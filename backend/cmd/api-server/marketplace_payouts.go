package main

// Marketplace payouts, operator earnings and the admin overview. An operator
// earns the marketplace lines of PAID invoices less the platform fee each line
// carries; POST /payouts/generate gathers every unpaid-out line per operator
// into one accrued payout, and POST /payouts/{id}/pay settles it by Stripe
// transfer (when Stripe is configured and the operator has a connected
// account) or by a manual reference.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/gorilla/mux"
	"github.com/lib/pq"
)

type marketplacePayout struct {
	ID                     string     `json:"id"`
	OperatorOrganizationID string     `json:"operator_organization_id"`
	OperatorName           string     `json:"operator_name"`
	GrossCents             int64      `json:"gross_cents"`
	FeeCents               int64      `json:"fee_cents"`
	NetCents               int64      `json:"net_cents"`
	Status                 string     `json:"status"`
	PaymentProvider        string     `json:"payment_provider"`
	PaymentReference       string     `json:"payment_reference"`
	CreatedAt              time.Time  `json:"created_at"`
	PaidAt                 *time.Time `json:"paid_at"`
}

// Payout statements. Each SELECT list is the column order scanPayout reads.
const (
	sqlPayoutByID = `
	SELECT p.id::text, p.operator_organization_id::text, COALESCE(op.display_name, ''),
	       p.gross_cents, p.fee_cents, p.net_cents, p.status, p.payment_provider, p.payment_reference,
	       p.created_at, p.paid_at
	FROM marketplace_payouts p
	LEFT JOIN marketplace_operators op ON op.organization_id = p.operator_organization_id
	WHERE p.id = $1`
	// sqlPayoutsByIDs: the payouts whose ids are in the text array $1.
	sqlPayoutsByIDs = `
	SELECT p.id::text, p.operator_organization_id::text, COALESCE(op.display_name, ''),
	       p.gross_cents, p.fee_cents, p.net_cents, p.status, p.payment_provider, p.payment_reference,
	       p.created_at, p.paid_at
	FROM marketplace_payouts p
	LEFT JOIN marketplace_operators op ON op.organization_id = p.operator_organization_id
	WHERE p.id::text = ANY($1)
	ORDER BY p.created_at DESC`
	sqlPayoutsPage = `
	SELECT p.id::text, p.operator_organization_id::text, COALESCE(op.display_name, ''),
	       p.gross_cents, p.fee_cents, p.net_cents, p.status, p.payment_provider, p.payment_reference,
	       p.created_at, p.paid_at
	FROM marketplace_payouts p
	LEFT JOIN marketplace_operators op ON op.organization_id = p.operator_organization_id
	ORDER BY p.created_at DESC, p.id DESC LIMIT $1 OFFSET $2`
	sqlOperatorPayoutsPage = `
	SELECT p.id::text, p.operator_organization_id::text, COALESCE(op.display_name, ''),
	       p.gross_cents, p.fee_cents, p.net_cents, p.status, p.payment_provider, p.payment_reference,
	       p.created_at, p.paid_at
	FROM marketplace_payouts p
	LEFT JOIN marketplace_operators op ON op.organization_id = p.operator_organization_id
	WHERE p.operator_organization_id = $1
	ORDER BY p.created_at DESC, p.id DESC LIMIT $2 OFFSET $3`
)

func scanPayout(s rowScanner) (marketplacePayout, error) {
	var p marketplacePayout
	var paid sql.NullTime
	err := s.Scan(&p.ID, &p.OperatorOrganizationID, &p.OperatorName, &p.GrossCents, &p.FeeCents, &p.NetCents,
		&p.Status, &p.PaymentProvider, &p.PaymentReference, &p.CreatedAt, &paid)
	if paid.Valid {
		t := paid.Time
		p.PaidAt = &t
	}
	return p, err
}

// queryPayouts runs one of the payout statements above.
func (m *marketplace) queryPayouts(ctx context.Context, query string, args ...interface{}) ([]marketplacePayout, error) {
	rows, err := m.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []marketplacePayout{}
	for rows.Next() {
		p, err := scanPayout(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

func (m *marketplace) registerPayoutRoutes(r *mux.Router) {
	r.HandleFunc("/payouts/generate", m.generatePayouts).Methods(http.MethodPost)
	r.HandleFunc("/payouts", m.listPayouts).Methods(http.MethodGet)
	r.HandleFunc("/payouts/{id}/pay", m.payPayout).Methods(http.MethodPost)
	r.HandleFunc("/earnings", m.earnings).Methods(http.MethodGet)
	r.HandleFunc("/admin/stats", m.adminStats).Methods(http.MethodGet)
}

// generateOperatorPayouts creates one accrued payout per operator that has
// marketplace lines on paid invoices not yet paid out, and stamps those lines
// with it. The line UPDATE locks the rows it stamps, so a concurrent run
// cannot count a line twice; an operator whose lines were taken meanwhile
// gets no payout. Returns the new payout ids.
func generateOperatorPayouts(ctx context.Context, db *sql.DB) ([]string, error) {
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = tx.Rollback() }()

	rows, err := tx.QueryContext(ctx, `
		SELECT DISTINCT l.operator_organization_id::text
		FROM invoice_lines l JOIN invoices i ON i.id = l.invoice_id
		WHERE l.kind = 'marketplace' AND l.payout_id IS NULL AND i.status = 'paid'
		  AND l.operator_organization_id IS NOT NULL`)
	if err != nil {
		return nil, err
	}
	var operators []string
	for rows.Next() {
		var op string
		if err := rows.Scan(&op); err != nil {
			rows.Close()
			return nil, err
		}
		operators = append(operators, op)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, err
	}

	ids := []string{}
	for _, op := range operators {
		var id string
		if err := tx.QueryRowContext(ctx, `
			INSERT INTO marketplace_payouts (operator_organization_id, gross_cents, fee_cents, net_cents)
			VALUES ($1, 0, 0, 0) RETURNING id::text`, op).Scan(&id); err != nil {
			return nil, err
		}
		var gross, fee int64
		var lines int
		if err := tx.QueryRowContext(ctx, `
			WITH stamped AS (
				UPDATE invoice_lines l SET payout_id = $1
				FROM invoices i
				WHERE i.id = l.invoice_id AND l.kind = 'marketplace' AND l.payout_id IS NULL
				  AND i.status = 'paid' AND l.operator_organization_id = $2
				RETURNING l.amount_cents, l.fee_cents)
			SELECT COALESCE(SUM(amount_cents), 0), COALESCE(SUM(fee_cents), 0), COUNT(*) FROM stamped`,
			id, op).Scan(&gross, &fee, &lines); err != nil {
			return nil, err
		}
		if lines == 0 {
			if _, err := tx.ExecContext(ctx, `DELETE FROM marketplace_payouts WHERE id = $1`, id); err != nil {
				return nil, err
			}
			continue
		}
		if _, err := tx.ExecContext(ctx, `
			UPDATE marketplace_payouts SET gross_cents = $2, fee_cents = $3, net_cents = $4 WHERE id = $1`,
			id, gross, fee, payoutNet(gross, fee)); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, tx.Commit()
}

// payoutNet is what the operator receives: gross less the platform fee.
func payoutNet(gross, fee int64) int64 { return gross - fee }

func (m *marketplace) generatePayouts(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	ids, err := generateOperatorPayouts(r.Context(), m.db)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "payout generation failed")
		return
	}
	payouts := []marketplacePayout{}
	if len(ids) > 0 {
		payouts, err = m.queryPayouts(r.Context(), sqlPayoutsByIDs, pq.Array(ids))
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "payout read failed")
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{"payouts": payouts})
}

func (m *marketplace) listPayouts(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	var payouts []marketplacePayout
	var err error
	var limit, offset int
	switch {
	case mpIsAdmin(ctx):
		var ok bool
		if limit, offset, ok = marketplacePage(w, r); !ok {
			return
		}
		payouts, err = m.queryPayouts(ctx, sqlPayoutsPage, limit+1, offset)
	case mpIsOperator(ctx):
		orgID, _, ok := m.caller(w, r)
		if !ok {
			return
		}
		if limit, offset, ok = marketplacePage(w, r); !ok {
			return
		}
		payouts, err = m.queryPayouts(ctx, sqlOperatorPayoutsPage, orgID, limit+1, offset)
	default:
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "payout query failed")
		return
	}
	hasMore := len(payouts) > limit
	if hasMore {
		payouts = payouts[:limit]
	}
	writeJSON(w, http.StatusOK, pageBody("payouts", payouts, limit, offset, hasMore))
}

func (m *marketplace) payPayout(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	id := mux.Vars(r)["id"]
	var in struct {
		Reference string `json:"reference"`
	}
	// The body is optional: a Stripe payout needs no reference.
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&in); err != nil && !errors.Is(err, io.EOF) {
		writeJSONError(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	in.Reference = strings.TrimSpace(in.Reference)
	if !isUUID(id) {
		writeJSONError(w, http.StatusNotFound, "payout not found")
		return
	}
	ctx := r.Context()

	// The status row is locked while it is read and moved on, so two
	// concurrent pays cannot both start a transfer or both settle manually.
	tx, err := m.db.BeginTx(ctx, nil)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "payout pay failed")
		return
	}
	defer func() { _ = tx.Rollback() }()
	var status, account string
	var net int64
	err = tx.QueryRowContext(ctx, sqlLockPayout, id).Scan(&status, &net, &account)
	if errors.Is(err, sql.ErrNoRows) {
		writeJSONError(w, http.StatusNotFound, "payout not found")
		return
	}
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "payout query failed")
		return
	}
	stripe := loadStripeConfig()
	viaStripe := stripe.enabled() && account != ""
	switch {
	case status == "paying" && !viaStripe:
		// A transfer may already have reached Stripe: only Stripe can settle it.
		writeJSONError(w, http.StatusConflict, "payout has a Stripe transfer in flight; configure Stripe to resume it")
		return
	case status != "accrued" && status != "paying":
		writeJSONError(w, http.StatusConflict, "payout is not accrued")
		return
	}

	if !viaStripe {
		if in.Reference == "" {
			writeJSONError(w, http.StatusBadRequest, "reference is required when the payout is not paid through Stripe")
			return
		}
		if _, err := tx.ExecContext(ctx, sqlSettlePayout, id, "manual", in.Reference, status); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "payout update failed")
			return
		}
		if err := tx.Commit(); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "payout commit failed")
			return
		}
		m.writePayout(ctx, w, id)
		return
	}

	// Stripe: commit 'paying' BEFORE any money moves, so a lost reply, a
	// client disconnect or a failed bookkeeping write leaves a payout that a
	// retry resumes (same Idempotency-Key, transfer_group lookup) rather than
	// an 'accrued' one a retry pays again.
	resuming := status == "paying"
	if !resuming {
		if _, err := tx.ExecContext(ctx, sqlMarkPayoutPaying, id); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "payout update failed")
			return
		}
	}
	if err := tx.Commit(); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "payout commit failed")
		return
	}

	// The transfer and its bookkeeping run on a context the client cannot
	// cancel: once Stripe may have accepted, the outcome must be recorded.
	bg, cancel := context.WithTimeout(context.WithoutCancel(ctx), payoutSettleTimeout)
	defer cancel()
	if _, err := settleStripePayout(bg, m.db, stripe, id, net, account, resuming); err != nil {
		log.Printf("marketplace: payout %s stripe transfer failed (left paying; retry resumes it): %s", id, logSafe(err.Error()))
		writeJSONError(w, http.StatusBadGateway, "stripe transfer failed; the payout stays paying and a retry resumes it")
		return
	}
	m.writePayout(bg, w, id)
}

// payoutSettleTimeout bounds the Stripe transfer plus its bookkeeping.
const payoutSettleTimeout = 60 * time.Second

const (
	sqlLockPayout = `
		SELECT p.status, p.net_cents, COALESCE(op.stripe_account_id, '')
		FROM marketplace_payouts p
		LEFT JOIN marketplace_operators op ON op.organization_id = p.operator_organization_id
		WHERE p.id = $1 FOR UPDATE OF p`
	sqlMarkPayoutPaying = `
		UPDATE marketplace_payouts SET status = 'paying', payment_provider = 'stripe'
		WHERE id = $1 AND status = 'accrued'`
	// sqlSettlePayout is guarded by the status the caller saw, so a settle
	// never overwrites a payout another request already settled.
	sqlSettlePayout = `
		UPDATE marketplace_payouts SET status = 'paid', paid_at = NOW(), payment_provider = $2, payment_reference = $3
		WHERE id = $1 AND status = $4`
)

// settleStripePayout makes (or, when resuming a 'paying' payout, finds) the
// payout's transfer and marks the payout paid with its id. Every transfer
// attempt for one payout carries the same Idempotency-Key, and a resumed
// payout first looks for a transfer already made in its transfer_group, so
// a payout is never transferred twice.
func settleStripePayout(ctx context.Context, db *sql.DB, stripe stripeConfig, payoutID string, net int64, account string, resuming bool) (string, error) {
	transferID := ""
	if resuming {
		found, err := stripe.findTransferByGroup(ctx, payoutID)
		if err != nil {
			return "", fmt.Errorf("look up existing transfer: %w", err)
		}
		transferID = found
	}
	if transferID == "" {
		created, err := stripe.createTransfer(ctx, net, account, payoutID)
		if err != nil {
			return "", err
		}
		transferID = created
	}
	if _, err := db.ExecContext(ctx, sqlSettlePayout, payoutID, "stripe", transferID, "paying"); err != nil {
		return "", fmt.Errorf("record transfer %s: %w", transferID, err)
	}
	return transferID, nil
}

// writePayout answers with the payout's current row.
func (m *marketplace) writePayout(ctx context.Context, w http.ResponseWriter, id string) {
	payouts, err := m.queryPayouts(ctx, sqlPayoutByID, id)
	if err != nil || len(payouts) != 1 {
		writeJSONError(w, http.StatusInternalServerError, "payout read failed")
		return
	}
	writeJSON(w, http.StatusOK, payouts[0])
}

type offerEarnings struct {
	OfferID    string `json:"offer_id"`
	Title      string `json:"title"`
	GrossCents int64  `json:"gross_cents"`
	NetCents   int64  `json:"net_cents"`
	Orders     int    `json:"orders"`
}

type monthEarnings struct {
	Month      string `json:"month"`
	GrossCents int64  `json:"gross_cents"`
	NetCents   int64  `json:"net_cents"`
}

type operatorEarnings struct {
	PendingCents int64           `json:"pending_cents"`
	AccruedCents int64           `json:"accrued_cents"`
	PaidCents    int64           `json:"paid_cents"`
	ByOffer      []offerEarnings `json:"by_offer"`
	Monthly      []monthEarnings `json:"monthly"`
}

// earningsMonths lists the 12 calendar months ending with now's month (UTC),
// oldest first, as "YYYY-MM".
func earningsMonths(now time.Time) []string {
	u := now.UTC()
	first := time.Date(u.Year(), u.Month(), 1, 0, 0, 0, 0, time.UTC)
	out := make([]string, 12)
	for i := range 12 {
		out[i] = first.AddDate(0, i-11, 0).Format("2006-01")
	}
	return out
}

// loadOperatorEarnings sums an operator's net earnings by stage: pending
// (lines on open invoices), accrued (lines on paid invoices not yet paid out,
// plus accrued payouts) and paid, then per offer and per month for the last
// 12 months (void invoices excluded throughout).
func loadOperatorEarnings(ctx context.Context, db *sql.DB, orgID string, now time.Time) (operatorEarnings, error) {
	var e operatorEarnings
	var linesAccrued, payoutsAccrued int64
	if err := db.QueryRowContext(ctx, `
		SELECT COALESCE(SUM(l.amount_cents - l.fee_cents) FILTER (WHERE i.status = 'open'), 0),
		       COALESCE(SUM(l.amount_cents - l.fee_cents) FILTER (WHERE i.status = 'paid' AND l.payout_id IS NULL), 0)
		FROM invoice_lines l JOIN invoices i ON i.id = l.invoice_id
		WHERE l.kind = 'marketplace' AND l.operator_organization_id = $1`, orgID).Scan(&e.PendingCents, &linesAccrued); err != nil {
		return e, err
	}
	if err := db.QueryRowContext(ctx, `
		SELECT COALESCE(SUM(net_cents) FILTER (WHERE status IN ('accrued', 'paying')), 0),
		       COALESCE(SUM(net_cents) FILTER (WHERE status = 'paid'), 0)
		FROM marketplace_payouts WHERE operator_organization_id = $1`, orgID).Scan(&payoutsAccrued, &e.PaidCents); err != nil {
		return e, err
	}
	e.AccruedCents = linesAccrued + payoutsAccrued

	rows, err := db.QueryContext(ctx, `
		SELECT f.id::text, f.title,
		       COALESCE(SUM(l.amount_cents), 0), COALESCE(SUM(l.amount_cents - l.fee_cents), 0),
		       (SELECT COUNT(*) FROM marketplace_orders o WHERE o.offer_id = f.id)
		FROM marketplace_offers f
		LEFT JOIN (invoice_lines l JOIN invoices i ON i.id = l.invoice_id AND i.status <> 'void')
		       ON l.offer_id = f.id AND l.kind = 'marketplace'
		WHERE f.operator_organization_id = $1
		GROUP BY f.id, f.title, f.created_at
		ORDER BY f.created_at`, orgID)
	if err != nil {
		return e, err
	}
	e.ByOffer = []offerEarnings{}
	for rows.Next() {
		var oe offerEarnings
		if err := rows.Scan(&oe.OfferID, &oe.Title, &oe.GrossCents, &oe.NetCents, &oe.Orders); err != nil {
			rows.Close()
			return e, err
		}
		e.ByOffer = append(e.ByOffer, oe)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return e, err
	}

	months := earningsMonths(now)
	since, _ := time.Parse("2006-01", months[0])
	byMonth := map[string]monthEarnings{}
	rows, err = db.QueryContext(ctx, `
		SELECT to_char(date_trunc('month', i.period_start AT TIME ZONE 'UTC'), 'YYYY-MM'),
		       SUM(l.amount_cents), SUM(l.amount_cents - l.fee_cents)
		FROM invoice_lines l JOIN invoices i ON i.id = l.invoice_id
		WHERE l.kind = 'marketplace' AND l.operator_organization_id = $1
		  AND i.status <> 'void' AND i.period_start >= $2
		GROUP BY 1`, orgID, since)
	if err != nil {
		return e, err
	}
	for rows.Next() {
		var me monthEarnings
		if err := rows.Scan(&me.Month, &me.GrossCents, &me.NetCents); err != nil {
			rows.Close()
			return e, err
		}
		byMonth[me.Month] = me
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return e, err
	}
	e.Monthly = make([]monthEarnings, 0, len(months))
	for _, mo := range months {
		me := byMonth[mo]
		me.Month = mo
		e.Monthly = append(e.Monthly, me)
	}
	return e, nil
}

func (m *marketplace) earnings(w http.ResponseWriter, r *http.Request) {
	if !mpIsOperator(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "operator role required")
		return
	}
	orgID, _, ok := m.caller(w, r)
	if !ok {
		return
	}
	e, err := loadOperatorEarnings(r.Context(), m.db, orgID, time.Now())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "earnings query failed")
		return
	}
	writeJSON(w, http.StatusOK, e)
}

type marketplaceStats struct {
	GMVCents     int64            `json:"gmv_cents"`
	FeeCents     int64            `json:"fee_cents"`
	Operators    int              `json:"operators"`
	ActiveOffers int              `json:"active_offers"`
	Orders       map[string]int64 `json:"orders"`
}

func loadMarketplaceStats(ctx context.Context, db *sql.DB) (marketplaceStats, error) {
	s := marketplaceStats{Orders: map[string]int64{
		"provisioning": 0, "active": 0, "completed": 0, "cancelled": 0, "failed": 0,
	}}
	if err := db.QueryRowContext(ctx, `
		SELECT COALESCE(SUM(l.amount_cents), 0), COALESCE(SUM(l.fee_cents), 0)
		FROM invoice_lines l JOIN invoices i ON i.id = l.invoice_id
		WHERE l.kind = 'marketplace' AND i.status <> 'void'`).Scan(&s.GMVCents, &s.FeeCents); err != nil {
		return s, err
	}
	if err := db.QueryRowContext(ctx, `
		SELECT (SELECT COUNT(*) FROM marketplace_operators),
		       (SELECT COUNT(*) FROM marketplace_offers WHERE status = 'active')`).Scan(&s.Operators, &s.ActiveOffers); err != nil {
		return s, err
	}
	rows, err := db.QueryContext(ctx, `SELECT status, COUNT(*) FROM marketplace_orders GROUP BY status`)
	if err != nil {
		return s, err
	}
	defer rows.Close()
	for rows.Next() {
		var status string
		var n int64
		if err := rows.Scan(&status, &n); err != nil {
			return s, err
		}
		s.Orders[status] = n
	}
	return s, rows.Err()
}

func (m *marketplace) adminStats(w http.ResponseWriter, r *http.Request) {
	if !mpIsAdmin(r.Context()) {
		writeJSONError(w, http.StatusForbidden, "admin role required")
		return
	}
	s, err := loadMarketplaceStats(r.Context(), m.db)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "stats query failed")
		return
	}
	writeJSON(w, http.StatusOK, s)
}
