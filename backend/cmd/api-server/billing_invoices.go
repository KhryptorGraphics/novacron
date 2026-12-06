package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// Invoicing turns measured usage into numbered, priced documents. The rate
// card (usageRates) prices the platform's own resources; a marketplace offer
// prices its guests at the operator's rates, and those lines carry the offer,
// order and operator ids plus a platform fee so Phase 4 can pay the operator
// out. This file is pure pricing + persistence: no clock beyond
// previousMonthUTC, no network.

// usageAggregate is one grouped bucket of measured consumption: an event type
// for a specific resource (a VM or job id, or "" for unattributed).
type usageAggregate struct {
	EventType  string
	ResourceID string
	Quantity   float64
}

// orderPricing is the per-order snapshot that overrides the platform rate card
// for marketplace guests. Phase 4 fills the map; Phase 3 callers pass it empty.
type orderPricing struct {
	OrderID     string
	OfferID     string
	OfferTitle  string
	OperatorOrg string
	Rates       usageRates
	TakeRate    float64
}

// invoiceLine is one priced line on an invoice. takeRate is unexported: it
// carries the platform fee rate from buildInvoiceLines to the fee computation
// without appearing on the wire.
type invoiceLine struct {
	Kind         string  `json:"kind"`
	Description  string  `json:"description"`
	Unit         string  `json:"unit"`
	Quantity     float64 `json:"quantity"`
	UnitPriceUSD float64 `json:"unit_price_usd"`
	AmountCents  int64   `json:"amount_cents"`
	FeeCents     int64   `json:"fee_cents"`
	OrderID      string  `json:"order_id,omitempty"`
	OfferID      string  `json:"offer_id,omitempty"`
	OperatorOrg  string  `json:"operator_organization_id,omitempty"`

	takeRate float64
}

// centsFor is the single money-rounding rule: quantity times unit price, in
// cents, rounded to the nearest cent.
func centsFor(quantity, unitPriceUSD float64) int64 {
	return int64(math.Round(quantity * unitPriceUSD * 100))
}

// usageLineSpec maps an event type onto its invoice kind, unit and human
// label, or returns ok=false for an event type nothing bills.
func usageLineSpec(eventType string) (kind, unit, label string, ok bool) {
	switch eventType {
	case "egress_bytes":
		return "egress", "GB", "Network egress", true
	case "vcpu_seconds":
		return "vcpu", "vCPU hour", "Compute", true
	case "job_seconds":
		return "job", "job second", "Fabric jobs", true
	case "migration":
		return "migration", "migration", "Migrations", true
	default:
		return "", "", "", false
	}
}

// billableQuantity converts a raw measured quantity into the unit an invoice
// line shows (bytes -> GB, seconds -> hours; jobs and migrations pass through).
func billableQuantity(kind string, raw float64) float64 {
	switch kind {
	case "egress":
		return raw / (1 << 30)
	case "vcpu":
		return raw / 3600.0
	default:
		return raw
	}
}

// rateFor picks the rate-card value that prices one kind.
func rateFor(rates usageRates, kind string) float64 {
	switch kind {
	case "egress":
		return rates.PerGBEgress
	case "vcpu":
		return rates.PerVCPUHour
	case "job":
		return rates.PerJobSecond
	case "migration":
		return rates.PerMigration
	default:
		return 0
	}
}

// kindToLabel recovers the unit and label for a kind already resolved by
// usageLineSpec, for the platform aggregation pass.
func kindToLabel(kind string) (unit, label string) {
	switch kind {
	case "egress":
		return "GB", "Network egress"
	case "vcpu":
		return "vCPU hour", "Compute"
	case "job":
		return "job second", "Fabric jobs"
	case "migration":
		return "migration", "Migrations"
	default:
		return "", ""
	}
}

// buildInvoiceLines turns grouped usage into priced lines. Usage for a
// resource that is NOT a marketplace order is summed into at most four platform
// lines (one per kind) at the platform rate card. Usage for a resource that IS
// an order yields one marketplace line per (order, event type), priced at that
// order's snapshot rates, with the platform fee carved out. Zero-amount lines
// are dropped: a rate of zero means "measured but unpriced", not a line.
func buildInvoiceLines(aggs []usageAggregate, rates usageRates, orders map[string]orderPricing) []invoiceLine {
	platformQty := map[string]float64{} // kind -> quantity
	type mpKey struct {
		orderID string
		event   string
	}
	mp := map[mpKey]*invoiceLine{}

	for _, agg := range aggs {
		kind, _, _, ok := usageLineSpec(agg.EventType)
		if !ok {
			continue
		}
		qty := billableQuantity(kind, agg.Quantity)

		if op, isOrder := orders[agg.ResourceID]; isOrder {
			key := mpKey{op.OrderID, agg.EventType}
			line := mp[key]
			if line == nil {
				unit, label := kindToLabel(kind)
				line = &invoiceLine{
					Kind:        "marketplace",
					Description: fmt.Sprintf("Marketplace: %s: %s", op.OfferTitle, label),
					Unit:        unit,
					OrderID:     op.OrderID,
					OfferID:     op.OfferID,
					OperatorOrg: op.OperatorOrg,
					takeRate:    op.TakeRate,
				}
				mp[key] = line
			}
			line.Quantity += qty
			line.UnitPriceUSD = rateFor(op.Rates, kind)
			continue
		}
		platformQty[kind] += qty
	}

	var lines []invoiceLine
	for kind, qty := range platformQty {
		price := rateFor(rates, kind)
		unit, label := kindToLabel(kind)
		amount := centsFor(qty, price)
		if amount == 0 {
			continue
		}
		lines = append(lines, invoiceLine{
			Kind: kind, Description: label, Unit: unit,
			Quantity: qty, UnitPriceUSD: price, AmountCents: amount,
		})
	}
	for _, line := range mp {
		line.AmountCents = centsFor(line.Quantity, line.UnitPriceUSD)
		if line.AmountCents == 0 {
			continue
		}
		line.FeeCents = int64(math.Round(float64(line.AmountCents) * line.takeRate))
		ln := *line
		ln.takeRate = 0 // wire shape carries no rate
		lines = append(lines, ln)
	}
	return lines
}

// previousMonthUTC returns the calendar month before now in UTC, as [start,
// end) instants. December wraps to the previous year's January.
func previousMonthUTC(now time.Time) (start, end time.Time) {
	u := now.UTC()
	first := time.Date(u.Year(), u.Month(), 1, 0, 0, 0, 0, time.UTC)
	return first.AddDate(0, -1, 0), first
}

// invoiceFromDB is the wire shape of a stored invoice.
type invoiceFromDB struct {
	ID               string        `json:"id"`
	Number           string        `json:"number"`
	OrganizationID   string        `json:"organization_id"`
	PeriodStart      time.Time     `json:"period_start"`
	PeriodEnd        time.Time     `json:"period_end"`
	Currency         string        `json:"currency"`
	TotalCents       int64         `json:"total_cents"`
	Status           string        `json:"status"`
	PaymentProvider  string        `json:"payment_provider,omitempty"`
	PaymentReference string        `json:"payment_reference,omitempty"`
	PaymentURL       string        `json:"payment_url,omitempty"`
	IssuedAt         time.Time     `json:"issued_at"`
	PaidAt           *time.Time    `json:"paid_at,omitempty"`
	Lines            []invoiceLine `json:"lines,omitempty"`
}

// errInvalidInvoicePeriod rejects a window whose end is not after its start.
var errInvalidInvoicePeriod = errors.New("period_end must be after period_start")

// invoiceOverlapError names the non-void invoice a requested window overlaps.
// Usage is not marked as invoiced, so an overlapping window would bill (and
// pay out) the shared part twice.
type invoiceOverlapError struct{ ID, Number string }

func (e *invoiceOverlapError) Error() string {
	return fmt.Sprintf("period overlaps invoice %s (%s)", e.Number, e.ID)
}

const (
	// sqlLockOrgInvoices serializes invoice generation per organization so
	// the overlap check and the insert cannot interleave with another run.
	sqlLockOrgInvoices = `SELECT pg_advisory_xact_lock(hashtextextended('novacron.invoices:' || $1, 0))`
	// sqlOverlappingInvoice finds a non-void invoice of the org whose window
	// intersects [$2, $3), other than the exact same window (which is the
	// idempotent re-generation case).
	sqlOverlappingInvoice = `
		SELECT id::text, number FROM invoices
		WHERE organization_id = $1 AND status <> 'void'
		  AND period_start < $3 AND period_end > $2
		  AND NOT (period_start = $2 AND period_end = $3)
		ORDER BY period_start LIMIT 1`
)

// generateInvoice aggregates one org's usage in [start, end) and, if anything
// is billable, inserts an invoice with its lines. It is idempotent per
// (org, period): a second call for the same window returns the existing id
// with created=false and never touches the lines. A window with end <= start
// returns errInvalidInvoicePeriod, and one that overlaps another non-void
// invoice of the org returns *invoiceOverlapError.
func generateInvoice(ctx context.Context, db *sql.DB, orgID string, start, end time.Time, rates usageRates) (invoiceID string, created bool, err error) {
	if db == nil {
		return "", false, fmt.Errorf("no database")
	}
	if !end.After(start) {
		return "", false, errInvalidInvoicePeriod
	}
	orders, err := loadOrderPricing(ctx, db, orgID)
	if err != nil {
		return "", false, err
	}
	aggs, err := aggregateUsage(ctx, db, orgID, start, end)
	if err != nil {
		return "", false, err
	}
	lines := buildInvoiceLines(aggs, rates, orders)
	if len(lines) == 0 {
		return "", false, nil
	}
	var total int64
	for _, l := range lines {
		total += l.AmountCents
	}
	rateJSON, _ := json.Marshal(rates)

	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return "", false, err
	}
	defer func() { _ = tx.Rollback() }()

	if _, err := tx.ExecContext(ctx, sqlLockOrgInvoices, orgID); err != nil {
		return "", false, err
	}
	var overlapID, overlapNumber string
	err = tx.QueryRowContext(ctx, sqlOverlappingInvoice, orgID, start, end).Scan(&overlapID, &overlapNumber)
	switch {
	case err == nil:
		return "", false, &invoiceOverlapError{ID: overlapID, Number: overlapNumber}
	case !errors.Is(err, sql.ErrNoRows):
		return "", false, err
	}

	// The id and number are minted here so the row satisfies number's NOT NULL
	// constraint in a single INSERT; the number is derived from the id.
	id := uuid.NewString()
	number := invoiceNumber(start, id)
	var insertedID string
	err = tx.QueryRowContext(ctx, `
		INSERT INTO invoices (id, number, organization_id, period_start, period_end, currency, total_cents, rate_card)
		VALUES ($1, $2, $3, $4, $5, 'usd', $6, $7)
		ON CONFLICT (organization_id, period_start, period_end) DO NOTHING
		RETURNING id`,
		id, number, orgID, start, end, total, rateJSON).Scan(&insertedID)
	switch {
	case err == sql.ErrNoRows:
		// A concurrent or earlier generate already wrote this window; leave
		// its lines untouched.
		var existing string
		if err := tx.QueryRowContext(ctx,
			`SELECT id FROM invoices WHERE organization_id = $1 AND period_start = $2 AND period_end = $3`,
			orgID, start, end).Scan(&existing); err != nil {
			return "", false, err
		}
		return existing, false, tx.Commit()
	case err != nil:
		return "", false, err
	}

	// Fresh invoice: add its lines.
	for _, l := range lines {
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO invoice_lines
				(invoice_id, kind, description, quantity, unit, unit_price_usd, amount_cents,
				 order_id, offer_id, operator_organization_id, fee_cents)
			VALUES
				($1, $2, $3, $4, $5, $6, $7, NULLIF($8,'')::uuid, NULLIF($9,'')::uuid, NULLIF($10,'')::uuid, $11)`,
			id, l.Kind, l.Description, l.Quantity, l.Unit, l.UnitPriceUSD, l.AmountCents,
			l.OrderID, l.OfferID, l.OperatorOrg, l.FeeCents); err != nil {
			return "", false, err
		}
	}
	if err := tx.Commit(); err != nil {
		return "", false, err
	}
	return id, true, nil
}

// invoiceNumber is INV-<YYYYMM of the period start>-<first 8 hex of the
// invoice id, upper case>: unique per period without exposing the whole id.
// id is always a canonical uuid minted by generateInvoice.
func invoiceNumber(periodStart time.Time, id string) string {
	return fmt.Sprintf("INV-%s-%s", periodStart.UTC().Format("200601"),
		strings.ToUpper(strings.ReplaceAll(id, "-", "")[:8]))
}

// aggregateUsage groups one org's usage in [start, end) by event type and
// resource. The resource id (VM or job) lets buildInvoiceLines route a
// marketplace guest onto its order's rates.
func aggregateUsage(ctx context.Context, db *sql.DB, orgID string, start, end time.Time) ([]usageAggregate, error) {
	rows, err := db.QueryContext(ctx, `
		SELECT event_type, COALESCE(vm_id::text, job_id::text, ''), SUM(quantity)
		FROM usage_events
		WHERE organization_id = $1 AND occurred_at >= $2 AND occurred_at < $3
		GROUP BY 1, 2`, orgID, start, end)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []usageAggregate
	for rows.Next() {
		var a usageAggregate
		if err := rows.Scan(&a.EventType, &a.ResourceID, &a.Quantity); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, rows.Err()
}

// loadOrderPricing returns, per VM id (text), the marketplace order pricing
// that overrides the platform rate card for orgID's guests: the order's price
// snapshot mapped onto usageRates (job rate 0: orders are KVM guests only) and
// its take rate. Orders that never got a VM are skipped.
func loadOrderPricing(ctx context.Context, db *sql.DB, orgID string) (map[string]orderPricing, error) {
	rows, err := db.QueryContext(ctx, `
		SELECT o.vm_id::text, o.id::text, o.offer_id::text, f.title, f.operator_organization_id::text,
		       o.usd_per_vcpu_hour, o.usd_per_gb_egress, o.usd_per_migration, o.take_rate
		FROM marketplace_orders o
		JOIN marketplace_offers f ON f.id = o.offer_id
		WHERE o.buyer_organization_id = $1 AND o.vm_id IS NOT NULL`, orgID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := map[string]orderPricing{}
	for rows.Next() {
		var vmID string
		var p orderPricing
		if err := rows.Scan(&vmID, &p.OrderID, &p.OfferID, &p.OfferTitle, &p.OperatorOrg,
			&p.Rates.PerVCPUHour, &p.Rates.PerGBEgress, &p.Rates.PerMigration, &p.TakeRate); err != nil {
			return nil, err
		}
		out[vmID] = p
	}
	return out, rows.Err()
}

// registerBillingInvoiceRoutes mounts the invoice API. root is the off-JWT
// router (the Stripe webhook lives in billing_stripe.go); apiRouter is the
// authenticated router.
func registerBillingInvoiceRoutes(root, apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, frontendURL string) {
	if db == nil {
		return
	}

	apiRouter.HandleFunc("/billing/invoices/generate", func(w http.ResponseWriter, r *http.Request) {
		if !hasAnyRole(r.Context(), "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "admin role required")
			return
		}
		var req struct {
			OrgID       string `json:"org_id"`
			PeriodStart string `json:"period_start"`
			PeriodEnd   string `json:"period_end"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)

		start, end := previousMonthUTC(time.Now())
		if req.PeriodStart != "" || req.PeriodEnd != "" {
			s, e, ok := parseInvoicePeriod(req.PeriodStart, req.PeriodEnd)
			if !ok {
				writeJSONError(w, http.StatusBadRequest, "period_start and period_end must be RFC3339")
				return
			}
			if !e.After(s) {
				writeJSONError(w, http.StatusBadRequest, errInvalidInvoicePeriod.Error())
				return
			}
			start, end = s, e
		}
		rates := loadUsageRates()

		// Collect peers first so the invoice covers the whole fabric.
		collected := map[string]peerCollectResult{}
		if vmManager != nil {
			peers := vmManager.MigrationPeers()
			delete(peers, selfNodeID())
			collected = collectPeerUsage(r.Context(), db, peers)
		}

		orgs := []string{}
		if req.OrgID != "" {
			orgs = []string{req.OrgID}
		} else {
			var err error
			orgs, err = orgsWithUsage(r.Context(), db, start, end)
			if err != nil {
				writeJSONError(w, http.StatusInternalServerError, "usage orgs query failed")
				return
			}
		}

		type gen struct {
			InvoiceID string `json:"invoice_id"`
			Created   bool   `json:"created"`
		}
		skip := []map[string]interface{}{}
		failed := []map[string]interface{}{}
		invoices := []gen{}
		for _, org := range orgs {
			id, created, err := generateInvoice(r.Context(), db, org, start, end, rates)
			var overlap *invoiceOverlapError
			switch {
			case errors.As(err, &overlap):
				if req.OrgID != "" {
					writeJSONError(w, http.StatusConflict, overlap.Error())
					return
				}
				skip = append(skip, map[string]interface{}{
					"organization_id": org, "reason": overlap.Error(),
					"overlapping_invoice_id": overlap.ID, "overlapping_invoice_number": overlap.Number,
				})
				continue
			case err != nil:
				// One organization's failure (e.g. bad imported usage) must
				// not stop the others from being invoiced.
				log.Printf("billing: invoice generation for org %s failed: %s", logSafe(org), logSafe(err.Error()))
				if req.OrgID != "" {
					writeJSONError(w, http.StatusInternalServerError, "invoice generation failed")
					return
				}
				failed = append(failed, map[string]interface{}{"organization_id": org, "reason": "invoice generation failed"})
				continue
			}
			if id == "" {
				skip = append(skip, map[string]interface{}{"organization_id": org, "reason": "no billable usage"})
				continue
			}
			invoices = append(invoices, gen{InvoiceID: id, Created: created})
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"invoices": invoices, "skipped": skip, "failed": failed, "collected": collected,
		})
	}).Methods(http.MethodPost)

	apiRouter.HandleFunc("/billing/invoices", func(w http.ResponseWriter, r *http.Request) {
		limit, offset, ok := listPage(w, r, marketplaceDefaultLimit, marketplaceMaxLimit)
		if !ok {
			return
		}
		scopeOrg, allOrgs, err := invoiceScope(r, db)
		if err != nil {
			writeJSONError(w, errStatusOf(err), "invoice access denied")
			return
		}
		status := strings.TrimSpace(r.URL.Query().Get("status"))
		query := `SELECT id, number, organization_id, period_start, period_end, currency,
		          total_cents, status, COALESCE(payment_provider,''), COALESCE(payment_reference,''),
		          COALESCE(payment_url,''), issued_at, paid_at
			FROM invoices WHERE 1=1`
		args := []interface{}{}
		if !allOrgs {
			args = append(args, scopeOrg)
			query += fmt.Sprintf(" AND organization_id = $%d", len(args))
		}
		if status != "" {
			args = append(args, status)
			query += fmt.Sprintf(" AND status = $%d", len(args))
		}
		args = append(args, limit+1, offset)
		query += fmt.Sprintf(" ORDER BY issued_at DESC, id DESC LIMIT $%d OFFSET $%d", len(args)-1, len(args))
		invoices, err := queryInvoices(r.Context(), db, query, args, false)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "invoice query failed")
			return
		}
		hasMore := len(invoices) > limit
		if hasMore {
			invoices = invoices[:limit]
		}
		writeJSON(w, http.StatusOK, pageBody("invoices", invoices, limit, offset, hasMore))
	}).Methods(http.MethodGet)

	apiRouter.HandleFunc("/billing/invoices/{id}", func(w http.ResponseWriter, r *http.Request) {
		scopeOrg, allOrgs, err := invoiceScope(r, db)
		if err != nil {
			writeJSONError(w, errStatusOf(err), "invoice access denied")
			return
		}
		id := mux.Vars(r)["id"]
		inv := fetchInvoice(r.Context(), db, id, allOrgs, scopeOrg, true)
		if inv.ID == "" {
			writeJSONError(w, http.StatusNotFound, "invoice not found")
			return
		}
		writeJSON(w, http.StatusOK, inv)
	}).Methods(http.MethodGet)

	apiRouter.HandleFunc("/billing/invoices/{id}/pay", func(w http.ResponseWriter, r *http.Request) {
		scopeOrg, allOrgs, err := invoiceScope(r, db)
		if err != nil {
			writeJSONError(w, errStatusOf(err), "invoice access denied")
			return
		}
		id := mux.Vars(r)["id"]
		invoicePay(w, r, db, id, allOrgs, scopeOrg, frontendURL)
	}).Methods(http.MethodPost)

	apiRouter.HandleFunc("/billing/invoices/{id}/mark-paid", func(w http.ResponseWriter, r *http.Request) {
		if !hasAnyRole(r.Context(), "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "admin role required")
			return
		}
		id := mux.Vars(r)["id"]
		var req struct {
			Reference string `json:"reference"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if strings.TrimSpace(req.Reference) == "" {
			writeJSONError(w, http.StatusBadRequest, "reference is required")
			return
		}
		res, err := db.ExecContext(r.Context(), `
			UPDATE invoices SET status='paid', paid_at=NOW(), payment_provider='manual', payment_reference=$2
			WHERE id = $1 AND status = 'open'`, id, req.Reference)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "mark paid failed")
			return
		}
		if n, _ := res.RowsAffected(); n == 0 {
			writeJSONError(w, http.StatusConflict, "invoice is not open")
			return
		}
		writeJSON(w, http.StatusOK, fetchInvoice(r.Context(), db, id, true, "", false))
	}).Methods(http.MethodPost)

	apiRouter.HandleFunc("/billing/invoices/{id}/void", func(w http.ResponseWriter, r *http.Request) {
		if !hasAnyRole(r.Context(), "admin", "super-admin") {
			writeJSONError(w, http.StatusForbidden, "admin role required")
			return
		}
		id := mux.Vars(r)["id"]
		res, err := db.ExecContext(r.Context(), `
			UPDATE invoices SET status='void', voided_at=NOW() WHERE id = $1 AND status = 'open'`, id)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "void failed")
			return
		}
		if n, _ := res.RowsAffected(); n == 0 {
			writeJSONError(w, http.StatusConflict, "invoice is not open")
			return
		}
		writeJSON(w, http.StatusOK, fetchInvoice(r.Context(), db, id, true, "", false))
	}).Methods(http.MethodPost)
}

// parseInvoicePeriod parses RFC3339 start/end; ok=false when either is missing
// or unparseable.
func parseInvoicePeriod(startStr, endStr string) (start, end time.Time, ok bool) {
	if startStr == "" || endStr == "" {
		return time.Time{}, time.Time{}, false
	}
	s, err := time.Parse(time.RFC3339, startStr)
	if err != nil {
		return time.Time{}, time.Time{}, false
	}
	e, err := time.Parse(time.RFC3339, endStr)
	if err != nil {
		return time.Time{}, time.Time{}, false
	}
	return s.UTC(), e.UTC(), true
}

// invoiceScope resolves the caller's organization for invoice reads: admins
// see all (or ?org_id=), everyone else only their own.
func invoiceScope(r *http.Request, db *sql.DB) (orgID string, allOrgs bool, err error) {
	role, _ := r.Context().Value("role").(string)
	if role == "admin" || role == "super-admin" {
		if q := strings.TrimSpace(r.URL.Query().Get("org_id")); q != "" {
			return q, false, nil
		}
		return "", true, nil
	}
	orgID, _, err = callerOrganization(r.Context(), db)
	if err != nil {
		return "", false, err
	}
	return orgID, false, nil
}

// orgsWithUsage lists organizations that have usage in [start, end).
func orgsWithUsage(ctx context.Context, db *sql.DB, start, end time.Time) ([]string, error) {
	rows, err := db.QueryContext(ctx, `
		SELECT DISTINCT organization_id FROM usage_events
		WHERE occurred_at >= $1 AND occurred_at < $2`, start, end)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var org string
		if err := rows.Scan(&org); err != nil {
			return nil, err
		}
		out = append(out, org)
	}
	return out, rows.Err()
}

// queryInvoices runs an invoice SELECT; withLines attaches the line items.
func queryInvoices(ctx context.Context, db *sql.DB, query string, args []interface{}, withLines bool) ([]invoiceFromDB, error) {
	rows, err := db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []invoiceFromDB{}
	for rows.Next() {
		var inv invoiceFromDB
		var provider, reference, url string
		var paid sql.NullTime
		if err := rows.Scan(&inv.ID, &inv.Number, &inv.OrganizationID, &inv.PeriodStart, &inv.PeriodEnd,
			&inv.Currency, &inv.TotalCents, &inv.Status, &provider, &reference, &url, &inv.IssuedAt, &paid); err != nil {
			return nil, err
		}
		inv.PaymentProvider, inv.PaymentReference, inv.PaymentURL = provider, reference, url
		if paid.Valid {
			t := paid.Time
			inv.PaidAt = &t
		}
		if withLines {
			inv.Lines = invoiceLinesFor(ctx, db, inv.ID)
		}
		out = append(out, inv)
	}
	return out, rows.Err()
}

// fetchInvoice reads one invoice, scoped: allOrgs skips the org predicate.
func fetchInvoice(ctx context.Context, db *sql.DB, id string, allOrgs bool, scopeOrg string, withLines bool) invoiceFromDB {
	query := `SELECT id, number, organization_id, period_start, period_end, currency,
	          total_cents, status, COALESCE(payment_provider,''), COALESCE(payment_reference,''),
	          COALESCE(payment_url,''), issued_at, paid_at
		FROM invoices WHERE id = $1`
	args := []interface{}{id}
	if !allOrgs {
		args = append(args, scopeOrg)
		query += fmt.Sprintf(" AND organization_id = $%d", len(args))
	}
	list, err := queryInvoices(ctx, db, query, args, withLines)
	if err != nil || len(list) == 0 {
		return invoiceFromDB{}
	}
	return list[0]
}

// invoiceLinesFor reads an invoice's line items.
func invoiceLinesFor(ctx context.Context, db *sql.DB, invoiceID string) []invoiceLine {
	rows, err := db.QueryContext(ctx, `
		SELECT kind, description, quantity, unit, unit_price_usd, amount_cents,
		       COALESCE(order_id::text,''), COALESCE(offer_id::text,''),
		       COALESCE(operator_organization_id::text,''), fee_cents
		FROM invoice_lines WHERE invoice_id = $1 ORDER BY id`, invoiceID)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []invoiceLine
	for rows.Next() {
		var l invoiceLine
		if err := rows.Scan(&l.Kind, &l.Description, &l.Quantity, &l.Unit, &l.UnitPriceUSD,
			&l.AmountCents, &l.OrderID, &l.OfferID, &l.OperatorOrg, &l.FeeCents); err != nil {
			return nil
		}
		out = append(out, l)
	}
	return out
}

// sqlRecordCheckoutSession stores a new checkout session on an open invoice
// whose reference is still the one the caller read.
const sqlRecordCheckoutSession = `
	UPDATE invoices SET payment_url = $2, payment_reference = $3
	WHERE id = $1 AND status = 'open' AND COALESCE(payment_reference, '') = $4`

// invoicePay is the Stripe checkout step. It reads the invoice, requires it be
// open, and hands the total to the gateway (billing_stripe.go).
func invoicePay(w http.ResponseWriter, r *http.Request, db *sql.DB, id string, allOrgs bool, scopeOrg, frontendURL string) {
	inv := fetchInvoice(r.Context(), db, id, allOrgs, scopeOrg, false)
	if inv.ID == "" {
		writeJSONError(w, http.StatusNotFound, "invoice not found")
		return
	}
	if inv.Status != "open" {
		writeJSONError(w, http.StatusConflict, "invoice is not open")
		return
	}
	cfg := loadStripeConfig()
	if !cfg.enabled() {
		writeJSONError(w, http.StatusServiceUnavailable, "payment gateway not configured")
		return
	}
	// The webhook settles the invoice only for the session stored in
	// payment_reference, so a session the payer may still complete is reused
	// rather than replaced; a completed one is awaiting its webhook.
	if strings.HasPrefix(inv.PaymentReference, "cs_") && isHTTPSURL(inv.PaymentURL) {
		status, err := cfg.checkoutSessionStatus(r.Context(), inv.PaymentReference)
		if err != nil {
			log.Printf("billing: invoice %s checkout session lookup failed: %s", id, logSafe(err.Error()))
			writeJSONError(w, http.StatusBadGateway, "payment gateway error")
			return
		}
		switch status {
		case "open":
			writeJSON(w, http.StatusOK, map[string]interface{}{"payment_url": inv.PaymentURL})
			return
		case "complete":
			writeJSONError(w, http.StatusConflict, "payment already submitted; awaiting confirmation")
			return
		}
	}
	successURL := frontendURL + "/billing?invoice=" + id + "&paid=1"
	cancelURL := frontendURL + "/billing?invoice=" + id
	sessionID, url, err := cfg.createCheckoutSession(r.Context(), id, inv.Number, inv.Currency, inv.TotalCents, successURL, cancelURL)
	if err != nil {
		log.Printf("billing: invoice %s checkout session failed: %s", id, logSafe(err.Error()))
		writeJSONError(w, http.StatusBadGateway, "payment gateway error")
		return
	}
	// Compare-and-set on the previous reference: of two concurrent pays only
	// one stores its session, so the stored session is the one handed out.
	res, err := db.ExecContext(r.Context(), sqlRecordCheckoutSession, id, url, sessionID, inv.PaymentReference)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to record payment session")
		return
	}
	if n, _ := res.RowsAffected(); n == 0 {
		writeJSONError(w, http.StatusConflict, "invoice payment changed; retry")
		return
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{"payment_url": url})
}
