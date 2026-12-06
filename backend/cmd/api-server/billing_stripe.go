package main

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/mux"
)

// Stripe payment links, standard library only (no SDK dependency). A checkout
// session is created per invoice; the webhook marks the invoice paid when
// Stripe confirms the session completed. Signature verification follows
// Stripe's documented scheme (t=<unix>,v1=<hex> over "<t>.<payload>").

// stripeConfig is the gateway surface, read from env on every call so an
// operator can rotate keys without a restart.
type stripeConfig struct {
	SecretKey     string
	WebhookSecret string
	APIBase       string
}

// loadStripeConfig reads STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET and
// STRIPE_API_BASE (default https://api.stripe.com).
func loadStripeConfig() stripeConfig {
	base := strings.TrimSpace(os.Getenv("STRIPE_API_BASE"))
	if base == "" {
		base = "https://api.stripe.com"
	}
	return stripeConfig{
		SecretKey:     strings.TrimSpace(os.Getenv("STRIPE_SECRET_KEY")),
		WebhookSecret: strings.TrimSpace(os.Getenv("STRIPE_WEBHOOK_SECRET")),
		APIBase:       base,
	}
}

// enabled reports whether a secret key is configured; without one the pay
// route answers 503 rather than pretending a gateway exists.
func (c stripeConfig) enabled() bool { return c.SecretKey != "" }

// createCheckoutSession creates a one-shot payment checkout session for the
// invoice total and returns its id and hosted URL. The URL is where the pay
// route sends the payer's browser, so anything but an https URL with a host
// is refused before it can be stored.
func (c stripeConfig) createCheckoutSession(ctx context.Context, invoiceID, invoiceNumber, currency string, totalCents int64, successURL, cancelURL string) (sessionID, checkoutURL string, err error) {
	form := url.Values{}
	form.Set("mode", "payment")
	form.Set("client_reference_id", invoiceID)
	form.Set("metadata[invoice_id]", invoiceID)
	form.Set("success_url", successURL)
	form.Set("cancel_url", cancelURL)
	form.Set("line_items[0][quantity]", "1")
	form.Set("line_items[0][price_data][currency]", strings.ToLower(currency))
	form.Set("line_items[0][price_data][unit_amount]", strconv.FormatInt(totalCents, 10))
	form.Set("line_items[0][price_data][product_data][name]", "NovaCron invoice "+invoiceNumber)

	reply, err := c.do(ctx, http.MethodPost, "/v1/checkout/sessions", form, "")
	if err != nil {
		return "", "", err
	}
	id, _ := reply["id"].(string)
	u, _ := reply["url"].(string)
	if id == "" || u == "" {
		return "", "", fmt.Errorf("stripe checkout session missing id or url")
	}
	if !isHTTPSURL(u) {
		return "", "", fmt.Errorf("stripe checkout session url is not https")
	}
	return id, u, nil
}

// checkoutSessionStatus reads a checkout session's status ("open",
// "complete" or "expired") so the pay route can reuse a live session instead
// of replacing the reference a payer may still complete.
func (c stripeConfig) checkoutSessionStatus(ctx context.Context, sessionID string) (string, error) {
	reply, err := c.do(ctx, http.MethodGet, "/v1/checkout/sessions/"+url.PathEscape(sessionID), nil, "")
	if err != nil {
		return "", err
	}
	status, _ := reply["status"].(string)
	if status == "" {
		return "", fmt.Errorf("stripe checkout session missing status")
	}
	return status, nil
}

// isHTTPSURL reports whether raw is an absolute https URL with a host.
func isHTTPSURL(raw string) bool {
	u, err := url.Parse(raw)
	return err == nil && u.Scheme == "https" && u.Host != ""
}

// payoutIdempotencyKey is the Idempotency-Key every transfer attempt for one
// payout carries, so a retried attempt can never create a second transfer.
func payoutIdempotencyKey(payoutID string) string { return "payout-" + payoutID }

// createTransfer moves net_cents to a connected account (the marketplace
// payout path) and returns the transfer id. The payout id is both the
// transfer_group and, through payoutIdempotencyKey, the Idempotency-Key.
func (c stripeConfig) createTransfer(ctx context.Context, amountCents int64, destinationAccount, payoutID string) (transferID string, err error) {
	form := url.Values{}
	form.Set("amount", strconv.FormatInt(amountCents, 10))
	form.Set("currency", "usd")
	form.Set("destination", destinationAccount)
	form.Set("transfer_group", payoutID)

	reply, err := c.do(ctx, http.MethodPost, "/v1/transfers", form, payoutIdempotencyKey(payoutID))
	if err != nil {
		return "", err
	}
	id, _ := reply["id"].(string)
	if id == "" {
		return "", fmt.Errorf("stripe transfer missing id")
	}
	return id, nil
}

// findTransferByGroup returns the id of a transfer already made for a payout
// (transfer_group = payout id), or "" when there is none. A payout left
// 'paying' is checked this way before it is retried, which also covers a
// retry after Stripe's 24 hour idempotency window.
func (c stripeConfig) findTransferByGroup(ctx context.Context, payoutID string) (string, error) {
	q := url.Values{}
	q.Set("transfer_group", payoutID)
	q.Set("limit", "1")
	reply, err := c.do(ctx, http.MethodGet, "/v1/transfers?"+q.Encode(), nil, "")
	if err != nil {
		return "", err
	}
	data, _ := reply["data"].([]interface{})
	if len(data) == 0 {
		return "", nil
	}
	first, _ := data[0].(map[string]interface{})
	id, _ := first["id"].(string)
	return id, nil
}

// do sends a request with the bearer token (form-encoded for POST, with an
// Idempotency-Key when one is given) and decodes the JSON reply. A non-2xx
// reply becomes an error carrying Stripe's error.message when present.
func (c stripeConfig) do(ctx context.Context, method, path string, form url.Values, idempotencyKey string) (map[string]interface{}, error) {
	endpoint := strings.TrimSuffix(c.APIBase, "/") + path
	var body io.Reader
	if form != nil {
		body = strings.NewReader(form.Encode())
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+c.SecretKey)
	if form != nil {
		req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	}
	if idempotencyKey != "" {
		req.Header.Set("Idempotency-Key", idempotencyKey)
	}

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("stripe request %s: %w", path, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))

	var out map[string]interface{}
	_ = json.Unmarshal(raw, &out)

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := fmt.Sprintf("stripe %s: %s", resp.Status, strings.TrimSpace(string(raw)))
		if errObj, ok := out["error"].(map[string]interface{}); ok {
			if m, ok := errObj["message"].(string); ok && m != "" {
				msg = m
			}
		}
		return nil, fmt.Errorf("%s", msg)
	}
	if out == nil {
		return nil, fmt.Errorf("stripe %s: unparseable reply", path)
	}
	return out, nil
}

// verifyStripeSignature checks Stripe's webhook signature header
// ("t=<unix>,v1=<hex>[,v1=<hex>...]") against the payload. It rejects a
// timestamp more than five minutes from now (replay window) and any payload
// whose HMAC does not match a listed v1.
func verifyStripeSignature(payload []byte, header, secret string, now time.Time) error {
	if secret == "" {
		return fmt.Errorf("no webhook secret configured")
	}
	var ts int64
	var sigs [][]byte
	for _, part := range strings.Split(header, ",") {
		kv := strings.SplitN(strings.TrimSpace(part), "=", 2)
		if len(kv) != 2 {
			continue
		}
		switch kv[0] {
		case "t":
			n, err := strconv.ParseInt(kv[1], 10, 64)
			if err != nil {
				return fmt.Errorf("bad signature timestamp")
			}
			ts = n
		case "v1":
			b, err := hex.DecodeString(kv[1])
			if err != nil {
				return fmt.Errorf("bad signature hex")
			}
			sigs = append(sigs, b)
		}
	}
	if ts == 0 || len(sigs) == 0 {
		return fmt.Errorf("signature header missing t or v1")
	}
	drift := now.Sub(time.Unix(ts, 0))
	if drift < 0 {
		drift = -drift
	}
	if drift > 5*time.Minute {
		return fmt.Errorf("signature timestamp outside tolerance")
	}

	signed := append([]byte(fmt.Sprintf("%d.", ts)), payload...)
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write(signed)
	want := mac.Sum(nil)

	for _, got := range sigs {
		if hmac.Equal(want, got) {
			return nil
		}
	}
	return fmt.Errorf("no matching signature")
}

// registerStripeWebhook mounts the unauthenticated webhook on the root router.
func registerStripeWebhook(root *mux.Router, db *sql.DB) {
	root.HandleFunc("/webhooks/stripe", func(w http.ResponseWriter, r *http.Request) {
		cfg := loadStripeConfig()
		if cfg.WebhookSecret == "" {
			writeJSONError(w, http.StatusServiceUnavailable, "webhook not configured")
			return
		}
		payload, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "unreadable body")
			return
		}
		if err := verifyStripeSignature(payload, r.Header.Get("Stripe-Signature"), cfg.WebhookSecret, time.Now()); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid signature")
			return
		}

		var event struct {
			Type string `json:"type"`
			Data struct {
				Object struct {
					ID                string `json:"id"`
					PaymentStatus     string `json:"payment_status"`
					ClientReferenceID string `json:"client_reference_id"`
					AmountTotal       *int64 `json:"amount_total"`
					Currency          string `json:"currency"`
				} `json:"object"`
			} `json:"data"`
		}
		if err := json.Unmarshal(payload, &event); err != nil {
			writeJSONError(w, http.StatusBadRequest, "unparseable event")
			return
		}

		if event.Type == "checkout.session.completed" && event.Data.Object.PaymentStatus == "paid" && db != nil {
			if err := applyCheckoutCompleted(r.Context(), db, event.Data.Object.ClientReferenceID,
				event.Data.Object.ID, event.Data.Object.AmountTotal, event.Data.Object.Currency); err != nil {
				log.Printf("billing: stripe webhook ignored session %s for invoice %s: %s",
					logSafe(event.Data.Object.ID), logSafe(event.Data.Object.ClientReferenceID), logSafe(err.Error()))
			}
		}
		// Every verified event answers 200 so Stripe stops retrying, including
		// one that was ignored: retrying it would never make it match.
		writeJSON(w, http.StatusOK, map[string]interface{}{"received": true})
	}).Methods(http.MethodPost)
}

// sqlMarkInvoicePaidByCheckout settles an invoice only when the completed
// session is the one the pay route created for it (payment_reference) and
// Stripe collected exactly the invoice's total in its currency. Any other
// Checkout or Payment Link on the account can set client_reference_id, so
// the invoice id alone proves nothing.
const sqlMarkInvoicePaidByCheckout = `
	UPDATE invoices SET status = 'paid', paid_at = NOW(), payment_provider = 'stripe'
	WHERE id = $1 AND status = 'open' AND payment_reference = $2
	  AND total_cents = $3 AND lower(currency) = lower($4)`

// applyCheckoutCompleted applies a verified checkout.session.completed event.
// It returns an error describing why the event did not settle an invoice.
func applyCheckoutCompleted(ctx context.Context, db *sql.DB, invoiceID, sessionID string, amountTotal *int64, currency string) error {
	if !isUUID(invoiceID) {
		return fmt.Errorf("client_reference_id is not an invoice id")
	}
	if sessionID == "" || amountTotal == nil || currency == "" {
		return fmt.Errorf("event lacks session id, amount_total or currency")
	}
	res, err := db.ExecContext(ctx, sqlMarkInvoicePaidByCheckout, invoiceID, sessionID, *amountTotal, currency)
	if err != nil {
		return fmt.Errorf("update invoice: %w", err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return fmt.Errorf("no open invoice with this session, amount %d and currency %q", *amountTotal, currency)
	}
	return nil
}
