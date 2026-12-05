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
	SecretKey       string
	WebhookSecret   string
	APIBase         string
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
// invoice total and returns its id and hosted URL.
func (c stripeConfig) createCheckoutSession(ctx context.Context, invoiceID, invoiceNumber string, totalCents int64, successURL, cancelURL string) (sessionID, checkoutURL string, err error) {
	form := url.Values{}
	form.Set("mode", "payment")
	form.Set("client_reference_id", invoiceID)
	form.Set("metadata[invoice_id]", invoiceID)
	form.Set("success_url", successURL)
	form.Set("cancel_url", cancelURL)
	form.Set("line_items[0][quantity]", "1")
	form.Set("line_items[0][price_data][currency]", "usd")
	form.Set("line_items[0][price_data][unit_amount]", strconv.FormatInt(totalCents, 10))
	form.Set("line_items[0][price_data][product_data][name]", "NovaCron invoice "+invoiceNumber)

	reply, err := c.post(ctx, "/v1/checkout/sessions", form)
	if err != nil {
		return "", "", err
	}
	id, _ := reply["id"].(string)
	u, _ := reply["url"].(string)
	if id == "" || u == "" {
		return "", "", fmt.Errorf("stripe checkout session missing id or url")
	}
	return id, u, nil
}

// createTransfer moves net_cents to a connected account (the marketplace
// payout path); returns the transfer id.
func (c stripeConfig) createTransfer(ctx context.Context, amountCents int64, destinationAccount, transferGroup string) (transferID string, err error) {
	form := url.Values{}
	form.Set("amount", strconv.FormatInt(amountCents, 10))
	form.Set("currency", "usd")
	form.Set("destination", destinationAccount)
	form.Set("transfer_group", transferGroup)

	reply, err := c.post(ctx, "/v1/transfers", form)
	if err != nil {
		return "", err
	}
	id, _ := reply["id"].(string)
	if id == "" {
		return "", fmt.Errorf("stripe transfer missing id")
	}
	return id, nil
}

// post sends a form-encoded request with the bearer token and decodes the
// JSON reply. A non-2xx reply becomes an error carrying Stripe's
// error.message when present.
func (c stripeConfig) post(ctx context.Context, path string, form url.Values) (map[string]interface{}, error) {
	endpoint := strings.TrimSuffix(c.APIBase, "/") + path
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+c.SecretKey)
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("stripe request %s: %w", path, err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))

	var out map[string]interface{}
	_ = json.Unmarshal(body, &out)

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := fmt.Sprintf("stripe %s: %s", resp.Status, strings.TrimSpace(string(body)))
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
				} `json:"object"`
			} `json:"data"`
		}
		if err := json.Unmarshal(payload, &event); err != nil {
			writeJSONError(w, http.StatusBadRequest, "unparseable event")
			return
		}

		if event.Type == "checkout.session.completed" && event.Data.Object.PaymentStatus == "paid" && db != nil {
			_, _ = db.ExecContext(r.Context(), `
				UPDATE invoices SET status='paid', paid_at=NOW(), payment_provider='stripe', payment_reference=$2
				WHERE id = $1 AND status = 'open'`,
				event.Data.Object.ClientReferenceID, event.Data.Object.ID)
		}
		// Every verified event answers 200 so Stripe stops retrying.
		writeJSON(w, http.StatusOK, map[string]interface{}{"received": true})
	}).Methods(http.MethodPost)
}
