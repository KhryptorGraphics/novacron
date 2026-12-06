package main

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// fakeStripe asserts the bearer token and every documented form field, then
// answers with the given reply body.
func fakeStripe(t *testing.T, wantBearer string, wantFields map[string]string, reply string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b := r.Header.Get("Authorization"); b != "Bearer "+wantBearer {
			t.Errorf("authorization = %q, want Bearer %s", b, wantBearer)
		}
		if err := r.ParseForm(); err != nil {
			t.Errorf("parse form: %v", err)
		}
		for k, v := range wantFields {
			if got := r.Form.Get(k); got != v {
				t.Errorf("form[%q] = %q, want %q", k, got, v)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, reply)
	}))
}

func TestCreateCheckoutSessionAgainstFakeStripe(t *testing.T) {
	srv := fakeStripe(t, "sk_test_123", map[string]string{
		"mode":                                          "payment",
		"client_reference_id":                           "inv-1",
		"metadata[invoice_id]":                          "inv-1",
		"success_url":                                   "http://app/billing?invoice=inv-1&paid=1",
		"cancel_url":                                    "http://app/billing?invoice=inv-1",
		"line_items[0][quantity]":                       "1",
		"line_items[0][price_data][currency]":           "usd",
		"line_items[0][price_data][unit_amount]":        "1234",
		"line_items[0][price_data][product_data][name]": "NovaCron invoice INV-202610-ABCDEF01",
	}, `{"id":"cs_test_9","url":"https://checkout.stripe.com/pay/cs_test_9"}`)
	defer srv.Close()

	cfg := stripeConfig{SecretKey: "sk_test_123", APIBase: srv.URL}
	id, u, err := cfg.createCheckoutSession(context.Background(), "inv-1", "INV-202610-ABCDEF01", "usd", 1234,
		"http://app/billing?invoice=inv-1&paid=1", "http://app/billing?invoice=inv-1")
	if err != nil {
		t.Fatalf("checkout: %v", err)
	}
	if id != "cs_test_9" || u != "https://checkout.stripe.com/pay/cs_test_9" {
		t.Fatalf("got %q/%q", id, u)
	}
}

func TestStripeErrorSurfacesMessage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"no such price"}}`)
	}))
	defer srv.Close()

	cfg := stripeConfig{SecretKey: "sk", APIBase: srv.URL}
	_, _, err := cfg.createCheckoutSession(context.Background(), "i", "n", "usd", 1, "s", "c")
	if err == nil || !strings.Contains(err.Error(), "no such price") {
		t.Fatalf("err = %v, want Stripe's message", err)
	}
}

func TestVerifyStripeSignature(t *testing.T) {
	secret := "whsec_test"
	payload := []byte(`{"type":"checkout.session.completed"}`)
	now := time.Unix(1700000000, 0)

	sign := func(ts int64, sec string) string {
		mac := hmac.New(sha256.New, []byte(sec))
		mac.Write(append([]byte(fmt.Sprintf("%d.", ts)), payload...))
		return fmt.Sprintf("t=%d,v1=%s", ts, hex.EncodeToString(mac.Sum(nil)))
	}

	if err := verifyStripeSignature(payload, sign(1700000000, secret), secret, now); err != nil {
		t.Fatalf("valid signature rejected: %v", err)
	}
	if err := verifyStripeSignature(payload, sign(1700000000, "wrong"), secret, now); err == nil {
		t.Fatal("wrong secret accepted")
	}
	stale := sign(1700000000-(10*60), secret) // 10 minutes old
	if err := verifyStripeSignature(payload, stale, secret, now); err == nil {
		t.Fatal("stale timestamp accepted")
	}
	if err := verifyStripeSignature(payload, "t=1700000000", secret, now); err == nil {
		t.Fatal("missing v1 accepted")
	}
}

// postSignedWebhook posts event to the webhook with a valid signature and
// returns the status code.
func postSignedWebhook(t *testing.T, baseURL, secret string, event map[string]interface{}) int {
	t.Helper()
	body, _ := json.Marshal(event)
	ts := time.Now().Unix()
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write(append([]byte(fmt.Sprintf("%d.", ts)), body...))
	req, _ := http.NewRequest(http.MethodPost, baseURL+"/webhooks/stripe", strings.NewReader(string(body)))
	req.Header.Set("Stripe-Signature", fmt.Sprintf("t=%d,v1=%s", ts, hex.EncodeToString(mac.Sum(nil))))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post webhook: %v", err)
	}
	resp.Body.Close()
	return resp.StatusCode
}

// checkoutCompleted is a checkout.session.completed event.
func checkoutCompleted(invoiceID, sessionID string, amountTotal int64, currency string) map[string]interface{} {
	return map[string]interface{}{
		"type": "checkout.session.completed",
		"data": map[string]interface{}{
			"object": map[string]interface{}{
				"id":                  sessionID,
				"payment_status":      "paid",
				"client_reference_id": invoiceID,
				"amount_total":        amountTotal,
				"currency":            currency,
			},
		},
	}
}

const webhookInvoiceID = "00000000-0000-0000-0000-00000000c0de"

// TestStripeWebhookMarksPaid: a verified completed session settles the
// invoice only through the guarded UPDATE, which carries the session id,
// amount and currency the invoice must match.
func TestStripeWebhookMarksPaid(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")

	mock.ExpectExec(regexp.QuoteMeta(sqlMarkInvoicePaidByCheckout)).
		WithArgs(webhookInvoiceID, "cs_test_9", int64(1234), "usd").
		WillReturnResult(sqlmock.NewResult(0, 1))

	router := mux.NewRouter()
	registerStripeWebhook(router, db)
	srv := httptest.NewServer(router)
	defer srv.Close()

	if code := postSignedWebhook(t, srv.URL, "whsec_test", checkoutCompleted(webhookInvoiceID, "cs_test_9", 1234, "usd")); code != http.StatusOK {
		t.Fatalf("status = %d, want 200", code)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestStripeWebhookIgnoresUnusableEvents: an event without amount_total or
// currency, or whose client_reference_id is not an invoice id, touches no
// row and still answers 200 so Stripe stops retrying it.
func TestStripeWebhookIgnoresUnusableEvents(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
	router := mux.NewRouter()
	registerStripeWebhook(router, db)
	srv := httptest.NewServer(router)
	defer srv.Close()

	noAmount := checkoutCompleted(webhookInvoiceID, "cs_test_9", 0, "usd")
	delete(noAmount["data"].(map[string]interface{})["object"].(map[string]interface{}), "amount_total")
	for name, ev := range map[string]map[string]interface{}{
		"no amount":      noAmount,
		"no currency":    checkoutCompleted(webhookInvoiceID, "cs_test_9", 1234, ""),
		"not an invoice": checkoutCompleted("inv-1", "cs_test_9", 1234, "usd"),
		"no session id":  checkoutCompleted(webhookInvoiceID, "", 1234, "usd"),
	} {
		if code := postSignedWebhook(t, srv.URL, "whsec_test", ev); code != http.StatusOK {
			t.Fatalf("%s: status = %d, want 200", name, code)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("an unusable event reached the database: %v", err)
	}
}

// TestCreateCheckoutSessionRejectsNonHTTPSURL: a session URL that is not
// https is refused before the pay route could store and redirect to it.
func TestCreateCheckoutSessionRejectsNonHTTPSURL(t *testing.T) {
	for _, u := range []string{"http://checkout.example/pay", "javascript:alert(1)", "https:///nohost", "//evil.example/x"} {
		reply, _ := json.Marshal(map[string]string{"id": "cs_1", "url": u})
		srv := fakeStripe(t, "sk", nil, string(reply))
		cfg := stripeConfig{SecretKey: "sk", APIBase: srv.URL}
		_, _, err := cfg.createCheckoutSession(context.Background(), "i", "n", "usd", 1, "s", "c")
		srv.Close()
		if err == nil || !strings.Contains(err.Error(), "not https") {
			t.Fatalf("url %q: err = %v, want a not-https refusal", u, err)
		}
	}
}

// TestCreateTransferSendsPayoutIdempotencyKey: every transfer attempt for a
// payout carries Idempotency-Key payout-<id>, so Stripe returns the first
// transfer to a retry instead of making a second one.
func TestCreateTransferSendsPayoutIdempotencyKey(t *testing.T) {
	var keys []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		keys = append(keys, r.Header.Get("Idempotency-Key"))
		_ = r.ParseForm()
		if r.PostForm.Get("transfer_group") != "p-1" || r.PostForm.Get("amount") != "880" {
			t.Errorf("transfer form = %v", r.PostForm)
		}
		fmt.Fprint(w, `{"id":"tr_1"}`)
	}))
	defer srv.Close()
	cfg := stripeConfig{SecretKey: "sk", APIBase: srv.URL}
	for range 2 {
		if id, err := cfg.createTransfer(context.Background(), 880, "acct_1", "p-1"); err != nil || id != "tr_1" {
			t.Fatalf("transfer = %q %v", id, err)
		}
	}
	if len(keys) != 2 || keys[0] != "payout-p-1" || keys[1] != "payout-p-1" {
		t.Fatalf("Idempotency-Key headers = %q, want payout-p-1 twice", keys)
	}
}

// TestFindTransferByGroup reads the first transfer of a transfer_group and
// reports none for an empty list.
func TestFindTransferByGroup(t *testing.T) {
	var query string
	reply := `{"object":"list","data":[{"id":"tr_9"}]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/v1/transfers" {
			t.Errorf("request = %s %s", r.Method, r.URL.Path)
		}
		query = r.URL.RawQuery
		fmt.Fprint(w, reply)
	}))
	defer srv.Close()
	cfg := stripeConfig{SecretKey: "sk", APIBase: srv.URL}
	if id, err := cfg.findTransferByGroup(context.Background(), "p-1"); err != nil || id != "tr_9" {
		t.Fatalf("find = %q %v, want tr_9", id, err)
	}
	if !strings.Contains(query, "transfer_group=p-1") {
		t.Fatalf("query = %q, want transfer_group=p-1", query)
	}
	reply = `{"object":"list","data":[]}`
	if id, err := cfg.findTransferByGroup(context.Background(), "p-1"); err != nil || id != "" {
		t.Fatalf("find on empty list = %q %v, want none", id, err)
	}
}

// TestStripeWebhookBadSignature: an unverified payload answers 400 and touches
// no database.
func TestStripeWebhookBadSignature(t *testing.T) {
	db, _, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")

	router := mux.NewRouter()
	registerStripeWebhook(router, db)
	srv := httptest.NewServer(router)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/webhooks/stripe", strings.NewReader(`{"type":"x"}`))
	req.Header.Set("Stripe-Signature", "t=1,v1=deadbeef")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}

// TestStripeAgainstStripeMock runs the two live calls against a real
// stripe-mock (STRIPE_MOCK_URL) and skips when it is not configured.
func TestStripeAgainstStripeMock(t *testing.T) {
	base := os.Getenv("STRIPE_MOCK_URL")
	if base == "" {
		t.Skip("STRIPE_MOCK_URL not set")
	}
	cfg := stripeConfig{SecretKey: "sk_test_00000000000000", APIBase: base}

	id, u, err := cfg.createCheckoutSession(context.Background(), "inv-mock", "INV-MOCK", "usd", 1234,
		"https://example.com/s", "https://example.com/c")
	if err != nil {
		t.Fatalf("checkout against stripe-mock: %v", err)
	}
	if id == "" || u == "" {
		t.Fatalf("stripe-mock returned %q/%q", id, u)
	}

	if status, err := cfg.checkoutSessionStatus(context.Background(), id); err != nil || status == "" {
		t.Fatalf("session status against stripe-mock = %q %v", status, err)
	}

	tID, err := cfg.createTransfer(context.Background(), 100, "acct_mock", "grp-1")
	if err != nil {
		t.Fatalf("transfer against stripe-mock: %v", err)
	}
	if tID == "" {
		t.Fatal("stripe-mock returned an empty transfer id")
	}
	if _, err := cfg.findTransferByGroup(context.Background(), "grp-1"); err != nil {
		t.Fatalf("transfer list against stripe-mock: %v", err)
	}
}

// TestLoadStripeConfigDefaults pins the API base default and the enabled gate.
func TestLoadStripeConfigDefaults(t *testing.T) {
	t.Setenv("STRIPE_API_BASE", "")
	t.Setenv("STRIPE_SECRET_KEY", "")
	cfg := loadStripeConfig()
	if cfg.APIBase != "https://api.stripe.com" {
		t.Fatalf("APIBase = %q, want the default", cfg.APIBase)
	}
	if cfg.enabled() {
		t.Fatal("enabled with no secret key")
	}
	t.Setenv("STRIPE_SECRET_KEY", "sk_x")
	if !loadStripeConfig().enabled() {
		t.Fatal("not enabled with a secret key")
	}
}

// TestInvoicePayGatewayNotConfigured: without a Stripe key the pay route
// answers 503 rather than pretending a gateway exists.
func TestInvoicePayGatewayNotConfigured(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("STRIPE_SECRET_KEY", "")

	// The scoped fetch finds an open invoice.
	mock.ExpectQuery("FROM invoices WHERE id").
		WithArgs("inv-1").
		WillReturnRows(sqlmock.NewRows(invoiceColumns()).
			AddRow("inv-1", "INV-202610-ABC", "org-a", time.Now(), time.Now(),
				"usd", int64(100), "open", "", "", "", time.Now(), nil))

	router := newInvoiceRouter(t, db, "admin", "user-1")
	srv := httptest.NewServer(router)
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/api/billing/invoices/inv-1/pay", "application/json", nil)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503", resp.StatusCode)
	}
	b, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(b), "payment gateway not configured") {
		t.Fatalf("body = %q, want the not-configured message", b)
	}
}
