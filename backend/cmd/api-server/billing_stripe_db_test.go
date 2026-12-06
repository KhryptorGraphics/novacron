package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

// seedOpenInvoice writes usage worth 112 cents and generates its invoice.
func seedOpenInvoice(t *testing.T, db *sql.DB) string {
	t.Helper()
	ctx := context.Background()
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds",
		Quantity: 7200, Unit: "vcpu_seconds", OccurredAt: billingTestStart.Add(time.Hour),
	})
	id, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd,
		usageRates{PerVCPUHour: 0.56})
	if err != nil || !created {
		t.Fatalf("generate: id=%q created=%v err=%v", id, created, err)
	}
	return id
}

func invoiceState(t *testing.T, db *sql.DB, id string) (status, reference, url string) {
	t.Helper()
	if err := db.QueryRow(`SELECT status, COALESCE(payment_reference,''), COALESCE(payment_url,'') FROM invoices WHERE id = $1`, id).
		Scan(&status, &reference, &url); err != nil {
		t.Fatalf("read invoice: %v", err)
	}
	return status, reference, url
}

// TestBillingDBStripeWebhookRequiresMatchingSession (SecBackend M2): a
// completed checkout carrying the invoice id settles it only when it is the
// session the pay route created and it collected the invoice's exact total
// in its currency. Another Checkout or Payment Link on the same account can
// set client_reference_id to any invoice id.
func TestBillingDBStripeWebhookRequiresMatchingSession(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
	id := seedOpenInvoice(t, db) // 2 vCPU hours * 0.56 = 112 cents
	if _, err := db.Exec(`UPDATE invoices SET payment_reference = 'cs_real', payment_url = 'https://checkout.stripe.com/c/pay/cs_real' WHERE id = $1`, id); err != nil {
		t.Fatalf("store session: %v", err)
	}
	router := mux.NewRouter()
	registerStripeWebhook(router, db)
	srv := httptest.NewServer(router)
	defer srv.Close()

	for name, ev := range map[string]map[string]interface{}{
		"foreign payment link": checkoutCompleted(id, "cs_attacker", 112, "usd"),
		"one cent":             checkoutCompleted(id, "cs_real", 1, "usd"),
		"other currency":       checkoutCompleted(id, "cs_real", 112, "jpy"),
	} {
		if code := postSignedWebhook(t, srv.URL, "whsec_test", ev); code != http.StatusOK {
			t.Fatalf("%s: status = %d, want 200 (ignored, not retried)", name, code)
		}
		if status, _, _ := invoiceState(t, db, id); status != "open" {
			t.Fatalf("%s: invoice became %s, want open", name, status)
		}
	}

	if code := postSignedWebhook(t, srv.URL, "whsec_test", checkoutCompleted(id, "cs_real", 112, "USD")); code != http.StatusOK {
		t.Fatalf("matching event status = %d, want 200", code)
	}
	if status, ref, _ := invoiceState(t, db, id); status != "paid" || ref != "cs_real" {
		t.Fatalf("matching event: invoice = %s %q, want paid cs_real", status, ref)
	}
}

// sessionStripe fakes the two checkout-session calls the pay route makes.
type sessionStripe struct {
	mu      sync.Mutex
	created int
	status  string // what GET /v1/checkout/sessions/{id} reports
	scheme  string
}

func (s *sessionStripe) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case r.Method == http.MethodPost && r.URL.Path == "/v1/checkout/sessions":
		s.created++
		id := fmt.Sprintf("cs_%d", s.created)
		_ = json.NewEncoder(w).Encode(map[string]string{"id": id, "url": s.scheme + "://checkout.stripe.com/c/pay/" + id})
	case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/v1/checkout/sessions/"):
		_ = json.NewEncoder(w).Encode(map[string]string{"id": strings.TrimPrefix(r.URL.Path, "/v1/checkout/sessions/"), "status": s.status})
	default:
		http.Error(w, `{"error":{"message":"unexpected"}}`, http.StatusBadRequest)
	}
}

func (s *sessionStripe) set(status, scheme string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.status, s.scheme = status, scheme
}

func (s *sessionStripe) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.created
}

// TestBillingDBInvoicePaySessionLifecycle: the pay route reuses a session the
// payer may still complete (replacing it would make the webhook ignore that
// payment), refuses a second pay once the session completed, starts a new
// session after the old one expired, and never stores a non-https URL.
func TestBillingDBInvoicePaySessionLifecycle(t *testing.T) {
	db := openTestDB(t)
	fake := &sessionStripe{status: "open", scheme: "https"}
	stripe := httptest.NewServer(fake)
	defer stripe.Close()
	t.Setenv("STRIPE_SECRET_KEY", "sk_test_1")
	t.Setenv("STRIPE_API_BASE", stripe.URL)
	id := seedOpenInvoice(t, db)
	srv := httptest.NewServer(newInvoiceRouter(t, db, "admin", "00000000-0000-0000-0000-0000000000aa"))
	defer srv.Close()

	pay := func() (int, string) {
		resp, err := http.Post(srv.URL+"/api/billing/invoices/"+id+"/pay", "application/json", nil)
		if err != nil {
			t.Fatalf("pay: %v", err)
		}
		defer resp.Body.Close()
		var m map[string]interface{}
		_ = json.NewDecoder(resp.Body).Decode(&m)
		u, _ := m["payment_url"].(string)
		return resp.StatusCode, u
	}

	code, first := pay()
	if code != http.StatusOK || first != "https://checkout.stripe.com/c/pay/cs_1" {
		t.Fatalf("first pay = %d %q", code, first)
	}
	if code, again := pay(); code != http.StatusOK || again != first || fake.count() != 1 {
		t.Fatalf("pay while session open = %d %q (sessions created %d), want the same session", code, again, fake.count())
	}
	if _, ref, _ := invoiceState(t, db, id); ref != "cs_1" {
		t.Fatalf("stored reference = %q, want cs_1", ref)
	}

	fake.set("complete", "https")
	if code, _ := pay(); code != http.StatusConflict || fake.count() != 1 {
		t.Fatalf("pay after completion = %d (sessions %d), want 409 and no new session", code, fake.count())
	}

	fake.set("expired", "https")
	if code, u := pay(); code != http.StatusOK || u != "https://checkout.stripe.com/c/pay/cs_2" {
		t.Fatalf("pay after expiry = %d %q, want a new session", code, u)
	}
	if _, ref, _ := invoiceState(t, db, id); ref != "cs_2" {
		t.Fatalf("stored reference = %q, want cs_2", ref)
	}

	fake.set("expired", "http")
	if code, _ := pay(); code != http.StatusBadGateway {
		t.Fatalf("pay with an http session url = %d, want 502", code)
	}
	if _, ref, u := invoiceState(t, db, id); ref != "cs_2" || !strings.HasPrefix(u, "https://") {
		t.Fatalf("stored session after an http url = %q %q, want cs_2 https", ref, u)
	}
}
