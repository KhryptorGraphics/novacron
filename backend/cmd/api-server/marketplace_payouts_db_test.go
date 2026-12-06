package main

import (
	"context"
	"database/sql"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// idempotentStripe is a fake Stripe that, like the real one, returns the
// first transfer to a request repeating an Idempotency-Key, and lists
// transfers by transfer_group. onCreate runs after a transfer is created and
// before the reply is written; returning false drops the connection instead
// of replying (Stripe accepted, the reply was lost).
type idempotentStripe struct {
	mu       sync.Mutex
	byKey    map[string]string
	byGroup  map[string]string
	created  int
	keys     []string
	onCreate func(n int) bool
}

func newIdempotentStripe() *idempotentStripe {
	return &idempotentStripe{byKey: map[string]string{}, byGroup: map[string]string{}}
}

func (s *idempotentStripe) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	if r.Method == http.MethodGet && r.URL.Path == "/v1/transfers" {
		id := s.byGroup[r.URL.Query().Get("transfer_group")]
		s.mu.Unlock()
		if id == "" {
			_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
			return
		}
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"` + id + `"}]}`))
		return
	}
	_ = r.ParseForm()
	key := r.Header.Get("Idempotency-Key")
	s.keys = append(s.keys, key)
	id, seen := s.byKey[key]
	if key == "" || !seen {
		s.created++
		id = "tr_" + strings.Repeat("x", s.created)
		if key != "" {
			s.byKey[key] = id
		}
		s.byGroup[r.PostForm.Get("transfer_group")] = id
	}
	n, hook := s.created, s.onCreate
	s.mu.Unlock()
	if hook != nil && !seen && !hook(n) {
		if hj, ok := w.(http.Hijacker); ok {
			conn, _, _ := hj.Hijack()
			_ = conn.Close()
			return
		}
	}
	_, _ = w.Write([]byte(`{"id":"` + id + `"}`))
}

// stats returns the transfers created so far and every Idempotency-Key seen.
func (s *idempotentStripe) stats() (int, []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.created, append([]string(nil), s.keys...)
}

// seedStripePayout inserts an operator with a connected account and one
// accrued payout of net 880 for it.
func seedStripePayout(t *testing.T, db *sql.DB) string {
	t.Helper()
	ctx := context.Background()
	if _, err := db.ExecContext(ctx, `INSERT INTO marketplace_operators (organization_id, display_name, stripe_account_id)
		VALUES ($1, 'Payout Op', 'acct_1')`, defaultOrganizationID); err != nil {
		t.Fatalf("seed operator: %v", err)
	}
	var id string
	if err := db.QueryRowContext(ctx, `INSERT INTO marketplace_payouts (operator_organization_id, gross_cents, fee_cents, net_cents)
		VALUES ($1, 1000, 120, 880) RETURNING id::text`, defaultOrganizationID).Scan(&id); err != nil {
		t.Fatalf("seed payout: %v", err)
	}
	return id
}

func payoutStatus(t *testing.T, db *sql.DB, id string) (status, reference string) {
	t.Helper()
	if err := db.QueryRow(`SELECT status, payment_reference FROM marketplace_payouts WHERE id = $1`, id).Scan(&status, &reference); err != nil {
		t.Fatalf("read payout: %v", err)
	}
	return status, reference
}

// TestPayoutDBStripeTransferIsNeverRepeated (SecBackend M1): Stripe accepts
// the transfer but the pay request does not see it through, first because
// the admin's client disconnects, then because Stripe's reply is lost. A
// retry must not move the money a second time.
func TestPayoutDBStripeTransferIsNeverRepeated(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("STRIPE_SECRET_KEY", "sk_test_1")

	t.Run("client disconnects after Stripe accepted", func(t *testing.T) {
		if _, err := db.Exec(`DELETE FROM marketplace_payouts; DELETE FROM marketplace_operators`); err != nil {
			t.Fatalf("reset: %v", err)
		}
		id := seedStripePayout(t, db)
		fake := newIdempotentStripe()
		ctx, cancel := context.WithCancel(context.Background())
		fake.onCreate = func(int) bool {
			cancel() // the admin's browser goes away while Stripe is replying
			time.Sleep(50 * time.Millisecond)
			return true
		}
		srv := httptest.NewServer(fake)
		defer srv.Close()
		t.Setenv("STRIPE_API_BASE", srv.URL)
		router := newMarketplaceRouter(t, db, "admin", mpUserA)

		req := httptest.NewRequest(http.MethodPost, "/api/marketplace/payouts/"+id+"/pay", nil).WithContext(ctx)
		router.ServeHTTP(httptest.NewRecorder(), req)

		// The admin retries.
		code, _ := mpCall(t, router, http.MethodPost, "/api/marketplace/payouts/"+id+"/pay", "")
		created, keys := fake.stats()
		if created != 1 {
			t.Fatalf("Stripe transfers created = %d, want 1 (double payout)", created)
		}
		if status, ref := payoutStatus(t, db, id); status != "paid" || ref != "tr_x" {
			t.Fatalf("payout = %s %q, want paid tr_x", status, ref)
		}
		if code != http.StatusConflict {
			t.Fatalf("retry of a settled payout = %d, want 409", code)
		}
		for _, k := range keys {
			if k != "payout-"+id {
				t.Fatalf("Idempotency-Key = %q, want payout-%s", k, id)
			}
		}
	})

	t.Run("Stripe's reply is lost", func(t *testing.T) {
		if _, err := db.Exec(`DELETE FROM marketplace_payouts; DELETE FROM marketplace_operators`); err != nil {
			t.Fatalf("reset: %v", err)
		}
		id := seedStripePayout(t, db)
		fake := newIdempotentStripe()
		fake.onCreate = func(n int) bool { return n > 1 } // drop the first reply only
		srv := httptest.NewServer(fake)
		defer srv.Close()
		t.Setenv("STRIPE_API_BASE", srv.URL)
		router := newMarketplaceRouter(t, db, "admin", mpUserA)

		if code, _ := mpCall(t, router, http.MethodPost, "/api/marketplace/payouts/"+id+"/pay", ""); code != http.StatusBadGateway {
			t.Fatalf("pay with a lost reply = %d, want 502", code)
		}
		if status, _ := payoutStatus(t, db, id); status != "paying" {
			t.Fatalf("payout after a lost reply = %s, want paying", status)
		}
		code, body := mpCall(t, router, http.MethodPost, "/api/marketplace/payouts/"+id+"/pay", "")
		if code != http.StatusOK || body["status"] != "paid" || body["payment_reference"] != "tr_x" {
			t.Fatalf("retry = %d %v, want 200 paid tr_x", code, body)
		}
		if created, _ := fake.stats(); created != 1 {
			t.Fatalf("Stripe transfers created = %d, want 1 (double payout)", created)
		}
		var accrued int64
		if err := db.QueryRow(`SELECT COALESCE(SUM(net_cents) FILTER (WHERE status IN ('accrued','paying')), 0) FROM marketplace_payouts`).Scan(&accrued); err != nil || accrued != 0 {
			t.Fatalf("accrued after settle = %d (err %v), want 0", accrued, err)
		}
	})

	t.Run("manual settle of a paying payout is refused", func(t *testing.T) {
		if _, err := db.Exec(`DELETE FROM marketplace_payouts; DELETE FROM marketplace_operators`); err != nil {
			t.Fatalf("reset: %v", err)
		}
		id := seedStripePayout(t, db)
		if _, err := db.Exec(`UPDATE marketplace_payouts SET status = 'paying' WHERE id = $1`, id); err != nil {
			t.Fatalf("mark paying: %v", err)
		}
		t.Setenv("STRIPE_SECRET_KEY", "")
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/payouts/"+id+"/pay", `{"reference":"wire-9"}`)
		if code != http.StatusConflict {
			t.Fatalf("manual pay of a paying payout = %d, want 409", code)
		}
		if status, _ := payoutStatus(t, db, id); status != "paying" {
			t.Fatalf("payout = %s, want still paying", status)
		}
	})
}
