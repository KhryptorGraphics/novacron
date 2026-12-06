package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"regexp"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
)

const mpPayout = "00000000-0000-0000-0000-0000000000e1"

// TestMarketplacePayoutArithmetic: one payout per operator carries the sum of
// its stamped lines, gross 1000 less fee 120 = net 880.
func TestMarketplacePayoutArithmetic(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectBegin()
	mock.ExpectQuery("SELECT DISTINCT l.operator_organization_id").
		WillReturnRows(sqlmock.NewRows([]string{"op"}).AddRow(mpOrgB))
	mock.ExpectQuery("INSERT INTO marketplace_payouts").WithArgs(mpOrgB).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(mpPayout))
	mock.ExpectQuery("WITH stamped AS").WithArgs(mpPayout, mpOrgB).
		WillReturnRows(sqlmock.NewRows([]string{"gross", "fee", "n"}).AddRow(int64(1000), int64(120), 3))
	mock.ExpectExec("UPDATE marketplace_payouts SET gross_cents").
		WithArgs(mpPayout, int64(1000), int64(120), int64(880)).
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()

	ids, err := generateOperatorPayouts(context.Background(), db)
	if err != nil || len(ids) != 1 || ids[0] != mpPayout {
		t.Fatalf("generate = %v %v, want one payout", ids, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
	if payoutNet(1000, 120) != 880 {
		t.Fatalf("payoutNet(1000, 120) = %d, want 880", payoutNet(1000, 120))
	}
}

// TestMarketplacePayoutLinesTakenConcurrently: an operator whose lines another
// run stamped first gets no (empty) payout.
func TestMarketplacePayoutLinesTakenConcurrently(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectBegin()
	mock.ExpectQuery("SELECT DISTINCT l.operator_organization_id").
		WillReturnRows(sqlmock.NewRows([]string{"op"}).AddRow(mpOrgB))
	mock.ExpectQuery("INSERT INTO marketplace_payouts").WithArgs(mpOrgB).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow(mpPayout))
	mock.ExpectQuery("WITH stamped AS").WithArgs(mpPayout, mpOrgB).
		WillReturnRows(sqlmock.NewRows([]string{"gross", "fee", "n"}).AddRow(int64(0), int64(0), 0))
	mock.ExpectExec("DELETE FROM marketplace_payouts").WithArgs(mpPayout).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()
	ids, err := generateOperatorPayouts(context.Background(), db)
	if err != nil || len(ids) != 0 {
		t.Fatalf("generate = %v %v, want no payout", ids, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

func expectPayoutLock(mock sqlmock.Sqlmock, status, account string) {
	mock.ExpectBegin()
	mock.ExpectQuery("FROM marketplace_payouts p").WithArgs(mpPayout).
		WillReturnRows(sqlmock.NewRows([]string{"status", "net", "account"}).AddRow(status, int64(880), account))
}

func TestMarketplacePayoutPayRules(t *testing.T) {
	t.Setenv("STRIPE_SECRET_KEY", "")
	pay := func(t *testing.T, h http.Handler, body string) int {
		code, _ := mpCall(t, h, http.MethodPost, "/api/marketplace/payouts/"+mpPayout+"/pay", body)
		return code
	}
	t.Run("already paid", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectPayoutLock(mock, "paid", "")
		mock.ExpectRollback()
		if code := pay(t, newMarketplaceRouter(t, db, "admin", mpUserA), `{"reference":"wire-1"}`); code != http.StatusConflict {
			t.Fatalf("pay of a paid payout = %d, want 409", code)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatalf("expectations: %v", err)
		}
	})
	t.Run("paying cannot be settled by hand", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectPayoutLock(mock, "paying", "acct_1")
		mock.ExpectRollback()
		if code := pay(t, newMarketplaceRouter(t, db, "admin", mpUserA), `{"reference":"wire-1"}`); code != http.StatusConflict {
			t.Fatalf("manual pay of a paying payout = %d, want 409", code)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatalf("expectations: %v", err)
		}
	})
	t.Run("manual pay needs a reference", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectPayoutLock(mock, "accrued", "acct_1")
		mock.ExpectRollback()
		if code := pay(t, newMarketplaceRouter(t, db, "admin", mpUserA), `{}`); code != http.StatusBadRequest {
			t.Fatalf("manual pay without reference = %d, want 400", code)
		}
	})
	t.Run("manual pay settles an accrued payout", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectPayoutLock(mock, "accrued", "")
		mock.ExpectExec(regexp.QuoteMeta(sqlSettlePayout)).
			WithArgs(mpPayout, "manual", "wire-1", "accrued").WillReturnResult(sqlmock.NewResult(0, 1))
		mock.ExpectCommit()
		expectPayoutRow(mock, "paid", "manual", "wire-1")
		code, body := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/payouts/"+mpPayout+"/pay", `{"reference":"wire-1"}`)
		if code != http.StatusOK || body["status"] != "paid" {
			t.Fatalf("manual pay = %d %v", code, body)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatalf("expectations: %v", err)
		}
	})
	t.Run("unknown payout", func(t *testing.T) {
		db, _, _ := sqlmock.New()
		defer db.Close()
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/payouts/nope/pay", `{"reference":"x"}`)
		if code != http.StatusNotFound {
			t.Fatalf("malformed payout id = %d, want 404", code)
		}
	})
}

func expectPayoutRow(mock sqlmock.Sqlmock, status, provider, reference string) {
	now := time.Now()
	mock.ExpectQuery("FROM marketplace_payouts p").WithArgs(mpPayout).
		WillReturnRows(sqlmock.NewRows([]string{"id", "op", "name", "g", "f", "n", "s", "pp", "pr", "c", "p"}).
			AddRow(mpPayout, mpOrgB, "Acme", int64(1000), int64(120), int64(880), status, provider, reference, now, now))
}

// stripeTransferServer is a fake Stripe /v1/transfers that asserts the bearer
// and records each request's form and Idempotency-Key.
func stripeTransferServer(t *testing.T, forms *[]map[string]string, keys *[]string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/transfers" || r.Header.Get("Authorization") != "Bearer sk_test_1" {
			http.Error(w, `{"error":{"message":"bad request"}}`, http.StatusBadRequest)
			return
		}
		_ = r.ParseForm()
		form := map[string]string{}
		for k := range r.PostForm {
			form[k] = r.PostForm.Get(k)
		}
		*forms = append(*forms, form)
		*keys = append(*keys, r.Header.Get("Idempotency-Key"))
		_, _ = w.Write([]byte(`{"id":"tr_123"}`))
	}))
}

// TestMarketplacePayoutPaysThroughStripe: with Stripe configured and a
// connected account, pay commits 'paying' BEFORE the transfer, sends the
// transfer with the payout's Idempotency-Key, then records the transfer id.
func TestMarketplacePayoutPaysThroughStripe(t *testing.T) {
	var forms []map[string]string
	var keys []string
	stripe := stripeTransferServer(t, &forms, &keys)
	defer stripe.Close()
	t.Setenv("STRIPE_SECRET_KEY", "sk_test_1")
	t.Setenv("STRIPE_API_BASE", stripe.URL)

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectPayoutLock(mock, "accrued", "acct_1")
	mock.ExpectExec(regexp.QuoteMeta(sqlMarkPayoutPaying)).WithArgs(mpPayout).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()
	mock.ExpectExec(regexp.QuoteMeta(sqlSettlePayout)).
		WithArgs(mpPayout, "stripe", "tr_123", "paying").WillReturnResult(sqlmock.NewResult(0, 1))
	expectPayoutRow(mock, "paid", "stripe", "tr_123")

	code, body := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/payouts/"+mpPayout+"/pay", "")
	if code != http.StatusOK || body["payment_reference"] != "tr_123" || body["status"] != "paid" {
		t.Fatalf("stripe pay = %d %v", code, body)
	}
	if len(forms) != 1 {
		t.Fatalf("transfers sent = %d, want 1", len(forms))
	}
	form := forms[0]
	if form["amount"] != "880" || form["destination"] != "acct_1" || form["transfer_group"] != mpPayout || form["currency"] != "usd" {
		t.Fatalf("transfer form = %v", form)
	}
	if keys[0] != "payout-"+mpPayout {
		t.Fatalf("Idempotency-Key = %q, want payout-%s", keys[0], mpPayout)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestMarketplacePayoutStripeFailureStaysPaying: a failed transfer leaves the
// payout 'paying' (nothing is rolled back to 'accrued') and answers 502.
func TestMarketplacePayoutStripeFailureStaysPaying(t *testing.T) {
	stripe := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"insufficient funds"}}`, http.StatusBadRequest)
	}))
	defer stripe.Close()
	t.Setenv("STRIPE_SECRET_KEY", "sk_test_1")
	t.Setenv("STRIPE_API_BASE", stripe.URL)
	db, mock, _ := sqlmock.New()
	defer db.Close()
	expectPayoutLock(mock, "accrued", "acct_1")
	mock.ExpectExec(regexp.QuoteMeta(sqlMarkPayoutPaying)).WithArgs(mpPayout).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectCommit()
	code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/payouts/"+mpPayout+"/pay", "")
	if code != http.StatusBadGateway {
		t.Fatalf("failed transfer = %d, want 502", code)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

func TestEarningsMonths(t *testing.T) {
	got := earningsMonths(time.Date(2026, 1, 15, 3, 0, 0, 0, time.UTC))
	if len(got) != 12 || got[0] != "2025-02" || got[11] != "2026-01" {
		t.Fatalf("months = %v, want 2025-02 .. 2026-01", got)
	}
}
