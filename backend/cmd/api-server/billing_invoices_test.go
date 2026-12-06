package main

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// TestCentsFor pins the money rounding at the half-cent boundary.
func TestCentsFor(t *testing.T) {
	cases := []struct {
		qty, price float64
		want       int64
	}{
		{1, 0.01, 1},            // exactly one cent
		{1, 0.014, 1},           // rounds down
		{1, 0.015, 2},           // rounds up at half cent
		{1, 0.025, 3},           // rounds up at half cent
		{3600, 0.027 / 3600, 3}, // 1 vCPU-hour at 0.027/hr
		{0, 5, 0},
	}
	for _, c := range cases {
		if got := centsFor(c.qty, c.price); got != c.want {
			t.Errorf("centsFor(%v, %v) = %d, want %d", c.qty, c.price, got, c.want)
		}
	}
}

// TestBuildInvoiceLines covers the platform lines, zero-rate dropping, and a
// marketplace line with its fee carved out.
func TestBuildInvoiceLines(t *testing.T) {
	rates := usageRates{PerGBEgress: 0.04, PerVCPUHour: 0.027, PerJobSecond: 0.001, PerMigration: 0.5}

	// Platform usage: 2 GiB egress, 3600 vCPU-seconds (=1 hour), 1 migration.
	aggs := []usageAggregate{
		{EventType: "egress_bytes", Quantity: 2 * (1 << 30)},
		{EventType: "vcpu_seconds", Quantity: 3600},
		{EventType: "migration", Quantity: 1},
		{EventType: "job_seconds", Quantity: 0}, // zero rate -> dropped
	}
	lines := buildInvoiceLines(aggs, rates, map[string]orderPricing{})
	byKind := map[string]invoiceLine{}
	for _, l := range lines {
		byKind[l.Kind] = l
	}
	if _, ok := byKind["job"]; ok {
		t.Fatalf("zero-quantity job line survived: %+v", byKind["job"])
	}
	if l := byKind["vcpu"]; l.AmountCents != 3 || l.Unit != "vCPU hour" {
		t.Fatalf("vcpu line = %+v, want 3 cents (0.027/hr)", l)
	}
	if l := byKind["egress"]; l.AmountCents != 8 || l.Unit != "GB" {
		t.Fatalf("egress line = %+v, want 8 cents (2GB*0.04)", l)
	}
	if l := byKind["migration"]; l.AmountCents != 50 {
		t.Fatalf("migration line = %+v, want 50 cents", l)
	}

	// Marketplace: a guest billed at the operator's rates, fee carved out.
	orders := map[string]orderPricing{
		"vm-1": {OrderID: "order-1", OfferID: "offer-1", OfferTitle: "Small VPS",
			OperatorOrg: "op-1", Rates: usageRates{PerVCPUHour: 0.1}, TakeRate: 0.12},
	}
	mpAggs := []usageAggregate{{EventType: "vcpu_seconds", ResourceID: "vm-1", Quantity: 3600}}
	mpLines := buildInvoiceLines(mpAggs, rates, orders)
	if len(mpLines) != 1 {
		t.Fatalf("marketplace lines = %d, want 1", len(mpLines))
	}
	l := mpLines[0]
	if l.Kind != "marketplace" || l.AmountCents != 10 || l.FeeCents != 1 {
		t.Fatalf("marketplace line = %+v, want 10 cents with 1 cent fee", l)
	}
	if !strings.HasPrefix(l.Description, "Marketplace: Small VPS:") {
		t.Fatalf("description = %q, want the offer title", l.Description)
	}
	if l.OrderID != "order-1" || l.OfferID != "offer-1" || l.OperatorOrg != "op-1" {
		t.Fatalf("marketplace ids not carried: %+v", l)
	}

	// Empty input yields no lines.
	if got := buildInvoiceLines(nil, rates, nil); len(got) != 0 {
		t.Fatalf("empty input produced %d lines", len(got))
	}
}

// TestPreviousMonthUTC pins the calendar edge: January wraps to the previous
// year's December.
func TestPreviousMonthUTC(t *testing.T) {
	start, end := previousMonthUTC(time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC))
	if want := time.Date(2025, 12, 1, 0, 0, 0, 0, time.UTC); !start.Equal(want) {
		t.Fatalf("start = %v, want %v", start, want)
	}
	if want := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC); !end.Equal(want) {
		t.Fatalf("end = %v, want %v", end, want)
	}
	// A mid-year month stays in the same year.
	start, end = previousMonthUTC(time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC))
	if start.Month() != 6 || start.Year() != 2026 || !end.Equal(time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("July: got %v..%v, want June 2026", start, end)
	}
}

// newInvoiceRouter wires the invoice routes with a JWT middleware that stamps
// the caller's role and user id, so scope and admin gates are testable.
func newInvoiceRouter(t *testing.T, db *sql.DB, role, userID string) *mux.Router {
	t.Helper()
	router := mux.NewRouter()
	api := router.PathPrefix("/api").Subrouter()
	api.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), "role", role)
			ctx = context.WithValue(ctx, "user_id", userID)
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	})
	registerBillingInvoiceRoutes(router, api, db, nil, "http://localhost:8092")
	return router
}

func invoiceJSON(t *testing.T, w *httptest.ResponseRecorder) map[string]interface{} {
	t.Helper()
	var m map[string]interface{}
	if err := json.Unmarshal(w.Body.Bytes(), &m); err != nil {
		t.Fatalf("decode: %v", err)
	}
	return m
}

// TestInvoiceGetScopedToOrg: a caller sees only their own org's invoices;
// another org's invoice answers 404.
func TestInvoiceGetScopedToOrg(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	// The caller's org lookup.
	mock.ExpectQuery("SELECT organization_id FROM users").
		WithArgs("user-1").
		WillReturnRows(sqlmock.NewRows([]string{"organization_id"}).AddRow("org-a"))
	// The scoped invoice fetch: id + org predicate, no rows -> 404.
	mock.ExpectQuery("FROM invoices WHERE id").
		WithArgs("inv-1", "org-a").
		WillReturnRows(sqlmock.NewRows(invoiceColumns()))

	router := newInvoiceRouter(t, db, "operator", "user-1")
	srv := httptest.NewServer(router)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/api/billing/invoices/inv-1")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404 for another org's invoice", resp.StatusCode)
	}
}

// TestInvoiceAdminOnlyRoutes: mark-paid and void answer 403 to a non-admin.
func TestInvoiceAdminOnlyRoutes(t *testing.T) {
	db, _, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	router := newInvoiceRouter(t, db, "operator", "user-1")
	srv := httptest.NewServer(router)
	defer srv.Close()

	for _, path := range []string{"/api/billing/invoices/inv-1/mark-paid", "/api/billing/invoices/inv-1/void", "/api/billing/invoices/generate"} {
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(`{"reference":"x"}`))
		if err != nil {
			t.Fatalf("post %s: %v", path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusForbidden {
			t.Errorf("%s status = %d, want 403 for operator", path, resp.StatusCode)
		}
	}
}

// TestInvoiceMarkPaidConflict: a non-open invoice answers 409.
func TestInvoiceMarkPaidConflict(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	mock.ExpectExec("UPDATE invoices SET status='paid'").
		WithArgs("inv-1", "wire-123").
		WillReturnResult(sqlmock.NewResult(0, 0)) // not open

	router := newInvoiceRouter(t, db, "admin", "user-1")
	srv := httptest.NewServer(router)
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/api/billing/invoices/inv-1/mark-paid", "application/json", strings.NewReader(`{"reference":"wire-123"}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("status = %d, want 409", resp.StatusCode)
	}
}

// TestInvoiceMarkPaidRequiresReference: an empty reference answers 400.
func TestInvoiceMarkPaidRequiresReference(t *testing.T) {
	db, _, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	router := newInvoiceRouter(t, db, "admin", "user-1")
	srv := httptest.NewServer(router)
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/api/billing/invoices/inv-1/mark-paid", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}

// TestGenerateInvoiceIdempotent: a second generate for the same window returns
// the existing id with created=false and never inserts lines.
func TestGenerateInvoiceIdempotent(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)

	// loadOrderPricing finds no marketplace orders; aggregateUsage returns one line.
	mock.ExpectQuery("FROM marketplace_orders o").
		WithArgs("org-a").
		WillReturnRows(sqlmock.NewRows(orderPricingColumns()))
	mock.ExpectQuery("SELECT event_type, COALESCE\\(vm_id").
		WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"event_type", "resource", "sum"}).
			AddRow("vcpu_seconds", "", 3600.0))

	// The INSERT ... ON CONFLICT DO NOTHING RETURNING id yields no rows.
	mock.ExpectBegin()
	expectNoOverlap(mock, "org-a", start, end)
	mock.ExpectQuery("INSERT INTO invoices \\(id, number, organization_id").
		WithArgs(sqlmock.AnyArg(), invoiceNumberArg{period: "202610"}, "org-a", start, end, int64(3), sqlmock.AnyArg()).
		WillReturnRows(sqlmock.NewRows([]string{"id"}))
	// The existing-id SELECT.
	mock.ExpectQuery("SELECT id FROM invoices WHERE organization_id").
		WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("existing-id"))
	mock.ExpectCommit()

	id, created, err := generateInvoice(context.Background(), db, "org-a", start, end,
		usageRates{PerVCPUHour: 0.027})
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if id != "existing-id" {
		t.Fatalf("id = %q, want the existing id", id)
	}
	if created {
		t.Fatal("created = true, want false for an existing window")
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestGenerateInvoiceNoUsageSkips: nothing billable means no invoice.
func TestGenerateInvoiceNoUsageSkips(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	mock.ExpectQuery("FROM marketplace_orders o").
		WithArgs("org-a").
		WillReturnRows(sqlmock.NewRows(orderPricingColumns()))
	mock.ExpectQuery("SELECT event_type, COALESCE\\(vm_id").
		WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"event_type", "resource", "sum"}))

	id, created, err := generateInvoice(context.Background(), db, "org-a", start, end, usageRates{})
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if id != "" || created {
		t.Fatalf("id/created = %q/%v, want empty/false", id, created)
	}
}

// TestGenerateInvoicePricesMarketplaceOrders: usage of a VM that is a
// marketplace order is priced at the order's snapshot rates on a marketplace
// line carrying the fee, while other usage stays on the platform rate card.
func TestGenerateInvoicePricesMarketplaceOrders(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	const vmID = "aaaaaaaa-0000-0000-0000-000000000001"
	mock.ExpectQuery("FROM marketplace_orders o").
		WithArgs("org-a").
		WillReturnRows(sqlmock.NewRows(orderPricingColumns()).
			AddRow(vmID, "order-1", "offer-1", "GPU box", "op-org", 1.0, 0.0, 0.0, 0.12))
	mock.ExpectQuery("SELECT event_type, COALESCE\\(vm_id").
		WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"event_type", "resource", "sum"}).
			AddRow("vcpu_seconds", vmID, 36000.0). // 10 vCPU hours at $1 = 1000 cents
			AddRow("vcpu_seconds", "", 3600.0))    // 1 vCPU hour at the platform $0.5 = 50 cents
	mock.ExpectBegin()
	expectNoOverlap(mock, "org-a", start, end)
	mock.ExpectQuery("INSERT INTO invoices \\(id, number, organization_id").
		WithArgs(sqlmock.AnyArg(), invoiceNumberArg{period: "202610"}, "org-a", start, end, int64(1050), sqlmock.AnyArg()).
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("ignored"))
	// Two lines in either order: the platform vcpu line and the marketplace
	// line (1000 cents, 120 fee, order/offer/operator ids).
	mock.MatchExpectationsInOrder(false)
	mock.ExpectExec("INSERT INTO invoice_lines").
		WithArgs(sqlmock.AnyArg(), "vcpu", "Compute", 1.0, "vCPU hour", 0.5, int64(50), "", "", "", int64(0)).
		WillReturnResult(sqlmock.NewResult(1, 1))
	mock.ExpectExec("INSERT INTO invoice_lines").
		WithArgs(sqlmock.AnyArg(), "marketplace", "Marketplace: GPU box: Compute", 10.0, "vCPU hour", 1.0, int64(1000),
			"order-1", "offer-1", "op-org", int64(120)).
		WillReturnResult(sqlmock.NewResult(2, 1))
	mock.ExpectCommit()

	_, created, err := generateInvoice(context.Background(), db, "org-a", start, end, usageRates{PerVCPUHour: 0.5})
	if err != nil || !created {
		t.Fatalf("generate: created=%v err=%v", created, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// expectNoOverlap expects the per-org invoice lock and an overlap check that
// finds nothing.
func expectNoOverlap(mock sqlmock.Sqlmock, org string, start, end time.Time) {
	mock.ExpectExec(regexp.QuoteMeta(sqlLockOrgInvoices)).WithArgs(org).WillReturnResult(sqlmock.NewResult(0, 0))
	mock.ExpectQuery(regexp.QuoteMeta(sqlOverlappingInvoice)).WithArgs(org, start, end).
		WillReturnRows(sqlmock.NewRows([]string{"id", "number"}))
}

// TestGenerateInvoiceRefusesOverlap (SecBackend M3): a window that overlaps
// another non-void invoice of the org is refused with that invoice named,
// before anything is inserted.
func TestGenerateInvoiceRefusesOverlap(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 0, 15)
	mock.ExpectQuery("FROM marketplace_orders o").WithArgs("org-a").WillReturnRows(sqlmock.NewRows(orderPricingColumns()))
	mock.ExpectQuery("SELECT event_type, COALESCE\\(vm_id").WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"event_type", "resource", "sum"}).AddRow("vcpu_seconds", "", 3600.0))
	mock.ExpectBegin()
	mock.ExpectExec(regexp.QuoteMeta(sqlLockOrgInvoices)).WithArgs("org-a").WillReturnResult(sqlmock.NewResult(0, 0))
	mock.ExpectQuery(regexp.QuoteMeta(sqlOverlappingInvoice)).WithArgs("org-a", start, end).
		WillReturnRows(sqlmock.NewRows([]string{"id", "number"}).AddRow("inv-oct", "INV-202610-ABCDEF01"))
	mock.ExpectRollback()

	_, created, err := generateInvoice(context.Background(), db, "org-a", start, end, usageRates{PerVCPUHour: 0.5})
	var overlap *invoiceOverlapError
	if !errors.As(err, &overlap) || overlap.ID != "inv-oct" || overlap.Number != "INV-202610-ABCDEF01" || created {
		t.Fatalf("generate = created %v err %v, want an overlap naming INV-202610-ABCDEF01", created, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestGenerateInvoiceRejectsEmptyPeriod: end <= start is refused before any
// query runs.
func TestGenerateInvoiceRejectsEmptyPeriod(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	for _, end := range []time.Time{start, start.Add(-time.Hour)} {
		if _, _, err := generateInvoice(context.Background(), db, "org-a", start, end, usageRates{}); !errors.Is(err, errInvalidInvoicePeriod) {
			t.Fatalf("end %v: err = %v, want errInvalidInvoicePeriod", end, err)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// orderPricingColumns is the column list loadOrderPricing scans.
func orderPricingColumns() []string {
	return []string{"vm_id", "id", "offer_id", "title", "operator_organization_id",
		"usd_per_vcpu_hour", "usd_per_gb_egress", "usd_per_migration", "take_rate"}
}

// invoiceColumns is the SELECT column list fetchInvoice/queryInvoices scan.
func invoiceColumns() []string {
	return []string{"id", "number", "organization_id", "period_start", "period_end",
		"currency", "total_cents", "status", "payment_provider", "payment_reference",
		"payment_url", "issued_at", "paid_at"}
}

// invoiceNumberArg matches an INV-<YYYYMM>-<8 upper-case hex> number for the
// given period, so the sqlmock test pins the number the INSERT carries.
type invoiceNumberArg struct{ period string }

func (a invoiceNumberArg) Match(v driver.Value) bool {
	s, ok := v.(string)
	return ok && regexp.MustCompile(`^INV-`+a.period+`-[0-9A-F]{8}$`).MatchString(s)
}

// TestInvoiceNumber pins the number format: period month from the UTC start,
// then the first 8 hex digits of the id in upper case.
func TestInvoiceNumber(t *testing.T) {
	start := time.Date(2026, 10, 1, 0, 0, 0, 0, time.UTC)
	got := invoiceNumber(start, "abcdef01-2345-6789-abcd-ef0123456789")
	if got != "INV-202610-ABCDEF01" {
		t.Fatalf("invoiceNumber = %q, want INV-202610-ABCDEF01", got)
	}
}

// TestInvoiceListPaged: the list reads limit+1 rows at the requested offset,
// reports has_more from the extra row, and a failed query is a 500, not an
// empty 200.
func TestInvoiceListPaged(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	now := time.Now().UTC()
	rows := sqlmock.NewRows(invoiceColumns())
	for _, id := range []string{"inv-3", "inv-2", "inv-1"} {
		rows.AddRow(id, "INV-"+id, "org-a", now, now, "usd", 100, "open", "", "", "", now, nil)
	}
	mock.ExpectQuery("SELECT organization_id FROM users").WithArgs("user-1").
		WillReturnRows(sqlmock.NewRows([]string{"organization_id"}).AddRow("org-a"))
	mock.ExpectQuery(`FROM invoices WHERE 1=1 AND organization_id = \$1 ORDER BY issued_at DESC, id DESC LIMIT \$2 OFFSET \$3`).
		WithArgs("org-a", 3, 4).WillReturnRows(rows)
	mock.ExpectQuery("SELECT organization_id FROM users").WithArgs("user-1").
		WillReturnRows(sqlmock.NewRows([]string{"organization_id"}).AddRow("org-a"))
	mock.ExpectQuery(`FROM invoices WHERE 1=1 AND organization_id = \$1 ORDER BY`).
		WillReturnError(errors.New("connection reset"))

	router := newInvoiceRouter(t, db, "operator", "user-1")
	w := httptest.NewRecorder()
	router.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/billing/invoices?limit=2&offset=4", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d (%s)", w.Code, w.Body.String())
	}
	body := invoiceJSON(t, w)
	list, _ := body["invoices"].([]interface{})
	if len(list) != 2 || body["has_more"] != true || body["limit"] != float64(2) || body["offset"] != float64(4) {
		t.Fatalf("page = %v", body)
	}

	w = httptest.NewRecorder()
	router.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/billing/invoices", nil))
	if w.Code != http.StatusInternalServerError {
		t.Fatalf("failed query: status = %d, want 500 (%s)", w.Code, w.Body.String())
	}

	w = httptest.NewRecorder()
	router.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/billing/invoices?limit=501", nil))
	if w.Code != http.StatusBadRequest {
		t.Fatalf("limit=501: status = %d, want 400", w.Code)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}
