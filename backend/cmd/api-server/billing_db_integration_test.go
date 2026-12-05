package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
	_ "github.com/lib/pq"
)

// These tests run the billing SQL against a real PostgreSQL with every
// migration applied, because sqlmock only matches statement prefixes and
// cannot catch constraint violations (a NOT NULL column the INSERT omitted
// passed every sqlmock test). They skip unless NOVACRON_TEST_DATABASE_URL is
// set, e.g. postgres://postgres:postgres@127.0.0.1:15432/postgres?sslmode=disable.

// openTestDB opens the integration database or skips the test.
func openTestDB(t *testing.T) *sql.DB {
	t.Helper()
	dsn := os.Getenv("NOVACRON_TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("NOVACRON_TEST_DATABASE_URL not set")
	}
	db, err := sql.Open("postgres", dsn)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if err := db.Ping(); err != nil {
		t.Fatalf("ping: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

// billingTestWindow is a period no real data lives in; every test cleans it
// before and after so reruns start from the same state.
var (
	billingTestStart = time.Date(2001, 2, 1, 0, 0, 0, 0, time.UTC)
	billingTestEnd   = time.Date(2001, 3, 1, 0, 0, 0, 0, time.UTC)
)

func cleanBillingWindow(t *testing.T, db *sql.DB, originNode string) {
	t.Helper()
	ctx := context.Background()
	if _, err := db.ExecContext(ctx,
		`DELETE FROM invoices WHERE period_start = $1 AND period_end = $2`, billingTestStart, billingTestEnd); err != nil {
		t.Fatalf("clean invoices: %v", err)
	}
	if _, err := db.ExecContext(ctx,
		`DELETE FROM usage_events WHERE occurred_at >= $1 AND occurred_at < $2`, billingTestStart, billingTestEnd); err != nil {
		t.Fatalf("clean usage: %v", err)
	}
	if originNode != "" {
		if _, err := db.ExecContext(ctx, `DELETE FROM usage_events WHERE origin_node_id = $1`, originNode); err != nil {
			t.Fatalf("clean imported usage: %v", err)
		}
	}
}

// TestBillingDBGenerateInvoiceTwice: a real insert succeeds with a well-formed
// number and priced lines, and a second generate for the same window returns
// the same id with created=false and adds no lines.
func TestBillingDBGenerateInvoiceTwice(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	cleanBillingWindow(t, db, "")
	t.Cleanup(func() { cleanBillingWindow(t, db, "") })

	// recordUsageEvent is the production write path (incl. the jsonb metadata).
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds",
		Quantity: 7200, Unit: "vcpu_seconds", SourceNodeID: "itest",
		Metadata:   map[string]interface{}{"source": "integration-test"},
		OccurredAt: billingTestStart.Add(time.Hour),
	})
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "egress_bytes",
		Quantity: float64(3 << 30), Unit: "bytes",
		OccurredAt: billingTestStart.Add(2 * time.Hour),
	})
	var n int
	if err := db.QueryRowContext(ctx,
		`SELECT COUNT(*) FROM usage_events WHERE occurred_at >= $1 AND occurred_at < $2`,
		billingTestStart, billingTestEnd).Scan(&n); err != nil || n != 2 {
		t.Fatalf("usage rows = %d (err %v), want 2: recordUsageEvent did not persist", n, err)
	}

	rates := usageRates{PerVCPUHour: 0.5, PerGBEgress: 0.04}
	id, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd, rates)
	if err != nil {
		t.Fatalf("first generate: %v", err)
	}
	if !created || id == "" {
		t.Fatalf("first generate: id=%q created=%v, want a new invoice", id, created)
	}

	inv := fetchInvoice(ctx, db, id, true, "", true)
	if !regexp.MustCompile(`^INV-200102-[0-9A-F]{8}$`).MatchString(inv.Number) {
		t.Fatalf("number = %q, want INV-200102-XXXXXXXX", inv.Number)
	}
	// 2 vCPU hours * 0.5 = 100 cents; 3 GiB * 0.04 = 12 cents.
	if inv.TotalCents != 112 || inv.Status != "open" {
		t.Fatalf("invoice = total %d status %q, want 112 open", inv.TotalCents, inv.Status)
	}
	if len(inv.Lines) != 2 {
		t.Fatalf("lines = %+v, want 2", inv.Lines)
	}

	again, created2, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd, rates)
	if err != nil {
		t.Fatalf("second generate: %v", err)
	}
	if again != id || created2 {
		t.Fatalf("second generate: id=%q created=%v, want %q false", again, created2, id)
	}
	if got := len(invoiceLinesFor(ctx, db, id)); got != 2 {
		t.Fatalf("lines after second generate = %d, want 2 (untouched)", got)
	}
}

// TestBillingDBInvoiceRoutes: mark-paid and void against real rows, through
// the admin routes, including the 409 once the invoice is no longer open.
func TestBillingDBInvoiceRoutes(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	cleanBillingWindow(t, db, "")
	t.Cleanup(func() { cleanBillingWindow(t, db, "") })

	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "migration",
		Quantity: 2, Unit: "count", OccurredAt: billingTestStart.Add(time.Hour),
	})
	id, _, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd,
		usageRates{PerMigration: 0.5})
	if err != nil || id == "" {
		t.Fatalf("generate: id=%q err=%v", id, err)
	}

	srv := httptest.NewServer(newInvoiceRouter(t, db, "admin", "00000000-0000-0000-0000-0000000000aa"))
	defer srv.Close()

	post := func(path, body string) (int, map[string]interface{}) {
		resp, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("post %s: %v", path, err)
		}
		defer resp.Body.Close()
		var m map[string]interface{}
		_ = json.NewDecoder(resp.Body).Decode(&m)
		return resp.StatusCode, m
	}

	code, body := post("/api/billing/invoices/"+id+"/mark-paid", `{"reference":"wire-42"}`)
	if code != http.StatusOK || body["status"] != "paid" || body["payment_reference"] != "wire-42" {
		t.Fatalf("mark-paid = %d %v, want 200 paid wire-42", code, body)
	}
	if code, _ := post("/api/billing/invoices/"+id+"/void", `{}`); code != http.StatusConflict {
		t.Fatalf("void of a paid invoice = %d, want 409", code)
	}

	resp, err := http.Get(srv.URL + "/api/billing/invoices/" + id)
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	var inv invoiceFromDB
	if err := json.NewDecoder(resp.Body).Decode(&inv); err != nil || inv.PaidAt == nil || len(inv.Lines) != 1 {
		t.Fatalf("get = %+v (err %v), want paid_at and one line", inv, err)
	}
}

// TestBillingDBCollectIsIdempotent: importing a peer's page twice inserts the
// events once (idx_usage_events_origin), and the internal read endpoint never
// re-exports imported rows.
func TestBillingDBCollectIsIdempotent(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	const peerNode = "itest-peer"
	cleanBillingWindow(t, db, peerNode)
	t.Cleanup(func() { cleanBillingWindow(t, db, peerNode) })
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	events := []collectedUsageEvent{
		{ID: 501, OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds", Quantity: 60,
			Unit: "vcpu_seconds", OccurredAt: billingTestStart.Add(time.Hour), Metadata: map[string]interface{}{"k": "v"}},
		{ID: 502, OrganizationID: "11111111-2222-3333-4444-555555555555", EventType: "egress_bytes", Quantity: 1024,
			Unit: "bytes", OccurredAt: billingTestStart.Add(2 * time.Hour)},
	}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	peers := map[string]string{peerNode: peerAddr(srv)}

	first := collectPeerUsage(ctx, db, peers)
	if first[peerNode].Error != "" || first[peerNode].Imported != 2 {
		t.Fatalf("first collect = %+v, want 2 imported", first[peerNode])
	}
	second := collectPeerUsage(ctx, db, peers)
	if second[peerNode].Error != "" || second[peerNode].Imported != 0 {
		t.Fatalf("second collect = %+v, want 0 imported", second[peerNode])
	}

	// The unknown organization landed on the default org.
	var org string
	if err := db.QueryRowContext(ctx,
		`SELECT organization_id FROM usage_events WHERE origin_node_id = $1 AND origin_event_id = 502`, peerNode).Scan(&org); err != nil {
		t.Fatalf("read imported row: %v", err)
	}
	if org != defaultOrganizationID {
		t.Fatalf("imported org = %q, want the default org", org)
	}

	// The internal endpoint exports only locally-produced rows.
	router := mux.NewRouter()
	registerBillingInternalRoutes(router, db)
	isrv := httptest.NewServer(router)
	defer isrv.Close()
	req, _ := http.NewRequest(http.MethodGet, isrv.URL+"/internal/billing/usage?after=0&limit=5000", nil)
	req.Header.Set("X-Migration-Secret", "s3cret")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("internal get: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("internal get status = %d, want 200", resp.StatusCode)
	}
	var page struct {
		Events []collectedUsageEvent `json:"events"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&page); err != nil {
		t.Fatalf("decode: %v", err)
	}
	// Only imported rows exist in the test window, so none may be exported.
	for _, ev := range page.Events {
		if !ev.OccurredAt.Before(billingTestStart) && ev.OccurredAt.Before(billingTestEnd) {
			t.Fatalf("internal endpoint re-exported an imported event: %+v", ev)
		}
	}
}
