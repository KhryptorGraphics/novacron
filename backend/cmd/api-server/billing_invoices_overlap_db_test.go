package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// TestBillingDBInvoiceOverlapRefused (SecBackend M3): usage is not marked as
// invoiced, so a second window overlapping a non-void invoice would bill (and
// pay out) the shared part again. It is refused, naming the invoice; the exact
// same window stays idempotent; a voided invoice no longer blocks.
func TestBillingDBInvoiceOverlapRefused(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds",
		Quantity: 7200, Unit: "vcpu_seconds", OccurredAt: billingTestStart.Add(time.Hour),
	})
	rates := usageRates{PerVCPUHour: 0.5}
	feb, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd, rates)
	if err != nil || !created {
		t.Fatalf("February: id=%q created=%v err=%v", feb, created, err)
	}
	var febNumber string
	if err := db.QueryRow(`SELECT number FROM invoices WHERE id = $1`, feb).Scan(&febNumber); err != nil {
		t.Fatalf("read number: %v", err)
	}

	firstHalf := billingTestStart.AddDate(0, 0, 14)
	_, _, err = generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, firstHalf, rates)
	var overlap *invoiceOverlapError
	if !errors.As(err, &overlap) || overlap.ID != feb {
		t.Fatalf("Feb 1-15 = %v, want an overlap with %s", err, feb)
	}
	// A window that only straddles the start is refused too.
	if _, _, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart.AddDate(0, 0, -3), billingTestStart.Add(2*time.Hour), rates); !errors.As(err, &overlap) {
		t.Fatalf("Jan 29 - Feb 1 02:00 = %v, want an overlap", err)
	}
	// Adjacent windows do not overlap ([start, end) is half-open).
	if _, _, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestEnd, billingTestEnd.AddDate(0, 1, 0), rates); err != nil {
		t.Fatalf("March = %v, want no overlap", err)
	}
	if again, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd, rates); err != nil || created || again != feb {
		t.Fatalf("February again = %q %v %v, want the same invoice", again, created, err)
	}
	if _, _, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestEnd, billingTestStart, rates); !errors.Is(err, errInvalidInvoicePeriod) {
		t.Fatalf("reversed window = %v, want errInvalidInvoicePeriod", err)
	}
	var n int
	if err := db.QueryRow(`SELECT COUNT(*) FROM invoices WHERE organization_id = $1`, defaultOrganizationID).Scan(&n); err != nil || n != 1 {
		t.Fatalf("invoices = %d (err %v), want only February", n, err)
	}

	// Through the route: 409 naming the invoice, and 400 for end <= start.
	t.Setenv("NOVACRON_RATE_PER_VCPU_HOUR", "0.5")
	srv := httptest.NewServer(newInvoiceRouter(t, db, "admin", "00000000-0000-0000-0000-0000000000aa"))
	defer srv.Close()
	post := func(body string) (int, map[string]interface{}) {
		resp, err := http.Post(srv.URL+"/api/billing/invoices/generate", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("generate: %v", err)
		}
		defer resp.Body.Close()
		var m map[string]interface{}
		_ = json.NewDecoder(resp.Body).Decode(&m)
		return resp.StatusCode, m
	}
	code, body := post(`{"org_id":"` + defaultOrganizationID + `","period_start":"2001-02-01T00:00:00Z","period_end":"2001-02-15T00:00:00Z"}`)
	if msg, _ := body["error"].(string); code != http.StatusConflict || !strings.Contains(msg, febNumber) {
		t.Fatalf("overlapping generate = %d %v, want 409 naming %s", code, body, febNumber)
	}
	if code, _ := post(`{"org_id":"` + defaultOrganizationID + `","period_start":"2001-02-15T00:00:00Z","period_end":"2001-02-15T00:00:00Z"}`); code != http.StatusBadRequest {
		t.Fatalf("empty window = %d, want 400", code)
	}

	// Voiding February frees the window.
	if _, err := db.Exec(`UPDATE invoices SET status = 'void', voided_at = NOW() WHERE id = $1`, feb); err != nil {
		t.Fatalf("void: %v", err)
	}
	if _, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, firstHalf, rates); err != nil || !created {
		t.Fatalf("Feb 1-15 after void = created %v err %v, want a new invoice", created, err)
	}
}

// TestBillingDBGenerateContinuesPastFailingOrg (SecBackend LD2): when one
// organization's invoice cannot be written, that organization is reported
// as failed and every other organization is still invoiced (the old loop
// answered 500 on the first error and invoiced nobody after it).
func TestBillingDBGenerateContinuesPastFailingOrg(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	const badOrg = "00000000-0000-0000-0000-00000000bad0"
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, 'Bad', 'bad-org')`, badOrg); err != nil {
		t.Fatalf("seed org: %v", err)
	}
	// The database refuses this one organization's invoice, standing in for
	// any per-organization failure (bad data, a constraint, a lock timeout).
	if _, err := db.Exec(`
		CREATE FUNCTION refuse_bad_org() RETURNS trigger LANGUAGE plpgsql AS $$
		BEGIN
			IF NEW.organization_id = '` + badOrg + `' THEN RAISE EXCEPTION 'refused for test'; END IF;
			RETURN NEW;
		END $$;
		CREATE TRIGGER refuse_bad_org BEFORE INSERT ON invoices FOR EACH ROW EXECUTE FUNCTION refuse_bad_org();`); err != nil {
		t.Fatalf("install trigger: %v", err)
	}
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: badOrg, EventType: "vcpu_seconds",
		Quantity: 7200, Unit: "vcpu_seconds", OccurredAt: billingTestStart.Add(time.Hour),
	})
	recordUsageEvent(ctx, db, usageEvent{
		OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds",
		Quantity: 7200, Unit: "vcpu_seconds", OccurredAt: billingTestStart.Add(time.Hour),
	})
	t.Setenv("NOVACRON_RATE_PER_VCPU_HOUR", "0.5")

	srv := httptest.NewServer(newInvoiceRouter(t, db, "admin", "00000000-0000-0000-0000-0000000000aa"))
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/api/billing/invoices/generate", "application/json",
		strings.NewReader(`{"period_start":"2001-02-01T00:00:00Z","period_end":"2001-03-01T00:00:00Z"}`))
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	defer resp.Body.Close()
	var body struct {
		Invoices []struct {
			InvoiceID string `json:"invoice_id"`
		} `json:"invoices"`
		Failed []map[string]interface{} `json:"failed"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("generate = %d (decode err %v), want 200", resp.StatusCode, err)
	}
	if len(body.Failed) != 1 || body.Failed[0]["organization_id"] != badOrg {
		t.Fatalf("failed = %v, want the bad org only", body.Failed)
	}
	var n int
	if err := db.QueryRow(`SELECT COUNT(*) FROM invoices WHERE organization_id = $1`, defaultOrganizationID).Scan(&n); err != nil || n != 1 {
		t.Fatalf("default org invoices = %d (err %v), want 1", n, err)
	}
}

// TestBillingDBCollectRefusesInvalidUsage (SecBackend LD2): a peer's events
// that this node would never record (a malformed vm id, a negative quantity,
// an unknown event type) are skipped and reported, and the valid event after
// them is still imported and invoiced. Before, the malformed id failed the
// INSERT and abandoned the rest of the page, and an unknown type was stored.
func TestBillingDBCollectRefusesInvalidUsage(t *testing.T) {
	db := openTestDB(t)
	ctx := context.Background()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")
	at := billingTestStart.Add(time.Hour)
	events := []collectedUsageEvent{
		{ID: 1, OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds", Quantity: 60,
			Unit: "vcpu_seconds", VMID: "not-a-uuid", OccurredAt: at},
		{ID: 2, OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds", Quantity: -720000,
			Unit: "vcpu_seconds", OccurredAt: at},
		{ID: 3, OrganizationID: defaultOrganizationID, EventType: "bitcoin_mined", Quantity: 1e9,
			Unit: "count", OccurredAt: at},
		{ID: 4, OrganizationID: defaultOrganizationID, EventType: "vcpu_seconds", Quantity: 7200,
			Unit: "vcpu_seconds", OccurredAt: at},
	}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	res := collectPeerUsage(ctx, db, map[string]string{"itest-peer": peerAddr(srv)})["itest-peer"]
	if res.Imported != 1 || res.Skipped != 3 || res.Error != "" {
		t.Fatalf("collect = %+v, want 1 imported, 3 skipped, no error", res)
	}
	var n int
	if err := db.QueryRow(`SELECT COUNT(*) FROM usage_events WHERE origin_node_id = 'itest-peer'`).Scan(&n); err != nil || n != 1 {
		t.Fatalf("imported rows = %d (err %v), want 1", n, err)
	}
	id, created, err := generateInvoice(ctx, db, defaultOrganizationID, billingTestStart, billingTestEnd, usageRates{PerVCPUHour: 0.5})
	if err != nil || !created {
		t.Fatalf("generate after collect = %q %v %v, want a new invoice", id, created, err)
	}
	var total int64
	if err := db.QueryRow(`SELECT total_cents FROM invoices WHERE id = $1`, id).Scan(&total); err != nil || total != 100 {
		t.Fatalf("total = %d (err %v), want 100", total, err)
	}
}
