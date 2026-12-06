package main

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// peerUsageServer serves a fixed set of events from a fake peer's
// /internal/billing/usage, paging by `after` exactly like the real endpoint.
func peerUsageServer(t *testing.T, events []collectedUsageEvent, secret string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if secret != "" && r.Header.Get("X-Migration-Secret") != secret {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		after, _ := strconv.ParseInt(r.URL.Query().Get("after"), 10, 64)
		limit := collectPageLimit
		if v, err := strconv.Atoi(r.URL.Query().Get("limit")); err == nil && v > 0 && v < limit {
			limit = v
		}
		page := make([]collectedUsageEvent, 0)
		next := after
		for _, ev := range events {
			if ev.ID > after && len(page) < limit {
				page = append(page, ev)
				if ev.ID > next {
					next = ev.ID
				}
			}
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"node_id": "peer", "events": page, "next_after": next,
		})
	}))
}

func peerAddr(srv *httptest.Server) string {
	return srv.URL[len("http://"):]
}

func collected(id int64, org, evtype string, qty float64) collectedUsageEvent {
	return collectedUsageEvent{
		ID: id, OrganizationID: org, EventType: evtype,
		Quantity: qty, Unit: "vcpu_seconds", OccurredAt: time.Now().UTC(),
		Metadata: map[string]interface{}{"k": "v"},
	}
}

// TestCollectPeerUsageImportsPages: a short page ends the loop; a full page
// makes the collector ask again from the returned cursor.
func TestCollectPeerUsageImportsPages(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	// Two events, one page (short page -> loop ends after one fetch).
	events := []collectedUsageEvent{
		collected(10, defaultOrganizationID, "vcpu_seconds", 120),
		collected(11, defaultOrganizationID, "vcpu_seconds", 60),
	}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\), 0\\) FROM usage_events").
		WithArgs("peer").
		WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(0))
	for range events {
		mock.ExpectExec("INSERT INTO usage_events").
			WillReturnResult(sqlmock.NewResult(0, 1))
	}

	results := collectPeerUsage(context.Background(), db, map[string]string{"peer": peerAddr(srv)})
	if results["peer"].Error != "" {
		t.Fatalf("peer error: %v", results["peer"].Error)
	}
	if results["peer"].Imported != 2 {
		t.Fatalf("imported = %d, want 2", results["peer"].Imported)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestCollectPeerUsageResumesFromStoredMax: the collector starts its `after`
// at the highest origin_event_id it already holds, so a re-run after a crash
// does not re-fetch the whole history.
func TestCollectPeerUsageResumesFromStoredMax(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	events := []collectedUsageEvent{
		collected(10, defaultOrganizationID, "vcpu_seconds", 120), // already held
		collected(11, defaultOrganizationID, "vcpu_seconds", 60),  // new
	}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	// Stored cursor is 10: the peer must only hand back id 11.
	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\), 0\\) FROM usage_events").
		WithArgs("peer").
		WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(10))
	mock.ExpectExec("INSERT INTO usage_events").
		WillReturnResult(sqlmock.NewResult(0, 1))

	results := collectPeerUsage(context.Background(), db, map[string]string{"peer": peerAddr(srv)})
	if results["peer"].Imported != 1 {
		t.Fatalf("imported = %d, want 1 (only the event after the cursor)", results["peer"].Imported)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestCollectPeerUsageDuplicateInsertsNothing: ON CONFLICT DO NOTHING returns
// zero rows affected, which the collector must not count as an import.
func TestCollectPeerUsageDuplicateInsertsNothing(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	events := []collectedUsageEvent{collected(10, defaultOrganizationID, "vcpu_seconds", 120)}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\), 0\\) FROM usage_events").
		WithArgs("peer").
		WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(0))
	mock.ExpectExec("INSERT INTO usage_events").
		WillReturnResult(sqlmock.NewResult(0, 0)) // conflict: nothing inserted

	results := collectPeerUsage(context.Background(), db, map[string]string{"peer": peerAddr(srv)})
	if results["peer"].Imported != 0 {
		t.Fatalf("imported = %d, want 0 for a duplicate", results["peer"].Imported)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestResolveImportedOrgUnknownBecomesDefault: an event from an org this node's
// directory has never seen must land on the default org, not fail the FK.
func TestResolveImportedOrgUnknownBecomesDefault(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	// Unknown org -> default.
	mock.ExpectQuery("SELECT EXISTS\\(SELECT 1 FROM organizations").
		WithArgs("11111111-1111-1111-1111-111111111111").
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(false))
	if got := resolveImportedOrg(context.Background(), db,
		collected(1, "11111111-1111-1111-1111-111111111111", "vcpu_seconds", 1)); got != defaultOrganizationID {
		t.Fatalf("unknown org resolved to %q, want the default", got)
	}

	// Known org -> itself.
	mock.ExpectQuery("SELECT EXISTS\\(SELECT 1 FROM organizations").
		WithArgs("22222222-2222-2222-2222-222222222222").
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	if got := resolveImportedOrg(context.Background(), db,
		collected(1, "22222222-2222-2222-2222-222222222222", "vcpu_seconds", 1)); got != "22222222-2222-2222-2222-222222222222" {
		t.Fatalf("known org resolved to %q, want itself", got)
	}

	// Empty org -> default, without a query.
	if got := resolveImportedOrg(context.Background(), db, collected(1, "", "vcpu_seconds", 1)); got != defaultOrganizationID {
		t.Fatalf("empty org resolved to %q, want the default", got)
	}
}

// TestCollectPeerUsageOnePeerFailsOthersImport: a 403 from one peer is reported
// on that peer only; the other peer still imports.
func TestCollectPeerUsageOnePeerFailsOthersImport(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(sqlmock.QueryMatcherRegexp))
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.MatchExpectationsInOrder(false)

	// good peer: one event.
	good := peerUsageServer(t, []collectedUsageEvent{collected(1, defaultOrganizationID, "vcpu_seconds", 1)}, "s3cret")
	defer good.Close()
	// bad peer: always 403.
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "no", http.StatusForbidden)
	}))
	defer bad.Close()

	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	// Both peers read their cursor; only the good one reaches an INSERT.
	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\)").WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(0))
	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\)").WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(0))
	mock.ExpectExec("INSERT INTO usage_events").WillReturnResult(sqlmock.NewResult(0, 1))

	results := collectPeerUsage(context.Background(), db, map[string]string{
		"good": peerAddr(good),
		"bad":  peerAddr(bad),
	})
	if results["bad"].Error == "" {
		t.Fatal("bad peer reported no error")
	}
	if results["good"].Imported != 1 {
		t.Fatalf("good peer imported %d, want 1", results["good"].Imported)
	}
	if results["good"].Error != "" {
		t.Fatalf("good peer error: %v", results["good"].Error)
	}
}

// TestRegisterBillingInternalRoutesSecretGate: the endpoint answers 403 without
// the secret and 200 with it, and its JSON carries node_id/events/next_after.
func TestRegisterBillingInternalRoutesSecretGate(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")

	router := mux.NewRouter()
	registerBillingInternalRoutes(router, db)

	// No secret -> 403.
	srv := httptest.NewServer(router)
	defer srv.Close()
	resp, err := http.Get(srv.URL + "/internal/billing/usage?after=0")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("no-secret status = %d, want 403", resp.StatusCode)
	}

	// With secret -> 200 and a page.
	mock.ExpectQuery("SELECT id, organization_id, event_type").
		WithArgs(int64(0), collectPageLimit).
		WillReturnRows(sqlmock.NewRows([]string{
			"id", "organization_id", "event_type", "vm_id", "job_id",
			"source_node_id", "target_node_id", "quantity", "unit", "metadata", "occurred_at",
		}).AddRow(int64(7), defaultOrganizationID, "vcpu_seconds", "", "",
			"fab-a", "", 120.0, "vcpu_seconds", []byte(`{}`), time.Now().UTC()))

	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/internal/billing/usage?after=0", nil)
	req.Header.Set("X-Migration-Secret", "s3cret")
	hresp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("get with secret: %v", err)
	}
	defer hresp.Body.Close()
	if hresp.StatusCode != http.StatusOK {
		t.Fatalf("with-secret status = %d, want 200", hresp.StatusCode)
	}
	var body struct {
		NodeID    string                `json:"node_id"`
		Events    []collectedUsageEvent `json:"events"`
		NextAfter int64                 `json:"next_after"`
	}
	if err := json.NewDecoder(hresp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if body.NodeID != selfNodeID() {
		t.Fatalf("node_id = %q, want %q", body.NodeID, selfNodeID())
	}
	if len(body.Events) != 1 || body.Events[0].ID != 7 {
		t.Fatalf("events = %+v, want one event id 7", body.Events)
	}
	if body.NextAfter != 7 {
		t.Fatalf("next_after = %d, want 7", body.NextAfter)
	}
}

// TestValidateCollectedEvent (SecBackend LD2): a peer is another machine, so
// an imported event must look like one this node would have recorded.
func TestValidateCollectedEvent(t *testing.T) {
	good := collected(1, defaultOrganizationID, "vcpu_seconds", 60)
	if err := validateCollectedEvent(good); err != nil {
		t.Fatalf("valid event refused: %v", err)
	}
	for _, unit := range []struct{ evtype, unit string }{
		{"job_seconds", "seconds"}, {"egress_bytes", "bytes"}, {"migration", "count"},
	} {
		ev := good
		ev.EventType, ev.Unit = unit.evtype, unit.unit
		if err := validateCollectedEvent(ev); err != nil {
			t.Fatalf("%s/%s refused: %v", unit.evtype, unit.unit, err)
		}
	}
	bad := map[string]func(*collectedUsageEvent){
		"negative quantity": func(e *collectedUsageEvent) { e.Quantity = -3600 },
		"zero quantity":     func(e *collectedUsageEvent) { e.Quantity = 0 },
		"NaN quantity":      func(e *collectedUsageEvent) { e.Quantity = math.NaN() },
		"infinite quantity": func(e *collectedUsageEvent) { e.Quantity = math.Inf(1) },
		"huge quantity":     func(e *collectedUsageEvent) { e.Quantity = 1e18 },
		"unknown type":      func(e *collectedUsageEvent) { e.EventType = "gpu_seconds" },
		"wrong unit":        func(e *collectedUsageEvent) { e.Unit = "bytes" },
		"bad vm id":         func(e *collectedUsageEvent) { e.VMID = "not-a-uuid" },
		"bad job id":        func(e *collectedUsageEvent) { e.JobID = "x'); DROP" },
		"no timestamp":      func(e *collectedUsageEvent) { e.OccurredAt = time.Time{} },
		"no id":             func(e *collectedUsageEvent) { e.ID = 0 },
	}
	for name, mutate := range bad {
		ev := good
		mutate(&ev)
		if err := validateCollectedEvent(ev); err == nil {
			t.Fatalf("%s accepted", name)
		}
	}
}

// TestCollectPeerUsageSkipsInvalidEvents: a refused event is counted and
// named, never inserted, and the valid events around it still import.
func TestCollectPeerUsageSkipsInvalidEvents(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	events := []collectedUsageEvent{
		collected(10, defaultOrganizationID, "vcpu_seconds", -3600),
		collected(11, defaultOrganizationID, "vcpu_seconds", 60),
		collected(12, defaultOrganizationID, "bitcoin_mined", 1),
	}
	srv := peerUsageServer(t, events, "s3cret")
	defer srv.Close()
	t.Setenv("NOVACRON_MIGRATION_SECRET", "s3cret")
	mock.ExpectQuery("SELECT COALESCE\\(MAX\\(origin_event_id\\), 0\\) FROM usage_events").
		WithArgs("peer").WillReturnRows(sqlmock.NewRows([]string{"max"}).AddRow(0))
	mock.ExpectQuery("SELECT EXISTS").WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	mock.ExpectExec("INSERT INTO usage_events").
		WithArgs(defaultOrganizationID, "vcpu_seconds", "", "", "", "", 60.0, "vcpu_seconds", sqlmock.AnyArg(), sqlmock.AnyArg(), "peer", int64(11)).
		WillReturnResult(sqlmock.NewResult(0, 1))

	res := collectPeerUsage(context.Background(), db, map[string]string{"peer": peerAddr(srv)})["peer"]
	if res.Error != "" || res.Imported != 1 || res.Skipped != 2 || len(res.Rejected) != 2 {
		t.Fatalf("result = %+v, want 1 imported and 2 skipped", res)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}
