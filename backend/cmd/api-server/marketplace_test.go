package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const (
	mpOrgA  = "00000000-0000-0000-0000-0000000000a1"
	mpOrgB  = "00000000-0000-0000-0000-0000000000b1"
	mpUserA = "00000000-0000-0000-0000-0000000000a2"
	mpUserB = "00000000-0000-0000-0000-0000000000b2"
	mpOffer = "00000000-0000-0000-0000-0000000000f1"
	mpOrder = "00000000-0000-0000-0000-0000000000c1"
)

// newMarketplaceRouter mounts the marketplace routes under /api with a fixed
// caller identity, as requireAuth would leave it on the request context.
func newMarketplaceRouter(t *testing.T, db *sql.DB, role, userID string) *mux.Router {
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
	registerMarketplaceRoutes(api, db, nil, t.TempDir())
	return router
}

func mpCall(t *testing.T, h http.Handler, method, path, body string) (int, map[string]interface{}) {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	var m map[string]interface{}
	_ = json.Unmarshal(w.Body.Bytes(), &m)
	return w.Code, m
}

// fakeFabric replaces the live node inventory with fixed profiles.
func fakeFabric(t *testing.T, profiles ...nodeProfile) {
	t.Helper()
	prev := marketplaceNodeProfiles
	marketplaceNodeProfiles = func(*sql.DB, *core_vm.VMManager, string, bool) []nodeProfile { return profiles }
	t.Cleanup(func() { marketplaceNodeProfiles = prev })
}

func fabricNode(id string, memTotal, memAlloc, freeGB int64, reachable bool) nodeProfile {
	return nodeProfile{NodeCapacity: NodeCapacity{
		// A peer address: the order tests place guests on a peer, whose
		// image directory the faked create stands in for.
		NodeID: id, Addr: "192.0.2.10:8090", Arch: "amd64", Cores: 8, MemTotalMB: memTotal, MemAllocatedMB: memAlloc,
		StorageTotalGB: 100, StorageFreeGB: freeGB, Reachable: reachable,
	}}
}

func expectCaller(mock sqlmock.Sqlmock, userID, orgID string) {
	mock.ExpectQuery("SELECT organization_id FROM users").
		WithArgs(userID).
		WillReturnRows(sqlmock.NewRows([]string{"organization_id"}).AddRow(orgID))
}

func offerRowColumns() []string {
	return []string{"id", "operator_organization_id", "display_name", "op_status", "node_id", "title",
		"description", "tags", "usd_per_vcpu_hour", "usd_per_gb_egress", "usd_per_migration",
		"max_vcpus", "max_memory_mb", "max_disk_gb", "status", "created_at", "updated_at", "avg", "cnt"}
}

func offerRow(rows *sqlmock.Rows, id, operatorOrg, opStatus, nodeID, status string) *sqlmock.Rows {
	now := time.Now()
	return rows.AddRow(id, operatorOrg, "Acme", opStatus, nodeID, "Fast box", "desc", "{gpu,fast}",
		0.027, 0.01, 0.0, 4, 4096, 40, status, now, now, 0.0, 0)
}

func operatorRow(orgID, status string) *sqlmock.Rows {
	now := time.Now()
	return sqlmock.NewRows([]string{"organization_id", "display_name", "description", "contact_email",
		"stripe_account_id", "status", "created_at", "updated_at"}).
		AddRow(orgID, "Acme", "", "", "", status, now, now)
}

func TestMarketplaceTakeRate(t *testing.T) {
	cases := map[string]float64{
		"": 0.12, "0.2": 0.2, "0": 0, "0.5": 0.5, "abc": 0.12, "0.6": 0.12, "-0.1": 0.12, "NaN": 0.12, " 0.05 ": 0.05,
	}
	for in, want := range cases {
		t.Setenv("NOVACRON_MARKETPLACE_TAKE_RATE", in)
		if got := marketplaceTakeRate(); got != want {
			t.Errorf("take rate %q = %v, want %v", in, got, want)
		}
	}
}

func TestValidateOfferInput(t *testing.T) {
	valid := offerInput{Title: "Fast box", Tags: []string{"gpu", "eu-west"}, USDPerVCPUHour: 0.03,
		MaxVCPUs: 4, MaxMemoryMB: 4096, MaxDiskGB: 40}
	if err := validateOfferInput(valid); err != nil {
		t.Fatalf("valid offer rejected: %v", err)
	}
	mutate := func(f func(*offerInput)) offerInput {
		in := valid
		in.Tags = append([]string(nil), valid.Tags...)
		f(&in)
		return in
	}
	bad := map[string]offerInput{
		"short title":    mutate(func(in *offerInput) { in.Title = "ab" }),
		"long title":     mutate(func(in *offerInput) { in.Title = strings.Repeat("x", 121) }),
		"negative price": mutate(func(in *offerInput) { in.USDPerGBEgress = -1 }),
		"infinite price": mutate(func(in *offerInput) { in.USDPerVCPUHour = math.Inf(1) }),
		"NaN price":      mutate(func(in *offerInput) { in.USDPerMigration = math.NaN() }),
		"zero vcpus":     mutate(func(in *offerInput) { in.MaxVCPUs = 0 }),
		"zero memory":    mutate(func(in *offerInput) { in.MaxMemoryMB = 0 }),
		"zero disk":      mutate(func(in *offerInput) { in.MaxDiskGB = -1 }),
		"nine tags":      mutate(func(in *offerInput) { in.Tags = strings.Split("a,b,c,d,e,f,g,h,i", ",") }),
		"upper tag":      mutate(func(in *offerInput) { in.Tags = []string{"GPU"} }),
		"empty tag":      mutate(func(in *offerInput) { in.Tags = []string{""} }),
		"long tag":       mutate(func(in *offerInput) { in.Tags = []string{strings.Repeat("a", 25)} }),
	}
	for name, in := range bad {
		if err := validateOfferInput(in); err == nil {
			t.Errorf("%s: accepted, want an error", name)
		}
	}
	if err := validateOfferInput(mutate(func(in *offerInput) { in.Tags = strings.Split("a,b,c,d,e,f,g,h", ",") })); err != nil {
		t.Errorf("eight tags rejected: %v", err)
	}
}

func TestOfferMatches(t *testing.T) {
	o := offerView{Title: "Fast GPU box", Description: "Ampere nodes", Tags: []string{"gpu", "eu-west"},
		USDPerVCPUHour: 0.05, MaxVCPUs: 8, MaxMemoryMB: 16384, Node: &offerNode{Arch: "arm64"}}
	price := func(p float64) *float64 { return &p }
	cases := []struct {
		name string
		f    offerFilter
		want bool
	}{
		{"empty filter", offerFilter{}, true},
		{"q in title, case-insensitive", offerFilter{Q: "gpu BOX"}, true},
		{"q in description", offerFilter{Q: "ampere"}, true},
		{"q in tag", offerFilter{Q: "west"}, true},
		{"q missing", offerFilter{Q: "tpu"}, false},
		{"arch match", offerFilter{Arch: "ARM64"}, true},
		{"arch mismatch", offerFilter{Arch: "amd64"}, false},
		{"min vcpus within", offerFilter{MinVCPUs: 8}, true},
		{"min vcpus above", offerFilter{MinVCPUs: 9}, false},
		{"min memory above", offerFilter{MinMemoryMB: 32768}, false},
		{"max price at", offerFilter{MaxPrice: price(0.05)}, true},
		{"max price below", offerFilter{MaxPrice: price(0.04)}, false},
		{"max price zero", offerFilter{MaxPrice: price(0)}, false},
		{"tag match", offerFilter{Tag: "gpu"}, true},
		{"tag mismatch", offerFilter{Tag: "fast"}, false},
	}
	for _, c := range cases {
		if got := offerMatches(o, c.f); got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
	noNode := o
	noNode.Node = nil
	if offerMatches(noNode, offerFilter{Arch: "arm64"}) {
		t.Error("an offer with no known node matched an arch filter")
	}
}

func TestSortOffers(t *testing.T) {
	offers := func() []offerView {
		return []offerView{
			{ID: "a", USDPerVCPUHour: 0.03, RatingAvg: 4, RatingCount: 2, Node: &offerNode{MemAvailableMB: 1000}},
			{ID: "b", USDPerVCPUHour: 0.01, RatingAvg: 4, RatingCount: 9, Node: nil},
			{ID: "c", USDPerVCPUHour: 0.02, RatingAvg: 5, RatingCount: 1, Node: &offerNode{MemAvailableMB: 8000}},
		}
	}
	ids := func(os []offerView) string {
		s := ""
		for _, o := range os {
			s += o.ID
		}
		return s
	}
	for by, want := range map[string]string{"": "bca", "price": "bca", "bogus": "bca", "rating": "cba", "capacity": "cab"} {
		got := offers()
		sortOffers(got, by)
		if ids(got) != want {
			t.Errorf("sort %q = %s, want %s", by, ids(got), want)
		}
	}
}

func TestOfferStatusMoveAllowed(t *testing.T) {
	allowed := [][2]string{{"draft", "active"}, {"active", "paused"}, {"paused", "active"},
		{"draft", "retired"}, {"active", "retired"}, {"paused", "retired"}}
	refused := [][2]string{{"draft", "paused"}, {"retired", "active"}, {"retired", "retired"},
		{"active", "draft"}, {"paused", "draft"}, {"active", "active"}}
	for _, mv := range allowed {
		if !offerStatusMoveAllowed(mv[0], mv[1]) {
			t.Errorf("%s -> %s refused, want allowed", mv[0], mv[1])
		}
	}
	for _, mv := range refused {
		if offerStatusMoveAllowed(mv[0], mv[1]) {
			t.Errorf("%s -> %s allowed, want refused", mv[0], mv[1])
		}
	}
}

// TestMarketplaceRoleGates: every route that needs the operator or admin role
// answers 403 before touching the database.
func TestMarketplaceRoleGates(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	viewerForbidden := []struct{ method, path string }{
		{http.MethodPost, "/api/marketplace/operators"},
		{http.MethodGet, "/api/marketplace/operators/me"},
		{http.MethodPut, "/api/marketplace/operators/me"},
		{http.MethodPost, "/api/marketplace/offers"},
		{http.MethodPut, "/api/marketplace/offers/" + mpOffer},
		{http.MethodPost, "/api/marketplace/orders"},
		{http.MethodPost, "/api/marketplace/orders/" + mpOrder + "/stop"},
		{http.MethodPost, "/api/marketplace/orders/" + mpOrder + "/start"},
		{http.MethodPost, "/api/marketplace/orders/" + mpOrder + "/cancel"},
		{http.MethodGet, "/api/marketplace/payouts"},
		{http.MethodGet, "/api/marketplace/earnings"},
	}
	adminOnly := []struct{ method, path string }{
		{http.MethodGet, "/api/marketplace/operators"},
		{http.MethodPut, "/api/marketplace/operators/" + mpOrgB + "/status"},
		{http.MethodPut, "/api/marketplace/nodes/node-1"},
		{http.MethodPost, "/api/marketplace/payouts/generate"},
		{http.MethodPost, "/api/marketplace/payouts/" + mpOrder + "/pay"},
		{http.MethodGet, "/api/marketplace/admin/stats"},
	}
	viewer := newMarketplaceRouter(t, db, "viewer", mpUserA)
	for _, c := range append(viewerForbidden, adminOnly...) {
		if code, _ := mpCall(t, viewer, c.method, c.path, `{"status":"active"}`); code != http.StatusForbidden {
			t.Errorf("viewer %s %s = %d, want 403", c.method, c.path, code)
		}
	}
	operator := newMarketplaceRouter(t, db, "operator", mpUserA)
	for _, c := range adminOnly {
		if code, _ := mpCall(t, operator, c.method, c.path, `{"status":"active"}`); code != http.StatusForbidden {
			t.Errorf("operator %s %s = %d, want 403", c.method, c.path, code)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("a role gate touched the database: %v", err)
	}
}

func TestMarketplaceRegisterOperatorConflict(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectCaller(mock, mpUserA, mpOrgA)
	mock.ExpectQuery("INSERT INTO marketplace_operators").
		WithArgs(mpOrgA, "Acme Compute", "", "", "").
		WillReturnRows(sqlmock.NewRows([]string{"organization_id"})) // ON CONFLICT DO NOTHING

	code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA),
		http.MethodPost, "/api/marketplace/operators", `{"display_name":"Acme Compute"}`)
	if code != http.StatusConflict {
		t.Fatalf("repeat registration = %d %v, want 409", code, body)
	}
	// The second call resolves the caller, then fails validation.
	expectCaller(mock, mpUserA, mpOrgA)
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA),
		http.MethodPost, "/api/marketplace/operators", `{"display_name":"ab"}`); code != http.StatusBadRequest {
		t.Fatalf("short display name = %d, want 400", code)
	}
}

func TestMarketplaceOperatorMeNotFound(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectCaller(mock, mpUserA, mpOrgA)
	mock.ExpectQuery("FROM marketplace_operators WHERE organization_id").
		WithArgs(mpOrgA).WillReturnError(sql.ErrNoRows)
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA),
		http.MethodGet, "/api/marketplace/operators/me", ""); code != http.StatusNotFound {
		t.Fatalf("unregistered operators/me = %d, want 404", code)
	}
}

func TestMarketplaceOperatorStatusUnknown(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("UPDATE marketplace_operators SET status").
		WithArgs(mpOrgB, "suspended").WillReturnError(sql.ErrNoRows)
	admin := newMarketplaceRouter(t, db, "admin", mpUserA)
	if code, _ := mpCall(t, admin, http.MethodPut, "/api/marketplace/operators/"+mpOrgB+"/status", `{"status":"suspended"}`); code != http.StatusNotFound {
		t.Fatalf("unknown operator status = %d, want 404", code)
	}
	if code, _ := mpCall(t, admin, http.MethodPut, "/api/marketplace/operators/"+mpOrgB+"/status", `{"status":"gone"}`); code != http.StatusBadRequest {
		t.Fatalf("bad status = %d, want 400", code)
	}
}

func TestMarketplaceAssignNodeUnknownOperator(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("SELECT operator_organization_id::text FROM marketplace_nodes").
		WithArgs("node-1").WillReturnError(sql.ErrNoRows)
	mock.ExpectQuery("FROM marketplace_operators WHERE organization_id").
		WithArgs(mpOrgB).WillReturnError(sql.ErrNoRows)
	code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA),
		http.MethodPut, "/api/marketplace/nodes/node-1", `{"operator_organization_id":"`+mpOrgB+`"}`)
	if code != http.StatusBadRequest {
		t.Fatalf("assign to unknown operator = %d, want 400", code)
	}
}

func TestMarketplaceReleaseNodeWithOffers(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("SELECT operator_organization_id::text FROM marketplace_nodes").
		WithArgs("node-1").WillReturnRows(sqlmock.NewRows([]string{"op"}).AddRow(mpOrgA))
	mock.ExpectQuery("SELECT COUNT\\(\\*\\) FROM marketplace_offers WHERE node_id").
		WithArgs("node-1").WillReturnRows(sqlmock.NewRows([]string{"n"}).AddRow(2))
	code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA),
		http.MethodPut, "/api/marketplace/nodes/node-1", `{"operator_organization_id":""}`)
	if code != http.StatusConflict {
		t.Fatalf("release with live offers = %d, want 409", code)
	}
}

func TestMarketplaceCreateOfferRefusals(t *testing.T) {
	body := `{"node_id":"node-1","title":"Fast box","usd_per_vcpu_hour":0.03,"max_vcpus":4,"max_memory_mb":4096,"max_disk_gb":40}`

	t.Run("not registered", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectCaller(mock, mpUserA, mpOrgA)
		mock.ExpectQuery("FROM marketplace_operators WHERE organization_id").WithArgs(mpOrgA).WillReturnError(sql.ErrNoRows)
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers", body); code != http.StatusForbidden {
			t.Fatalf("unregistered offer = %d, want 403", code)
		}
	})
	t.Run("suspended", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectCaller(mock, mpUserA, mpOrgA)
		mock.ExpectQuery("FROM marketplace_operators WHERE organization_id").WithArgs(mpOrgA).WillReturnRows(operatorRow(mpOrgA, "suspended"))
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers", body); code != http.StatusForbidden {
			t.Fatalf("suspended offer = %d, want 403", code)
		}
	})
	t.Run("node of another operator", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectCaller(mock, mpUserA, mpOrgA)
		mock.ExpectQuery("FROM marketplace_operators WHERE organization_id").WithArgs(mpOrgA).WillReturnRows(operatorRow(mpOrgA, "active"))
		mock.ExpectQuery("SELECT operator_organization_id::text FROM marketplace_nodes").
			WithArgs("node-1").WillReturnRows(sqlmock.NewRows([]string{"op"}).AddRow(mpOrgB))
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers", body); code != http.StatusForbidden {
			t.Fatalf("foreign node offer = %d, want 403", code)
		}
	})
	t.Run("invalid input", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		expectCaller(mock, mpUserA, mpOrgA)
		if code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers",
			`{"node_id":"node-1","title":"x","max_vcpus":4,"max_memory_mb":4096,"max_disk_gb":40}`); code != http.StatusBadRequest {
			t.Fatalf("invalid offer = %d, want 400", code)
		}
	})
}

func TestMarketplaceUnlistedOfferHiddenFromOtherOrg(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mock.ExpectQuery("FROM marketplace_offers f").WithArgs(mpOffer).
		WillReturnRows(offerRow(sqlmock.NewRows(offerRowColumns()), mpOffer, mpOrgB, "active", "node-1", "draft"))
	expectCaller(mock, mpUserA, mpOrgA)
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/offers/"+mpOffer, ""); code != http.StatusNotFound {
		t.Fatalf("another org's draft offer = %d, want 404", code)
	}
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/offers/not-a-uuid", ""); code != http.StatusNotFound {
		t.Fatalf("malformed offer id = %d, want 404", code)
	}
}

func TestMarketplaceOfferStatusRules(t *testing.T) {
	statusRow := func(owner, status string) *sqlmock.Rows {
		return sqlmock.NewRows([]string{"op", "status"}).AddRow(owner, status)
	}
	t.Run("admin may only pause another operator's offer", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("SELECT operator_organization_id::text, status FROM marketplace_offers").WithArgs(mpOffer).WillReturnRows(statusRow(mpOrgB, "draft"))
		expectCaller(mock, mpUserA, mpOrgA)
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "admin", mpUserA), http.MethodPost, "/api/marketplace/offers/"+mpOffer+"/status", `{"status":"active"}`)
		if code != http.StatusForbidden {
			t.Fatalf("admin activating = %d, want 403", code)
		}
	})
	t.Run("illegal move", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("SELECT operator_organization_id::text, status FROM marketplace_offers").WithArgs(mpOffer).WillReturnRows(statusRow(mpOrgA, "draft"))
		expectCaller(mock, mpUserA, mpOrgA)
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers/"+mpOffer+"/status", `{"status":"paused"}`)
		if code != http.StatusConflict {
			t.Fatalf("draft -> paused = %d, want 409", code)
		}
	})
	t.Run("other organization", func(t *testing.T) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		mock.ExpectQuery("SELECT operator_organization_id::text, status FROM marketplace_offers").WithArgs(mpOffer).WillReturnRows(statusRow(mpOrgB, "active"))
		expectCaller(mock, mpUserA, mpOrgA)
		code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/offers/"+mpOffer+"/status", `{"status":"paused"}`)
		if code != http.StatusNotFound {
			t.Fatalf("other org's offer = %d, want 404", code)
		}
	})
}

func TestMarketplaceOfferUpdateOtherOrg(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectCaller(mock, mpUserA, mpOrgA)
	mock.ExpectExec("UPDATE marketplace_offers").WillReturnResult(sqlmock.NewResult(0, 0))
	code, _ := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPut, "/api/marketplace/offers/"+mpOffer,
		`{"title":"Fast box","usd_per_vcpu_hour":0.03,"max_vcpus":4,"max_memory_mb":4096,"max_disk_gb":40}`)
	if code != http.StatusNotFound {
		t.Fatalf("update of another org's offer = %d, want 404", code)
	}
}

func TestMarketplaceBrowseLeavesOutNodesInMaintenance(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	drained := fabricNode("node-2", 8192, 0, 50, true)
	drained.DrainState = nodeDrainDrained
	fakeFabric(t, fabricNode("node-1", 8192, 0, 50, true), drained)
	const onDrained = "00000000-0000-0000-0000-0000000000f2"
	rows := func() *sqlmock.Rows {
		r := sqlmock.NewRows(offerRowColumns())
		offerRow(r, mpOffer, mpOrgA, "active", "node-1", "active")
		return offerRow(r, onDrained, mpOrgA, "active", "node-2", "active")
	}
	router := newMarketplaceRouter(t, db, "operator", mpUserA)
	list := func(path string) map[string]map[string]interface{} {
		t.Helper()
		code, body := mpCall(t, router, http.MethodGet, path, "")
		if code != http.StatusOK {
			t.Fatalf("%s = %d %v", path, code, body)
		}
		byID := map[string]map[string]interface{}{}
		offers, _ := body["offers"].([]interface{})
		for _, o := range offers {
			offer := o.(map[string]interface{})
			byID[offer["id"].(string)], _ = offer["node"].(map[string]interface{})
		}
		return byID
	}

	mock.ExpectQuery("WHERE f.status = 'active' AND op.status = 'active'").WillReturnRows(rows())
	if got := list("/api/marketplace/offers"); len(got) != 1 || got[mpOffer] == nil {
		t.Fatalf("browse = %v, want only the offer on the node in service", got)
	}
	expectCaller(mock, mpUserA, mpOrgA)
	mock.ExpectQuery("WHERE f.operator_organization_id = \\$1").WillReturnRows(rows())
	if got := list("/api/marketplace/offers?mine=1"); len(got) != 2 ||
		got[onDrained]["drain_state"] != nodeDrainDrained || got[mpOffer]["drain_state"] != nil {
		t.Fatalf("own offers = %v, want both, the drained node's marked", got)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestMarketplaceBrowseFiltersAndSorts(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	fakeFabric(t, fabricNode("node-1", 8192, 1024, 50, true))
	rows := sqlmock.NewRows(offerRowColumns())
	offerRow(rows, mpOffer, mpOrgA, "active", "node-1", "active")
	now := time.Now()
	rows.AddRow("00000000-0000-0000-0000-0000000000f2", mpOrgA, "Acme", "active", "node-2", "Cheap box", "", "{}",
		0.01, 0.0, 0.0, 1, 512, 10, "active", now, now, 4.5, 2)
	mock.ExpectQuery("WHERE f.status = 'active' AND op.status = 'active'").WillReturnRows(rows)

	code, body := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/offers?min_vcpus=2", "")
	if code != http.StatusOK {
		t.Fatalf("browse = %d %v", code, body)
	}
	offers, _ := body["offers"].([]interface{})
	if len(offers) != 1 {
		t.Fatalf("offers = %v, want only the 4-vCPU offer", body["offers"])
	}
	o := offers[0].(map[string]interface{})
	node, _ := o["node"].(map[string]interface{})
	if o["id"] != mpOffer || node == nil || node["mem_available_mb"].(float64) != 7168 || o["link"] != nil {
		t.Fatalf("offer view = %v, want node figures and a null link", o)
	}
	if tags, _ := o["tags"].([]interface{}); len(tags) != 2 {
		t.Fatalf("tags = %v", o["tags"])
	}
	if code, _ := mpCall(t, newMarketplaceRouter(t, db, "viewer", mpUserA), http.MethodGet, "/api/marketplace/offers?max_price=abc", ""); code != http.StatusBadRequest {
		t.Fatalf("bad max_price = %d, want 400", code)
	}
}

// An unmeasured half of a link is left out of the offer JSON, not sent as 0.
func TestMeasuredLinkOmitsUnmeasuredFields(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		link       *linkProfile
	}{
		{"rtt only", `{"rtt_ms":2.5}`, &linkProfile{RTTMS: 2.5}},
		{"throughput only", `{"throughput_bps":940000000}`,
			&linkProfile{RTTMS: 2.5, RTTStale: true, Outbound: &linkDirection{ThroughputBps: 9.4e8}}},
		{"nothing fresh", `null`, &linkProfile{RTTStale: true}},
	} {
		got, err := json.Marshal(measuredLink(nodeProfile{Link: tc.link}))
		if err != nil || string(got) != tc.want {
			t.Errorf("%s: link = %s (%v), want %s", tc.name, got, err, tc.want)
		}
	}
}
