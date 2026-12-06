//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/network/provision"
	"github.com/lib/pq"
)

// doNetworksAs is doNetworks with an explicit organization claim.
func doNetworksAs(t *testing.T, router *mux.Router, role, org, method, path, body string) (*httptest.ResponseRecorder, []byte) {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Test-Role", role)
	req.Header.Set("X-Test-Org", org)
	req.Header.Set("X-Test-User", testAdminID)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec, rec.Body.Bytes()
}

// M6: a non-admin's catalog is restricted to their organization's networks
// and the shared ones; a claim-less caller sees only shared networks.
func TestNetworksListScopedToOwnAndShared(t *testing.T) {
	router, mock, _ := newNetworksRouter(t)
	const org = "7a1f9c40-2222-4d3e-8b4c-000000000002"
	mock.ExpectQuery(`SELECT .* FROM networks n WHERE \(n\.shared OR n\.organization_id = \$2\) ORDER BY`).
		WithArgs(org, org).WillReturnRows(sqlmock.NewRows(networkCols))
	if rec, _ := doNetworksAs(t, router, "operator", org, http.MethodGet, "/api/networks", ""); rec.Code != http.StatusOK {
		t.Fatalf("operator list: %d %s", rec.Code, rec.Body)
	}
	mock.ExpectQuery(`SELECT .* FROM networks n WHERE n\.shared ORDER BY`).WithoutArgs().WillReturnRows(sqlmock.NewRows(networkCols))
	if rec, _ := doNetworksAs(t, router, "viewer", "", http.MethodGet, "/api/networks", ""); rec.Code != http.StatusOK {
		t.Fatalf("claim-less list: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestNetworksCreateOwnerAndSharedFlag(t *testing.T) {
	router, mock, _ := newNetworksRouter(t)
	const org = "9c1f9c40-3333-4d3e-8b4c-000000000003"
	now := time.Now().UTC()
	mock.ExpectBegin()
	mock.ExpectQuery(regexp.QuoteMeta("INSERT INTO networks")).
		WithArgs(sqlmock.AnyArg(), "lab", sqlmock.AnyArg(), "10.30.0.0/24", "", nil, 1500, org, true, testAdminID).
		WillReturnRows(sqlmock.NewRows([]string{"created_by", "created_at", "updated_at"}).AddRow(testAdminID, now, now))
	mock.ExpectCommit()
	rec, body := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks",
		`{"name":"lab","cidr":"10.30.0.0/24","organization_id":"`+strings.ToUpper(org)+`","shared":true}`)
	var out map[string]interface{}
	_ = json.Unmarshal(body, &out)
	if rec.Code != http.StatusCreated || out["organization_id"] != org || out["shared"] != true {
		t.Fatalf("create: %d %s", rec.Code, body)
	}

	if rec, body := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks", `{"name":"lab","cidr":"10.30.0.0/24","organization_id":"acme"}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("non-uuid org: %d %s", rec.Code, body)
	}
	mock.ExpectBegin()
	mock.ExpectQuery(regexp.QuoteMeta("INSERT INTO networks")).WillReturnError(&pq.Error{Code: "23503"})
	mock.ExpectRollback()
	if rec, body := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks", `{"name":"lab","cidr":"10.30.0.0/24","organization_id":"`+org+`"}`); rec.Code != http.StatusBadRequest || !strings.Contains(string(body), "does not name an organization") {
		t.Fatalf("unknown org: %d %s", rec.Code, body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestNetworksSharingPatch(t *testing.T) {
	router, mock, fake := newNetworksRouter(t)
	now := time.Now().UTC()
	row := func(shared bool) *sqlmock.Rows {
		return sqlmock.NewRows(networkCols).AddRow(testNetworkID, "prod", testBridge, "10.20.0.0/24", nil, nil, 1500, defaultOrganizationID, shared, nil, now, now, 1)
	}
	const lock = `SELECT .* FROM networks n WHERE n\.id = \$1 FOR UPDATE`

	for _, role := range []string{"viewer", "user", "operator"} {
		if rec, _ := doNetworksAs(t, router, role, defaultOrganizationID, http.MethodPatch, "/api/networks/"+testNetworkID, `{"shared":true}`); rec.Code != http.StatusForbidden {
			t.Fatalf("PATCH as %s: %d", role, rec.Code)
		}
	}
	if rec, _ := doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+testNetworkID, `{}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("missing shared: %d", rec.Code)
	}

	mock.ExpectBegin()
	mock.ExpectQuery(lock).WithArgs(testNetworkID).WillReturnRows(row(false))
	mock.ExpectQuery(`UPDATE networks SET shared = \$2 WHERE id = \$1 RETURNING updated_at`).WithArgs(testNetworkID, true).
		WillReturnRows(sqlmock.NewRows([]string{"updated_at"}).AddRow(now))
	mock.ExpectCommit()
	rec, body := doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+testNetworkID, `{"shared":true}`)
	if rec.Code != http.StatusOK || !strings.Contains(string(body), `"shared":true`) {
		t.Fatalf("share: %d %s", rec.Code, body)
	}

	// Making it private while another organization's VM is attached: 409.
	mock.ExpectBegin()
	mock.ExpectQuery(lock).WithArgs(testNetworkID).WillReturnRows(row(true))
	mock.ExpectQuery(`SELECT id::text FROM vms WHERE network_id = \$1 AND organization_id IS DISTINCT FROM \$2::uuid`).
		WithArgs(testNetworkID, defaultOrganizationID).WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("vm-x"))
	mock.ExpectRollback()
	rec, body = doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+testNetworkID, `{"shared":false}`)
	if rec.Code != http.StatusConflict || !strings.Contains(string(body), "vm-x") {
		t.Fatalf("unshare with foreign VMs: %d %s", rec.Code, body)
	}

	mock.ExpectBegin()
	mock.ExpectQuery(lock).WithArgs(testNetworkID).WillReturnRows(sqlmock.NewRows(networkCols))
	mock.ExpectRollback()
	if rec, _ := doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+testNetworkID, `{"shared":false}`); rec.Code != http.StatusNotFound {
		t.Fatalf("missing network: %d", rec.Code)
	}
	if calls := fake.Calls(); len(calls) != 0 {
		t.Fatalf("sharing touched the host: %v", calls)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestResolveCatalogNetworkForOrgPassesTheVMsOrganization(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(sqlmock.QueryMatcherRegexp))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	const org = "7a1f9c40-2222-4d3e-8b4c-000000000002"
	mock.ExpectQuery(sqlUsableNetwork).WithArgs(testNetworkID, org).WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(false))
	_, err = resolveCatalogNetworkForOrg(context.Background(), db, testNetworkID, strings.ToUpper(org))
	if err == nil || !strings.Contains(err.Error(), "no network "+testNetworkID) {
		t.Fatalf("foreign network: %v", err)
	}
	mock.ExpectQuery(sqlUsableNetwork).WithArgs(testNetworkID, org).WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	if id, err := resolveCatalogNetworkForOrg(context.Background(), db, testNetworkID, org); err != nil || id != testNetworkID {
		t.Fatalf("own network: %q %v", id, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestNetworksTenancyRealPostgres runs the M6 model against a migrated
// database: org A cannot see or attach to org B's private network, every
// organization can use a shared one, and a shared network with org A's VM on
// it cannot be made private.
func TestNetworksTenancyRealPostgres(t *testing.T) {
	db := openTestDB(t)
	const (
		orgA = "aaaaaaaa-0000-4000-8000-00000000000a"
		orgB = "bbbbbbbb-0000-4000-8000-00000000000b"
	)
	for _, o := range []string{orgA, orgB} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, o, "org-"+o[:8]); err != nil {
			t.Fatalf("insert org: %v", err)
		}
	}
	router := mux.NewRouter()
	api := router.PathPrefix("/api").Subrouter()
	api.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), "role", r.Header.Get("X-Test-Role"))
			ctx = context.WithValue(ctx, "organization_id", r.Header.Get("X-Test-Org"))
			ctx = context.WithValue(ctx, "user_id", r.Header.Get("X-Test-User"))
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	})
	registerNetworkRoutes(api, db, &provision.Fake{})

	create := func(name, cidr, org string, shared bool) string {
		t.Helper()
		body, _ := json.Marshal(map[string]interface{}{"name": name, "cidr": cidr, "organization_id": org, "shared": shared})
		rec, out := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks", string(body))
		var n map[string]interface{}
		if err := json.Unmarshal(out, &n); err != nil || rec.Code != http.StatusCreated || n["organization_id"] != org || n["shared"] != shared {
			t.Fatalf("create %s: %d %s", name, rec.Code, out)
		}
		return n["id"].(string)
	}
	privA := create("a-private", "10.41.0.0/24", orgA, false)
	privB := create("b-private", "10.42.0.0/24", orgB, false)
	sharedB := create("b-shared", "10.43.0.0/24", orgB, true)
	// An admin without an organization claim creates into the default org.
	rec, out := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks", `{"name":"infra","cidr":"10.44.0.0/24"}`)
	if rec.Code != http.StatusCreated || !strings.Contains(string(out), defaultOrganizationID) {
		t.Fatalf("default-org create: %d %s", rec.Code, out)
	}
	if rec, out := doNetworksAs(t, router, "admin", "", http.MethodPost, "/api/networks", `{"name":"ghost","cidr":"10.45.0.0/24","organization_id":"cccccccc-0000-4000-8000-00000000000c"}`); rec.Code != http.StatusBadRequest {
		t.Fatalf("unknown org: %d %s", rec.Code, out)
	}

	ctx := context.Background()
	for _, tc := range []struct {
		network, org string
		usable       bool
	}{
		{privA, orgA, true}, {privB, orgA, false}, {sharedB, orgA, true},
		{privB, orgB, true}, {privA, "", false}, {sharedB, "", true},
	} {
		_, err := resolveCatalogNetworkForOrg(ctx, db, tc.network, tc.org)
		if (err == nil) != tc.usable {
			t.Fatalf("attach %s for org %q: err %v, want usable=%v", tc.network, tc.org, err, tc.usable)
		}
	}

	names := func(role, org string) string {
		t.Helper()
		rec, out := doNetworksAs(t, router, role, org, http.MethodGet, "/api/networks", "")
		var list []map[string]interface{}
		if err := json.Unmarshal(out, &list); err != nil || rec.Code != http.StatusOK {
			t.Fatalf("list as %s/%s: %d %s", role, org, rec.Code, out)
		}
		var got []string
		for _, n := range list {
			got = append(got, n["name"].(string))
		}
		return strings.Join(got, ",")
	}
	if got := names("operator", orgA); got != "b-shared,a-private" {
		t.Fatalf("org A sees %q", got)
	}
	if got := names("viewer", ""); got != "b-shared" {
		t.Fatalf("claim-less caller sees %q", got)
	}
	if got := names("admin", ""); got != "infra,b-shared,b-private,a-private" {
		t.Fatalf("admin sees %q", got)
	}
	if rec, _ := doNetworksAs(t, router, "operator", orgA, http.MethodGet, "/api/networks/"+privB, ""); rec.Code != http.StatusNotFound {
		t.Fatalf("org A get of org B's private network: %d", rec.Code)
	}
	if rec, _ := doNetworksAs(t, router, "operator", orgA, http.MethodGet, "/api/networks/"+sharedB, ""); rec.Code != http.StatusOK {
		t.Fatalf("org A get of shared network: %d", rec.Code)
	}

	const vmA = "dddddddd-0000-4000-8000-00000000000d"
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id, organization_id, network_id)
		VALUES ($1, 'a-vm', 'stopped', 1, 512, 1, 'node-1', $2, $3)`, vmA, orgA, sharedB); err != nil {
		t.Fatalf("insert vm: %v", err)
	}
	rec, out = doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+sharedB, `{"shared":false}`)
	if rec.Code != http.StatusConflict || !strings.Contains(string(out), vmA) {
		t.Fatalf("unshare with org A's VM attached: %d %s", rec.Code, out)
	}
	if _, err := db.Exec(`DELETE FROM vms WHERE id = $1`, vmA); err != nil {
		t.Fatal(err)
	}
	rec, out = doNetworksAs(t, router, "admin", "", http.MethodPatch, "/api/networks/"+sharedB, `{"shared":false}`)
	if rec.Code != http.StatusOK || !strings.Contains(string(out), `"shared":false`) {
		t.Fatalf("unshare: %d %s", rec.Code, out)
	}
	if _, err := resolveCatalogNetworkForOrg(ctx, db, sharedB, orgA); err == nil {
		t.Fatal("org A can still attach to the network after it was made private")
	}
}
