//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// vmInterfaceBody is the part of an interface record response the tests read.
type vmInterfaceBody struct {
	ID        string  `json:"id"`
	Name      string  `json:"name"`
	NetworkID *string `json:"network_id"`
	Bridge    *string `json:"bridge_name"`
	Status    string  `json:"status"`
}

// network renders the named network as "id/bridge", "-" where absent.
func (b vmInterfaceBody) network() string {
	deref := func(s *string) string {
		if s == nil {
			return "-"
		}
		return *s
	}
	return deref(b.NetworkID) + "/" + deref(b.Bridge)
}

// newVMInterfaceRouter mounts the secure routes for a caller of organization
// org whose role is the X-Test-Role header (operator when unset).
func newVMInterfaceRouter(t *testing.T, db *sql.DB, org string) *mux.Router {
	t.Helper()
	router := mux.NewRouter()
	api := router.PathPrefix("/api").Subrouter()
	api.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			role := r.Header.Get("X-Test-Role")
			if role == "" {
				role = "operator"
			}
			ctx := context.WithValue(r.Context(), "role", role)
			next.ServeHTTP(w, r.WithContext(context.WithValue(ctx, "organization_id", org)))
		})
	})
	registerSecureAPIRoutes(api, db, nil, t.TempDir())
	return router
}

const (
	ifOrg = "aaaaaaaa-6666-4000-8000-00000000000a"
	ifVM  = "dddddddd-6666-4000-8000-0000000000d1"
	ifNet = "0f3c2a9e-6666-4000-8000-0000000000e1"
)

const sqlVMInScope = `SELECT EXISTS (SELECT 1 FROM vms WHERE id = $1 AND organization_id = $2)`

// The list carries the catalog network each record names.
func TestVMInterfaceListReturnsCatalogNetwork(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	router := newVMInterfaceRouter(t, db, ifOrg)
	mock.ExpectQuery(regexp.QuoteMeta(sqlVMInScope)).WithArgs(ifVM, ifOrg).
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	now := time.Now().UTC()
	mock.ExpectQuery(regexp.QuoteMeta(sqlVMInterfaces)).WithArgs(ifVM).WillReturnRows(
		sqlmock.NewRows([]string{"id", "vm_id", "name", "mac_address", "ip_address", "network_id", "bridge_name", "created_at"}).
			AddRow("if-1", ifVM, "eth1", "02:00:00:00:00:01", "192.0.2.15", ifNet, "ncbr-0f3c2a9e66", now).
			AddRow("if-2", ifVM, "eth2", "02:00:00:00:00:02", nil, nil, nil, now))

	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/vms/"+ifVM+"/interfaces", nil))
	var got []vmInterfaceBody
	if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &got) != nil || len(got) != 2 {
		t.Fatalf("list: code=%d body=%s", rec.Code, rec.Body.String())
	}
	if got[0].network() != ifNet+"/ncbr-0f3c2a9e66" || got[1].network() != "-/-" || got[0].Status != "recorded" {
		t.Fatalf("list: %s", rec.Body.String())
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("unmet db expectations: %v", err)
	}
}

// A record names only a catalog network the VM may use, stored by bridge name.
// A refused request never inserts (an unexpected INSERT would answer 500).
func TestVMInterfaceAttachValidatesNetworkID(t *testing.T) {
	for _, tc := range []struct {
		name, network string
		lookup        func(*sqlmock.ExpectedQuery)
		want          int
	}{
		{name: "not a network id", network: "lab", want: http.StatusBadRequest},
		{name: "unknown or foreign private network", network: ifNet, want: http.StatusBadRequest,
			lookup: func(q *sqlmock.ExpectedQuery) {
				q.WillReturnRows(sqlmock.NewRows([]string{"bridge"}).AddRow(nil))
			}},
		{name: "missing vm", network: ifNet, want: http.StatusNotFound,
			lookup: func(q *sqlmock.ExpectedQuery) { q.WillReturnError(sql.ErrNoRows) }},
		{name: "usable network", network: ifNet, want: http.StatusCreated,
			lookup: func(q *sqlmock.ExpectedQuery) {
				q.WillReturnRows(sqlmock.NewRows([]string{"bridge"}).AddRow("ncbr-0f3c2a9e66"))
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			db, mock, err := sqlmock.New()
			if err != nil {
				t.Fatalf("sqlmock: %v", err)
			}
			defer db.Close()
			router := newVMInterfaceRouter(t, db, ifOrg)
			mock.ExpectQuery(regexp.QuoteMeta(sqlVMInScope)).WithArgs(ifVM, ifOrg).
				WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
			if tc.lookup != nil {
				tc.lookup(mock.ExpectQuery(regexp.QuoteMeta(sqlInterfaceNetworkBridge)).WithArgs(ifVM, ifNet))
			}
			if tc.want == http.StatusCreated {
				mock.ExpectExec("INSERT INTO network_interfaces").
					WithArgs(sqlmock.AnyArg(), ifVM, "eth1", "02:00:00:00:00:01", "", "ncbr-0f3c2a9e66").
					WillReturnResult(sqlmock.NewResult(1, 1))
			}

			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, mustJSONRequest(t, http.MethodPost, "/api/vms/"+ifVM+"/interfaces",
				map[string]string{"network_id": tc.network, "name": "eth1", "mac_address": "02:00:00:00:00:01"}))
			if rec.Code != tc.want {
				t.Fatalf("code=%d body=%s, want %d", rec.Code, rec.Body.String(), tc.want)
			}
			var got vmInterfaceBody
			if tc.want == http.StatusCreated && (json.Unmarshal(rec.Body.Bytes(), &got) != nil || got.network() != ifNet+"/ncbr-0f3c2a9e66") {
				t.Fatalf("body=%s", rec.Body.String())
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("unmet db expectations: %v", err)
			}
		})
	}
}

// The record statements on a migrated database: tenancy by the VM's
// organization, bridge names stored, and records written before (network id in
// bridge_name) still resolving to their network.
func TestVMInterfaceRecordsRealPostgres(t *testing.T) {
	db := openTestDB(t)
	const (
		orgB = "bbbbbbbb-6666-4000-8000-00000000000b"
		netA = "0a0a0a0a-7777-4000-8000-0000000000a1"
		netB = "0b0b0b0b-7777-4000-8000-0000000000b1" // organization B, private
		netS = "0c0c0c0c-7777-4000-8000-0000000000c1" // organization B, shared
	)
	for _, o := range []string{ifOrg, orgB} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, o, "org-"+o[:8]); err != nil {
			t.Fatalf("insert org: %v", err)
		}
	}
	if _, err := db.Exec(`INSERT INTO networks (id, name, bridge, cidr, organization_id, shared) VALUES
		($1, 'a-lan', 'ncbr-0a0a0a0a77', '10.71.0.0/24', $4, false),
		($2, 'b-private', 'ncbr-0b0b0b0b77', '10.72.0.0/24', $5, false),
		($3, 'b-shared', 'ncbr-0c0c0c0c77', '10.73.0.0/24', $5, true)`, netA, netB, netS, ifOrg, orgB); err != nil {
		t.Fatalf("insert networks: %v", err)
	}
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id, organization_id)
		VALUES ($1, 'v', 'stopped', 1, 512, 1, 'itest-node', $2)`, ifVM, ifOrg); err != nil {
		t.Fatalf("insert vm: %v", err)
	}
	router := newVMInterfaceRouter(t, db, ifOrg)
	send := func(role, method, path string, body any) (int, []byte) {
		t.Helper()
		req := mustJSONRequest(t, method, "/api/vms/"+path, body)
		req.Header.Set("X-Test-Role", role)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec.Code, rec.Body.Bytes()
	}
	record := func(name, network string) vmInterfaceBody {
		t.Helper()
		code, body := send("operator", http.MethodPost, ifVM+"/interfaces",
			map[string]string{"name": name, "mac_address": "02:00:00:00:00:01", "network_id": network})
		var got vmInterfaceBody
		if code != http.StatusCreated || json.Unmarshal(body, &got) != nil {
			t.Fatalf("record %s: code=%d body=%s", name, code, body)
		}
		return got
	}

	// The VM's organization decides, also for an admin.
	for _, role := range []string{"operator", "admin"} {
		if code, body := send(role, http.MethodPost, ifVM+"/interfaces",
			map[string]string{"name": "x", "mac_address": "02:00:00:00:00:02", "network_id": netB}); code != http.StatusBadRequest {
			t.Fatalf("%s recording another organization's private network: code=%d body=%s", role, code, body)
		}
	}
	if code, body := send("admin", http.MethodPost, "dddddddd-6666-4000-8000-0000000000ff/interfaces",
		map[string]string{"name": "x", "mac_address": "02:00:00:00:00:02", "network_id": netA}); code != http.StatusNotFound {
		t.Fatalf("recording on a missing vm: code=%d body=%s", code, body)
	}

	own := record("own", netA)
	record("shared", netS)
	record("none", "")
	if _, err := db.Exec(`INSERT INTO network_interfaces (vm_id, name, mac_address, bridge_name) VALUES ($1, 'legacy', '02:00:00:00:00:03', $2)`,
		ifVM, netA); err != nil {
		t.Fatalf("insert legacy record: %v", err)
	}

	code, body := send("operator", http.MethodGet, ifVM+"/interfaces", nil)
	var listed []vmInterfaceBody
	if code != http.StatusOK || json.Unmarshal(body, &listed) != nil {
		t.Fatalf("list: code=%d body=%s", code, body)
	}
	got := map[string]string{}
	for _, i := range listed {
		got[i.Name] = i.network()
	}
	want := map[string]string{
		"own":    netA + "/ncbr-0a0a0a0a77",
		"shared": netS + "/ncbr-0c0c0c0c77",
		"none":   "-/-",
		"legacy": netA + "/ncbr-0a0a0a0a77",
	}
	if len(got) != len(want) {
		t.Fatalf("listed %v", got)
	}
	for name, network := range want {
		if got[name] != network {
			t.Errorf("%s: network %q, want %q", name, got[name], network)
		}
	}

	update := func(change map[string]string, wantCode int, wantNetwork string) {
		t.Helper()
		code, body := send("operator", http.MethodPut, ifVM+"/interfaces/"+own.ID, change)
		if code != wantCode {
			t.Fatalf("update %v: code=%d body=%s", change, code, body)
		}
		if wantCode != http.StatusOK {
			return
		}
		code, body = send("operator", http.MethodGet, ifVM+"/interfaces/"+own.ID, nil)
		var stored vmInterfaceBody
		if code != http.StatusOK || json.Unmarshal(body, &stored) != nil || stored.network() != wantNetwork {
			t.Fatalf("after %v: code=%d body=%s, want network %s", change, code, body, wantNetwork)
		}
	}
	update(map[string]string{"network_id": netS}, http.StatusOK, netS+"/ncbr-0c0c0c0c77")
	update(map[string]string{"name": "renamed"}, http.StatusOK, netS+"/ncbr-0c0c0c0c77")
	update(map[string]string{"network_id": netB}, http.StatusBadRequest, "")

	if code, body := send("operator", http.MethodDelete, ifVM+"/interfaces/"+own.ID, nil); code != http.StatusOK {
		t.Fatalf("delete: code=%d body=%s", code, body)
	}
}
