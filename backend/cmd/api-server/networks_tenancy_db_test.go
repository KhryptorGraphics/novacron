//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/network/provision"
)

// TestNetworkCatalogIsNotSharedAcrossOrganizationsRealPostgres is the M6
// attack on a migrated database: a member of organization A lists, reads and
// attaches a VM to organization B's private network. Every step must fail
// for A while B's own member keeps access.
func TestNetworkCatalogIsNotSharedAcrossOrganizationsRealPostgres(t *testing.T) {
	db := openTestDB(t)
	const (
		orgA = "aaaaaaaa-2222-4000-8000-00000000000a"
		orgB = "bbbbbbbb-2222-4000-8000-00000000000b"
		netB = "0b0b0b0b-3333-4000-8000-0000000000b1"
	)
	for _, o := range []string{orgA, orgB} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, o, "org-"+o[:8]); err != nil {
			t.Fatalf("insert org: %v", err)
		}
	}
	// Organization B's private network (000024 columns).
	if _, err := db.Exec(`INSERT INTO networks (id, name, bridge, cidr, organization_id) VALUES ($1, 'b-private', 'ncbr-0b0b0b0b33', '10.51.0.0/24', $2)`,
		netB, orgB); err != nil {
		t.Fatalf("insert network: %v", err)
	}

	router := mux.NewRouter()
	api := router.PathPrefix("/api").Subrouter()
	api.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			ctx := context.WithValue(r.Context(), "role", "operator")
			ctx = context.WithValue(ctx, "organization_id", r.Header.Get("X-Test-Org"))
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	})
	registerNetworkRoutes(api, db, &provision.Fake{})
	get := func(org, path string) (int, string) {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req.Header.Set("X-Test-Org", org)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec.Code, rec.Body.String()
	}

	if code, body := get(orgA, "/api/networks"); code != http.StatusOK || strings.Contains(body, netB) {
		t.Fatalf("org A's catalog: %d %s, want it without org B's network", code, body)
	}
	if code, _ := get(orgA, "/api/networks/"+netB); code != http.StatusNotFound {
		t.Fatalf("org A reading org B's network: %d, want 404", code)
	}
	if _, err := resolveCatalogNetworkForOrg(context.Background(), db, netB, orgA); err == nil {
		t.Fatal("a VM of org A may attach to org B's private network")
	}

	code, body := get(orgB, "/api/networks")
	var list []map[string]interface{}
	if err := json.Unmarshal([]byte(body), &list); err != nil || code != http.StatusOK || len(list) != 1 || list[0]["id"] != netB {
		t.Fatalf("org B's catalog: %d %s", code, body)
	}
	if id, err := resolveCatalogNetworkForOrg(context.Background(), db, netB, orgB); err != nil || id != netB {
		t.Fatalf("org B attaching to its own network: %q %v", id, err)
	}
}

// TestNetworkStatementsAgainstPostgres runs every network catalog statement
// on a migrated database: each tenancy scope sees and counts exactly its rows.
func TestNetworkStatementsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	const (
		orgA      = "aaaaaaaa-4444-4000-8000-00000000000a"
		orgB      = "bbbbbbbb-4444-4000-8000-00000000000b"
		netShared = "0a0a0a0a-5555-4000-8000-0000000000a1"
		netAPriv  = "0a0a0a0a-5555-4000-8000-0000000000a2"
		netBPriv  = "0b0b0b0b-5555-4000-8000-0000000000b1"
	)
	for _, o := range []string{orgA, orgB} {
		if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, o, "org-"+o[:8]); err != nil {
			t.Fatalf("insert org: %v", err)
		}
	}
	for _, n := range []struct {
		id, name, bridge, cidr, org string
		shared                      bool
	}{
		{netShared, "shared", "ncbr-0a0a0a0a55", "10.61.0.0/24", orgA, true},
		{netAPriv, "a-private", "ncbr-0a0a0a0a56", "10.62.0.0/24", orgA, false},
		{netBPriv, "b-private", "ncbr-0b0b0b0b55", "10.63.0.0/24", orgB, false},
	} {
		if _, err := db.Exec(`INSERT INTO networks (id, name, bridge, cidr, organization_id, shared) VALUES ($1, $2, $3, $4, $5, $6)`,
			n.id, n.name, n.bridge, n.cidr, n.org, n.shared); err != nil {
			t.Fatalf("insert network %s: %v", n.name, err)
		}
	}
	for _, org := range []interface{}{orgA, orgB, nil} {
		if _, err := db.Exec(`INSERT INTO vms (name, state, cpu_cores, memory_mb, disk_gb, node_id, organization_id, network_id) VALUES ('v', 'stopped', 1, 512, 1, 'itest-node', $1, $2)`,
			org, netShared); err != nil {
			t.Fatalf("insert vm: %v", err)
		}
	}

	counts := func(name string, rows *sql.Rows, err error) map[string]int64 {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		defer rows.Close()
		out := map[string]int64{}
		for rows.Next() {
			n, err := scanNetwork(rows)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			out[n.Name] = n.VMCount
		}
		if err := rows.Err(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return out
	}
	check := func(name string, got, want map[string]int64) {
		t.Helper()
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("%s: got %v, want %v", name, got, want)
		}
	}
	rows, err := db.Query(sqlListNetworksAll)
	check("list all", counts("list all", rows, err), map[string]int64{"shared": 3, "a-private": 0, "b-private": 0})
	rows, err = db.Query(sqlListNetworksOrg, orgA)
	check("list org A", counts("list org A", rows, err), map[string]int64{"shared": 1, "a-private": 0})
	rows, err = db.Query(sqlListNetworksNullOrg)
	check("list claim-less", counts("list claim-less", rows, err), map[string]int64{"shared": 1})
	rows, err = db.Query(sqlAllNetworksForReconcile)
	check("reconcile", counts("reconcile", rows, err), map[string]int64{"shared": 0, "a-private": 0, "b-private": 0})

	get := func(name string, row *sql.Row) (networkRecord, bool) {
		t.Helper()
		n, err := scanNetwork(row)
		if errors.Is(err, sql.ErrNoRows) {
			return n, false
		}
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return n, true
	}
	if n, ok := get("get all", db.QueryRow(sqlGetNetworkAll, netBPriv)); !ok || n.ID != netBPriv {
		t.Fatalf("admin get of b-private: %v %v", n, ok)
	}
	if _, ok := get("get org A", db.QueryRow(sqlGetNetworkOrg, netBPriv, orgA)); ok {
		t.Fatal("org A reads org B's private network")
	}
	if n, ok := get("get org B shared", db.QueryRow(sqlGetNetworkOrg, netShared, orgB)); !ok || n.VMCount != 1 {
		t.Fatalf("org B get of shared: %v %v, want vm_count 1", n, ok)
	}
	if _, ok := get("get claim-less private", db.QueryRow(sqlGetNetworkNullOrg, netAPriv)); ok {
		t.Fatal("a claim-less caller reads a private network")
	}
	if n, ok := get("get claim-less shared", db.QueryRow(sqlGetNetworkNullOrg, netShared)); !ok || n.VMCount != 1 {
		t.Fatalf("claim-less get of shared: %v %v, want vm_count 1", n, ok)
	}

	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()
	if n, ok := get("lock counted", tx.QueryRow(sqlLockNetworkCounted, netShared)); !ok || n.VMCount != 3 {
		t.Fatalf("lock counted: %v %v, want vm_count 3", n, ok)
	}
	if n, ok := get("lock", tx.QueryRow(sqlLockNetwork, netAPriv)); !ok || n.Name != "a-private" {
		t.Fatalf("lock: %v %v", n, ok)
	}
}
