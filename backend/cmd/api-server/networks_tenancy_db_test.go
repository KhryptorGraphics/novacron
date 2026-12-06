//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"encoding/json"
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
