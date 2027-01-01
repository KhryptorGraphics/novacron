package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gorilla/mux"
)

// TestFabricTopologyIsAdminOnly: /cluster, /cluster/nodes and /cluster/links
// show every caller each node's capacity and reachability, but peer addresses
// and per-node / total VM counts only to admins.
func TestFabricTopologyIsAdminOnly(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", "test-fabric-secret-0123456789abcdef")
	t.Setenv("NOVACRON_NODE_ID", "node-self")
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"node_id":"peer-a","arch":"amd64","cores":4,"mem_total_mb":4096,"storage_free_gb":20,"vm_count":7,"reachable":true}`))
	}))
	defer peer.Close()
	peerAddr := strings.TrimPrefix(peer.URL, "http://")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-a", peerAddr)
	// Inventory reads never wait for a peer's first probe; in production the
	// heartbeat has filled the cache.
	peerCapacities.capacity(mgr.MigrationPeers(), "peer-a", true)

	root, api := mux.NewRouter(), mux.NewRouter()
	registerClusterRoutes(root, api, nil, mgr, t.TempDir())
	registerClusterJoinRoutes(root, api, nil, mgr, t.TempDir())
	get := func(role, path string) string {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req = req.WithContext(context.WithValue(req.Context(), "role", role))
		rec := httptest.NewRecorder()
		api.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("%s as %s: %d %s", path, role, rec.Code, rec.Body.String())
		}
		return rec.Body.String()
	}

	for _, path := range []string{"/cluster", "/cluster/nodes", "/cluster/links"} {
		viewer := get("viewer", path)
		if strings.Contains(viewer, peerAddr) || strings.Contains(viewer, `"addr"`) || strings.Contains(viewer, `"vm_count"`) {
			t.Fatalf("%s leaks topology to a viewer: %s", path, viewer)
		}
		if !strings.Contains(viewer, `"peer-a"`) {
			t.Fatalf("%s must still list the peer to a viewer: %s", path, viewer)
		}
		admin := get("admin", path)
		if !strings.Contains(admin, peerAddr) {
			t.Fatalf("%s hides the peer address from an admin: %s", path, admin)
		}
	}

	var cluster struct {
		Nodes []struct {
			NodeID  string `json:"node_id"`
			Cores   int    `json:"cores"`
			VMCount *int   `json:"vm_count"`
		} `json:"nodes"`
		Aggregate struct {
			Cores   int  `json:"cores"`
			VMCount *int `json:"vm_count"`
		} `json:"aggregate"`
	}
	if err := json.Unmarshal([]byte(get("viewer", "/cluster")), &cluster); err != nil {
		t.Fatal(err)
	}
	if cluster.Aggregate.VMCount != nil || cluster.Aggregate.Cores < 4 {
		t.Fatalf("viewer aggregate = %+v, want capacity without vm_count", cluster.Aggregate)
	}
	if err := json.Unmarshal([]byte(get("admin", "/cluster")), &cluster); err != nil {
		t.Fatal(err)
	}
	var peerCount *int
	for _, n := range cluster.Nodes {
		if n.NodeID == "peer-a" {
			peerCount = n.VMCount
		}
	}
	if peerCount == nil || *peerCount != 7 || cluster.Aggregate.VMCount == nil || *cluster.Aggregate.VMCount < 7 {
		t.Fatalf("admin must see per-node and total vm counts: %+v", cluster)
	}
}
