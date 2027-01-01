package main

import (
	"context"
	"database/sql"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/auth"
	"github.com/khryptorgraphics/novacron/backend/core/orchestration/placement"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
)

// POST /api/orchestration/placement answers with this fabric's nodes (the
// capacities the create path places by), never with a made-up node set.
func TestOrchestrationPlacementUsesFabricNodes(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "placement-node-a")
	cfg := &config.Config{}
	cfg.VM.StoragePath = t.TempDir()
	if err := os.MkdirAll(vmBasePath(cfg), 0o755); err != nil {
		t.Fatal(err)
	}
	// Unconnected handle: the orchestration handlers never touch the DB.
	db, err := sql.Open("postgres", "postgres://127.0.0.1:1/none?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	services, err := initializeCanonicalServices(cfg, db, auth.NewSimpleAuthManager("test-secret", db), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer services.shutdown()

	router := mux.NewRouter()
	apiRouter := router.PathPrefix("/api").Subrouter()
	apiRouter.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), "role", "admin")))
		})
	})
	registerOrchestrationRoutes(apiRouter, services.orchestrationAPI)

	req := httptest.NewRequest(http.MethodPost, "/api/orchestration/placement",
		strings.NewReader(`{"vm_id":"vm-1","vm_spec":{"cpu_cores":1,"memory_mb":64,"storage_gb":1}}`))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"selected_node":"placement-node-a"`) {
		t.Fatalf("placement answered %d %s", rec.Code, rec.Body.String())
	}
}

func TestPlacementNodeCarriesMeasuredLinkLatency(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "me")
	base := NodeCapacity{NodeID: "me", Cores: 4, MemTotalMB: 1024, StorageTotalGB: 10, Reachable: true}
	// Local node is 0 ms from itself.
	local := placementNodeForProfile(nodeProfile{NodeCapacity: base})
	if local.LatencyMs == nil || *local.LatencyMs != 0 {
		t.Fatalf("local latency = %v, want 0", local.LatencyMs)
	}
	// A peer with a fresh heartbeat RTT carries it.
	peer := NodeCapacity{NodeID: "peer-a", Cores: 4, MemTotalMB: 1024, StorageTotalGB: 10, Reachable: true}
	rtt := 7.5
	withRTT := placementNodeForProfile(nodeProfile{NodeCapacity: peer, Link: &linkProfile{RTTMS: rtt}})
	if withRTT.LatencyMs == nil || *withRTT.LatencyMs != rtt {
		t.Fatalf("peer latency = %v, want %v", withRTT.LatencyMs, rtt)
	}
	// A stale RTT is not used: unmeasured.
	stale := placementNodeForProfile(nodeProfile{NodeCapacity: peer, Link: &linkProfile{RTTMS: rtt, RTTStale: true}})
	if stale.LatencyMs != nil {
		t.Fatalf("stale peer latency = %v, want nil", *stale.LatencyMs)
	}
	// A peer without link data is unmeasured and fails a network_latency budget.
	unmeasured := placementNode(peer)
	if unmeasured.LatencyMs != nil {
		t.Fatalf("unmeasured peer latency = %v, want nil", *unmeasured.LatencyMs)
	}
}

func TestPlacementNodeFromFabricCapacity(t *testing.T) {
	// Memory reserved beyond the total leaves nothing available, not a negative.
	busy := placementNode(NodeCapacity{NodeID: "b", Cores: 8, MemTotalMB: 1000, MemAllocatedMB: 1500,
		StorageTotalGB: 100, StorageFreeGB: 40, Reachable: true})
	if busy.State != placement.NodeStateReady || busy.Available.Memory != 0 || busy.Available.Storage != 40 || busy.Available.CPU != 8 {
		t.Fatalf("oversubscribed node: %+v", busy)
	}
	for name, capacity := range map[string]NodeCapacity{
		"unreachable":     {NodeID: "d", Cores: 8, MemTotalMB: 1000, StorageTotalGB: 100},
		"unknown storage": {NodeID: "s", Cores: 8, MemTotalMB: 1000, Reachable: true},
		"in maintenance":  {NodeID: "m", Cores: 8, MemTotalMB: 1000, StorageTotalGB: 100, Reachable: true, DrainState: nodeDrainDraining},
	} {
		if node := placementNode(capacity); node.State != placement.NodeStateNotReady {
			t.Errorf("%s node is %s, want not ready", name, node.State)
		}
	}
}
