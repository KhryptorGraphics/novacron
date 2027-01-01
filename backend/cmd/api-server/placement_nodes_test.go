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
