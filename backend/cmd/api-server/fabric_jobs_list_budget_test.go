package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// listJobsOnPeer serves GET /compute/jobs as an admin over n running jobs
// whose executors live on peer-x, and returns the elapsed time and decoded
// jobs. The request runs on its own goroutine and the test fails at deadline,
// so a list that outlives the budget by far fails fast instead of hanging.
func listJobsOnPeer(t *testing.T, mgr *core_vm.VMManager, n int, deadline time.Duration) (time.Duration, []map[string]interface{}) {
	t.Helper()
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	rows := sqlmock.NewRows([]string{"id", "vm_id", "node_id", "command", "name", "status", "error", "placed_by", "created_at"})
	for i := range n {
		rows.AddRow(fmt.Sprintf("job-%02d", i), fmt.Sprintf("20000000-0000-4000-8000-%012d", i), "peer-x",
			"/bin/true", "job", jobStatusRunning, "", "pin", time.Now())
	}
	mock.ExpectQuery("FROM fabric_jobs ORDER BY created_at DESC").WillReturnRows(rows)
	router := mux.NewRouter()
	registerFabricJobRoutes(router, db, mgr, t.TempDir())

	type result struct {
		code int
		body []byte
	}
	done := make(chan result, 1)
	begin := time.Now()
	go func() {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, workUnitAdminRequest(httptest.NewRequest(http.MethodGet, "/compute/jobs", nil)))
		done <- result{rec.Code, rec.Body.Bytes()}
	}()
	var res result
	select {
	case res = <-done:
	case <-time.After(deadline):
		t.Fatalf("GET /compute/jobs still running after %v (budget %v)", deadline, peerRefreshBudget)
	}
	elapsed := time.Since(begin)
	var body struct {
		Jobs []map[string]interface{} `json:"jobs"`
	}
	if res.code != http.StatusOK || json.Unmarshal(res.body, &body) != nil || len(body.Jobs) != n {
		t.Fatalf("list = %d %s, want 200 with %d jobs", res.code, res.body, n)
	}
	return elapsed, body.Jobs
}

// TestFabricJobListBoundedByRefreshBudget: an admin lists 40 running jobs on a
// peer that never answers. The list used to ask the peer twice per job, one
// job at a time, 5 s per call (40 x 2 x 5 s = 400 s, far past WRITE_TIMEOUT).
// It now returns within the refresh budget with the stored status marked
// stale, dials the hanging peer at most peerRefreshPerNode times, and does
// not dial a peer the heartbeat already holds as unreachable.
func TestFabricJobListBoundedByRefreshBudget(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "local")
	t.Setenv("NOVACRON_MIGRATION_SECRET", "fabric-secret")
	prev := peerRefreshBudget
	peerRefreshBudget = time.Second
	t.Cleanup(func() { peerRefreshBudget = prev })

	addr, conns := blackholePeer(t)
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-x", addr)
	t.Cleanup(func() { peerCapacities.forget("peer-x") })

	assertStale := func(t *testing.T, jobs []map[string]interface{}) {
		t.Helper()
		for _, j := range jobs {
			if j["status"] != jobStatusRunning || j["status_stale"] != true {
				t.Fatalf("job %v: want stored status running with status_stale true", j)
			}
		}
	}

	t.Run("hanging peer costs at most the budget", func(t *testing.T) {
		elapsed, jobs := listJobsOnPeer(t, mgr, 40, peerRefreshBudget+3*time.Second)
		if elapsed > peerRefreshBudget+1500*time.Millisecond {
			t.Fatalf("list took %v, want at most the %v budget", elapsed, peerRefreshBudget)
		}
		assertStale(t, jobs)
		if n := conns.Load(); n > peerRefreshPerNode {
			t.Fatalf("the hanging peer was dialled %d times, want at most %d", n, peerRefreshPerNode)
		}
	})

	t.Run("peer known down is not asked", func(t *testing.T) {
		peerCapacities.record("peer-x", addr, NodeCapacity{}, errors.New("heartbeat: unreachable"))
		before := conns.Load()
		elapsed, jobs := listJobsOnPeer(t, mgr, 40, 3*time.Second)
		if elapsed > 500*time.Millisecond {
			t.Fatalf("list took %v with the peer known down", elapsed)
		}
		assertStale(t, jobs)
		if conns.Load() != before {
			t.Fatal("a peer the heartbeat holds as unreachable was dialled")
		}
	})
}

// TestFabricJobListAsksEachJobOnce: with a live peer, each remote job's status
// is fetched exactly once per list (it used to be fetched twice: once in
// listFabricJobs and again while building the response), and the peer's
// answer is the reported status with no stale marker.
func TestFabricJobListAsksEachJobOnce(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "local")
	t.Setenv("NOVACRON_MIGRATION_SECRET", "fabric-secret")
	var mu sync.Mutex
	asked := map[string]int{}
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		vmID, ok := strings.CutPrefix(r.URL.Path, "/internal/fabric/vm-status/")
		if !ok {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		asked[vmID]++
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"state":"running"}`))
	}))
	defer peer.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-x", strings.TrimPrefix(peer.URL, "http://"))
	peerCapacities.forget("peer-x")

	_, jobs := listJobsOnPeer(t, mgr, 10, 10*time.Second)
	for _, j := range jobs {
		if j["status"] != jobStatusRunning || j["status_stale"] != nil || j["placed_by"] != "pin" {
			t.Fatalf("job %v: want live status running without status_stale, placed_by pin", j)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if len(asked) != 10 {
		t.Fatalf("peer was asked about %d VMs, want 10", len(asked))
	}
	for vmID, n := range asked {
		if n != 1 {
			t.Fatalf("VM %s status fetched %d times in one list, want 1", vmID, n)
		}
	}
}
