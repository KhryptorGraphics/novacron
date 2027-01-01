package main

// A node that is draining or drained takes no new VMs and no inbound
// migrations (node_admin.go); activate returns it to service. A request naming
// a peer acts on that peer.

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/google/uuid"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const maintenanceSecret = "maintenance-test-secret-0123456789abcdef"

// maintenancePeer serves a same-architecture peer with memTotalMB free that
// reports drainState about itself. Its create RPC is create; nil fails the test
// when a VM is dispatched to it.
func maintenancePeer(t *testing.T, memTotalMB int64, drainState string, create http.HandlerFunc) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/internal/cluster/capacity":
			writeJSON(w, http.StatusOK, NodeCapacity{Arch: runtime.GOARCH, Cores: 64, MemTotalMB: memTotalMB,
				StorageTotalGB: 1000, StorageFreeGB: 900, Reachable: true, DrainState: drainState})
		case r.URL.Path == "/internal/vms/create" && create != nil:
			create(w, r)
		default:
			t.Errorf("unexpected peer request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return strings.TrimPrefix(srv.URL, "http://")
}

func postCreate(t *testing.T, h http.Handler, body map[string]interface{}) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, "/api/vms", body)))
	return rec
}

func wantOutOfService(t *testing.T, rec *httptest.ResponseRecorder, nodeID string) {
	t.Helper()
	body := rec.Body.String()
	if rec.Code != http.StatusConflict || !strings.Contains(body, nodeOutOfServiceCode) || !strings.Contains(body, nodeID) {
		t.Fatalf("want 409 %s naming %s, got %d %s", nodeOutOfServiceCode, nodeID, rec.Code, body)
	}
}

func TestAutoPlacementSkipsNodesInMaintenance(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	accept := func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusCreated, map[string]interface{}{"id": "vm-peer"})
	}
	for name, c := range map[string]struct {
		peerID   string
		reported string // the big peer's report about itself
		self     string // this node's drain state
		create   http.HandlerFunc
		wantOn   string
	}{
		"peer reports itself drained": {peerID: "drain-auto-a", reported: nodeDrainDrained, wantOn: "drain-self"},
		"this node is draining":       {peerID: "drain-auto-b", self: nodeDrainDraining, create: accept, wantOn: "drain-auto-b"},
	} {
		t.Run(name, func(t *testing.T) {
			mgr := newStubVMManager(t)
			defer mgr.Stop()
			// The peer has far more room than this host, so best-fit picks it
			// whenever it is in service.
			mgr.RegisterMigrationPeer(c.peerID, maintenancePeer(t, 1<<30, c.reported, c.create))
			db, mock, err := sqlmock.New()
			if err != nil {
				t.Fatalf("sqlmock: %v", err)
			}
			defer db.Close()
			expectDrainState(mock, "drain-self", c.self)
			if c.wantOn == "drain-self" {
				expectDrainState(mock, "drain-self", c.self)
				mock.ExpectExec("INSERT INTO vms").WillReturnResult(sqlmock.NewResult(0, 1))
			}

			rec := postCreate(t, clusteredCreateHandler(db, mgr, t.TempDir()), map[string]interface{}{"name": "auto", "memory_mb": 64})
			if rec.Code != http.StatusCreated || !strings.Contains(rec.Body.String(), `"placed_on":"`+c.wantOn+`"`) {
				t.Fatalf("auto placement: %d %s, want %s", rec.Code, rec.Body.String(), c.wantOn)
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// Fabric jobs follow the same rule: a pin on a node in maintenance is refused,
// and unpinned jobs are placed elsewhere.
func TestFabricJobPlacementSkipsNodesInMaintenance(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-job", maintenancePeer(t, 1<<30, nodeDrainDrained, nil))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	place := func(spec fabricJobSpec) (NodeCapacity, error) {
		expectDrainState(mock, "drain-self", "")
		mock.ExpectQuery("SELECT node_id, last_rtt_ms").
			WillReturnRows(sqlmock.NewRows([]string{"node_id", "last_rtt_ms", "last_heartbeat", "link"}))
		node, _, err := placeFabricJob(db, mgr, t.TempDir(), spec)
		return node, err
	}

	var maintenance *outOfServiceError
	if _, err := place(fabricJobSpec{NodeID: "drain-job", MemoryMB: 64}); !errors.As(err, &maintenance) {
		t.Fatalf("pinned job: %v, want a maintenance refusal", err)
	}
	if node, err := place(fabricJobSpec{InputsNodeID: "drain-job", MemoryMB: 64}); err != nil || node.NodeID != "drain-self" {
		t.Fatalf("job with inputs on a drained node: %+v, %v; want this node", node, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// A peer that drained since its last heartbeat refuses the dispatch; automatic
// placement moves to the next node instead of failing the create.
func TestAutoPlacementMovesOnWhenPeerRefuses(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	refusals := 0
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-just", maintenancePeer(t, 1<<30, "", func(w http.ResponseWriter, _ *http.Request) {
		refusals++
		(&outOfServiceError{NodeID: "drain-just", State: nodeDrainDraining}).write(w)
	}))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectDrainState(mock, "drain-self", "")
	expectDrainState(mock, "drain-self", "")
	mock.ExpectExec("INSERT INTO vms").WillReturnResult(sqlmock.NewResult(0, 1))

	rec := postCreate(t, clusteredCreateHandler(db, mgr, t.TempDir()), map[string]interface{}{"name": "auto", "memory_mb": 64})
	if rec.Code != http.StatusCreated || !strings.Contains(rec.Body.String(), `"placed_on":"drain-self"`) || refusals != 1 {
		t.Fatalf("create after refusal: %d %s (%d refusals)", rec.Code, rec.Body.String(), refusals)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestExplicitCreateOnNodeInMaintenanceIs409(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-explicit", maintenancePeer(t, 4096, "", func(w http.ResponseWriter, _ *http.Request) {
		(&outOfServiceError{NodeID: "drain-explicit", State: nodeDrainDrained}).write(w)
	}))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	h := clusteredCreateHandler(db, mgr, t.TempDir())

	// The peer refuses for itself; its code reaches the caller.
	wantOutOfService(t, postCreate(t, h, map[string]interface{}{"name": "x", "node_id": "drain-explicit"}), "drain-explicit")

	expectDrainState(mock, "drain-self", nodeDrainDrained)
	wantOutOfService(t, postCreate(t, h, map[string]interface{}{"name": "x", "node_id": "drain-self"}), "drain-self")

	if n := len(mgr.ListVMs()); n != 0 {
		t.Fatalf("a refused create built %d VM(s)", n)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// A node that drained itself says so in its capacity RPC and refuses the
// creates peers still dispatch to it, with the code the dispatcher relays.
func TestDrainedNodeReportsItselfAndRefusesDispatch(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-remote")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	root := mux.NewRouter()
	registerClusterRoutes(root, root.PathPrefix("/api").Subrouter(), db, mgr, t.TempDir())
	srv := httptest.NewServer(root)
	defer srv.Close()
	addr := strings.TrimPrefix(srv.URL, "http://")

	expectDrainState(mock, "drain-remote", nodeDrainDraining)
	capacity, err := fetchPeerCapacityWithSecret(addr, maintenanceSecret)
	if err != nil || capacity.DrainState != nodeDrainDraining {
		t.Fatalf("capacity RPC: %+v, %v; want drain_state draining", capacity, err)
	}

	expectDrainState(mock, "drain-remote", nodeDrainDrained)
	_, err = dispatchCreateToPeerAs("drain-remote", addr, clusterCreateSpec{Name: "x"})
	var refusal *peerRejection
	if !errors.As(err, &refusal) || refusal.Status != http.StatusConflict || refusal.Code != nodeOutOfServiceCode {
		t.Fatalf("dispatch: %v, want a 409 %s refusal", err, nodeOutOfServiceCode)
	}
	if n := len(mgr.ListVMs()); n != 0 {
		t.Fatalf("a refused dispatch built %d VM(s)", n)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestMigrationCandidatesSkipNodesInMaintenance(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-cand-drained", maintenancePeer(t, 4096, nodeDrainDrained, nil))
	mgr.RegisterMigrationPeer("drain-cand-ok", maintenancePeer(t, 4096, "", nil))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	expectDrainState(mock, "drain-self", "")
	mock.ExpectQuery("SELECT node_id, last_rtt_ms").
		WillReturnRows(sqlmock.NewRows([]string{"node_id", "last_rtt_ms", "last_heartbeat", "link"}))

	got := migrationCandidatesFunc(mgr, t.TempDir(), db)("drain-self")
	if len(got) != 1 || got[0].NodeID != "drain-cand-ok" {
		t.Fatalf("candidates = %+v, want only drain-cand-ok", got)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// POST /transfers, the synchronous migrate route (production wiring) and the
// destination's incoming RPC all refuse a target in maintenance.
func TestMigrationsIntoNodeInMaintenanceAre409(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	const orgA = "11111111-1111-1111-1111-111111111111"
	const vmID = "dddddddd-dddd-dddd-dddd-dddddddddddd"
	defer setupTransferStore(t)()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	seedManagerVM(t, mgr, vmID)
	mgr.RegisterMigrationPeer("drain-target", maintenancePeer(t, 4096, nodeDrainDrained, nil))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	mock.ExpectQuery(`SELECT EXISTS \(SELECT 1 FROM vms WHERE id = \$1 AND organization_id = \$2\)`).
		WithArgs(vmID, orgA).WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	mock.ExpectQuery(`SELECT organization_id FROM vms WHERE id = \$1`).
		WithArgs(vmID).WillReturnRows(sqlmock.NewRows([]string{"organization_id"}).AddRow(orgA))
	expectDrainState(mock, "drain-self", "")
	mock.ExpectQuery("SELECT node_id, last_rtt_ms").
		WillReturnRows(sqlmock.NewRows([]string{"node_id", "last_rtt_ms", "last_heartbeat", "link"}))
	wantOutOfService(t, postTransferRequest(t, vmID, "drain-target", mgr, db), "drain-target")
	if got := transfers.list(); len(got) != 0 {
		t.Fatalf("a refused transfer must not be queued, got %d", len(got))
	}

	router := mux.NewRouter()
	registerVMMigrateRoute(router, db, mgr)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, "/vms/"+vmID+"/migrate", map[string]string{"target_node": "drain-target"})))
	wantOutOfService(t, rec, "drain-target")

	internal := mux.NewRouter()
	registerInternalMigrationRoutes(internal, db, mgr, t.TempDir())
	expectDrainState(mock, "drain-self", nodeDrainDraining)
	req := mustJSONRequest(t, http.MethodPost, "/internal/migrate/incoming", map[string]string{"vm_id": uuid.NewString()})
	req.Header.Set("X-Migration-Secret", maintenanceSecret)
	rec = httptest.NewRecorder()
	internal.ServeHTTP(rec, req)
	wantOutOfService(t, rec, "drain-self")

	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestMarketplaceOrderOnNodeInMaintenanceIs409(t *testing.T) {
	fakeOrderVM(t, "", errors.New("must not be called"), nil)
	drained := fabricNode("node-1", 8192, 0, 50, true)
	drained.DrainState = nodeDrainDrained
	for name, c := range map[string]struct {
		node nodeProfile
		self string // the offer node is this node, draining
	}{
		"peer reports itself drained": {node: drained},
		"offer on this draining node": {node: fabricNode("node-1", 8192, 0, 50, true), self: nodeDrainDraining},
	} {
		t.Run(name, func(t *testing.T) {
			db, mock, err := sqlmock.New()
			if err != nil {
				t.Fatalf("sqlmock: %v", err)
			}
			defer db.Close()
			fakeFabric(t, c.node)
			expectListedOffer(mock, "active", "active")
			if c.self != "" {
				t.Setenv("NOVACRON_NODE_ID", "node-1")
				expectDrainState(mock, "node-1", c.self)
			}
			code, body := mpCall(t, newMarketplaceRouter(t, db, "operator", mpUserA), http.MethodPost, "/api/marketplace/orders", orderBody)
			if code != http.StatusConflict || body["code"] != nodeOutOfServiceCode {
				t.Fatalf("order = %d %v, want 409 %s", code, body, nodeOutOfServiceCode)
			}
			if err := mock.ExpectationsWereMet(); err != nil { // no order row
				t.Fatal(err)
			}
		})
	}
}

// A restore is a new VM: a node in maintenance refuses it before fetching the
// file, and the holder relays the refusal with its code.
func TestRestoreOnNodeInMaintenanceIs409(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	expectDrainState(mock, "drain-self", nodeDrainDrained)
	_, refusal := receiveBackupRestore(context.Background(), db, mgr, t.TempDir(), backupRestoreRequest{SourceNodeID: "holder"})

	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeRestoreError(w, refusal)
	}))
	defer target.Close()
	_, err = requestPeerRestore(context.Background(), "drain-self", strings.TrimPrefix(target.URL, "http://"), backupRestoreRequest{})
	rec := httptest.NewRecorder()
	writeRestoreError(rec, err)
	wantOutOfService(t, rec, "drain-self")
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// A retry restarts work on the unit's node: refused while that node is in
// maintenance, before an attempt is spent.
func TestWorkUnitRetryOnNodeInMaintenanceSpendsNoAttempt(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/cluster/capacity" {
			writeJSON(w, http.StatusOK, NodeCapacity{Reachable: true, DrainState: nodeDrainDrained})
			return
		}
		w.WriteHeader(http.StatusNotFound) // no status of the old run
	}))
	defer peer.Close()
	mgr.RegisterMigrationPeer("drain-unit", strings.TrimPrefix(peer.URL, "http://"))

	for _, node := range []string{"drain-self", "drain-unit"} {
		db, mock, err := sqlmock.New()
		if err != nil {
			t.Fatalf("sqlmock: %v", err)
		}
		const id = "0b3b7f5e-8a41-4d1a-9c2e-1f0a2b3c4d5e"
		mock.ExpectQuery("SELECT id, vm_id, node_id, command").WithArgs(id).WillReturnRows(sqlmock.NewRows([]string{
			"id", "vm_id", "node_id", "command", "name", "status", "error", "attempts", "attempt_limit",
			"artifact_hashes", "input_bytes", "checkpoint_path", "checkpoint_state", "created_at", "organization_id",
		}).AddRow(id, "vm-unit", node, "/bin/sh", "", jobStatusFailed, "", 1, 2, []byte(`[]`), 0, "", "none", time.Now(), nil))
		if node == "drain-self" {
			expectDrainState(mock, node, nodeDrainDraining)
		}
		router := mux.NewRouter()
		registerFabricWorkUnitRoutes(mux.NewRouter(), router, db, mgr, t.TempDir())
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, workUnitAdminRequest(httptest.NewRequest(http.MethodPost, "/compute/work-units/"+id+"/retry", nil)))
		wantOutOfService(t, rec, node)
		if err := mock.ExpectationsWereMet(); err != nil { // no attempt reserved
			t.Fatal(err)
		}
		db.Close()
	}
}

// The watcher only moves 'draining' to 'drained': after an activate it stops
// without touching the row, whether or not VMs remain.
func TestDrainWatcherDoesNotOverrideActivate(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	coord := &drainCoordinator{db: db}

	expectNodeVMs(mock, "node-a", "running", "stopped")
	expectDrainState(mock, "node-a", nodeDrainActive)
	if done, err := coord.settle("node-a"); err != nil || !done {
		t.Fatalf("settle after activate with VMs left: done=%v err=%v, want done", done, err)
	}

	expectNodeVMs(mock, "node-a", "running", "stopped")
	expectDrainState(mock, "node-a", nodeDrainDraining)
	if done, err := coord.settle("node-a"); err != nil || done {
		t.Fatalf("settle while draining: done=%v err=%v, want not done", done, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// Activating this node cancels the drain's queued moves (the running one
// finishes) and gives parked VMs their state back.
func TestActivateNodeReturnsItToService(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	release := make(chan struct{})
	defer close(release)
	store := newTransferStore(8, func(context.Context, *fabricTransfer, *core_vm.VMManager) error {
		<-release
		return nil
	})
	reason := drainTransferReason("drain-self")
	store.admit(&fabricTransfer{ID: "running", VMID: "vm-run", TargetNode: "peer", Decision: transferDecisionInputs{Reason: reason}})
	store.admit(&fabricTransfer{ID: "queued", VMID: "vm-queued", TargetNode: "peer", Decision: transferDecisionInputs{Reason: reason}})
	store.admit(&fabricTransfer{ID: "mine", VMID: "vm-mine", TargetNode: "peer"})

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	router := mux.NewRouter()
	registerNodeAdminRoutesWithCoordinator(router, &drainCoordinator{db: db, vmManager: mgr, store: store, pollInterval: time.Hour})
	activate := func() *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, nodeAdminRequest(http.MethodPost, "/nodes/drain-self/activate"))
		return rec
	}

	mock.ExpectExec("UPDATE cluster_nodes SET drain_state = 'active'").WithArgs("drain-self").
		WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectQuery("SELECT id FROM vms WHERE node_id = \\$1 AND state = 'migrating'").WithArgs("drain-self").
		WillReturnRows(sqlmock.NewRows([]string{"id"}).AddRow("vm-parked"))
	mock.ExpectExec("UPDATE vms SET state = \\$2").WithArgs("vm-parked", "stopped").
		WillReturnResult(sqlmock.NewResult(0, 1))
	rec := activate()
	body := rec.Body.String()
	if rec.Code != http.StatusOK || !strings.Contains(body, `"drain_state":"active"`) ||
		!strings.Contains(body, `"migrations_cancelled":1`) || !strings.Contains(body, `"vms_restored":1`) {
		t.Fatalf("activate: %d %s", rec.Code, body)
	}
	if got, _ := store.get("queued"); got.Status != transferFailed || !strings.Contains(got.Error, "returned to service") {
		t.Fatalf("queued drain move must be cancelled, got %+v", got)
	}
	if got, _ := store.get("running"); got.Status != transferRunning {
		t.Fatalf("running move must finish, got %+v", got)
	}
	if got, _ := store.get("mine"); got.Status != transferQueued || got.QueuePosition != 1 {
		t.Fatalf("an unrelated queued move keeps its place, got %+v", got)
	}

	mock.ExpectExec("UPDATE cluster_nodes SET drain_state = 'active'").WithArgs("drain-self").
		WillReturnResult(sqlmock.NewResult(0, 0))
	if rec := activate(); rec.Code != http.StatusConflict {
		t.Fatalf("activate of a node in service: %d %s, want 409", rec.Code, rec.Body.String())
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// A request naming a peer is answered by that peer, from its database, over
// /internal/nodes with its credential; this node's database is never read.
func TestPeerNodeRequestsActOnThePeer(t *testing.T) {
	// One process stands for both nodes: the internal routes are the peer's,
	// and forwardToPeer is the control node's side.
	t.Setenv("NOVACRON_NODE_ID", "drain-peer")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	peerMgr := newStubVMManager(t)
	defer peerMgr.Stop()
	root := mux.NewRouter()
	registerNodeInternalRoutes(root, &drainCoordinator{db: db, vmManager: peerMgr, store: newTransferStore(1, nil)})
	peer := httptest.NewServer(root)
	defer peer.Close()

	mgr := newStubVMManager(t)
	defer mgr.Stop()
	addr := strings.TrimPrefix(peer.URL, "http://")
	mgr.RegisterMigrationPeer("drain-peer", addr)
	mgr.RegisterMigrationPeer("drain-stale", addr) // a wrong registry entry
	control := &drainCoordinator{vmManager: mgr}
	forward := func(nodeID, action string) (int, string) {
		rec := httptest.NewRecorder()
		control.forwardToPeer(rec, httptest.NewRequest(http.MethodPost, "/", nil), nodeID, action)
		return rec.Code, rec.Body.String()
	}

	expectDrainState(mock, "drain-peer", "")
	mock.ExpectExec("INSERT INTO cluster_nodes").WithArgs("drain-peer", nodeDrainDraining).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectQuery("SELECT id, memory_mb, state FROM vms").WithArgs("drain-peer").
		WillReturnRows(sqlmock.NewRows([]string{"id", "memory_mb", "state"}))
	mock.ExpectExec("UPDATE cluster_nodes SET drain_state = 'drained'").WithArgs("drain-peer").WillReturnResult(sqlmock.NewResult(0, 1))
	if code, body := forward("drain-peer", "drain"); code != http.StatusAccepted || !strings.Contains(body, `"drain_state":"drained"`) {
		t.Fatalf("drain: %d %s", code, body)
	}
	expectDrainState(mock, "drain-peer", nodeDrainDrained)
	expectNodeVMs(mock, "drain-peer", "running", "paused")
	if code, body := forward("drain-peer", ""); code != http.StatusOK || !strings.Contains(body, `"drain_state":"drained"`) || !strings.Contains(body, `"vm_count":2`) {
		t.Fatalf("status: %d %s", code, body)
	}
	mock.ExpectExec("UPDATE cluster_nodes SET drain_state = 'active'").WithArgs("drain-peer").WillReturnResult(sqlmock.NewResult(0, 0))
	if code, body := forward("drain-peer", "activate"); code != http.StatusConflict || !strings.Contains(body, "not draining or drained") {
		t.Fatalf("activate: %d %s, want the peer's own 409", code, body)
	}
	if code, body := forward("drain-stale", "drain"); code != http.StatusConflict || !strings.Contains(body, `this node is \"drain-peer\"`) {
		t.Fatalf("misregistered peer: %d %s", code, body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// A peer that cannot be asked is a 409 that says why; an unknown node is 404.
// The control node never answers for a peer from its own records.
func TestPeerNodeRequestsRefuseWhenPeerCannotAnswer(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	answering := func(status int, body string) string {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(status)
			_, _ = w.Write([]byte(body))
		}))
		t.Cleanup(srv.Close)
		return strings.TrimPrefix(srv.URL, "http://")
	}
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-gone", "127.0.0.1:1")
	mgr.RegisterMigrationPeer("drain-old", answering(http.StatusNotFound, "404 page not found"))
	mgr.RegisterMigrationPeer("drain-foreign", answering(http.StatusForbidden, `{"error":"forbidden"}`))
	mgr.RegisterMigrationPeer("drain-full", answering(http.StatusServiceUnavailable, `{"error":"drain failed: dial 10.1.2.3:49152: no route"}`))
	db, mock, err := sqlmock.New() // no expectation: any read fails the request
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()
	router := mux.NewRouter()
	registerNodeAdminRoutesWithCoordinator(router, &drainCoordinator{db: db, vmManager: mgr})

	for _, c := range []struct {
		method, path string
		code         int
		want         string
	}{
		{http.MethodGet, "/nodes/drain-gone", http.StatusConflict, "did not answer"},
		{http.MethodPost, "/nodes/drain-gone/drain", http.StatusConflict, "did not answer"},
		{http.MethodPost, "/nodes/drain-gone/activate", http.StatusConflict, "did not answer"},
		{http.MethodPost, "/nodes/drain-old/drain", http.StatusConflict, "does not serve remote maintenance"},
		{http.MethodGet, "/nodes/drain-foreign", http.StatusConflict, "refused this node's peer credential"},
		{http.MethodPost, "/nodes/drain-full/drain", http.StatusServiceUnavailable, "drain failed: dial \\u003caddress\\u003e"},
		{http.MethodGet, "/nodes/drain-nobody", http.StatusNotFound, "node not found"},
	} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, nodeAdminRequest(c.method, c.path))
		if rec.Code != c.code || !strings.Contains(rec.Body.String(), c.want) {
			t.Errorf("%s %s: %d %s, want %d %q", c.method, c.path, rec.Code, rec.Body.String(), c.code, c.want)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// After a drain or activate forwarded to a peer, placement asks the peer again
// instead of trusting the state it cached before.
func TestForwardedActivateRefreshesPeerState(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "drain-self")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	state := nodeDrainDrained
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/nodes/drain-cached/activate" {
			state = ""
		}
		writeJSON(w, http.StatusOK, NodeCapacity{Reachable: true, DrainState: state})
	}))
	defer peer.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("drain-cached", strings.TrimPrefix(peer.URL, "http://"))
	if got := peerCapacities.capacity(mgr.MigrationPeers(), "drain-cached", true).DrainState; got != nodeDrainDrained {
		t.Fatalf("heartbeat view = %q", got)
	}

	rec := httptest.NewRecorder()
	(&drainCoordinator{vmManager: mgr}).forwardToPeer(rec, httptest.NewRequest(http.MethodPost, "/", nil), "drain-cached", "activate")
	if rec.Code != http.StatusOK {
		t.Fatalf("activate: %d %s", rec.Code, rec.Body.String())
	}
	if got := peerCapacities.capacity(mgr.MigrationPeers(), "drain-cached", true).DrainState; got != "" {
		t.Fatalf("placement still sees %q after the activate", got)
	}
}

// The lifecycle against a real migrated database: compare-and-set transitions,
// the record placement reads, the create refusal, the drain and activate
// routes, and the parked rows an activate restores.
func TestNodeMaintenanceSQLAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("NOVACRON_NODE_ID", "itest-node")
	ctx := context.Background()
	stateIs := func(want string) {
		t.Helper()
		if got, err := nodeDrainState(db, "itest-node"); err != nil || got != want {
			t.Fatalf("drain state = %q, %v; want %q", got, err, want)
		}
	}
	apply := func(stmt string, want bool) {
		t.Helper()
		if got, err := casNodeDrainState(db, stmt, "itest-node"); err != nil || got != want {
			t.Fatalf("transition applied=%v, %v; want %v", got, err, want)
		}
	}

	if err := setNodeDrainState(db, "itest-node", nodeDrainDraining); err != nil {
		t.Fatalf("drain: %v", err)
	}
	apply(sqlActivateNode, true)
	apply(sqlFinishNodeDrain, false) // a late watcher
	stateIs(nodeDrainActive)
	apply(sqlActivateNode, false)
	if err := setNodeDrainState(db, "itest-node", nodeDrainDraining); err != nil {
		t.Fatalf("drain: %v", err)
	}
	apply(sqlFinishNodeDrain, true)
	stateIs(nodeDrainDrained)

	caps, err := withOwnDrainState(db, []NodeCapacity{{NodeID: "peer", DrainState: nodeDrainDraining}, {NodeID: "itest-node"}})
	if err != nil || caps[0].DrainState != nodeDrainDraining || caps[1].DrainState != nodeDrainDrained {
		t.Fatalf("drain states = %+v, %v", caps, err)
	}

	spec := clusterCreateSpec{Name: "vm", MemoryMB: 128, DiskSizeGB: 1}
	var maintenance *outOfServiceError
	if _, _, err := createVMLocal(ctx, db, nil, spec); !errors.As(err, &maintenance) {
		t.Fatalf("create on a drained node: %v, want a maintenance refusal", err)
	}

	parked := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id)
		VALUES ($1, 'parked', 'migrating', 1, 256, 1, 'itest-node')`, parked); err != nil {
		t.Fatalf("seed parked vm: %v", err)
	}
	router := mux.NewRouter()
	registerNodeAdminRoutesWithCoordinator(router, &drainCoordinator{db: db, store: newTransferStore(1, nil)})
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, nodeAdminRequest(http.MethodPost, "/nodes/itest-node/activate"))
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"vms_restored":1`) {
		t.Fatalf("activate: %d %s", rec.Code, rec.Body.String())
	}
	stateIs(nodeDrainActive)
	var state string
	if err := db.QueryRow(`SELECT state FROM vms WHERE id = $1`, parked).Scan(&state); err != nil || state != "stopped" {
		t.Fatalf("parked vm state = %q, %v; want stopped", state, err)
	}
	if _, _, err := createVMLocal(ctx, db, nil, spec); err != nil {
		t.Fatalf("create after activate: %v", err)
	}
}

// Drain waits for running jobs and ignores finished ones, which keep their
// rows; no job process starts on the node while it is in maintenance. Real
// Postgres and a real process driver.
func TestDrainWaitsForRunningJobsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	t.Setenv("NOVACRON_NODE_ID", "itest-node")
	t.Setenv("NOVACRON_MIGRATION_SECRET", maintenanceSecret)
	t.Setenv("NOVACRON_PROCESS_SANDBOX", "none")
	ctx := context.Background()
	mgr := newStubVMManager(t)
	defer mgr.Stop()

	job := func(seconds string) string {
		t.Helper()
		id, _, err := createVMLocal(ctx, db, mgr, clusterCreateSpec{Name: "job", MemoryMB: 64, Command: "/bin/sleep", Args: []string{seconds}})
		if err != nil {
			t.Fatalf("create job: %v", err)
		}
		if err := startNodeVM(ctx, db, mgr, id); err != nil {
			t.Fatalf("start job: %v", err)
		}
		return id
	}
	finished, running := job("0"), job("60")
	t.Cleanup(func() { _ = mgr.StopVM(context.Background(), running) })
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		if _, alive := jobProcess(mgr, finished); !alive {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the short job did not exit")
		}
	}
	// A paused guest neither moves nor holds the drain.
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id)
		VALUES ($1, 'paused', 'paused', 1, 256, 1, 'itest-node')`, uuid.NewString()); err != nil {
		t.Fatalf("seed paused guest: %v", err)
	}

	coord := &drainCoordinator{db: db, vmManager: mgr, store: newTransferStore(1, nil), pollInterval: time.Hour,
		candidates: func(string) []drainCandidate { t.Error("no guest needs a target"); return nil }}
	router := mux.NewRouter()
	registerNodeAdminRoutesWithCoordinator(router, coord)
	registerVMPowerRoute(router, db, mgr, "restart")
	call := func(method, path string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, nodeAdminRequest(method, path))
		return rec
	}
	wantBody := func(rec *httptest.ResponseRecorder, code int, parts ...string) {
		t.Helper()
		for _, part := range parts {
			if rec.Code != code || !strings.Contains(rec.Body.String(), part) {
				t.Fatalf("got %d %s, want %d with %s", rec.Code, rec.Body.String(), code, part)
			}
		}
	}

	wantBody(call(http.MethodPost, "/nodes/itest-node/drain"), http.StatusAccepted,
		`"drain_state":"draining"`, `"jobs_running":1`, `"vms_total":0`)
	wantBody(call(http.MethodGet, "/nodes/itest-node"), http.StatusOK, `"vm_count":2`, `"jobs_running":1`)
	if done, err := coord.settle("itest-node"); err != nil || done {
		t.Fatalf("settle with a running job: done=%v err=%v, want the drain to wait", done, err)
	}

	// Nothing starts: not the finished job here or over a peer's request, and
	// a restart leaves the running one alone.
	var maintenance *outOfServiceError
	if err := startNodeVM(ctx, db, mgr, finished); !errors.As(err, &maintenance) {
		t.Fatalf("start of a finished job on a draining node: %v, want a maintenance refusal", err)
	}
	internal := mux.NewRouter()
	registerFabricNodeRPCs(internal, db, mgr, t.TempDir())
	peer := httptest.NewServer(internal)
	defer peer.Close()
	refusal := httptest.NewRecorder()
	if err := startRemoteJob("itest-node", strings.TrimPrefix(peer.URL, "http://"), finished); !writeOutOfService(refusal, err) {
		t.Fatalf("vm-start on a draining node: %v, want a maintenance refusal the caller can relay", err)
	}
	wantOutOfService(t, refusal, "itest-node")
	wantOutOfService(t, call(http.MethodPost, "/vms/"+running+"/restart"), "itest-node")
	if _, alive := jobProcess(mgr, running); !alive {
		t.Fatal("a refused restart stopped the running job")
	}

	if err := mgr.StopVM(ctx, running); err != nil {
		t.Fatalf("stop job: %v", err)
	}
	if done, err := coord.settle("itest-node"); err != nil || !done {
		t.Fatalf("settle once the job ended: done=%v err=%v", done, err)
	}
	wantBody(call(http.MethodGet, "/nodes/itest-node"), http.StatusOK,
		`"drain_state":"drained"`, `"vm_count":1`, `"jobs_running":0`)
	var rows int
	if err := db.QueryRow(`SELECT COUNT(*) FROM vms`).Scan(&rows); err != nil || rows != 3 {
		t.Fatalf("vms rows = %d, %v; want the finished jobs kept", rows, err)
	}

	wantBody(call(http.MethodPost, "/nodes/itest-node/activate"), http.StatusOK, `"drain_state":"active"`)
	if err := startNodeVM(ctx, db, mgr, finished); err != nil {
		t.Fatalf("start after activate: %v", err)
	}
}
