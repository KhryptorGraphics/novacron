package main

// Node drain (lifecycle): POST /api/nodes/{id}/drain moves every drainable VM
// off a node so it can be taken out of service; GET /api/nodes/{id} reports the
// node's drain state and how many VMs still live on it; POST
// /api/nodes/{id}/activate returns it to service.
//
// Lifecycle: cluster_nodes.drain_state (migration 000013) is
// active -> draining -> drained -> (activate) active, and draining -> active.
// Duplicate drain POSTs while draining get 409.
//
// A node that is draining or drained is out of service: it takes no new VMs and
// no inbound migrations. A node's VMs and drain state live in its own database,
// so a request naming a peer is answered by that peer (/internal/nodes/...),
// and peers learn a node's state from its capacity RPC
// (NodeCapacity.DrainState) and from its refusals.
//
// Fabric jobs and work units run as native processes, which cannot migrate: a
// drain waits for the running ones, ignores the finished ones, and a node in
// maintenance starts none.
//
// Drain is cooperative, not destructive: VMs are queued onto the SAME
// admission-controlled transfer machinery the public /api/transfers endpoint
// uses (per-link serialization, measured budget, compression decision). A VM
// that already has an active/queued transfer is skipped harmlessly — that
// transfer IS its move off the node. A VM no reachable peer has room for is
// marked 'migrating' (a pending-move marker an operator or retry can pick up)
// instead of failing the whole drain; only when NO VM could be placed
// anywhere does the drain fail (state rolls back to 'active', 503).
//
// Honest scope: the drain->drained watcher and the transfer queue are
// in-process. If this api-server restarts mid-drain, drain_state stays
// 'draining' (the row survives) until the node is activated.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"runtime"
	"slices"
	"sort"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// drain states (mirrors migration 000013's CHECK constraint).
const (
	nodeDrainActive   = "active"
	nodeDrainDraining = "draining"
	nodeDrainDrained  = "drained"
)

// nodeOutOfServiceCode is the "code" of the 409 refusing work for a node in
// maintenance; a dispatching node recognises a peer's refusal by it.
const nodeOutOfServiceCode = "node_out_of_service"

// outOfService reports whether a drain state takes a node out of service.
func outOfService(state string) bool {
	return state == nodeDrainDraining || state == nodeDrainDrained
}

// outOfServiceError refuses new work for a node in maintenance.
type outOfServiceError struct {
	NodeID string
	State  string
}

func (e *outOfServiceError) Error() string {
	return fmt.Sprintf("node %q is %s for maintenance and takes no new VMs or inbound migrations; choose another node or return it to service", e.NodeID, e.State)
}

func (e *outOfServiceError) write(w http.ResponseWriter) {
	writeOutOfServiceRefusal(w, e.Error())
}

func writeOutOfServiceRefusal(w http.ResponseWriter, message string) {
	writeJSON(w, http.StatusConflict, map[string]interface{}{"error": message, "code": nodeOutOfServiceCode})
}

// nodeInService refuses nodeID with an *outOfServiceError when it reported
// itself out of service (reported; "" when unknown) or, for this node, its
// database says so: a peer's state lives in the peer's database. A record that
// cannot be read is an error, never "in service".
func nodeInService(db *sql.DB, nodeID, reported string) error {
	if outOfService(reported) {
		return &outOfServiceError{NodeID: nodeID, State: reported}
	}
	if db == nil || nodeID != selfNodeID() {
		return nil
	}
	state, err := nodeDrainState(db, nodeID)
	if err != nil {
		return fmt.Errorf("read drain state of node %s: %w", nodeID, err)
	}
	if outOfService(state) {
		return &outOfServiceError{NodeID: nodeID, State: state}
	}
	return nil
}

// writeOutOfService answers a maintenance refusal (this node's, or a peer's
// answer to a dispatched create) and reports whether err was one.
func writeOutOfService(w http.ResponseWriter, err error) bool {
	var local *outOfServiceError
	if errors.As(err, &local) {
		local.write(w)
		return true
	}
	var peer *peerRejection
	if errors.As(err, &peer) && peer.Code == nodeOutOfServiceCode {
		writeOutOfServiceRefusal(w, peer.Message)
		return true
	}
	return false
}

// refuseOutOfService answers the request when nodeID may not take new work
// (409, or 500 when its state cannot be read) and reports whether it did.
func refuseOutOfService(w http.ResponseWriter, db *sql.DB, nodeID, reported string) bool {
	err := nodeInService(db, nodeID, reported)
	if err == nil {
		return false
	}
	if !writeOutOfService(w, err) {
		writeInternalError(w, "failed to read node drain state", err)
	}
	return true
}

// withOwnDrainState marks this node's capacity with the maintenance state in
// its database; a peer's comes with the peer's own report.
func withOwnDrainState(db *sql.DB, caps []NodeCapacity) ([]NodeCapacity, error) {
	self := selfNodeID()
	i := slices.IndexFunc(caps, func(c NodeCapacity) bool { return c.NodeID == self })
	if db == nil || i < 0 {
		return caps, nil
	}
	state, err := nodeDrainState(db, self)
	if err != nil {
		return caps, fmt.Errorf("read drain state: %w", err)
	}
	if outOfService(state) {
		caps[i].DrainState = state
	}
	return caps, nil
}

// loggedOwnDrainState is withOwnDrainState for ranking and inventory views: a
// failed read is logged and the capacities stay as they are.
func loggedOwnDrainState(db *sql.DB, caps []NodeCapacity) []NodeCapacity {
	caps, err := withOwnDrainState(db, caps)
	if err != nil {
		log.Print(err)
	}
	return caps
}

// Drain transitions are compare-and-set, so the drain watcher and an activate
// never override each other.
const (
	sqlFinishNodeDrain = `UPDATE cluster_nodes SET drain_state = 'drained', updated_at = NOW()
		WHERE node_id = $1 AND drain_state = 'draining'`
	sqlActivateNode = `UPDATE cluster_nodes SET drain_state = 'active', updated_at = NOW()
		WHERE node_id = $1 AND drain_state IN ('draining', 'drained')`
)

// casNodeDrainState runs a transition and reports whether it applied.
func casNodeDrainState(db *sql.DB, stmt, nodeID string) (bool, error) {
	res, err := db.Exec(stmt, nodeID)
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

// drainPollInterval is how often the drain coordinator re-checks whether the
// node is empty. Exported (via struct field on newDrainCoordinatorForTest) so
// tests can shrink it.
const drainPollInterval = 5 * time.Second

// drainVM is one VM row relevant to a drain.
type drainVM struct {
	ID       string
	MemoryMB int64
	State    string
	// Job marks a running fabric job or work unit.
	Job bool
}

// blocksDrain reports whether the drain still waits on vm: a running job, or a
// guest that has not left (an unplaced one, marked 'migrating', included).
func (vm drainVM) blocksDrain() bool {
	return vm.Job || vm.State == "running" || vm.State == "stopped" || vm.State == "migrating"
}

// drainCandidate is a peer that may accept VMs, with the measured facts the
// placement rule consumes.
type drainCandidate struct {
	NodeID    string
	LinkBps   float64 // measured link throughput; <= 0 means unmeasured
	MemFreeMB int64   // guest memory the node can still reserve
}

// drainAssignment records that one VM should move to one peer.
type drainAssignment struct {
	VM         drainVM
	TargetNode string
}

// medianBWOrder returns candidates ordered median-link-bandwidth first, then
// alternating higher/lower ranks, with unmeasured links last. Rationale:
// queueing drain traffic median-first spreads a node's load across the middle
// of the link-quality band instead of piling every VM onto the single fastest
// link (failing-over outward covers both directions).
func medianBWOrder(candidates []drainCandidate) []drainCandidate {
	cs := make([]drainCandidate, len(candidates))
	copy(cs, candidates)
	sort.SliceStable(cs, func(i, j int) bool {
		bi, bj := cs[i].LinkBps, cs[j].LinkBps
		if bi <= 0 {
			return false // unmeasured links sort last
		}
		if bj <= 0 {
			return true
		}
		return bi < bj
	})
	n := len(cs)
	if n == 0 {
		return cs
	}
	out := make([]drainCandidate, 0, n)
	// Lower median first, then alternate higher/lower ranks until every
	// candidate (the unmeasured tail included) has been offered once.
	m := (n - 1) / 2
	up, down := m+1, m-1
	out = append(out, cs[m])
	for len(out) < n {
		if up < n {
			out = append(out, cs[up])
			up++
		}
		if len(out) < n && down >= 0 {
			out = append(out, cs[down])
			down--
		}
	}
	return out
}

// planDrain assigns each VM to the first median-ordered peer that can still
// hold it (reservations are summed so several VMs can share one peer). VMs
// with no fitting peer come back in unplaced.
func planDrain(vms []drainVM, candidates []drainCandidate) (assignments []drainAssignment, unplaced []drainVM) {
	ordered := medianBWOrder(candidates)
	for _, vm := range vms {
		placed := false
		for i := range ordered {
			if ordered[i].MemFreeMB >= vm.MemoryMB {
				assignments = append(assignments, drainAssignment{VM: vm, TargetNode: ordered[i].NodeID})
				ordered[i].MemFreeMB -= vm.MemoryMB
				placed = true
				break
			}
		}
		if !placed {
			unplaced = append(unplaced, vm)
		}
	}
	return assignments, unplaced
}

// drainCoordinator owns one drain's queueing and its final-state watcher.
type drainCoordinator struct {
	db          *sql.DB
	vmManager   *core_vm.VMManager
	storagePath string
	store       *transferStore
	// candidates lists placeable peers; overridable in tests (live path uses
	// nodeProfiles so only REACHABLE peers with real capacity are offered).
	candidates func(excludeNode string) []drainCandidate
	// pollInterval paces the completion watcher.
	pollInterval time.Duration
}

func newDrainCoordinator(db *sql.DB, vmManager *core_vm.VMManager, storagePath string, store *transferStore) *drainCoordinator {
	return &drainCoordinator{
		db:           db,
		vmManager:    vmManager,
		storagePath:  storagePath,
		store:        store,
		pollInterval: drainPollInterval,
		candidates:   migrationCandidatesFunc(vmManager, storagePath, db),
	}
}

// migrationCandidatesFunc builds the reachable-peer candidate list drain and
// healing migrations both place onto: nodeProfiles filtered to REACHABLE
// in-service peers other than excludeNode. Deliberately not
// allNodeCapacities/placeVM: their list starts with the local node, whose own
// MigrationPeers() entry is empty.
func migrationCandidatesFunc(vmManager *core_vm.VMManager, storagePath string, db *sql.DB) func(excludeNode string) []drainCandidate {
	return func(excludeNode string) []drainCandidate {
		var out []drainCandidate
		for _, n := range nodeProfiles(vmManager, storagePath, db) {
			if !n.Reachable || n.NodeID == excludeNode || outOfService(n.DrainState) {
				continue
			}
			// Live migration is same-architecture only: a KNOWN mismatch is
			// skipped (unknown arch stays a candidate; see migration_arch_gate.go).
			if archsIncompatible(runtime.GOARCH, n.Arch) {
				log.Printf("migration candidates: skipping %s (arch %s; this node is %s)",
					n.NodeID, normalizeArch(n.Arch), normalizeArch(runtime.GOARCH))
				continue
			}
			bps := 0.0
			if n.Link != nil && n.Link.Outbound != nil &&
				!n.Link.Outbound.Stale && n.Link.Outbound.ThroughputBps > 0 {
				bps = n.Link.Outbound.ThroughputBps
			}
			out = append(out, drainCandidate{
				NodeID:    n.NodeID,
				LinkBps:   bps,
				MemFreeMB: n.memAvailMB(),
			})
		}
		return out
	}
}

// --- DB helpers ------------------------------------------------------------

// nodeDrainState reads the current drain state; absent row = active.
func nodeDrainState(db *sql.DB, nodeID string) (string, error) {
	var state string
	err := db.QueryRow(`SELECT drain_state FROM cluster_nodes WHERE node_id = $1`, nodeID).Scan(&state)
	if err == sql.ErrNoRows {
		return nodeDrainActive, nil
	}
	return state, err
}

// setNodeDrainState upserts the lifecycle row.
func setNodeDrainState(db *sql.DB, nodeID, state string) error {
	_, err := db.Exec(`INSERT INTO cluster_nodes (node_id, drain_state) VALUES ($1, $2)
		ON CONFLICT (node_id) DO UPDATE SET drain_state = EXCLUDED.drain_state, updated_at = NOW()`,
		nodeID, state)
	return err
}

// nodeVMs lists the VMs nodeID holds: every vms row but the finished jobs,
// which are only the record of completed work.
func (c *drainCoordinator) nodeVMs(nodeID string) ([]drainVM, error) {
	rows, err := c.db.Query(`SELECT id, memory_mb, state FROM vms WHERE node_id = $1`, nodeID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make([]drainVM, 0)
	for rows.Next() {
		var vm drainVM
		if err := rows.Scan(&vm.ID, &vm.MemoryMB, &vm.State); err != nil {
			return nil, err
		}
		isJob, running := jobProcess(c.vmManager, vm.ID)
		if isJob && !running {
			continue
		}
		vm.Job = isJob
		out = append(out, vm)
	}
	return out, rows.Err()
}

// runningJobs counts the jobs among vms.
func runningJobs(vms []drainVM) (n int) {
	for _, vm := range vms {
		if vm.Job {
			n++
		}
	}
	return n
}

// jobProcess reports whether vmID is a job VM (a fabric job or work unit run by
// the process driver) and whether its process is running. It reads the driver's
// files, which outlive an api-server restart; job VMs are not re-adopted into
// the manager.
func jobProcess(vmManager *core_vm.VMManager, vmID string) (isJob, running bool) {
	if vmManager == nil {
		return false, false
	}
	driver, err := vmManager.GetDriverForConfig(core_vm.VMConfig{Type: core_vm.VMTypeProcess})
	if err != nil {
		return false, false
	}
	state, err := driver.GetStatus(context.Background(), vmID)
	if err != nil {
		return false, false // no such process VM
	}
	return true, state == core_vm.StateRunning
}

// jobStartMu orders job starts against a drain: a start holds it shared from
// its maintenance check to the spawn, a drain holds it exclusively while it
// marks the node draining. So a drain sees every job started before it, and
// none starts afterwards: a job it finds not running stays that way.
var jobStartMu sync.RWMutex

// startNodeVM is VMManager.StartVM, refused for a job while this node is in
// maintenance.
func startNodeVM(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, vmID string) error {
	if isJob, _ := jobProcess(vmManager, vmID); isJob {
		jobStartMu.RLock()
		defer jobStartMu.RUnlock()
		if err := nodeInService(db, selfNodeID(), ""); err != nil {
			return err
		}
	}
	return vmManager.StartVM(ctx, vmID)
}

// markVMMigrating flags an unplaced VM so operators (and a retry) can see it
// needs a home.
func markVMMigrating(db *sql.DB, vmID string) error {
	_, err := db.Exec(sqlMarkVMMigrating, vmID)
	return err
}

// --- queueing + completion -------------------------------------------------

// transferStoreFor returns the store the coordinator admits into.
func (c *drainCoordinator) transferStoreFor() *transferStore {
	if c.store != nil {
		return c.store
	}
	return transfers
}

// transferInFlightFor returns true when a queued/running transfer already
// moves this VM — re-admitting a duplicate is a no-op, not an error.
func transferInFlightFor(store *transferStore, vmID string) bool {
	for _, t := range store.list() {
		if t.VMID == vmID && (t.Status == transferQueued || t.Status == transferRunning) {
			return true
		}
	}
	return false
}

// queueMigrationTransfer admits one migration transfer for vmID to target,
// shared by node drain and VM healing. Mirrors the /transfers route's
// guards that don't need an HTTP request (peer holds a real addr; VM exists
// on this node); a VM with an in-flight transfer already moving it is a
// no-op duplicate (errDrainDuplicate), not a second admission.
func queueMigrationTransfer(store *transferStore, vmManager *core_vm.VMManager, vmID string, memoryMB int64, targetNode, reason string) (string, error) {
	if transferInFlightFor(store, vmID) {
		return "", errDrainDuplicate
	}
	if _, err := vmManager.GetVM(vmID); err != nil {
		return "", fmt.Errorf("vm %s not managed by this node: %w", vmID, err)
	}
	targetAddr := vmManager.MigrationPeers()[targetNode]
	if targetAddr == "" {
		return "", fmt.Errorf("target node %q is not a registered peer", targetNode)
	}
	// Same-architecture gate: drain/healing candidate selection already skips
	// incompatible peers; this refuses a direct caller that names one.
	if _, mismatch := checkMigrationArch(vmManager.MigrationPeers(), targetNode, targetAddr); mismatch != nil {
		return "", mismatch
	}
	bytesEst := memoryMB << 20
	if bytesEst <= 0 {
		bytesEst = 1 << 20
	}
	t := &fabricTransfer{
		ID:             uuid.NewString(),
		Kind:           "migration",
		VMID:           vmID,
		TargetNode:     targetNode,
		BytesEstimated: bytesEst,
		CreatedAt:      time.Now().UTC(),
		Decision:       transferDecisionInputs{Reason: reason},
	}
	store.admit(t)
	snapshot, _ := store.get(t.ID)
	return snapshot.ID, nil
}

// drainTransferReason records why a drain queued a move; activate cancels the
// queued ones by it.
func drainTransferReason(nodeID string) string {
	return fmt.Sprintf("node drain of %s — target auto-picked by median-bandwidth placement", nodeID)
}

// queueDrainTransfer admits one migration transfer for a drained VM: the
// node-drain caller of queueMigrationTransfer.
func (c *drainCoordinator) queueDrainTransfer(vm drainVM, targetNode string) (string, error) {
	return queueMigrationTransfer(c.transferStoreFor(), c.vmManager, vm.ID, vm.MemoryMB, targetNode, drainTransferReason(selfNodeID()))
}

var errDrainDuplicate = fmt.Errorf("transfer already in flight for this vm")

// settle performs ONE completion check and reports whether watching is over:
// no VM blocks the drain and the row went draining -> drained, or the row left
// 'draining' meanwhile (an activate), which settle never overrides. The watcher
// loops on this; tests call it directly so the final transition is observable
// synchronously.
func (c *drainCoordinator) settle(nodeID string) (bool, error) {
	vms, err := c.nodeVMs(nodeID)
	if err != nil {
		return false, err
	}
	if slices.ContainsFunc(vms, drainVM.blocksDrain) {
		state, err := nodeDrainState(c.db, nodeID)
		if err != nil {
			return false, err
		}
		return state != nodeDrainDraining, nil
	}
	if _, err := casNodeDrainState(c.db, sqlFinishNodeDrain, nodeID); err != nil {
		return false, err
	}
	return true, nil
}

// watch polls until the drain is over or the server shuts down. It logs and
// stops on a DB error instead of spinning.
func (c *drainCoordinator) watch(ctx context.Context, nodeID string) {
	for {
		// Wait BEFORE checking: a just-queued drain always has VMs on the
		// node; settle-first would just burn a query per poll cycle.
		select {
		case <-ctx.Done():
			return
		case <-time.After(c.pollInterval):
		}
		done, err := c.settle(nodeID)
		if err != nil {
			log.Printf("drain watcher for %s: settle failed: %v (stopping watcher; state stays draining)", nodeID, err)
			return
		}
		if done {
			log.Printf("drain of node %s is over", logSafe(nodeID))
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(c.pollInterval):
		}
	}
}

// --- HTTP surface ----------------------------------------------------------

// registerNodeAdminRoutes wires the node-lifecycle endpoints: the authed ones,
// admin/super-admin only (a drain moves every tenant's VMs off a node), and the
// node-to-node side a peer's requests arrive on.
//
//	GET  /nodes/{id}           node detail: drain_state + vm_count
//	POST /nodes/{id}/drain     begin draining the node
//	POST /nodes/{id}/activate  return it to service
func registerNodeAdminRoutes(root, apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	coord := newDrainCoordinator(db, vmManager, storagePath, nil)
	registerNodeAdminRoutesWithCoordinator(apiRouter, coord)
	registerNodeInternalRoutes(root, coord)
}

// registerNodeAdminRoutesWithCoordinator wires the handlers against a specific
// coordinator — the seam tests use to inject placeable candidates and a
// stubbed transfer store.
func registerNodeAdminRoutesWithCoordinator(apiRouter *mux.Router, coord *drainCoordinator) {
	nodes := apiRouter.NewRoute().Subrouter()
	nodes.Use(requireAnyRoleMiddleware("admin", "super-admin"))
	nodes.HandleFunc("/nodes/{id}", coord.ownOrPeer("", coord.serveStatus)).Methods(http.MethodGet)
	nodes.HandleFunc("/nodes/{id}/drain", coord.ownOrPeer("drain", coord.serveDrain)).Methods(http.MethodPost)
	nodes.HandleFunc("/nodes/{id}/activate", coord.ownOrPeer("activate", coord.serveActivate)).Methods(http.MethodPost)
}

// registerNodeInternalRoutes wires the node-to-node side: a peer asks this node
// about itself, or tells it to drain or return to service.
func registerNodeInternalRoutes(root *mux.Router, coord *drainCoordinator) {
	own := func(serve func(http.ResponseWriter)) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if !internalSecretOK(r) {
				writeJSONError(w, http.StatusForbidden, "forbidden")
				return
			}
			// A stale or mistyped peer entry must not act on the wrong node.
			if nodeID := mux.Vars(r)["id"]; nodeID != selfNodeID() {
				writeJSONError(w, http.StatusConflict,
					fmt.Sprintf("this node is %q, not %q; check the peer registry", selfNodeID(), nodeID))
				return
			}
			serve(w)
		}
	}
	root.HandleFunc("/internal/nodes/{id}", own(coord.serveStatus)).Methods(http.MethodGet)
	root.HandleFunc("/internal/nodes/{id}/drain", own(coord.serveDrain)).Methods(http.MethodPost)
	root.HandleFunc("/internal/nodes/{id}/activate", own(coord.serveActivate)).Methods(http.MethodPost)
}

// ownOrPeer answers a request about this node with serve, and one about a peer
// with that peer's own answer.
func (c *drainCoordinator) ownOrPeer(action string, serve func(http.ResponseWriter)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if nodeID := mux.Vars(r)["id"]; nodeID != selfNodeID() {
			c.forwardToPeer(w, r, nodeID, action)
			return
		}
		serve(w)
	}
}

// Budgets for a peer's answer about itself: a status read, and a drain or
// activate (a drain probes candidates and queues every VM before answering).
const (
	peerNodeStatusTimeout = 5 * time.Second
	peerNodeActionTimeout = 30 * time.Second
)

// forwardToPeer answers a request about peer nodeID with that peer's answer to
// /internal/nodes/{id}[/action]. Its VMs and drain state exist only there, so a
// peer that cannot be asked is a 409, never this node's guess.
func (c *drainCoordinator) forwardToPeer(w http.ResponseWriter, r *http.Request, nodeID, action string) {
	var addr string
	if c.vmManager != nil {
		addr = c.vmManager.MigrationPeers()[nodeID]
	}
	if addr == "" {
		writeJSONError(w, http.StatusNotFound, "node not found")
		return
	}
	method, path, timeout := http.MethodGet, "/internal/nodes/"+url.PathEscape(nodeID), peerNodeStatusTimeout
	if action != "" {
		method, path, timeout = http.MethodPost, path+"/"+action, peerNodeActionTimeout
		extendWriteDeadline(w, timeout)
		// Its state may change: placement must ask it again.
		defer peerCapacities.forget(nodeID)
	}
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, method, netutil.PeerURL(addr, path), nil)
	if err != nil {
		writeInternalError(w, "failed to build the node request", err)
		return
	}
	if err := setNodeCredential(req, nodeID); err != nil {
		writeJSONError(w, http.StatusConflict, fmt.Sprintf("%v; manage node %q from its own API", err, nodeID))
		return
	}
	var body []byte
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err == nil {
		defer resp.Body.Close()
		body, err = io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	}
	if err != nil {
		log.Printf("node %s maintenance request failed: %s", logSafe(nodeID), logSafe(err.Error()))
		writeJSONError(w, http.StatusConflict, fmt.Sprintf(
			"node %q did not answer; its VMs and maintenance state are recorded on it, so retry when it is reachable", nodeID))
		return
	}
	switch status := resp.StatusCode; {
	case status/100 == 2:
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = w.Write(body)
	case status == http.StatusForbidden:
		writeJSONError(w, http.StatusConflict, fmt.Sprintf("node %q refused this node's peer credential", nodeID))
	case status == http.StatusNotFound:
		writeJSONError(w, http.StatusConflict, fmt.Sprintf("node %q does not serve remote maintenance; upgrade it or use its own API", nodeID))
	default:
		var answer struct {
			Error string `json:"error"`
		}
		_ = json.Unmarshal(body, &answer)
		message := sanitizePeerText(answer.Error)
		if message == "" {
			message = fmt.Sprintf("node %q answered %d", nodeID, status)
		}
		if status >= http.StatusInternalServerError && status != http.StatusServiceUnavailable {
			status = http.StatusBadGateway
		}
		writeJSONError(w, status, message)
	}
}

// serveStatus answers this node's drain state and VM count.
func (c *drainCoordinator) serveStatus(w http.ResponseWriter) {
	nodeID := selfNodeID()
	state, err := nodeDrainState(c.db, nodeID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to query node drain state")
		return
	}
	vms, err := c.nodeVMs(nodeID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to count node VMs")
		return
	}
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"node_id":      nodeID,
		"drain_state":  state,
		"vm_count":     len(vms),
		"jobs_running": runningJobs(vms),
	})
}

// serveDrain starts draining this node.
func (c *drainCoordinator) serveDrain(w http.ResponseWriter) {
	nodeID := selfNodeID()
	state, err := nodeDrainState(c.db, nodeID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to query node drain state")
		return
	}
	if state == nodeDrainDraining {
		writeJSONError(w, http.StatusConflict, "node is already draining")
		return
	}
	jobStartMu.Lock()
	err = setNodeDrainState(c.db, nodeID, nodeDrainDraining)
	jobStartMu.Unlock()
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to mark node draining")
		return
	}

	vms, err := c.nodeVMs(nodeID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to list node VMs")
		return
	}
	// Running and stopped guests move; running jobs are waited for.
	jobs := runningJobs(vms)
	guests := slices.DeleteFunc(vms, func(vm drainVM) bool {
		return vm.Job || (vm.State != "running" && vm.State != "stopped")
	})
	if len(guests) == 0 && jobs == 0 {
		// Nothing to move or wait for: the drain is already finished.
		if _, err := casNodeDrainState(c.db, sqlFinishNodeDrain, nodeID); err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to mark node drained")
			return
		}
		writeJSON(w, http.StatusAccepted, map[string]interface{}{
			"node_id":         nodeID,
			"drain_state":     nodeDrainDrained,
			"migration_ids":   []string{},
			"vms_total":       0,
			"vms_queued":      0,
			"vms_unplaced":    0,
			"vms_duplicating": 0,
			"jobs_running":    0,
		})
		return
	}

	var assignments []drainAssignment
	var unplaced []drainVM
	if len(guests) > 0 {
		assignments, unplaced = planDrain(guests, c.candidates(nodeID))
		if len(assignments) == 0 {
			// No peer could take ANY VM: the drain fails; roll the state back
			// so the node is not stuck 'draining' forever and a retry is legal.
			_ = setNodeDrainState(c.db, nodeID, state)
			writeJSONError(w, http.StatusServiceUnavailable,
				fmt.Sprintf("drain failed: no peer had capacity for any of the %d VMs on this node (peers in maintenance are excluded, as are peers of a different CPU architecture: live migration is same-architecture only)", len(guests)))
			return
		}
	}

	migrationIDs := make([]string, 0, len(assignments))
	duplicates := 0
	for _, a := range assignments {
		id, qerr := c.queueDrainTransfer(a.VM, a.TargetNode)
		if qerr == errDrainDuplicate {
			duplicates++
			continue
		}
		if qerr != nil {
			log.Printf("drain %s: failed to queue vm %s -> %s: %v", logSafe(nodeID), a.VM.ID, a.TargetNode, qerr)
			unplaced = append(unplaced, a.VM)
			continue
		}
		migrationIDs = append(migrationIDs, id)
	}

	// Unplaced VMs are parked in 'migrating' (not an error for the drain):
	// the watcher keeps them visible until they leave.
	for _, vm := range unplaced {
		if err := markVMMigrating(c.db, vm.ID); err != nil {
			// Honest failure: the marker could not be persisted, so the
			// watcher (which counts 'migrating' rows too) would finish the
			// drain while this VM still sits on the node. Fail instead.
			_ = setNodeDrainState(c.db, nodeID, state)
			writeJSONError(w, http.StatusInternalServerError,
				fmt.Sprintf("failed to mark unplaced vm %s migrating; drain aborted", vm.ID))
			return
		}
	}

	// Background ctx, not the request's: it is canceled when the handler
	// returns, which would kill the watcher.
	go c.watch(context.Background(), nodeID)

	writeJSON(w, http.StatusAccepted, map[string]interface{}{
		"node_id":         nodeID,
		"drain_state":     nodeDrainDraining,
		"migration_ids":   migrationIDs,
		"vms_total":       len(guests),
		"vms_queued":      len(migrationIDs),
		"vms_unplaced":    len(unplaced),
		"vms_duplicating": duplicates,
		"jobs_running":    jobs,
	})
}

// serveActivate returns this node to service.
func (c *drainCoordinator) serveActivate(w http.ResponseWriter) {
	nodeID := selfNodeID()
	activated, err := casNodeDrainState(c.db, sqlActivateNode, nodeID)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to return node to service")
		return
	}
	if !activated {
		writeJSONError(w, http.StatusConflict, "node is not draining or drained")
		return
	}
	cancelled, restored := c.abandonDrain(nodeID)
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"node_id":              nodeID,
		"drain_state":          nodeDrainActive,
		"migrations_cancelled": cancelled,
		"vms_restored":         restored,
	})
}

// abandonDrain undoes what a drain of this node left behind: its queued moves
// are cancelled (a running one finishes) and VMs it parked as 'migrating' get
// their live state back.
func (c *drainCoordinator) abandonDrain(nodeID string) (cancelled, restored int) {
	store := c.transferStoreFor()
	reason := drainTransferReason(nodeID)
	cancelled = store.cancelQueued(func(t *fabricTransfer) bool { return t.Decision.Reason == reason },
		"cancelled: the node was returned to service")
	restored, err := restoreParkedVMs(c.db, c.vmManager, store, nodeID)
	if err != nil {
		log.Printf("activate %s: restore parked VMs: %v", logSafe(nodeID), err)
	}
	return cancelled, restored
}

// restoreParkedVMs gives every VM of nodeID that is marked 'migrating' while no
// transfer moves it the state the manager holds for it.
func restoreParkedVMs(db *sql.DB, vmManager *core_vm.VMManager, store *transferStore, nodeID string) (int, error) {
	rows, err := db.Query(`SELECT id FROM vms WHERE node_id = $1 AND state = 'migrating'`, nodeID)
	if err != nil {
		return 0, err
	}
	defer rows.Close()
	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return 0, err
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return 0, err
	}
	restored := 0
	for _, id := range ids {
		state := parkedVMState(vmManager, id)
		if state == "migrating" || transferInFlightFor(store, id) {
			continue
		}
		if _, err := db.Exec(`UPDATE vms SET state = $2, updated_at = NOW() WHERE id = $1 AND state = 'migrating'`,
			id, state); err != nil {
			return restored, err
		}
		restored++
	}
	return restored, nil
}

// parkedVMState is the manager's state of a parked VM in the vm_state enum.
func parkedVMState(vmManager *core_vm.VMManager, id string) string {
	switch state := liveVMState(vmManager, id, "stopped"); core_vm.State(state) {
	case core_vm.StateRunning, core_vm.StatePaused, core_vm.StateMigrating:
		return state
	case core_vm.StateFailed:
		return "error"
	default:
		return "stopped"
	}
}

// sqlMarkVMMigrating flags a drained VM's row while its transfer runs.
const sqlMarkVMMigrating = `UPDATE vms SET state = 'migrating', updated_at = NOW() WHERE id = $1`
