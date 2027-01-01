package main

// Fabric compute jobs (P2/G2) — the thinnest surface that reuses the existing
// cluster-dispatch path end to end. A fabric job IS a Process VM: submit →
// placement (bandwidth/locality cost) → create + start on the chosen node
// (local createVMLocal or the /internal/vms/create dispatch RPC) → status and
// logs read back from the VM the Process driver runs.
//
// No second executor exists: dispatch, placement, VM lifecycle, process
// supervision, stdout/stderr capture and restart re-adoption are all the
// already-verified VM paths. This file adds only the job record + HTTP surface
// and the placement decision.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// trustedOperatorHeader is the opt-in marker a client sends when it intends the
// workload to run as a native process in the api-server's account.
//
// It is NOT an authorization control and it is NOT a sandbox. The
// authorization is workUnitAdmin (the caller's role must be admin/super-admin),
// which is checked separately and is what actually decides access. This header
// only records the caller's INTENT, so that an operator can tell a
// trusted-operator submission apart from any future sandboxed path, and so that
// a client which does not understand the non-sandboxed trust boundary cannot
// silently start native commands by accident.
//
// Because the header is client-supplied it carries no security weight on its
// own: a caller who can authenticate as an admin could send it anyway. That is
// inherent to the documented non-sandboxed trust boundary — the workload runs
// unsandboxed as the api-server's account either way.
const trustedOperatorHeader = "X-NovaCron-Trusted-Operator"

// requireTrustedOperator rejects a request that did not explicitly opt into
// trusted-operator execution. It is applied AFTER the admin-role check, so a
// non-admin still gets 403 for the reason that actually matters (their role),
// and only an admin who also forgot the header sees this message.
func requireTrustedOperator(w http.ResponseWriter, r *http.Request) bool {
	if strings.TrimSpace(r.Header.Get(trustedOperatorHeader)) != "" {
		return true
	}
	writeJSONError(w, http.StatusBadRequest,
		"this route runs the workload as a native process in the api-server's account (no sandbox); "+
			"send "+trustedOperatorHeader+" to opt in")
	return false
}

// jobStatus* mirror the VM lifecycle as a job outcome. "pending" covers the
// window between create and start; the VM state then drives everything.
const (
	jobStatusPending   = "pending"
	jobStatusRunning   = "running"
	jobStatusCompleted = "completed"
	jobStatusFailed    = "failed"
	jobStatusCancelled = "cancelled"
	jobStatusQueued    = "queued"
)

// fabricJob is the persisted record mapping a job to its executor VM + node.
type fabricJob struct {
	ID        string    `json:"job_id"`
	Name      string    `json:"name,omitempty"`
	VMID      string    `json:"vm_id"`
	NodeID    string    `json:"node_id"`
	Command   string    `json:"command"`
	Status    string    `json:"status"`
	Error     string    `json:"error,omitempty"`
	PlacedBy  string    `json:"placed_by,omitempty"`
	CreatedAt time.Time `json:"created_at"`
	// StatusStale is set by listFabricJobs when the job's node was not asked
	// (known down, unregistered, failing or past the list's budget): Status
	// is then the stored one.
	StatusStale bool `json:"status_stale,omitempty"`
}

// fabricJobSpec is the submit payload.
type fabricJobSpec struct {
	Name         string            `json:"name,omitempty"`
	Command      string            `json:"command"`
	Args         []string          `json:"args,omitempty"`
	Env          map[string]string `json:"env,omitempty"`
	NodeID       string            `json:"node_id,omitempty"` // pin to a node
	BytesToMove  int               `json:"bytes_to_move,omitempty"`
	MemoryMB     int               `json:"memory_mb,omitempty"`
	VCPUs        int               `json:"vcpus,omitempty"`
	InputsNodeID string            `json:"inputs_node_id,omitempty"` // where the data already is
}

// placementDecision is the observable result of the placement cost — exposed on
// submit so the user can see WHY a node was chosen (G2: "the node the placement
// cost picks").
type placementDecision struct {
	Decision      string  `json:"decision"` // pinned | locality | cost | local-only | default
	CostEstimateS float64 `json:"cost_estimate_s,omitempty"`
	Reason        string  `json:"reason"`
}

// registerFabricJobRoutes wires the fabric job API on the authed /api router.
func registerFabricJobRoutes(apiRouter *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	apiRouter.HandleFunc("/compute/jobs", func(w http.ResponseWriter, r *http.Request) {
		if !workUnitAdmin(r.Context()) {
			writeJSONError(w, http.StatusForbidden, "job submission is restricted to admins")
			return
		}
		if !requireTrustedOperator(w, r) {
			return
		}
		var spec fabricJobSpec
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&spec); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid request body")
			return
		}
		spec.Command = strings.TrimSpace(spec.Command)
		if spec.Command == "" {
			writeJSONError(w, http.StatusBadRequest, "command is required")
			return
		}
		job, decision, err := submitFabricJob(r.Context(), db, vmManager, storagePath, spec)
		if err != nil {
			// No-fit and an unreachable pin are the caller's to act on;
			// anything else carries peer or driver detail and stays in the log.
			if errors.Is(err, errNoNodeFits) || errors.Is(err, errPinnedNodeUnreachable) {
				writeJSONError(w, http.StatusServiceUnavailable, err.Error())
				return
			}
			if writeOutOfService(w, err) {
				return
			}
			writeInternalError(w, "job could not be started", err)
			return
		}
		writeJSON(w, http.StatusCreated, map[string]interface{}{
			"job_id": job.ID, "vm_id": job.VMID, "node_id": job.NodeID,
			"status": job.Status, "placement": decision,
		})
	}).Methods(http.MethodPost)

	apiRouter.HandleFunc("/compute/jobs", func(w http.ResponseWriter, r *http.Request) {
		// Tenancy: fabric_jobs persists the submitter's organization so the
		// executing VM may live on a different node/database.
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		jobs, err := listFabricJobs(r.Context(), db, vmManager, scopeOrg, isAdmin)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, err.Error())
			return
		}
		out := make([]map[string]interface{}, 0, len(jobs))
		for i := range jobs {
			j := &jobs[i]
			item := map[string]interface{}{
				"job_id": j.ID, "name": j.Name, "command": j.Command,
				"status":  j.Status,
				"node_id": j.NodeID, "vm_id": j.VMID,
				"created_at": j.CreatedAt.UTC().Format(time.RFC3339),
				"error":      j.Error,
				"placed_by":  j.PlacedBy,
			}
			if j.StatusStale {
				item["status_stale"] = true
			}
			out = append(out, item)
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"jobs": out})
	}).Methods(http.MethodGet)

	apiRouter.HandleFunc("/compute/jobs/{id}", func(w http.ResponseWriter, r *http.Request) {
		job, jobOrg, err := getFabricJob(r.Context(), db, mux.Vars(r)["id"])
		if err != nil {
			writeJSONError(w, http.StatusNotFound, "job not found")
			return
		}
		// Tenancy: a job is visible only within the organization recorded at
		// submission, regardless of which node hosts its executor VM.
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		if !isAdmin && !orgVisible(scopeOrg, jobOrg) {
			writeJSONError(w, http.StatusNotFound, "job not found")
			return
		}
		status := liveJobStatus(vmManager, job)
		payload := map[string]interface{}{
			"job_id": job.ID, "name": job.Name, "command": job.Command,
			"status": status, "node_id": job.NodeID, "vm_id": job.VMID,
			"created_at": job.CreatedAt.UTC().Format(time.RFC3339),
			"error":      job.Error,
			"placed_by":  job.PlacedBy,
		}
		if reason := jobExitReason(vmManager, job.NodeID, job.VMID); reason != "" {
			payload["exit_reason"] = reason
		}
		// Logs exist only where the process runs: locally when the job's node
		// is this node; a peer's logs are fetched through its own API surface.
		if job.NodeID == selfNodeID() || job.NodeID == "" {
			payload["logs"] = processLogTails(storagePath, job.VMID)
		} else if addr := vmManager.MigrationPeers()[job.NodeID]; addr != "" {
			if remote, err := fetchRemoteJobLogs(job.NodeID, addr, job.VMID); err == nil {
				payload["logs"] = remote
			} else {
				payload["logs"] = map[string]string{"stdout": "", "stderr": ""}
				payload["logs_error"] = err.Error()
			}
		}
		writeJSON(w, http.StatusOK, payload)
	}).Methods(http.MethodGet)

	apiRouter.HandleFunc("/compute/jobs/{id}/cancel", func(w http.ResponseWriter, r *http.Request) {
		job, jobOrg, err := getFabricJob(r.Context(), db, mux.Vars(r)["id"])
		if err != nil {
			writeJSONError(w, http.StatusNotFound, "job not found")
			return
		}
		// Tenancy: cancellation is scoped to the job's submitter organization.
		scopeOrg, isAdmin, _ := requireOrgScope(r.Context(), nil, "")
		if !isAdmin && !orgVisible(scopeOrg, jobOrg) {
			writeJSONError(w, http.StatusNotFound, "job not found")
			return
		}
		var cancelErr error
		if job.NodeID == selfNodeID() || job.NodeID == "" {
			cancelErr = vmManager.StopVM(r.Context(), job.VMID)
		} else if addr := vmManager.MigrationPeers()[job.NodeID]; addr != "" {
			cancelErr = cancelRemoteJob(job.NodeID, addr, job.VMID)
		} else {
			cancelErr = fmt.Errorf("job's node %q is not registered", job.NodeID)
		}
		if cancelErr != nil {
			log.Printf("fabric: cancel of job %s failed: %s", logSafe(job.ID), logSafe(cancelErr.Error()))
			writeJSON(w, http.StatusBadGateway, map[string]interface{}{
				"cancelled": false, "status": "failed-to-cancel", "error": "the job's node could not stop it; try again",
			})
			return
		}
		if db != nil {
			_, _ = db.ExecContext(r.Context(),
				sqlSetFabricJobStatus,
				jobStatusCancelled, job.ID)
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"cancelled": true, "status": jobStatusCancelled})
	}).Methods(http.MethodPost)
}

var (
	errNoNodeFits            = errors.New("no node in the fabric can fit the job")
	errPinnedNodeUnreachable = errors.New("pinned node is not reachable")
)

// submitFabricJob places and starts one job, returning the persisted record and
// the placement decision that chose its node.
func submitFabricJob(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, storagePath string, spec fabricJobSpec) (*fabricJob, *placementDecision, error) {
	jobID := uuid.NewString()
	spec.MemoryMB = clampJobMemory(spec.MemoryMB)
	jobVCPUs := spec.VCPUs
	if jobVCPUs <= 0 {
		jobVCPUs = 1
	}

	node, decision, err := placeFabricJob(db, vmManager, storagePath, spec)
	if err != nil {
		return nil, nil, err
	}

	// The job's VM is created with the Process driver (Command non-empty), on
	// the selected node: local create, or dispatch RPC to the peer. The
	// submitting identity's org (requireAuth's organization_id context value --
	// this is called with r.Context()) rides with the VM either way, so the
	// job_seconds/vcpu_seconds metered off it attribute to the org that
	// submitted the work instead of falling back to the default org.
	submitterOrg, _ := ctx.Value("organization_id").(string)
	createSpec := clusterCreateSpec{
		Name:     fabricJobName(spec, jobID),
		MemoryMB: spec.MemoryMB,
		VCPUs:    jobVCPUs,
		Command:  spec.Command,
		Args:     spec.Args,
		Env:      spec.Env,
		Tags:     map[string]interface{}{"fabric_job_id": jobID},

		OrganizationID: orgLabelForVM(submitterOrg),
	}

	vmID, err := createAndStartJobVM(ctx, db, vmManager, node, createSpec)
	if err != nil {
		return nil, nil, err
	}

	job := &fabricJob{
		ID: jobID, Name: spec.Name, VMID: vmID, NodeID: node.NodeID,
		Command: spec.Command, Status: jobStatusRunning,
		PlacedBy: decision.Decision, CreatedAt: time.Now().UTC(),
	}
	if db != nil {
		if _, err := db.ExecContext(ctx, sqlInsertFabricJob, job.ID, job.VMID, job.NodeID, job.Command, job.Name, job.Status, job.PlacedBy, orgLabelForVM(submitterOrg)); err != nil {
			// Created and started, but not recorded: stop it so no untracked
			// process keeps running, and surface the failure.
			if node.NodeID == selfNodeID() {
				_ = vmManager.StopVM(context.Background(), vmID)
			} else {
				_ = cancelRemoteJob(node.NodeID, node.Addr, vmID)
			}
			return nil, nil, fmt.Errorf("failed to persist job record: %w", err)
		}
	}
	return job, decision, nil
}

// createAndStartJobVM creates and starts the Process-driver VM for a job on the
// placed node and rolls back an orphan when the start fails. It is shared by
// plain fabric jobs and work units so both keep one dispatch path.
func createAndStartJobVM(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, node NodeCapacity, createSpec clusterCreateSpec) (string, error) {
	local := node.Addr == "" || node.NodeID == selfNodeID()
	var vmID string
	if local {
		var state string
		var err error
		vmID, state, err = createVMLocal(ctx, db, vmManager, createSpec)
		if err != nil {
			return "", fmt.Errorf("failed to create job VM locally: %w", err)
		}
		_ = state
		if err := startNodeVM(ctx, db, vmManager, vmID); err != nil {
			// Roll back the orphaned VM so a failed start leaves no debris.
			_ = vmManager.DeleteVM(context.Background(), vmID)
			if db != nil {
				_, _ = db.ExecContext(ctx, `DELETE FROM vms WHERE id = $1`, vmID)
			}
			return "", fmt.Errorf("failed to start job VM: %w", err)
		}
		return vmID, nil
	}
	// As (not the cluster-secret-only wrapper): the job lands on a KNOWN node,
	// and that peer's gate expects its own credential.
	out, err := dispatchCreateToPeerAs(node.NodeID, node.Addr, createSpec)
	if err != nil {
		return "", fmt.Errorf("failed to dispatch job to %s: %w", node.NodeID, err)
	}
	vmID, _ = out["id"].(string)
	if vmID == "" {
		return "", fmt.Errorf("peer %s returned no VM id for the job", node.NodeID)
	}
	if err := startRemoteJob(node.NodeID, node.Addr, vmID); err != nil {
		_ = deleteRemoteJob(node.NodeID, node.Addr, vmID)
		return "", fmt.Errorf("failed to start job on %s: %w", node.NodeID, err)
	}
	return vmID, nil
}

// rollbackJobVM removes an executor VM whose job record could not be persisted,
// so a failed bookkeeping write never leaves an untracked process running.
func rollbackJobVM(node NodeCapacity, vmManager *core_vm.VMManager, vmID string) {
	if node.Addr == "" || node.NodeID == selfNodeID() {
		_ = vmManager.StopVM(context.Background(), vmID)
		return
	}
	_ = cancelRemoteJob(node.NodeID, node.Addr, vmID)
}

// placeFabricJob picks the execution node. Order of precedence:
//  1. explicit pin (node_id) — data-locality floor: the caller knows where the
//     work must run; an unreachable pin is an error, never a silent move.
//  2. inputs_node_id — the node that already holds the inputs, unless its
//     link/locality cost is worse than running elsewhere AND bytes_to_move
//     makes the transfer dominate (see estimatedMoveCostS).
//  3. cost-optimal: min estimated transfer time over reachable nodes that fit.
//  4. single reachable node → it (default).
func placeFabricJob(db *sql.DB, vmManager *core_vm.VMManager, storagePath string, spec fabricJobSpec) (NodeCapacity, *placementDecision, error) {
	nodes := nodeProfiles(vmManager, storagePath, db)
	byID := make(map[string]nodeProfile, len(nodes))
	for _, n := range nodes {
		byID[n.NodeID] = n
	}

	if pin := strings.TrimSpace(spec.NodeID); pin != "" {
		n, ok := byID[pin]
		if !ok || !n.Reachable {
			return NodeCapacity{}, nil, fmt.Errorf("%w: %q", errPinnedNodeUnreachable, pin)
		}
		if err := nodeInService(db, pin, n.DrainState); err != nil {
			return NodeCapacity{}, nil, err
		}
		return n.NodeCapacity, &placementDecision{
			Decision: "pinned",
			Reason:   fmt.Sprintf("node %s pinned by caller", pin),
		}, nil
	}

	if src := strings.TrimSpace(spec.InputsNodeID); src != "" {
		if n, ok := byID[src]; ok && n.Reachable && !outOfService(n.DrainState) && n.memAvailMB() >= int64(spec.MemoryMB) {
			return n.NodeCapacity, &placementDecision{
				Decision: "locality",
				Reason:   fmt.Sprintf("inputs live on %s; running there moves zero bytes", src),
			}, nil
		}
	}

	memMB := int64(spec.MemoryMB)
	candidates := make([]nodeProfile, 0, len(nodes))
	for _, n := range nodes {
		if n.Reachable && !outOfService(n.DrainState) && n.MemTotalMB > 0 && n.memAvailMB() >= memMB {
			candidates = append(candidates, n)
		}
	}
	if len(candidates) == 0 {
		return NodeCapacity{}, nil, errNoNodeFits
	}
	if len(candidates) == 1 {
		c := candidates[0]
		return c.NodeCapacity, &placementDecision{
			Decision: "default",
			Reason:   fmt.Sprintf("only reachable node with capacity: %s", c.NodeID),
		}, nil
	}

	// Cost-optimal: time to move bytes_to_move at the link rate + estimated run
	// time proxy (memory size as a stand-in when no measured runtime exists).
	type scored struct {
		n    nodeProfile
		cost float64 // seconds
	}
	scoredNodes := make([]scored, 0, len(candidates))
	for _, c := range candidates {
		scoredNodes = append(scoredNodes, scored{n: c, cost: estimatedMoveCostS(c, spec)})
	}
	sort.SliceStable(scoredNodes, func(i, j int) bool { return scoredNodes[i].cost < scoredNodes[j].cost })
	best := scoredNodes[0]
	return best.n.NodeCapacity, &placementDecision{
		Decision:      "cost",
		CostEstimateS: best.cost,
		Reason:        fmt.Sprintf("lowest estimated cost (%.3fs): transfer %d bytes over %s link", best.cost, spec.BytesToMove, linkBandwidthLabel(best.n)),
	}, nil
}

// estimatedMoveCostS is the seconds to move bytes_to_move at the outbound link
// rate (bits per second) plus a fixed run-time proxy.
func estimatedMoveCostS(n nodeProfile, spec fabricJobSpec) float64 {
	bytes := float64(spec.BytesToMove)
	linkBps := outboundBpsEstimate(n)
	transfer := 0.0
	if bytes > 0 {
		transfer = bytes * 8 / linkBps
	}
	// Run-time proxy: guest memory footprint / 1 GiB/s baseline.
	run := float64(spec.MemoryMB) / 1024.0
	return transfer + run
}

type linkRateEstimate struct {
	Bps    float64
	Source string
}

// outboundLinkEstimate describes local -> peer capacity. Inbound measurements
// must never be substituted for the direction a job dispatch or migration uses.
func outboundLinkEstimate(n nodeProfile) linkRateEstimate {
	if n.NodeID == selfNodeID() {
		return linkRateEstimate{Bps: 1e9, Source: "local"}
	}
	if n.Link != nil && n.Link.Outbound != nil &&
		!n.Link.Outbound.Stale && n.Link.Outbound.ThroughputBps > 0 {
		return linkRateEstimate{Bps: n.Link.Outbound.ThroughputBps, Source: "measured"}
	}
	if n.Link != nil && !n.Link.RTTStale && n.Link.RTTMS > 0 {
		bps := 1e9 / n.Link.RTTMS
		if bps < 1e7 {
			bps = 1e7
		}
		return linkRateEstimate{Bps: bps, Source: "rtt"}
	}
	return linkRateEstimate{Bps: 1e7, Source: "unknown"}
}

func outboundBpsEstimate(n nodeProfile) float64 {
	return outboundLinkEstimate(n).Bps
}

func linkBandwidthLabel(n nodeProfile) string {
	estimate := outboundLinkEstimate(n)
	switch estimate.Source {
	case "local":
		return "local"
	case "measured":
		return fmt.Sprintf("outbound measured %.1f Mbps", estimate.Bps/1e6)
	case "rtt":
		return fmt.Sprintf("outbound RTT estimate %.1f Mbps", estimate.Bps/1e6)
	default:
		return "outbound unmeasured (10 Mbps conservative fallback)"
	}
}

func clampJobMemory(mb int) int {
	if mb <= 0 {
		return 128
	}
	if mb > 32768 {
		return 32768
	}
	return mb
}

func fabricJobName(spec fabricJobSpec, jobID string) string {
	if strings.TrimSpace(spec.Name) != "" {
		return spec.Name
	}
	base := filepath.Base(strings.Fields(spec.Command)[0])
	return fmt.Sprintf("fabric-job-%s-%s", base, jobID[:8])
}

// liveJobStatus derives a job's outcome from DRIVER truth (pid liveness +
// recorded exit code), not from the manager's cached VM state: the manager's
// maintenance loop is a placeholder, so vm.State() stays frozen at whatever
// create/start set and a finished process would read "running" forever.
//
// A job placed on a peer is resolved through that peer's status RPC: the local
// manager does not know the VM at all, and falling back to the stored row
// would report "running" forever alongside an already-written log tail.
func liveJobStatus(vmManager *core_vm.VMManager, job *fabricJob) string {
	if job.Status == jobStatusCancelled {
		return jobStatusCancelled
	}
	if vmManager == nil {
		return job.Status
	}
	if job.NodeID != "" && job.NodeID != selfNodeID() {
		addr := vmManager.MigrationPeers()[job.NodeID]
		if addr == "" {
			return job.Status
		}
		remote, err := fetchRemoteJobStatus(context.Background(), job.NodeID, addr, job.VMID)
		if err != nil {
			return job.Status
		}
		return remote.effectiveStatus(job.Status)
	}
	return localJobStatus(vmManager, job)
}

// jobExitReason is the process driver's recorded reason for ending a job's
// executor (e.g. "memory limit exceeded: ..."), asked of the node that runs
// it; "" when none was recorded or the node cannot be reached.
func jobExitReason(vmManager *core_vm.VMManager, nodeID, vmID string) string {
	if vmManager == nil || vmID == "" {
		return ""
	}
	if nodeID != "" && nodeID != selfNodeID() {
		addr := vmManager.MigrationPeers()[nodeID]
		if addr == "" {
			return ""
		}
		remote, err := fetchRemoteJobStatus(context.Background(), nodeID, addr, vmID)
		if err != nil {
			return ""
		}
		return remote.ExitReason
	}
	return localVMStatus(vmManager, vmID).ExitReason
}

// localJobStatus is liveJobStatus against THIS node's manager.
func localJobStatus(vmManager *core_vm.VMManager, job *fabricJob) string {
	vm, err := vmManager.GetVM(job.VMID)
	if err != nil {
		return job.Status
	}
	drv, derr := vmManager.GetDriverForConfig(vm.Config())
	if derr != nil {
		return job.Status
	}
	st, serr := drv.GetStatus(context.Background(), job.VMID)
	if serr != nil {
		return job.Status
	}
	switch st {
	case core_vm.StateRunning, core_vm.StateStarting:
		return jobStatusRunning
	case core_vm.StateStopped:
		// The process is gone. The exit code tells success from failure; when
		// the driver doesn't record it (non-process VM) a started job counts
		// as completed.
		if pd, ok := drv.(*core_vm.ProcessDriver); ok {
			if code, has := pd.ExitCode(job.VMID); has {
				if code == 0 {
					return jobStatusCompleted
				}
				return jobStatusFailed
			}
			// A Process VM writes exit.code exactly once per run, and Start
			// clears the previous one before spawning. Its absence therefore
			// means the current run has not been reaped yet — the window
			// between spawn and pid-file write, or between exit and the Wait
			// goroutine — so claiming completion here would be premature.
			if job.Status == jobStatusRunning {
				return jobStatusRunning
			}
			return job.Status
		}
		if job.Status == jobStatusRunning {
			return jobStatusCompleted
		}
		return job.Status
	case core_vm.StateUnknown, core_vm.StateDeleting:
		return jobStatusFailed
	default:
		return job.Status
	}
}

// remoteVMStatus is the peer's answer for one VM.
type remoteVMStatus struct {
	State    string `json:"state"` // running | stopped | failed | unknown
	ExitCode *int   `json:"exit_code,omitempty"`
	Error    string `json:"error,omitempty"`
	// ExitReason says why the process driver ended the unit (e.g. a memory
	// or CPU-time limit), when the driver recorded one.
	ExitReason string `json:"exit_reason,omitempty"`
}

// effectiveStatus maps a peer-reported VM state onto a job status, with the
// stored row as the fallback for states the peer couldn't determine.
func (r remoteVMStatus) effectiveStatus(stored string) string {
	switch r.State {
	case "running":
		return jobStatusRunning
	case "stopped":
		if r.ExitCode != nil && *r.ExitCode != 0 {
			return jobStatusFailed
		}
		if stored == jobStatusRunning {
			return jobStatusCompleted
		}
		return stored
	case "failed":
		return jobStatusFailed
	default:
		return stored
	}
}

// fetchRemoteJobStatus asks peer nodeID at addr for driver-truth status of a
// VM it owns, within ctx and at most 5 s, authenticated with nodeID's own
// credential.
func fetchRemoteJobStatus(ctx context.Context, nodeID, addr, vmID string) (remoteVMStatus, error) {
	var out remoteVMStatus
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, netutil.PeerURL(addr, "/internal/fabric/vm-status/"+vmID), nil)
	if err != nil {
		return out, err
	}
	if err := setNodeCredential(req, nodeID); err != nil {
		return out, err
	}
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return out, fmt.Errorf("status RPC %s: %s", addr, resp.Status)
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&out); err != nil {
		return out, err
	}
	return out, nil
}

// localVMStatus answers the peer-facing status RPC for a VM this node owns.
func localVMStatus(vmManager *core_vm.VMManager, vmID string) remoteVMStatus {
	var out remoteVMStatus
	if vmManager == nil {
		out.State = "unknown"
		out.Error = "no vm manager"
		return out
	}
	vm, err := vmManager.GetVM(vmID)
	if err != nil {
		out.State = "unknown"
		out.Error = "vm not found on this node"
		return out
	}
	drv, derr := vmManager.GetDriverForConfig(vm.Config())
	if derr != nil {
		out.State = "unknown"
		out.Error = derr.Error()
		return out
	}
	st, serr := drv.GetStatus(context.Background(), vmID)
	if serr != nil {
		out.State = "unknown"
		out.Error = serr.Error()
		return out
	}
	switch st {
	case core_vm.StateRunning, core_vm.StateStarting:
		out.State = "running"
	case core_vm.StateStopped:
		out.State = "stopped"
		if pd, ok := drv.(*core_vm.ProcessDriver); ok {
			if code, has := pd.ExitCode(vmID); has {
				c := code
				out.ExitCode = &c
			}
			if reason, has := pd.ExitReason(vmID); has {
				out.ExitReason = reason
			}
		}
	case core_vm.StateUnknown, core_vm.StateDeleting:
		out.State = "failed"
	default:
		out.State = "unknown"
	}
	return out
}

// getFabricJob loads one job row. Organization ownership is stored on the job
// itself because the executor VM may live on a peer with a separate database.
func getFabricJob(ctx context.Context, db *sql.DB, id string) (*fabricJob, sql.NullString, error) {
	if db == nil {
		return nil, sql.NullString{}, errors.New("no database")
	}
	var j fabricJob
	var org sql.NullString
	var created time.Time
	err := db.QueryRowContext(ctx, `
		SELECT j.id, j.vm_id, j.node_id, j.command, COALESCE(j.name,''), j.status, COALESCE(j.error,''), COALESCE(j.placed_by,''), j.created_at,
		       j.organization_id
		FROM fabric_jobs j
		WHERE j.id = $1`, id).
		Scan(&j.ID, &j.VMID, &j.NodeID, &j.Command, &j.Name, &j.Status, &j.Error, &j.PlacedBy, &created, &org)
	if err != nil {
		return nil, sql.NullString{}, err
	}
	j.CreatedAt = created
	return &j, org, nil
}

// listFabricJobs returns the most recent jobs, newest first. Scoped callers
// filter on the submitter organization stored in fabric_jobs, independent of
// where the executor VM resides.
func listFabricJobs(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, scopeOrg string, isAdmin bool) ([]fabricJob, error) {
	if db == nil {
		return nil, errors.New("no database")
	}
	var rows *sql.Rows
	var err error
	switch {
	case isAdmin:
		rows, err = db.QueryContext(ctx, `
		SELECT id, vm_id, node_id, command, COALESCE(name,''), status, COALESCE(error,''), COALESCE(placed_by,''), created_at
		FROM fabric_jobs ORDER BY created_at DESC LIMIT 200`)
	case scopeOrg != "":
		rows, err = db.QueryContext(ctx, `
		SELECT id, vm_id, node_id, command, COALESCE(name,''), status, COALESCE(error,''), COALESCE(placed_by,''), created_at
		FROM fabric_jobs WHERE organization_id = $1
		ORDER BY created_at DESC LIMIT 200`, scopeOrg)
	default:
		rows, err = db.QueryContext(ctx, `
		SELECT id, vm_id, node_id, command, COALESCE(name,''), status, COALESCE(error,''), COALESCE(placed_by,''), created_at
		FROM fabric_jobs WHERE organization_id IS NULL
		ORDER BY created_at DESC LIMIT 200`)
	}
	if err != nil {
		return nil, err
	}
	out := make([]fabricJob, 0, 16)
	for rows.Next() {
		var j fabricJob
		if err := rows.Scan(&j.ID, &j.VMID, &j.NodeID, &j.Command, &j.Name, &j.Status, &j.Error, &j.PlacedBy, &j.CreatedAt); err != nil {
			rows.Close()
			return nil, err
		}
		out = append(out, j)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, err
	}
	// Release the connection before any node is asked.
	rows.Close()
	stored := make([]string, len(out))
	for i := range out {
		stored[i] = out[i].Status
	}
	resolveJobStatuses(ctx, vmManager, out)
	// Meter once when a job reaches a terminal state. The stored job row
	// never flips from 'running' — the status is computed fresh from the
	// driver on every read — so we gate on a usage_events marker keyed on
	// the job's ID to avoid double-billing on retries.
	for i := range out {
		j := &out[i]
		if j.ID != "" && j.Status != stored[i] && (j.Status == jobStatusCompleted || j.Status == jobStatusFailed) {
			maybeMeterJobOnce(db, j, j.Status, vmManager)
			// Advance the row to match the observed terminal state.
			_, _ = db.ExecContext(context.Background(), sqlSetFabricJobStatus, j.Status, j.ID)
		}
	}
	return out, nil
}

// resolveJobStatuses replaces each job's stored status with liveJobStatus's
// answer, asking each remote job's node once through refreshFromNodes (the
// marketplace order list's budget, per-node cap and known-down skip). A
// remote job whose node is unregistered or was not answered keeps its stored
// status with StatusStale set.
func resolveJobStatuses(ctx context.Context, vmManager *core_vm.VMManager, jobs []fabricJob) {
	if vmManager == nil {
		return
	}
	self := selfNodeID()
	peers := vmManager.MigrationPeers()
	var remote []*fabricJob
	var nodeOf []string
	for i := range jobs {
		j := &jobs[i]
		switch {
		case j.Status == jobStatusCancelled:
		case j.NodeID == "" || j.NodeID == self:
			j.Status = localJobStatus(vmManager, j)
		case peers[j.NodeID] == "":
			j.StatusStale = true
		default:
			remote = append(remote, j)
			nodeOf = append(nodeOf, j.NodeID)
		}
	}
	refreshFromNodes(ctx, peers, nodeOf,
		func(fetchCtx context.Context, i int) error {
			j := remote[i]
			st, err := fetchRemoteJobStatus(fetchCtx, j.NodeID, peers[j.NodeID], j.VMID)
			if err != nil {
				return err
			}
			j.Status = st.effectiveStatus(j.Status)
			return nil
		},
		func(i int) { remote[i].StatusStale = true })
}

// processLogTails reads the tail of the Process driver's captured output for a
// VM. Missing files are empty, not an error (the process may not have written
// anything yet).
func processLogTails(storagePath, vmID string) map[string]string {
	const tailBytes = 64 << 10
	read := func(name string) string {
		path := filepath.Join(storagePath, "processes", vmID, name)
		f, err := os.Open(path)
		if err != nil {
			return ""
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			return ""
		}
		off := int64(0)
		if st.Size() > tailBytes {
			off = st.Size() - tailBytes
		}
		if _, err := f.Seek(off, io.SeekStart); err != nil {
			return ""
		}
		b, err := io.ReadAll(io.LimitReader(f, tailBytes))
		if err != nil {
			return ""
		}
		return string(b)
	}
	return map[string]string{"stdout": read("stdout.log"), "stderr": read("stderr.log")}
}

// fetchRemoteJobLogs pulls the log tail of a VM peer nodeID at addr owns,
// authenticated with nodeID's own credential.
func fetchRemoteJobLogs(nodeID, addr, vmID string) (map[string]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, netutil.PeerURL(addr, "/internal/fabric/vm-logs/"+vmID), nil)
	if err != nil {
		return nil, err
	}
	if err := setNodeCredential(req, nodeID); err != nil {
		return nil, err
	}
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("log fetch from %s: %s", addr, resp.Status)
	}
	var out map[string]string
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&out); err != nil {
		return nil, err
	}
	return out, nil
}

// startRemoteJob tells peer nodeID at addr to start a VM it owns.
func startRemoteJob(nodeID, addr, vmID string) error {
	return postInternalVM(nodeID, addr, "/internal/fabric/vm-start", map[string]string{"vm_id": vmID})
}

// cancelRemoteJob tells peer nodeID at addr to stop a VM it owns.
func cancelRemoteJob(nodeID, addr, vmID string) error {
	return postInternalVM(nodeID, addr, "/internal/fabric/vm-stop", map[string]string{"vm_id": vmID})
}

// deleteRemoteJob tells peer nodeID at addr to delete a VM it owns (rollback
// path).
func deleteRemoteJob(nodeID, addr, vmID string) error {
	return postInternalVM(nodeID, addr, "/internal/fabric/vm-delete", map[string]string{"vm_id": vmID})
}

// postInternalVM posts payload to path on peer nodeID at addr, authenticated
// with nodeID's own credential.
func postInternalVM(nodeID, addr, path string, payload map[string]string) error {
	body, _ := json.Marshal(payload)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, netutil.PeerURL(addr, path), strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if err := setNodeCredential(req, nodeID); err != nil {
		return err
	}
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		return fmt.Errorf("%s: %w", path, newPeerRejection(resp.StatusCode, b))
	}
	return nil
}

// registerFabricNodeRPCs wires the node-to-node helpers the job API needs on a
// peer: start/stop/delete of a VM this node owns, plus its process log tails.
// All are shared-secret gated, like every other /internal route.
func registerFabricNodeRPCs(root *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	vmOp := func(action string, fn func(context.Context, string) error) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if !internalSecretOK(r) {
				writeJSONError(w, http.StatusForbidden, "forbidden")
				return
			}
			var req struct {
				VMID string `json:"vm_id"`
			}
			if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil || strings.TrimSpace(req.VMID) == "" {
				writeJSONError(w, http.StatusBadRequest, "vm_id is required")
				return
			}
			extendWriteDeadline(w, 60*time.Second)
			ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
			defer cancel()
			if err := fn(ctx, req.VMID); err != nil {
				if writeOutOfService(w, err) {
					return
				}
				writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("%s %s: %v", action, req.VMID, err))
				return
			}
			writeJSON(w, http.StatusOK, map[string]interface{}{action: true, "vm_id": req.VMID})
		}
	}
	root.HandleFunc("/internal/fabric/vm-start", vmOp("started", func(ctx context.Context, vmID string) error {
		return startNodeVM(ctx, db, vmManager, vmID)
	})).Methods(http.MethodPost)
	root.HandleFunc("/internal/fabric/vm-stop", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		var req struct {
			VMID string `json:"vm_id"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil || strings.TrimSpace(req.VMID) == "" {
			writeJSONError(w, http.StatusBadRequest, "vm_id is required")
			return
		}
		extendWriteDeadline(w, 60*time.Second)
		ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
		defer cancel()
		if err := vmManager.StopVM(ctx, req.VMID); err != nil {
			writeJSONError(w, http.StatusInternalServerError, fmt.Sprintf("stop %s: %v", req.VMID, err))
			return
		}
		// A remote stop is a job cancel: record it on the local job row too,
		// otherwise this node would keep showing the job as running until its
		// driver-truth reconcile reports the killed process as failed.
		if db != nil {
			if _, err := db.ExecContext(ctx,
				sqlCancelFabricJobsByVM,
				jobStatusCancelled, req.VMID, jobStatusCancelled); err != nil {
				log.Printf("cancel marking failed for vm %s: %v", logSafe(req.VMID), err)
			}
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"stopped": true, "vm_id": req.VMID})
	}).Methods(http.MethodPost)
	// Delete also retires this node's vms row: a peer-side delete (job rollback,
	// marketplace cancel) must not leave a row for a guest that no longer exists.
	// The node_id predicate protects another node's row if two nodes ever share
	// a database.
	deleteVM := func(ctx context.Context, vmID string) error {
		if err := vmManager.DeleteVM(ctx, vmID); err != nil {
			return err
		}
		if db == nil {
			return nil
		}
		if _, err := db.ExecContext(ctx, `DELETE FROM vms WHERE id = $1 AND node_id = $2`, vmID, selfNodeID()); err != nil {
			return fmt.Errorf("vm deleted but row cleanup failed: %w", err)
		}
		return nil
	}
	root.HandleFunc("/internal/fabric/vm-delete", vmOp("deleted", deleteVM)).Methods(http.MethodPost)

	root.HandleFunc("/internal/fabric/vm-logs/{id}", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		writeJSON(w, http.StatusOK, processLogTails(storagePath, mux.Vars(r)["id"]))
	}).Methods(http.MethodGet)

	// Driver-truth status for one VM this node owns: pid liveness plus the
	// recorded exit code. The job API on another node reads this to report a
	// remote job's outcome instead of a stale stored row.
	root.HandleFunc("/internal/fabric/vm-status/{id}", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		writeJSON(w, http.StatusOK, localVMStatus(vmManager, mux.Vars(r)["id"]))
	}).Methods(http.MethodGet)
}

// Fabric job row writes (named so the real-Postgres test runs the same text).
const (
	sqlInsertFabricJob = `
		INSERT INTO fabric_jobs (id, vm_id, node_id, command, name, status, placed_by, organization_id, created_at, updated_at)
		VALUES ($1, $2, $3, $4, NULLIF($5, ''), $6, $7, NULLIF($8, '')::uuid, NOW(), NOW())`
	sqlSetFabricJobStatus   = `UPDATE fabric_jobs SET status = $1, updated_at = NOW() WHERE id = $2`
	sqlCancelFabricJobsByVM = `UPDATE fabric_jobs SET status = $1, updated_at = NOW() WHERE vm_id = $2 AND status <> $3`
)
