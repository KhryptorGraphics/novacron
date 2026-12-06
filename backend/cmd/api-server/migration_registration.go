//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Each node has its own organizations table, and self-registration creates a
// new organization per account on the node that served it. A VM that reaches
// another node (live migration, a dispatched create, boot adoption of an
// orphaned migration destination) carries its organization id, which that
// node may never have seen; vms.organization_id (and usage_events, fabric jobs)
// reference the LOCAL organizations table. The receiving node therefore learns
// the organization: it inserts a row with the same id in the transaction that
// registers the VM, so the guest stays in its tenant's scope and its usage is
// attributed to that tenant (and lands on the tenant's invoice where usage is
// collected).
const sqlLearnFabricOrg = `INSERT INTO organizations (id, name, slug) VALUES ($1::uuid, $2, $3) ON CONFLICT DO NOTHING`

// learnedOrgName marks an organization row this node created because a fabric
// peer (or a fabric-signed token) referred to it.
func learnedOrgName(orgID, via string) string {
	return fmt.Sprintf("Fabric organization %s (learned via %s on node %s)", orgID[:8], via, selfNodeID())
}

// execWithLearnedOrg runs stmt after making sure orgID exists in this node's
// organizations table, both in one transaction. orgID must already be a
// canonical UUID (orgLabelForVM) or empty; empty runs stmt alone.
func execWithLearnedOrg(ctx context.Context, db *sql.DB, orgID, via, stmt string, args ...interface{}) (sql.Result, error) {
	if orgID == "" {
		return db.ExecContext(ctx, stmt, args...)
	}
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return nil, err
	}
	if _, err := tx.ExecContext(ctx, sqlLearnFabricOrg, orgID, learnedOrgName(orgID, via), "fabric-"+orgID); err != nil {
		_ = tx.Rollback()
		return nil, fmt.Errorf("learn organization %s: %w", orgID, err)
	}
	res, err := tx.ExecContext(ctx, stmt, args...)
	if err != nil {
		_ = tx.Rollback()
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	return res, nil
}

// Registration outcome of a migrated-in VM on the destination, reported to
// the source so it retires its own row only once the destination holds one.
const (
	migratedDestPending    = "pending"
	migratedDestRegistered = "registered"
	migratedDestFailed     = "failed"
)

type migratedDestOutcome struct {
	Status string
	Error  string
	At     time.Time
}

type migratedDestRegistry struct {
	mu      sync.Mutex
	entries map[string]migratedDestOutcome
}

// migratedDestRegistrations is this node's record of incoming migrations.
var migratedDestRegistrations = &migratedDestRegistry{entries: map[string]migratedDestOutcome{}}

// migratedDestRetention bounds how long an outcome is kept for a source to read.
const migratedDestRetention = time.Hour

func (r *migratedDestRegistry) set(vmID, status string, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	for id, e := range r.entries {
		if now.Sub(e.At) > migratedDestRetention {
			delete(r.entries, id)
		}
	}
	o := migratedDestOutcome{Status: status, At: now}
	if err != nil {
		o.Error = err.Error()
	}
	r.entries[vmID] = o
}

func (r *migratedDestRegistry) get(vmID string) (migratedDestOutcome, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	o, ok := r.entries[vmID]
	return o, ok
}

// recordMigratedDest registers a migrated-in VM and records the outcome.
func recordMigratedDest(db *sql.DB, manager *core_vm.VMManager, vmID string, cfg core_vm.VMConfig, nodeID, orgID, via string) {
	if err := registerMigratedDest(db, manager, vmID, cfg, nodeID, orgID, via); err != nil {
		logger.Error("migrated-in VM could not be registered on this node; the source keeps its row", "vm", logSafe(vmID), "error", err)
		migratedDestRegistrations.set(vmID, migratedDestFailed, err)
		return
	}
	migratedDestRegistrations.set(vmID, migratedDestRegistered, nil)
}

// registerMigrationRegistrationRoute serves GET
// /internal/migrate/registration?vm_id=<id>: {"status": pending|registered|
// failed, "error"?}. Without an in-memory outcome (this process restarted) a
// row owned by this node means registered; otherwise 404 "unknown".
func registerMigrationRegistrationRoute(router *mux.Router, db *sql.DB) {
	router.HandleFunc("/internal/migrate/registration", func(w http.ResponseWriter, r *http.Request) {
		if !migrationAuthOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		vmID := strings.TrimSpace(r.URL.Query().Get("vm_id"))
		if vmID == "" {
			writeJSONError(w, http.StatusBadRequest, "vm_id is required")
			return
		}
		if o, ok := migratedDestRegistrations.get(vmID); ok {
			resp := map[string]interface{}{"vm_id": vmID, "status": o.Status}
			if o.Error != "" {
				resp["error"] = o.Error
			}
			writeJSON(w, http.StatusOK, resp)
			return
		}
		if db != nil {
			var exists bool
			if err := db.QueryRowContext(r.Context(),
				`SELECT EXISTS (SELECT 1 FROM vms WHERE id::text = $1 AND node_id = $2)`, vmID, selfNodeID()).Scan(&exists); err == nil && exists {
				writeJSON(w, http.StatusOK, map[string]interface{}{"vm_id": vmID, "status": migratedDestRegistered})
				return
			}
		}
		writeJSON(w, http.StatusNotFound, map[string]interface{}{"vm_id": vmID, "status": "unknown"})
	}).Methods(http.MethodGet)
}

// errMigratedDestUnconfirmed marks a migration whose guest moved but whose
// destination did not confirm it registered the VM; the source keeps its row.
var errMigratedDestUnconfirmed = errors.New("migration completed but the destination did not confirm the VM registration; the source VM row was kept")

// migratedDestConfirm waits for the destination of a finished migration to
// report the VM registered. nil in tests that drive a fake executor.
type migratedDestConfirm func(ctx context.Context, targetNode, targetAddr, vmID string) error

// Confirmation budget and poll interval (vars for tests).
var (
	migratedDestConfirmTimeout = 60 * time.Second
	migratedDestPollInterval   = 250 * time.Millisecond
)

func newMigratedDestConfirm(vmManager *core_vm.VMManager) migratedDestConfirm {
	if vmManager == nil {
		return nil
	}
	return func(ctx context.Context, targetNode, targetAddr, vmID string) error {
		return confirmMigratedDest(ctx, vmManager.MigrationPeers(), targetNode, targetAddr, vmID)
	}
}

// confirmMigratedDest polls the destination's registration outcome. The
// returned error carries no peer address; details go to the log.
func confirmMigratedDest(ctx context.Context, peers map[string]string, targetNode, targetAddr, vmID string) error {
	addr := strings.TrimSpace(targetAddr)
	credNode := targetNode
	if addr != "" {
		if id, ok := registeredPeerAt(peers, addr); ok {
			credNode = id
		}
	} else {
		addr = strings.TrimSpace(peers[targetNode])
	}
	fail := func(reason, detail string) error {
		logger.Warn("migration destination did not confirm the VM registration", "vm", logSafe(vmID),
			"node", logSafe(targetNode), "reason", reason, "detail", logSafe(detail))
		return fmt.Errorf("%w (node %s: %s)", errMigratedDestUnconfirmed, targetNode, reason)
	}
	if addr == "" {
		return fail("no address is registered for the node", "")
	}
	secret, ok := nodeCredential(credNode)
	if !ok {
		return fail("no credential is configured for the node", "")
	}
	ctx, cancel := context.WithTimeout(ctx, migratedDestConfirmTimeout)
	defer cancel()
	target := netutil.PeerURL(addr, "/internal/migrate/registration?vm_id="+url.QueryEscape(vmID))
	last := ""
	for {
		status, detail, err := fetchMigratedDestStatus(ctx, target, secret)
		switch {
		case err != nil:
			last = err.Error()
		case status == migratedDestRegistered:
			return nil
		case status == migratedDestFailed:
			return fail("the destination could not register the VM", detail)
		case status == "forbidden":
			return fail("the destination rejected this node's credential", "")
		default:
			last = status
		}
		select {
		case <-ctx.Done():
			return fail("timed out waiting for the destination to register the VM", last)
		case <-time.After(migratedDestPollInterval):
		}
	}
}

func fetchMigratedDestStatus(ctx context.Context, target, secret string) (status, detail string, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return "", "", err
	}
	req.Header.Set("X-Migration-Secret", secret)
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusForbidden {
		return "forbidden", "", nil
	}
	var body struct {
		Status string `json:"status"`
		Error  string `json:"error"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(nil, resp.Body, 64<<10)).Decode(&body); err != nil {
		return "", "", fmt.Errorf("status %d: %w", resp.StatusCode, err)
	}
	return body.Status, body.Error, nil
}
