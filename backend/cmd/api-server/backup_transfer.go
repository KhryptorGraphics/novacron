//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Cross-node restore. The node holding a backup file (the holder) is asked to
// restore it on a peer (the target):
//
//	client -> holder  POST /api/backups/{id}/restore {"name", "node_id": target}
//	holder -> target  POST /internal/backups/restore (backup id, size, SHA-256, VM shape)
//	target -> holder  GET  /internal/backups/{id}/file (streamed)
//
// The target streams the file into incoming/<id>-<nonce>.qcow2.partial,
// checks size and SHA-256, renames it, creates the VM from it through the
// normal create path (which copies it into the VM's own disk) and removes the
// fetched copy. Both internal routes sit behind the node-to-node credential.

// backupTransferTimeout bounds one cross-node file transfer:
// NOVACRON_BACKUP_TRANSFER_TIMEOUT as a Go duration, default 30 minutes.
func backupTransferTimeout() time.Duration {
	raw := strings.TrimSpace(os.Getenv("NOVACRON_BACKUP_TRANSFER_TIMEOUT"))
	if raw == "" {
		return 30 * time.Minute
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		return 30 * time.Minute
	}
	return d
}

// backupRestoreRequest is the holder -> target RPC body.
type backupRestoreRequest struct {
	BackupID       string `json:"backup_id"`
	SourceNodeID   string `json:"source_node_id"`
	Name           string `json:"name"`
	SizeBytes      int64  `json:"size_bytes"`
	SHA256         string `json:"sha256"`
	VCPUs          int    `json:"vcpus,omitempty"`
	CPUShares      int    `json:"cpu_shares,omitempty"`
	MemoryMB       int    `json:"memory_mb,omitempty"`
	DiskSizeGB     int    `json:"disk_size_gb,omitempty"`
	OwnerID        string `json:"owner_id,omitempty"`
	OrganizationID string `json:"organization_id,omitempty"`
}

// backupRestoreError is a restore failure with the HTTP status that reports it.
type backupRestoreError struct {
	status int
	msg    string
}

func (e *backupRestoreError) Error() string { return e.msg }

func restoreErrorf(status int, format string, args ...interface{}) error {
	return &backupRestoreError{status: status, msg: fmt.Sprintf(format, args...)}
}

// writeRestoreError answers err with its status; an untyped error is a masked
// 500 with the detail logged.
func writeRestoreError(w http.ResponseWriter, err error) {
	if writeOutOfService(w, err) {
		return
	}
	var re *backupRestoreError
	if errors.As(err, &re) {
		writeJSONError(w, re.status, re.msg)
		return
	}
	writeInternalError(w, "backup restore failed", err)
}

// restoreCreateVM creates the restored VM; tests replace it.
var restoreCreateVM = createVMLocal

// incomingBackupDir holds files fetched from a peer until the VM is built.
func incomingBackupDir(storagePath string) string {
	return filepath.Join(backupDir(storagePath), "incoming")
}

// removeStaleIncoming deletes fetched copies a restart cut off: partial
// transfers and complete ones whose VM create never finished.
func removeStaleIncoming(storagePath string) {
	for _, pattern := range []string{"*.qcow2.partial", "*.qcow2"} {
		matches, _ := filepath.Glob(filepath.Join(incomingBackupDir(storagePath), pattern))
		for _, m := range matches {
			if err := os.Remove(m); err != nil && !errors.Is(err, os.ErrNotExist) {
				logger.Warn("backup: remove stale incoming file", "path", m, "error", err)
			}
		}
	}
}

// fetchBackupFile streams backup backupID from the holder at addr into dst,
// through dst.partial. The copy is accepted only when it has exactly size
// bytes with the expected SHA-256; any failure removes the partial file.
func fetchBackupFile(ctx context.Context, holderNodeID, addr, backupID string, size int64, sum, dst string) error {
	secret, ok := nodeCredential(holderNodeID)
	if !ok {
		return restoreErrorf(http.StatusServiceUnavailable, "no credential configured for node %s", holderNodeID)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, netutil.PeerURL(addr, "/internal/backups/"+backupID+"/file"), nil)
	if err != nil {
		return restoreErrorf(http.StatusBadGateway, "fetch backup from %s: %v", holderNodeID, err)
	}
	req.Header.Set("X-Migration-Secret", secret)
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return restoreErrorf(http.StatusBadGateway, "fetch backup from %s: %v", holderNodeID, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return restoreErrorf(http.StatusBadGateway, "fetch backup from %s: %s: %s", holderNodeID, resp.Status, strings.TrimSpace(string(b)))
	}

	partial := dst + ".partial"
	f, err := os.OpenFile(partial, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return restoreErrorf(http.StatusInternalServerError, "create transfer file: %v", err)
	}
	fail := func(e error) error {
		_ = f.Close()
		_ = os.Remove(partial)
		return e
	}
	h := sha256.New()
	// One byte past the expected size is read so an oversized stream is
	// detected instead of silently truncated.
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, size+1))
	if err != nil {
		return fail(restoreErrorf(http.StatusBadGateway, "backup transfer from %s interrupted after %d bytes: %v", holderNodeID, n, err))
	}
	if n != size {
		return fail(restoreErrorf(http.StatusBadGateway, "backup transfer failed verification: received %d bytes, expected %d", n, size))
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sum {
		return fail(restoreErrorf(http.StatusBadGateway, "backup transfer failed verification: sha256 %s, expected %s", got, sum))
	}
	if err := f.Sync(); err != nil {
		return fail(restoreErrorf(http.StatusInternalServerError, "flush transfer file: %v", err))
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(partial)
		return restoreErrorf(http.StatusInternalServerError, "close transfer file: %v", err)
	}
	if err := os.Rename(partial, dst); err != nil {
		_ = os.Remove(partial)
		return restoreErrorf(http.StatusInternalServerError, "finish transfer file: %v", err)
	}
	return nil
}

// receiveBackupRestore runs on the target: fetch, verify, create, clean up.
func receiveBackupRestore(ctx context.Context, db *sql.DB, vmManager *core_vm.VMManager, storagePath string, req backupRestoreRequest) (map[string]interface{}, error) {
	if vmManager == nil {
		return nil, restoreErrorf(http.StatusServiceUnavailable, "vm manager unavailable")
	}
	// A node in maintenance takes no new VMs: refuse before fetching the file.
	if err := nodeInService(db, selfNodeID(), ""); err != nil {
		return nil, err
	}
	addr := vmManager.MigrationPeers()[req.SourceNodeID]
	if addr == "" {
		return nil, restoreErrorf(http.StatusConflict, "holder node %s is not registered on node %s", req.SourceNodeID, selfNodeID())
	}
	dir := incomingBackupDir(storagePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, restoreErrorf(http.StatusInternalServerError, "create incoming backup directory: %v", err)
	}
	dst := filepath.Join(dir, req.BackupID+"-"+uuid.NewString()+".qcow2")
	fetchCtx, cancelFetch := context.WithTimeout(ctx, backupTransferTimeout())
	err := fetchBackupFile(fetchCtx, req.SourceNodeID, addr, req.BackupID, req.SizeBytes, req.SHA256, dst)
	cancelFetch()
	if err != nil {
		return nil, err
	}
	// The create path copies the image into the VM's own disk, so the
	// fetched file is consumed either way.
	defer func() {
		if err := os.Remove(dst); err != nil && !errors.Is(err, os.ErrNotExist) {
			logger.Warn("backup: remove fetched backup copy", "path", dst, "error", err)
		}
	}()
	createCtx, cancel := context.WithTimeout(ctx, vmCreateTimeout())
	defer cancel()
	vmID, state, err := restoreCreateVM(createCtx, db, vmManager, clusterCreateSpec{
		Name: req.Name, VCPUs: req.VCPUs, CPUShares: req.CPUShares, MemoryMB: req.MemoryMB,
		DiskSizeGB: req.DiskSizeGB, TrustedImagePath: dst,
		OwnerID: req.OwnerID, OrganizationID: req.OrganizationID,
		orgVia: "a backup restore requested by a fabric peer",
	})
	if err != nil {
		return nil, restoreErrorf(http.StatusInternalServerError, "failed to restore VM on node %s: %v", selfNodeID(), err)
	}
	return map[string]interface{}{
		"id": vmID, "name": req.Name, "state": state, "status": state,
		"vcpus": vcpusOrDefault(req.VCPUs), "memory_mb": req.MemoryMB, "disk_gb": req.DiskSizeGB,
		"node_id": selfNodeID(), "restored_from": req.BackupID, "transferred_bytes": req.SizeBytes,
	}, nil
}

// requestPeerRestore asks the target node to restore a backup held here and
// returns the target's answer. A target's 4xx keeps its status, a 5xx is a
// 502; either way the client sees the target's error message only after
// sanitizePeerText removed addresses. An unreachable target is a fixed 502.
// The full detail is logged only.
func requestPeerRestore(ctx context.Context, nodeID, addr string, req backupRestoreRequest) (map[string]interface{}, error) {
	secret, ok := nodeCredential(nodeID)
	if !ok {
		return nil, restoreErrorf(http.StatusServiceUnavailable, "no credential configured for node %s", nodeID)
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, netutil.PeerURL(addr, "/internal/backups/restore"), bytes.NewReader(body))
	if err != nil {
		logger.Warn("backup: peer restore request could not be built", "node", logSafe(nodeID), "error", logSafe(err.Error()))
		return nil, restoreErrorf(http.StatusBadGateway, "peer node %s unreachable", nodeID)
	}
	hreq.Header.Set("Content-Type", "application/json")
	hreq.Header.Set("X-Migration-Secret", secret)
	resp, err := netutil.PeerHTTPClient().Do(hreq)
	if err != nil {
		logger.Warn("backup: peer restore request failed", "node", logSafe(nodeID), "error", logSafe(err.Error()))
		return nil, restoreErrorf(http.StatusBadGateway, "peer node %s unreachable", nodeID)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if resp.StatusCode != http.StatusCreated {
		logger.Warn("backup: peer refused the restore", "node", logSafe(nodeID), "status", resp.StatusCode,
			"body", logSafe(string(raw[:min(len(raw), 2048)])))
		status := resp.StatusCode
		if status < 400 || status >= 500 {
			status = http.StatusBadGateway
		}
		var e struct {
			Error string `json:"error"`
			Code  string `json:"code"`
		}
		msg := ""
		if json.Unmarshal(raw, &e) == nil {
			msg = sanitizePeerText(e.Error)
		}
		// A target in maintenance keeps its 409 code.
		if e.Code == nodeOutOfServiceCode {
			return nil, &peerRejection{Status: status, Message: msg, Code: e.Code, Body: msg}
		}
		if msg == "" {
			return nil, restoreErrorf(status, "restore on node %s failed (peer answered %d)", nodeID, resp.StatusCode)
		}
		return nil, restoreErrorf(status, "restore on node %s failed (peer answered %d): %s", nodeID, resp.StatusCode, msg)
	}
	var out map[string]interface{}
	if err := json.Unmarshal(raw, &out); err != nil {
		logger.Warn("backup: peer restore answer unreadable", "node", logSafe(nodeID), "error", logSafe(err.Error()))
		return nil, restoreErrorf(http.StatusBadGateway, "restore on node %s returned an unreadable answer", nodeID)
	}
	return out, nil
}

// restoreBackupOnPeer is the holder side of a cross-node restore of b.
func restoreBackupOnPeer(ctx context.Context, vmManager *core_vm.VMManager, b vmBackup, nodeID, name, ownerID, orgID string) (map[string]interface{}, error) {
	addr := vmManager.MigrationPeers()[nodeID]
	if addr == "" {
		return nil, restoreErrorf(http.StatusBadRequest, "node %s is not a registered peer", nodeID)
	}
	if !sha256HexRE.MatchString(b.SHA256) || b.SizeBytes <= 0 {
		return nil, restoreErrorf(http.StatusConflict, "backup has no recorded size and checksum")
	}
	var cfg core_vm.VMConfig
	if err := json.Unmarshal(b.VMConfig, &cfg); err != nil {
		return nil, restoreErrorf(http.StatusInternalServerError, "stored vm config is unreadable")
	}
	ctx, cancel := context.WithTimeout(ctx, backupTransferTimeout()+vmCreateTimeout())
	defer cancel()
	return requestPeerRestore(ctx, nodeID, addr, backupRestoreRequest{
		BackupID: b.ID, SourceNodeID: selfNodeID(), Name: name,
		SizeBytes: b.SizeBytes, SHA256: b.SHA256,
		VCPUs: cfg.VCPUs, CPUShares: cfg.CPUShares, MemoryMB: cfg.MemoryMB, DiskSizeGB: cfg.DiskSizeGB,
		OwnerID: ownerID, OrganizationID: orgID,
	})
}

// registerBackupInternalRoutes mounts the node-to-node backup RPCs on the root
// router (no JWT; the node credential gate instead).
func registerBackupInternalRoutes(root *mux.Router, db *sql.DB, vmManager *core_vm.VMManager, storagePath string) {
	removeStaleIncoming(storagePath)

	// GET streams a completed backup file held by this node.
	root.HandleFunc("/internal/backups/{id}/file", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		id, err := uuid.Parse(mux.Vars(r)["id"])
		if err != nil || db == nil {
			writeJSONError(w, http.StatusNotFound, "backup not found")
			return
		}
		b, err := scanVMBackup(db.QueryRowContext(r.Context(), sqlVMBackupByID, id.String()))
		if errors.Is(err, sql.ErrNoRows) {
			writeJSONError(w, http.StatusNotFound, "backup not found")
			return
		}
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query backup")
			return
		}
		if b.Status != backupStatusCompleted || b.NodeID != selfNodeID() {
			writeJSONError(w, http.StatusConflict, "backup is not a completed backup held by this node")
			return
		}
		f, err := os.Open(b.Path)
		if err != nil {
			writeJSONError(w, http.StatusNotFound, "backup file is missing on this node")
			return
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to stat backup file")
			return
		}
		extendWriteDeadline(w, backupTransferTimeout())
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("X-Backup-SHA256", b.SHA256)
		// ServeContent streams from the file (and honours Range), never
		// holding the image in memory.
		http.ServeContent(w, r, "", st.ModTime(), f)
	}).Methods(http.MethodGet)

	// POST restores a peer-held backup on this node.
	root.HandleFunc("/internal/backups/restore", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		var req backupRestoreRequest
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, "invalid request body")
			return
		}
		parsed, err := uuid.Parse(req.BackupID)
		req.Name = strings.TrimSpace(req.Name)
		switch {
		case err != nil || parsed.String() != req.BackupID:
			writeJSONError(w, http.StatusBadRequest, "invalid backup id")
			return
		case req.Name == "":
			writeJSONError(w, http.StatusBadRequest, "name is required")
			return
		case !sha256HexRE.MatchString(req.SHA256) || req.SizeBytes <= 0:
			writeJSONError(w, http.StatusBadRequest, "size_bytes and sha256 are required")
			return
		case strings.TrimSpace(req.SourceNodeID) == "":
			writeJSONError(w, http.StatusBadRequest, "source_node_id is required")
			return
		}
		extendWriteDeadline(w, backupTransferTimeout()+vmCreateTimeout())
		out, err := receiveBackupRestore(r.Context(), db, vmManager, storagePath, req)
		if err != nil {
			logger.Warn("backup: cross-node restore failed", "backup_id", req.BackupID, "source", logSafe(req.SourceNodeID), "error", err)
			writeRestoreError(w, err)
			return
		}
		writeJSON(w, http.StatusCreated, out)
	}).Methods(http.MethodPost)
}
