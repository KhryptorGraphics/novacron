//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/google/uuid"

	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Backup sidecars: every completed backup file <id>.qcow2 gets <id>.json next
// to it, carrying what a restore needs. A node whose database is lost (or a
// node handed another node's backup directory) re-registers its files from
// the sidecars with POST /api/backups/import; each file is re-hashed first.

// backupSidecarVersion is the sidecar format this server writes and reads.
const backupSidecarVersion = 1

type backupSidecar struct {
	FormatVersion  int       `json:"format_version"`
	BackupID       string    `json:"backup_id"`
	VMID           string    `json:"vm_id"`
	VMName         string    `json:"vm_name"`
	OrganizationID string    `json:"organization_id,omitempty"`
	VCPUs          int       `json:"vcpus"`
	CPUShares      int       `json:"cpu_shares,omitempty"`
	MemoryMB       int       `json:"memory_mb"`
	DiskSizeGB     int       `json:"disk_size_gb"`
	NodeID         string    `json:"node_id"` // the node that took the backup
	SizeBytes      int64     `json:"size_bytes"`
	SHA256         string    `json:"sha256"`
	CreatedAt      time.Time `json:"created_at"`
	CompletedAt    time.Time `json:"completed_at"`
}

var sha256HexRE = regexp.MustCompile(`^[0-9a-f]{64}$`)

// backupSidecarPath is the sidecar of one backup. backupID is a uuid, so the
// name cannot leave backupDir.
func backupSidecarPath(storagePath, backupID string) string {
	return filepath.Join(backupDir(storagePath), backupID+".json")
}

// sidecarFor builds the sidecar of a completed backup row.
func sidecarFor(b vmBackup) backupSidecar {
	var cfg core_vm.VMConfig
	_ = json.Unmarshal(b.VMConfig, &cfg)
	sc := backupSidecar{
		FormatVersion: backupSidecarVersion,
		BackupID:      b.ID, VMID: b.VMID, VMName: b.VMName,
		VCPUs: vcpusOrDefault(cfg.VCPUs), CPUShares: cfg.CPUShares, MemoryMB: cfg.MemoryMB, DiskSizeGB: cfg.DiskSizeGB,
		NodeID: b.NodeID, SizeBytes: b.SizeBytes, SHA256: b.SHA256,
		CreatedAt: b.CreatedAt.UTC(),
	}
	if b.OrgID.Valid {
		sc.OrganizationID = b.OrgID.String
	}
	if b.CompletedAt.Valid {
		sc.CompletedAt = b.CompletedAt.Time.UTC()
	}
	return sc
}

// writeBackupSidecar writes the sidecar atomically (temp file + rename), so a
// crash never leaves a half-written one for import to trip over.
func writeBackupSidecar(storagePath string, sc backupSidecar) error {
	data, err := json.MarshalIndent(sc, "", "  ")
	if err != nil {
		return err
	}
	final := backupSidecarPath(storagePath, sc.BackupID)
	tmp := final + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o600); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, final); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// vmConfigFromSidecar is the vm_config stored for an imported backup: exactly
// the fields a restore reads.
func vmConfigFromSidecar(sc backupSidecar) ([]byte, error) {
	return json.Marshal(core_vm.VMConfig{
		ID: sc.VMID, Name: sc.VMName, Type: core_vm.VMTypeKVM,
		VCPUs: sc.VCPUs, CPUShares: sc.CPUShares, MemoryMB: sc.MemoryMB, DiskSizeGB: sc.DiskSizeGB,
	})
}

// validate checks a sidecar read from disk against the file name it came from.
func (sc backupSidecar) validate(fileID string) error {
	switch {
	case sc.FormatVersion != backupSidecarVersion:
		return fmt.Errorf("unsupported sidecar format_version %d", sc.FormatVersion)
	case sc.BackupID != fileID:
		return fmt.Errorf("sidecar backup_id %q does not match its file name", sc.BackupID)
	case strings.TrimSpace(sc.VMName) == "":
		return errors.New("sidecar has no vm_name")
	case !sha256HexRE.MatchString(sc.SHA256):
		return errors.New("sidecar sha256 is not a hex SHA-256")
	case sc.SizeBytes <= 0:
		return errors.New("sidecar size_bytes must be positive")
	case sc.MemoryMB < 0 || sc.VCPUs < 0 || sc.DiskSizeGB < 0 || sc.CPUShares < 0:
		return errors.New("sidecar sizes must not be negative")
	}
	if _, err := uuid.Parse(sc.VMID); err != nil {
		return errors.New("sidecar vm_id is not a uuid")
	}
	if sc.OrganizationID != "" {
		if _, err := uuid.Parse(sc.OrganizationID); err != nil {
			return errors.New("sidecar organization_id is not a uuid")
		}
	}
	return nil
}

type backupImportEntry struct {
	BackupID string `json:"backup_id"`
	VMName   string `json:"vm_name,omitempty"`
	Reason   string `json:"reason,omitempty"`
}

type backupImportResult struct {
	Imported []backupImportEntry `json:"imported"`
	Skipped  []backupImportEntry `json:"skipped"`
	Rejected []backupImportEntry `json:"rejected"`
}

// importBackups registers every backup file in this node's backup directory
// that carries a valid sidecar, whose bytes still match it, and which this
// node's vm_backups table does not know. Re-running it imports nothing new.
func importBackups(ctx context.Context, db *sql.DB, storagePath string) (backupImportResult, error) {
	res := backupImportResult{Imported: []backupImportEntry{}, Skipped: []backupImportEntry{}, Rejected: []backupImportEntry{}}
	dir := backupDir(storagePath)
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return res, nil
	}
	if err != nil {
		return res, fmt.Errorf("read backup directory: %w", err)
	}
	have := make(map[string]bool, len(entries))
	for _, e := range entries {
		have[e.Name()] = true
	}
	// os.ReadDir returns the entries sorted by name, so reports are stable.
	for _, e := range entries {
		name := e.Name()
		var id string
		switch {
		case strings.HasSuffix(name, ".json"):
			id = strings.TrimSuffix(name, ".json")
		case strings.HasSuffix(name, ".qcow2"):
			// A backup file without a sidecar cannot be described; report it.
			id = strings.TrimSuffix(name, ".qcow2")
			if _, err := uuid.Parse(id); err == nil && !have[id+".json"] {
				res.Rejected = append(res.Rejected, backupImportEntry{BackupID: id, Reason: "no sidecar " + id + ".json"})
			}
			continue
		default:
			continue
		}
		parsed, err := uuid.Parse(id)
		if err != nil || parsed.String() != id {
			continue // not a backup sidecar
		}
		entry, outcome, err := importOneBackup(ctx, db, storagePath, id, have[id+".qcow2"])
		if err != nil {
			return res, err
		}
		switch outcome {
		case "imported":
			res.Imported = append(res.Imported, entry)
		case "skipped":
			res.Skipped = append(res.Skipped, entry)
		default:
			res.Rejected = append(res.Rejected, entry)
		}
	}
	return res, nil
}

// importOneBackup handles one sidecar. outcome is imported, skipped or
// rejected; err is only a database failure, which aborts the import.
func importOneBackup(ctx context.Context, db *sql.DB, storagePath, id string, fileExists bool) (backupImportEntry, string, error) {
	entry := backupImportEntry{BackupID: id}
	data, err := os.ReadFile(backupSidecarPath(storagePath, id))
	if err != nil {
		entry.Reason = "unreadable sidecar: " + err.Error()
		return entry, "rejected", nil
	}
	var sc backupSidecar
	if err := json.Unmarshal(data, &sc); err != nil {
		entry.Reason = "invalid sidecar JSON: " + err.Error()
		return entry, "rejected", nil
	}
	entry.VMName = sc.VMName
	if err := sc.validate(id); err != nil {
		entry.Reason = err.Error()
		return entry, "rejected", nil
	}
	var known bool
	if err := db.QueryRowContext(ctx, `SELECT EXISTS (SELECT 1 FROM vm_backups WHERE id = $1)`, id).Scan(&known); err != nil {
		return entry, "", fmt.Errorf("look up backup %s: %w", id, err)
	}
	if known {
		entry.Reason = "already registered"
		return entry, "skipped", nil
	}
	if !fileExists {
		entry.Reason = "backup file " + id + ".qcow2 is missing"
		return entry, "rejected", nil
	}
	path := backupFilePath(storagePath, id)
	size, sum, err := fileDigest(path)
	if err != nil {
		entry.Reason = "cannot read backup file: " + err.Error()
		return entry, "rejected", nil
	}
	if size != sc.SizeBytes {
		entry.Reason = fmt.Sprintf("size mismatch: file has %d bytes, sidecar says %d", size, sc.SizeBytes)
		return entry, "rejected", nil
	}
	if sum != sc.SHA256 {
		entry.Reason = "sha256 mismatch: file " + sum + ", sidecar " + sc.SHA256
		return entry, "rejected", nil
	}
	cfg, err := vmConfigFromSidecar(sc)
	if err != nil {
		entry.Reason = err.Error()
		return entry, "rejected", nil
	}
	completed := sc.CompletedAt
	if completed.IsZero() {
		completed = time.Now().UTC()
	}
	created := sc.CreatedAt
	if created.IsZero() {
		created = completed
	}
	// The file lives here now, so node_id is this node: restores and deletes
	// are served by the node holding the bytes. An organization this node's
	// directory does not know is stored as NULL (admin-visible only).
	res, err := db.ExecContext(ctx, `
		INSERT INTO vm_backups (id, vm_id, vm_name, organization_id, node_id, path, size_bytes, sha256, vm_config, status, created_at, completed_at)
		VALUES ($1, $2, $3, (SELECT o.id FROM organizations o WHERE o.id = NULLIF($4, '')::uuid), $5, $6, $7, $8, $9, 'completed', $10, $11)
		ON CONFLICT (id) DO NOTHING`,
		id, sc.VMID, sc.VMName, sc.OrganizationID, selfNodeID(), path, size, sum, string(cfg), created, completed)
	if err != nil {
		return entry, "", fmt.Errorf("register backup %s: %w", id, err)
	}
	if n, _ := res.RowsAffected(); n == 0 {
		entry.Reason = "already registered"
		return entry, "skipped", nil
	}
	return entry, "imported", nil
}

// backfillBackupSidecars writes the sidecar of every completed backup on this
// node that has none (backups taken before sidecars existed), so they too
// survive the loss of this node's database.
func backfillBackupSidecars(ctx context.Context, db *sql.DB, storagePath string) {
	rows, err := db.QueryContext(ctx,
		`SELECT `+vmBackupColumns+` FROM vm_backups WHERE status = 'completed' AND node_id = $1`, selfNodeID())
	if err != nil {
		logger.Warn("backup: could not list backups for sidecar backfill", "error", err)
		return
	}
	defer rows.Close()
	for rows.Next() {
		b, err := scanVMBackup(rows)
		if err != nil {
			logger.Warn("backup: sidecar backfill scan", "error", err)
			return
		}
		if _, err := os.Stat(backupSidecarPath(storagePath, b.ID)); err == nil {
			continue
		}
		if _, err := os.Stat(b.Path); err != nil {
			continue // the file is gone; there is nothing to describe
		}
		if err := writeBackupSidecar(storagePath, sidecarFor(b)); err != nil {
			logger.Warn("backup: write sidecar", "backup_id", b.ID, "error", err)
		}
	}
}
