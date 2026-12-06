//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/google/uuid"

	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

func expectSidecarBackfill(mock sqlmock.Sqlmock, rows *sqlmock.Rows) {
	mock.ExpectQuery(`SELECT id, vm_id, vm_name, organization_id, node_id, path, size_bytes, sha256, vm_config, status, error, created_at, completed_at FROM vm_backups WHERE status = 'completed' AND node_id = \$1`).
		WithArgs(selfNodeID()).WillReturnRows(rows)
}

func readSidecar(t *testing.T, storage, id string) backupSidecar {
	t.Helper()
	data, err := os.ReadFile(backupSidecarPath(storage, id))
	if err != nil {
		t.Fatalf("read sidecar: %v", err)
	}
	var sc backupSidecar
	if err := json.Unmarshal(data, &sc); err != nil {
		t.Fatal(err)
	}
	return sc
}

// stageBackup writes a random backup file and a matching sidecar; mutate may
// corrupt the sidecar before it is written.
func stageBackup(t *testing.T, storage, id string, mutate func(*backupSidecar)) backupSidecar {
	t.Helper()
	sum := randomFile(t, backupFilePath(storage, id), 8192)
	sc := backupSidecar{
		FormatVersion: backupSidecarVersion, BackupID: id, VMID: backupVMID, VMName: "web-" + id[:4],
		OrganizationID: backupOrgA, VCPUs: 2, CPUShares: 512, MemoryMB: 256, DiskSizeGB: 1,
		NodeID: "node-lost", SizeBytes: 8192, SHA256: sum,
		CreatedAt: time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC), CompletedAt: time.Date(2026, 12, 1, 10, 1, 0, 0, time.UTC),
	}
	if mutate != nil {
		mutate(&sc)
	}
	if err := writeBackupSidecar(storage, sc); err != nil {
		t.Fatal(err)
	}
	return sc
}

func TestBackupSidecarBackfill(t *testing.T) {
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	storage := t.TempDir()
	withFile := filepath.Join(backupDir(storage), backupID+".qcow2")
	sum := randomFile(t, withFile, 4096)
	goneID := uuid.NewString()

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	rows := sqlmock.NewRows([]string{"id", "vm_id", "vm_name", "organization_id", "node_id", "path", "size_bytes", "sha256", "vm_config", "status", "error", "created_at", "completed_at"}).
		AddRow(backupID, backupVMID, "web-01", backupOrgA, selfNodeID(), withFile, int64(4096), sum,
			[]byte(`{"vcpus":2,"memory_mb":512,"disk_size_gb":3}`), "completed", "", time.Now(), time.Now()).
		AddRow(goneID, backupVMID, "web-02", nil, selfNodeID(), withFile+".gone", int64(1), sum,
			[]byte(`{}`), "completed", "", time.Now(), time.Now())
	expectSidecarBackfill(mock, rows)
	backfillBackupSidecars(context.Background(), db, storage)

	sc := readSidecar(t, storage, backupID)
	if sc.FormatVersion != 1 || sc.VMName != "web-01" || sc.OrganizationID != backupOrgA || sc.VCPUs != 2 || sc.MemoryMB != 512 ||
		sc.DiskSizeGB != 3 || sc.NodeID != selfNodeID() || sc.SizeBytes != 4096 || sc.SHA256 != sum || sc.CreatedAt.IsZero() {
		t.Fatalf("sidecar = %+v", sc)
	}
	if _, err := os.Stat(backupSidecarPath(storage, goneID)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("no sidecar may describe a missing file, stat err=%v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestRunBackupWritesSidecar(t *testing.T) {
	requireQemuImg(t)
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	storage := t.TempDir()
	makeQcow2(t, filepath.Join(storage, backupVMID, "disk.qcow2"))
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	var size int64
	var sum string
	mock.ExpectQuery(`UPDATE vm_backups SET status = 'completed', size_bytes = \$2, sha256 = \$3, completed_at = NOW\(\) WHERE id = \$1\s+RETURNING id, vm_id, vm_name, organization_id, node_id, path, size_bytes, sha256, vm_config, status, error, created_at, completed_at`).
		WithArgs(backupID, sqlmock.AnyArg(), sqlmock.AnyArg()).
		WillReturnRows(sqlmock.NewRows([]string{"id", "vm_id", "vm_name", "organization_id", "node_id", "path", "size_bytes", "sha256", "vm_config", "status", "error", "created_at", "completed_at"}).
			AddRow(backupID, backupVMID, "web-01", backupOrgA, selfNodeID(), backupFilePath(storage, backupID), int64(123), "f00d",
				[]byte(`{"vcpus":1,"memory_mb":256,"disk_size_gb":1}`), "completed", "", time.Now(), time.Now()))
	runBackup(db, nil, storage, backupID, backupVMID)
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
	size, sum, err = fileDigest(backupFilePath(storage, backupID))
	if err != nil || size == 0 || sum == "" {
		t.Fatalf("backup file: %d %s %v", size, sum, err)
	}
	// The sidecar carries what the database recorded for the backup.
	if sc := readSidecar(t, storage, backupID); sc.VMName != "web-01" || sc.SHA256 != "f00d" || sc.SizeBytes != 123 || sc.MemoryMB != 256 {
		t.Fatalf("sidecar = %+v", sc)
	}
}

func TestImportBackups(t *testing.T) {
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	storage := t.TempDir()
	ids := map[string]string{}
	for _, k := range []string{"new", "known", "tampered", "nofile", "version", "mismatchid"} {
		ids[k] = uuid.NewString()
	}
	newSC := stageBackup(t, storage, ids["new"], nil)
	stageBackup(t, storage, ids["known"], nil)
	stageBackup(t, storage, ids["tampered"], func(sc *backupSidecar) { sc.SHA256 = strings.Repeat("b", 64) })
	stageBackup(t, storage, ids["nofile"], nil)
	if err := os.Remove(backupFilePath(storage, ids["nofile"])); err != nil {
		t.Fatal(err)
	}
	stageBackup(t, storage, ids["version"], func(sc *backupSidecar) { sc.FormatVersion = 99 })
	stageBackup(t, storage, ids["mismatchid"], nil)
	// Point the last sidecar at another backup id by rewriting it in place.
	data, _ := os.ReadFile(backupSidecarPath(storage, ids["mismatchid"]))
	_ = os.WriteFile(backupSidecarPath(storage, ids["mismatchid"]), []byte(strings.ReplaceAll(string(data), ids["mismatchid"], ids["new"])), 0o600)
	orphan := uuid.NewString()
	randomFile(t, backupFilePath(storage, orphan), 64)

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.MatchExpectationsInOrder(false)
	exists := func(id string, known bool) {
		mock.ExpectQuery(`SELECT EXISTS \(SELECT 1 FROM vm_backups WHERE id = \$1\)`).WithArgs(id).
			WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(known))
	}
	exists(ids["new"], false)
	exists(ids["known"], true)
	exists(ids["tampered"], false)
	exists(ids["nofile"], false)
	mock.ExpectExec(`INSERT INTO vm_backups \(id, vm_id, vm_name, organization_id, node_id, path, size_bytes, sha256, vm_config, status, created_at, completed_at\)\s+VALUES \(\$1, \$2, \$3, \(SELECT o.id FROM organizations o WHERE o.id = NULLIF\(\$4, ''\)::uuid\), \$5, \$6, \$7, \$8, \$9, 'completed', \$10, \$11\)\s+ON CONFLICT \(id\) DO NOTHING`).
		WithArgs(ids["new"], backupVMID, newSC.VMName, backupOrgA, selfNodeID(), backupFilePath(storage, ids["new"]), int64(8192), newSC.SHA256,
			sqlmock.AnyArg(), newSC.CreatedAt, newSC.CompletedAt).
		WillReturnResult(sqlmock.NewResult(0, 1))

	res, err := importBackups(context.Background(), db, storage)
	if err != nil {
		t.Fatal(err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
	reasons := map[string]string{}
	for _, e := range res.Rejected {
		reasons[e.BackupID] = e.Reason
	}
	if len(res.Imported) != 1 || res.Imported[0].BackupID != ids["new"] {
		t.Fatalf("imported = %+v", res.Imported)
	}
	if len(res.Skipped) != 1 || res.Skipped[0].BackupID != ids["known"] || res.Skipped[0].Reason != "already registered" {
		t.Fatalf("skipped = %+v", res.Skipped)
	}
	for id, want := range map[string]string{
		ids["tampered"]: "sha256 mismatch", ids["nofile"]: "is missing", ids["version"]: "format_version",
		ids["mismatchid"]: "does not match its file name", orphan: "no sidecar",
	} {
		if !strings.Contains(reasons[id], want) {
			t.Fatalf("rejection of %s = %q, want %q (all: %+v)", id, reasons[id], want, res.Rejected)
		}
	}
	if len(res.Rejected) != 5 {
		t.Fatalf("rejected = %+v", res.Rejected)
	}
}

func TestBackupImportRoute(t *testing.T) {
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	for _, role := range []string{"viewer", "operator"} {
		db, _ := newBackupMock(t)
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, role), http.MethodPost, "/api/backups/import", nil)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("%s: got %d", role, rec.Code)
		}
	}
	db, mock := newBackupMock(t)
	router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
	rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-admin", "", "admin"), http.MethodPost, "/api/backups/import", nil)
	var out backupImportResult
	if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil || out.Imported == nil || len(out.Imported)+len(out.Skipped)+len(out.Rejected) != 0 {
		t.Fatalf("empty import: %d %s", rec.Code, rec.Body.String())
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestVMBackupsDBImportAfterDatabaseLoss: a real backup's sidecar re-registers
// it after its row is gone; a second import is a no-op; a tampered file is
// rejected; delete removes the sidecar.
func TestVMBackupsDBImportAfterDatabaseLoss(t *testing.T) {
	requireQemuImg(t)
	db := openTestDB(t)
	ctx := context.Background()
	seedBackupOrg(t, db, backupOrgA)
	storage := t.TempDir()
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	vmID := createBackupSourceVM(t, db, storage)

	router, authMgr := newBackupRouter(t, db, managerWithKVMVM(t, vmID), storage)
	tok := orgScopeToken(t, authMgr, "u-a", backupOrgA, "operator")
	admin := orgScopeToken(t, authMgr, "u-admin", "", "admin")
	syncBackups(t)
	rec := doBackupRequest(t, router, tok, http.MethodPost, "/api/vms/"+vmID+"/backups", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("backup: %d %s", rec.Code, rec.Body.String())
	}
	var created struct {
		BackupID string `json:"backup_id"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &created)
	before := getBackup(t, router, tok, created.BackupID)
	sc := readSidecar(t, storage, created.BackupID)
	if sc.SHA256 != before["sha256"] || sc.VMName != "db-vm" || sc.OrganizationID != backupOrgA || sc.NodeID != selfNodeID() || sc.MemoryMB != 256 {
		t.Fatalf("sidecar %+v does not describe backup %v", sc, before)
	}

	// A completed backup whose sidecar is missing (taken before sidecars
	// existed) gets one when the routes are registered at boot.
	if err := os.Remove(backupSidecarPath(storage, created.BackupID)); err != nil {
		t.Fatal(err)
	}
	newBackupRouter(t, db, nil, storage)
	if again := readSidecar(t, storage, created.BackupID); again != sc {
		t.Fatalf("backfilled sidecar %+v differs from the original %+v", again, sc)
	}

	// The database loses the row.
	if _, err := db.ExecContext(ctx, `DELETE FROM vm_backups`); err != nil {
		t.Fatal(err)
	}
	importOnce := func() backupImportResult {
		rec := doBackupRequest(t, router, admin, http.MethodPost, "/api/backups/import", nil)
		var out backupImportResult
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &out) != nil {
			t.Fatalf("import: %d %s", rec.Code, rec.Body.String())
		}
		return out
	}
	if out := importOnce(); len(out.Imported) != 1 || out.Imported[0].BackupID != created.BackupID || len(out.Rejected) != 0 {
		t.Fatalf("first import: %+v", out)
	}
	after := getBackup(t, router, tok, created.BackupID)
	for _, k := range []string{"status", "sha256", "size_bytes", "vm_name", "organization_id", "node_id"} {
		if after[k] != before[k] {
			t.Fatalf("imported %s = %v, was %v", k, after[k], before[k])
		}
	}
	var cfgMem int
	if err := db.QueryRow(`SELECT (vm_config->>'memory_mb')::int FROM vm_backups WHERE id = $1`, created.BackupID).Scan(&cfgMem); err != nil || cfgMem != 256 {
		t.Fatalf("imported vm_config memory=%d err=%v", cfgMem, err)
	}
	if out := importOnce(); len(out.Imported) != 0 || len(out.Skipped) != 1 {
		t.Fatalf("second import must be a no-op: %+v", out)
	}

	// Tampered bytes are refused.
	if _, err := db.ExecContext(ctx, `DELETE FROM vm_backups`); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(backupFilePath(storage, created.BackupID), os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.Write([]byte("x"))
	f.Close()
	if out := importOnce(); len(out.Imported) != 0 || len(out.Rejected) != 1 || !strings.Contains(out.Rejected[0].Reason, "size mismatch") {
		t.Fatalf("tampered import: %+v", out)
	}
	var n int
	if err := db.QueryRow(`SELECT COUNT(*) FROM vm_backups`).Scan(&n); err != nil || n != 0 {
		t.Fatalf("a rejected backup must not be registered: %d %v", n, err)
	}
}

// createBackupSourceVM writes a vms row in org A and a qcow2 disk for it.
func createBackupSourceVM(t *testing.T, db *sql.DB, storage string) string {
	t.Helper()
	vmID, _, err := createVMLocal(context.Background(), db, nil, clusterCreateSpec{Name: "db-vm", VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1, OrganizationID: backupOrgA})
	if err != nil {
		t.Fatalf("createVMLocal: %v", err)
	}
	makeQcow2(t, filepath.Join(storage, vmID, "disk.qcow2"))
	return vmID
}

// managerWithKVMVM is a VM manager that knows vmID as a KVM guest (stopped).
func managerWithKVMVM(t *testing.T, vmID string) *core_vm.VMManager {
	t.Helper()
	m, err := core_vm.NewVMManager(core_vm.VMManagerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	vm, err := core_vm.NewVM(core_vm.VMConfig{ID: vmID, Name: "db-vm", Type: core_vm.VMTypeKVM, VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.AddVM(vm)
	return m
}
