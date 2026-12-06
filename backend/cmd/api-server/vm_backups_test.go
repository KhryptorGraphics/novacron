package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	"github.com/lib/pq"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const (
	backupOrgA = "aaaaaaaa-1111-1111-1111-aaaaaaaaaaaa"
	backupOrgB = "bbbbbbbb-2222-2222-2222-bbbbbbbbbbbb"
	backupVMID = "cccccccc-3333-3333-3333-cccccccccccc"
	backupID   = "dddddddd-4444-4444-4444-dddddddddddd"
)

func requireQemuImg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("qemu-img"); err != nil {
		t.Skip("skip: qemu-img not installed")
	}
}

func qemuImg(t *testing.T, args ...string) {
	t.Helper()
	if out, err := exec.Command("qemu-img", args...).CombinedOutput(); err != nil {
		t.Fatalf("qemu-img %s: %v: %s", strings.Join(args, " "), err, out)
	}
}

// makeQcow2 writes a qcow2 image whose first MiB is random data, so a copy
// that drops or reorders blocks fails `qemu-img compare`.
func makeQcow2(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	raw := path + ".raw"
	data := make([]byte, 1<<20)
	if _, err := rand.Read(data); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(16 << 20); err != nil {
		t.Fatal(err)
	}
	f.Close()
	qemuImg(t, "convert", "-f", "raw", "-O", "qcow2", raw, path)
	os.Remove(raw)
}

func TestCopyDiskConsistentBackupProducesValidQcow2(t *testing.T) {
	requireQemuImg(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "src.qcow2")
	dst := filepath.Join(dir, "dst.qcow2")
	makeQcow2(t, src)

	if err := copyDiskConsistent(context.Background(), nil, backupVMID, src, dst); err != nil {
		t.Fatalf("copy: %v", err)
	}
	qemuImg(t, "check", dst)
	qemuImg(t, "compare", src, dst)
	if _, err := os.Stat(dst + ".partial"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial file must be gone after success, stat err=%v", err)
	}
}

func TestCopyDiskConsistentBackupFailureLeavesNoPartial(t *testing.T) {
	requireQemuImg(t)
	dir := t.TempDir()
	// The source is gone (the VM's disk vanished between check and copy).
	src := filepath.Join(dir, "missing.qcow2")
	dst := filepath.Join(dir, "dst.qcow2")
	// A stale partial from an earlier attempt must not survive the failure.
	if err := os.WriteFile(dst+".partial", []byte("stale"), 0o600); err != nil {
		t.Fatal(err)
	}

	err := copyDiskConsistent(context.Background(), nil, backupVMID, src, dst)
	if err == nil || !strings.Contains(err.Error(), "qemu-img convert") {
		t.Fatalf("expected a qemu-img convert error, got %v", err)
	}
	for _, p := range []string{dst, dst + ".partial"} {
		if _, serr := os.Stat(p); !errors.Is(serr, os.ErrNotExist) {
			t.Fatalf("%s must not exist after a failed copy, stat err=%v", p, serr)
		}
	}
}

// A running guest is paused for the copy and resumed afterwards.
func TestCopyDiskConsistentBackupResumesRunningGuest(t *testing.T) {
	requireQemuImg(t)
	m := newStubVMManager(t)
	defer m.Shutdown()
	seedManagerVM(t, m, backupVMID)
	if err := m.StartVM(context.Background(), backupVMID); err != nil {
		t.Fatalf("start: %v", err)
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "src.qcow2")
	makeQcow2(t, src)

	if err := copyDiskConsistent(context.Background(), m, backupVMID, src, filepath.Join(dir, "dst.qcow2")); err != nil {
		t.Fatalf("copy: %v", err)
	}
	vm, err := m.GetVM(backupVMID)
	if err != nil {
		t.Fatal(err)
	}
	if vm.State() != core_vm.StateRunning {
		t.Fatalf("guest must be running again after the copy, got %s", vm.State())
	}
}

func TestBackupDirEnv(t *testing.T) {
	t.Setenv("NOVACRON_BACKUP_PATH", "")
	if got := backupDir("/srv/novacron/vms"); got != "/srv/novacron/backups" {
		t.Fatalf("default backup dir: got %s", got)
	}
	t.Setenv("NOVACRON_BACKUP_PATH", "/mnt/backups")
	if got := backupDir("/srv/novacron/vms"); got != "/mnt/backups" {
		t.Fatalf("env backup dir: got %s", got)
	}
}

// --- handler tests (sqlmock) -------------------------------------------------

func newBackupRouter(t *testing.T, db *sql.DB, m *core_vm.VMManager, storagePath string) (*mux.Router, *auth.SimpleAuthManager) {
	t.Helper()
	authMgr := auth.NewSimpleAuthManager("test-secret", db)
	router := mux.NewRouter()
	api := router.PathPrefix("/api").Subrouter()
	api.Use(requireAuth(authMgr, nil))
	registerVMBackupRoutes(api, db, m, storagePath)
	return router, authMgr
}

func newBackupMock(t *testing.T) (*sql.DB, sqlmock.Sqlmock) {
	t.Helper()
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	// Registration fails this node's interrupted backups.
	mock.ExpectExec(`UPDATE vm_backups SET status = 'failed', error = 'interrupted by restart' WHERE status = 'running' AND node_id = \$1`).
		WithArgs(selfNodeID()).WillReturnResult(sqlmock.NewResult(0, 0))
	// ... and writes the sidecars its completed backups lack.
	expectSidecarBackfill(mock, sqlmock.NewRows([]string{"id"}))
	return db, mock
}

func doBackupRequest(t *testing.T, router http.Handler, token, method, path string, body interface{}) *httptest.ResponseRecorder {
	t.Helper()
	var rd *bytes.Reader
	if body != nil {
		rd = bytes.NewReader(marshalBody(t, body))
	} else {
		rd = bytes.NewReader(nil)
	}
	req := httptest.NewRequest(method, path, rd)
	req.Header.Set("Authorization", "Bearer "+token)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}

func managerWithVM(t *testing.T, vmType core_vm.VMType) *core_vm.VMManager {
	t.Helper()
	m, err := core_vm.NewVMManager(core_vm.VMManagerConfig{})
	if err != nil {
		t.Fatalf("NewVMManager: %v", err)
	}
	cfg := core_vm.VMConfig{ID: backupVMID, Name: "web-01", Type: vmType, MemoryMB: 256, VCPUs: 1}
	if vmType == core_vm.VMTypeProcess {
		cfg.Command = "/bin/true"
	}
	vm, err := core_vm.NewVM(cfg)
	if err != nil {
		t.Fatalf("NewVM: %v", err)
	}
	m.AddVM(vm)
	return m
}

func expectVisible(mock sqlmock.Sqlmock, org string, visible bool) {
	mock.ExpectQuery(`SELECT EXISTS \(SELECT 1 FROM vms WHERE id = \$1 AND organization_id = \$2\)`).
		WithArgs(backupVMID, org).
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(visible))
}

func backupRow(org, node, status, path string) *sqlmock.Rows {
	return sqlmock.NewRows([]string{"id", "vm_id", "vm_name", "organization_id", "node_id", "path", "size_bytes", "sha256", "vm_config", "status", "error", "created_at", "completed_at"}).
		AddRow(backupID, backupVMID, "web-01", org, node, path, int64(4096), "ab", []byte(`{"vcpus":1,"memory_mb":256,"disk_size_gb":1}`), status, "", time.Now(), nil)
}

func expectLoadBackup(mock sqlmock.Sqlmock, rows *sqlmock.Rows) {
	mock.ExpectQuery(`SELECT id, vm_id, vm_name, organization_id, node_id, path, size_bytes, sha256, vm_config, status, error, created_at, completed_at FROM vm_backups WHERE id = \$1`).
		WithArgs(backupID).WillReturnRows(rows)
}

func noBackupStart(t *testing.T) *[]string {
	t.Helper()
	started := []string{}
	orig := startBackup
	startBackup = func(_ *sql.DB, _ *core_vm.VMManager, _, id, vmID string) { started = append(started, id+"/"+vmID) }
	t.Cleanup(func() { startBackup = orig })
	return &started
}

func TestVMBackupsCreateRules(t *testing.T) {
	kvmDisk := func(t *testing.T) string {
		storage := t.TempDir()
		if err := os.MkdirAll(filepath.Join(storage, backupVMID), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(storage, backupVMID, "disk.qcow2"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		return storage
	}
	insertRE := `INSERT INTO vm_backups \(id, vm_id, vm_name, organization_id, node_id, path, vm_config\)\s+SELECT \$1, v.id, v.name, v.organization_id, \$3, \$4, \$5 FROM vms v WHERE v.id = \$2`

	cases := []struct {
		name    string
		role    string
		vmType  core_vm.VMType
		disk    bool
		mock    func(sqlmock.Sqlmock)
		want    int
		wantMsg string
		started int
	}{
		{name: "viewer is forbidden", role: "viewer", want: http.StatusForbidden},
		{name: "other organization is hidden", role: "operator", mock: func(m sqlmock.Sqlmock) { expectVisible(m, backupOrgB, false) }, want: http.StatusNotFound},
		{name: "process VM is refused", role: "operator", vmType: core_vm.VMTypeProcess, disk: true,
			mock: func(m sqlmock.Sqlmock) { expectVisible(m, backupOrgB, true) }, want: http.StatusBadRequest, wantMsg: "KVM guests only"},
		{name: "no disk image", role: "operator", vmType: core_vm.VMTypeKVM,
			mock: func(m sqlmock.Sqlmock) { expectVisible(m, backupOrgB, true) }, want: http.StatusConflict, wantMsg: "no disk image"},
		{name: "already running", role: "operator", vmType: core_vm.VMTypeKVM, disk: true,
			mock: func(m sqlmock.Sqlmock) {
				expectVisible(m, backupOrgB, true)
				m.ExpectExec(insertRE).WillReturnError(&pq.Error{Code: "23505"})
			}, want: http.StatusConflict, wantMsg: "already running"},
		{name: "accepted", role: "operator", vmType: core_vm.VMTypeKVM, disk: true,
			mock: func(m sqlmock.Sqlmock) {
				expectVisible(m, backupOrgB, true)
				m.ExpectExec(insertRE).WithArgs(sqlmock.AnyArg(), backupVMID, selfNodeID(), sqlmock.AnyArg(), sqlmock.AnyArg()).
					WillReturnResult(sqlmock.NewResult(0, 1))
			}, want: http.StatusAccepted, started: 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, mock := newBackupMock(t)
			started := noBackupStart(t)
			storage := t.TempDir()
			if tc.disk {
				storage = kvmDisk(t)
			}
			var m *core_vm.VMManager
			if tc.vmType != "" {
				m = managerWithVM(t, tc.vmType)
			} else {
				m = managerWithVM(t, core_vm.VMTypeKVM)
			}
			if tc.mock != nil {
				tc.mock(mock)
			}
			router, authMgr := newBackupRouter(t, db, m, storage)
			rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgB, tc.role), http.MethodPost, "/api/vms/"+backupVMID+"/backups", nil)
			if rec.Code != tc.want {
				t.Fatalf("status: got %d want %d body=%s", rec.Code, tc.want, rec.Body.String())
			}
			if tc.wantMsg != "" && !strings.Contains(rec.Body.String(), tc.wantMsg) {
				t.Fatalf("body %s must mention %q", rec.Body.String(), tc.wantMsg)
			}
			if len(*started) != tc.started {
				t.Fatalf("backups started: got %d want %d", len(*started), tc.started)
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("unmet db expectations: %v", err)
			}
		})
	}
}

func TestVMBackupsReadScope(t *testing.T) {
	t.Run("detail of another organization is 404", func(t *testing.T) {
		db, mock := newBackupMock(t)
		expectLoadBackup(mock, backupRow(backupOrgA, selfNodeID(), "completed", "/x"))
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgB, "viewer"), http.MethodGet, "/api/backups/"+backupID, nil)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("got %d body=%s", rec.Code, rec.Body.String())
		}
	})
	t.Run("detail in scope hides the path from non-admins", func(t *testing.T) {
		db, mock := newBackupMock(t)
		expectLoadBackup(mock, backupRow(backupOrgA, selfNodeID(), "completed", "/secret/path"))
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, "viewer"), http.MethodGet, "/api/backups/"+backupID, nil)
		if rec.Code != http.StatusOK || strings.Contains(rec.Body.String(), "/secret/path") {
			t.Fatalf("got %d body=%s", rec.Code, rec.Body.String())
		}
	})
	t.Run("list is filtered by the caller's organization", func(t *testing.T) {
		db, mock := newBackupMock(t)
		mock.ExpectQuery(regexp.QuoteMeta(sqlScopedVMBackups)).
			WithArgs(false, backupOrgA, nil, 1001).WillReturnRows(backupRow(backupOrgA, selfNodeID(), "completed", "/x"))
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, "viewer"), http.MethodGet, "/api/backups", nil)
		var payload struct {
			Backups []map[string]interface{} `json:"backups"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil || rec.Code != http.StatusOK || len(payload.Backups) != 1 {
			t.Fatalf("got %d body=%s err=%v", rec.Code, rec.Body.String(), err)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("per-VM list for a claimless caller sees unattributed rows only", func(t *testing.T) {
		db, mock := newBackupMock(t)
		mock.ExpectQuery(regexp.QuoteMeta(sqlScopedVMBackups)).
			WithArgs(false, nil, backupVMID, 1001).WillReturnRows(sqlmock.NewRows(nil))
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", "legacy", "viewer"), http.MethodGet, "/api/vms/"+backupVMID+"/backups", nil)
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"backups":[]`) {
			t.Fatalf("got %d body=%s", rec.Code, rec.Body.String())
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("list is bounded by ?limit= and reports truncation", func(t *testing.T) {
		for _, tc := range []struct {
			query     string
			sqlLimit  int
			rows      int
			wantLen   int
			truncated bool
		}{
			{query: "?limit=2", sqlLimit: 3, rows: 3, wantLen: 2, truncated: true},
			{query: "?limit=2", sqlLimit: 3, rows: 2, wantLen: 2, truncated: false},
			{query: "?limit=0", sqlLimit: 1001, rows: 1, wantLen: 1, truncated: false},
			{query: "?limit=10001", sqlLimit: 1001, rows: 1, wantLen: 1, truncated: false},
		} {
			db, mock := newBackupMock(t)
			rows := sqlmock.NewRows([]string{"id", "vm_id", "vm_name", "organization_id", "node_id", "path", "size_bytes", "sha256", "vm_config", "status", "error", "created_at", "completed_at"})
			for i := 0; i < tc.rows; i++ {
				rows.AddRow(fmt.Sprintf("dddddddd-4444-4444-4444-%012d", i), backupVMID, "web-01", backupOrgA, selfNodeID(), "/x", int64(1), "ab", []byte(`{}`), "completed", "", time.Now(), nil)
			}
			mock.ExpectQuery(regexp.QuoteMeta(sqlScopedVMBackups)).
				WithArgs(false, backupOrgA, nil, tc.sqlLimit).WillReturnRows(rows)
			router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
			rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, "viewer"), http.MethodGet, "/api/backups"+tc.query, nil)
			var payload struct {
				Backups   []map[string]interface{} `json:"backups"`
				Truncated bool                     `json:"truncated"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil || rec.Code != http.StatusOK ||
				len(payload.Backups) != tc.wantLen || payload.Truncated != tc.truncated {
				t.Fatalf("%s with %d rows: got %d body=%s", tc.query, tc.rows, rec.Code, rec.Body.String())
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("%s: %v", tc.query, err)
			}
		}
	})
}

func TestVMBackupsRestoreGuard(t *testing.T) {
	existing := filepath.Join(t.TempDir(), "b.qcow2")
	if err := os.WriteFile(existing, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name    string
		role    string
		rows    *sqlmock.Rows
		want    int
		wantMsg string
	}{
		{name: "viewer is forbidden", role: "viewer", want: http.StatusForbidden},
		{name: "other organization is hidden", role: "operator", rows: backupRow(backupOrgB, selfNodeID(), "completed", existing), want: http.StatusNotFound},
		{name: "running backup", role: "operator", rows: backupRow(backupOrgA, selfNodeID(), "running", existing), want: http.StatusConflict, wantMsg: "not completed"},
		{name: "failed backup", role: "operator", rows: backupRow(backupOrgA, selfNodeID(), "failed", existing), want: http.StatusConflict, wantMsg: "not completed"},
		{name: "backup on another node", role: "operator", rows: backupRow(backupOrgA, "node-far", "completed", existing), want: http.StatusConflict, wantMsg: "backup lives on node node-far"},
		{name: "file missing", role: "operator", rows: backupRow(backupOrgA, selfNodeID(), "completed", existing+".gone"), want: http.StatusConflict, wantMsg: "missing"},
		{name: "no vm manager", role: "operator", rows: backupRow(backupOrgA, selfNodeID(), "completed", existing), want: http.StatusServiceUnavailable},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, mock := newBackupMock(t)
			if tc.rows != nil {
				expectLoadBackup(mock, tc.rows)
			}
			router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
			rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, tc.role), http.MethodPost,
				"/api/backups/"+backupID+"/restore", map[string]string{"name": "restored"})
			if rec.Code != tc.want {
				t.Fatalf("status: got %d want %d body=%s", rec.Code, tc.want, rec.Body.String())
			}
			if tc.wantMsg != "" && !strings.Contains(rec.Body.String(), tc.wantMsg) {
				t.Fatalf("body %s must mention %q", rec.Body.String(), tc.wantMsg)
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("unmet db expectations: %v", err)
			}
		})
	}
	t.Run("name is required", func(t *testing.T) {
		db, _ := newBackupMock(t)
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, "operator"), http.MethodPost,
			"/api/backups/"+backupID+"/restore", map[string]string{"name": " "})
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("got %d body=%s", rec.Code, rec.Body.String())
		}
	})
}

func TestVMBackupsDeleteRules(t *testing.T) {
	cases := []struct {
		name string
		role string
		rows *sqlmock.Rows
		want int
	}{
		{name: "viewer is forbidden", role: "viewer", want: http.StatusForbidden},
		{name: "other organization is hidden", role: "operator", rows: backupRow(backupOrgB, selfNodeID(), "completed", "/x"), want: http.StatusNotFound},
		{name: "running backup", role: "operator", rows: backupRow(backupOrgA, selfNodeID(), "running", "/x"), want: http.StatusConflict},
		{name: "backup on another node", role: "operator", rows: backupRow(backupOrgA, "node-far", "completed", "/x"), want: http.StatusConflict},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, mock := newBackupMock(t)
			if tc.rows != nil {
				expectLoadBackup(mock, tc.rows)
			}
			router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
			rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, tc.role), http.MethodDelete, "/api/backups/"+backupID, nil)
			if rec.Code != tc.want {
				t.Fatalf("status: got %d want %d body=%s", rec.Code, tc.want, rec.Body.String())
			}
			if err := mock.ExpectationsWereMet(); err != nil {
				t.Fatalf("unmet db expectations: %v", err)
			}
		})
	}
	t.Run("completed backup: file and row removed", func(t *testing.T) {
		file := filepath.Join(t.TempDir(), "b.qcow2")
		if err := os.WriteFile(file, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		db, mock := newBackupMock(t)
		expectLoadBackup(mock, backupRow(backupOrgA, selfNodeID(), "completed", file))
		mock.ExpectExec(`DELETE FROM vm_backups WHERE id = \$1`).WithArgs(backupID).WillReturnResult(sqlmock.NewResult(0, 1))
		router, authMgr := newBackupRouter(t, db, nil, t.TempDir())
		rec := doBackupRequest(t, router, orgScopeToken(t, authMgr, "u-1", backupOrgA, "operator"), http.MethodDelete, "/api/backups/"+backupID, nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("got %d body=%s", rec.Code, rec.Body.String())
		}
		if _, err := os.Stat(file); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("backup file must be removed, stat err=%v", err)
		}
		if err := mock.ExpectationsWereMet(); err != nil {
			t.Fatal(err)
		}
	})
}

// --- real-Postgres tests -----------------------------------------------------

// seedBackupOrg inserts an organization the vms and vm_backups FKs accept.
func seedBackupOrg(t *testing.T, db *sql.DB, id string) {
	t.Helper()
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $2)`, id, "org-"+id[:8]); err != nil {
		t.Fatalf("seed org: %v", err)
	}
}

func getBackup(t *testing.T, router http.Handler, token, id string) map[string]interface{} {
	t.Helper()
	rec := doBackupRequest(t, router, token, http.MethodGet, "/api/backups/"+id, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET backup %s: %d %s", id, rec.Code, rec.Body.String())
	}
	var out map[string]interface{}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func listBackups(t *testing.T, router http.Handler, token, path string) []map[string]interface{} {
	t.Helper()
	rec := doBackupRequest(t, router, token, http.MethodGet, path, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET %s: %d %s", path, rec.Code, rec.Body.String())
	}
	var out struct {
		Backups []map[string]interface{} `json:"backups"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out.Backups
}

func syncBackups(t *testing.T) {
	t.Helper()
	orig := startBackup
	startBackup = runBackup
	t.Cleanup(func() { startBackup = orig })
}

// TestVMBackupsDBLifecycle drives the routes against a real database: the
// insert-from-vms statement, the completed and failed updates, the one-running
// unique index, the scoped list queries and the delete.
func TestVMBackupsDBLifecycle(t *testing.T) {
	requireQemuImg(t)
	db := openTestDB(t)
	ctx := context.Background()
	seedBackupOrg(t, db, backupOrgA)
	seedBackupOrg(t, db, backupOrgB)
	storage := t.TempDir()
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))

	// The production create path writes the vms row.
	vmID, _, err := createVMLocal(ctx, db, nil, clusterCreateSpec{Name: "db-vm", VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1, OrganizationID: backupOrgA})
	if err != nil {
		t.Fatalf("createVMLocal: %v", err)
	}
	m, err := core_vm.NewVMManager(core_vm.VMManagerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	vm, err := core_vm.NewVM(core_vm.VMConfig{ID: vmID, Name: "db-vm", Type: core_vm.VMTypeKVM, VCPUs: 1, MemoryMB: 256, DiskSizeGB: 1})
	if err != nil {
		t.Fatal(err)
	}
	m.AddVM(vm)
	makeQcow2(t, filepath.Join(storage, vmID, "disk.qcow2"))

	router, authMgr := newBackupRouter(t, db, m, storage)
	tokA := orgScopeToken(t, authMgr, "u-a", backupOrgA, "operator")
	tokB := orgScopeToken(t, authMgr, "u-b", backupOrgB, "operator")
	admin := orgScopeToken(t, authMgr, "u-admin", "", "admin")

	// Completed backup.
	syncBackups(t)
	rec := doBackupRequest(t, router, tokA, http.MethodPost, "/api/vms/"+vmID+"/backups", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("create backup: %d %s", rec.Code, rec.Body.String())
	}
	var created struct {
		BackupID string `json:"backup_id"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &created)
	b := getBackup(t, router, tokA, created.BackupID)
	if b["status"] != "completed" || b["vm_name"] != "db-vm" || b["organization_id"] != backupOrgA || b["node_id"] != selfNodeID() || b["completed_at"] == nil {
		t.Fatalf("unexpected completed backup: %v", b)
	}
	path := backupFilePath(storage, created.BackupID)
	size, sum, err := fileDigest(path)
	if err != nil {
		t.Fatal(err)
	}
	if int64(b["size_bytes"].(float64)) != size || b["sha256"] != sum {
		t.Fatalf("recorded size/sha %v/%v, file %d/%s", b["size_bytes"], b["sha256"], size, sum)
	}
	qemuImg(t, "check", path)
	var cfgVCPUs int
	if err := db.QueryRow(`SELECT (vm_config->>'vcpus')::int FROM vm_backups WHERE id = $1`, created.BackupID).Scan(&cfgVCPUs); err != nil || cfgVCPUs != 1 {
		t.Fatalf("stored vm_config vcpus=%d err=%v", cfgVCPUs, err)
	}

	// A second running backup of the same VM is refused by the unique index.
	if _, err := db.Exec(`INSERT INTO vm_backups (vm_id, vm_name, node_id, path, vm_config) VALUES ($1, 'db-vm', $2, '/p', '{}')`, vmID, selfNodeID()); err != nil {
		t.Fatalf("seed running backup: %v", err)
	}
	if rec := doBackupRequest(t, router, tokA, http.MethodPost, "/api/vms/"+vmID+"/backups", nil); rec.Code != http.StatusConflict {
		t.Fatalf("second running backup: got %d %s", rec.Code, rec.Body.String())
	}
	if _, err := db.Exec(`DELETE FROM vm_backups WHERE path = '/p'`); err != nil {
		t.Fatal(err)
	}

	// A copy failure is recorded as failed with its error.
	if err := os.Remove(filepath.Join(storage, vmID, "disk.qcow2")); err != nil {
		t.Fatal(err)
	}
	var failedID string
	if err := db.QueryRow(`INSERT INTO vm_backups (vm_id, vm_name, organization_id, node_id, path, vm_config) VALUES ($1, 'db-vm', $2, $3, '/f', '{}') RETURNING id`, vmID, backupOrgA, selfNodeID()).Scan(&failedID); err != nil {
		t.Fatal(err)
	}
	runBackup(db, m, storage, failedID, vmID)
	f := getBackup(t, router, tokA, failedID)
	if f["status"] != "failed" || !strings.Contains(f["error"].(string), "no disk image") {
		t.Fatalf("unexpected failed backup: %v", f)
	}

	// Scoped lists.
	if got := listBackups(t, router, tokA, "/api/vms/"+vmID+"/backups"); len(got) != 2 {
		t.Fatalf("org A per-VM list: %d", len(got))
	}
	if got := listBackups(t, router, tokB, "/api/backups"); len(got) != 0 {
		t.Fatalf("org B must see nothing, got %d", len(got))
	}
	if got := listBackups(t, router, tokB, "/api/vms/"+vmID+"/backups"); len(got) != 0 {
		t.Fatalf("org B per-VM list must be empty, got %d", len(got))
	}
	if got := listBackups(t, router, admin, "/api/backups"); len(got) != 2 || got[0]["path"] == nil {
		t.Fatalf("admin list: %v", got)
	}
	// The bounded statement runs on postgres: one row of two, truncated.
	rec = doBackupRequest(t, router, admin, http.MethodGet, "/api/backups?limit=1", nil)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"truncated":true`) || len(listBackups(t, router, admin, "/api/backups?limit=1")) != 1 {
		t.Fatalf("limited admin list: %d %s", rec.Code, rec.Body.String())
	}

	// Delete removes the file and the row.
	if rec := doBackupRequest(t, router, tokA, http.MethodDelete, "/api/backups/"+created.BackupID, nil); rec.Code != http.StatusOK {
		t.Fatalf("delete: %d %s", rec.Code, rec.Body.String())
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("backup file must be removed, stat err=%v", err)
	}
	if rec := doBackupRequest(t, router, tokA, http.MethodGet, "/api/backups/"+created.BackupID, nil); rec.Code != http.StatusNotFound {
		t.Fatalf("deleted backup must 404, got %d", rec.Code)
	}
}

// TestVMBackupsDBInterruptedByRestart: registration fails this node's running
// rows and leaves other nodes' rows alone.
func TestVMBackupsDBInterruptedByRestart(t *testing.T) {
	db := openTestDB(t)
	var mine, theirs string
	if err := db.QueryRow(`INSERT INTO vm_backups (vm_id, vm_name, node_id, path, vm_config) VALUES ($1, 'a', $2, '/a', '{}') RETURNING id`, backupVMID, selfNodeID()).Scan(&mine); err != nil {
		t.Fatal(err)
	}
	if err := db.QueryRow(`INSERT INTO vm_backups (vm_id, vm_name, node_id, path, vm_config) VALUES ($1, 'b', 'node-far', '/b', '{}') RETURNING id`, backupID).Scan(&theirs); err != nil {
		t.Fatal(err)
	}
	storage := t.TempDir()
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(storage, "backups"))
	if err := os.MkdirAll(backupDir(storage), 0o700); err != nil {
		t.Fatal(err)
	}
	stale := filepath.Join(backupDir(storage), mine+".qcow2.partial")
	if err := os.WriteFile(stale, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}

	newBackupRouter(t, db, nil, storage)

	var status, msg string
	if err := db.QueryRow(`SELECT status, error FROM vm_backups WHERE id = $1`, mine).Scan(&status, &msg); err != nil || status != "failed" || msg != "interrupted by restart" {
		t.Fatalf("own running backup: status=%s error=%q err=%v", status, msg, err)
	}
	if err := db.QueryRow(`SELECT status FROM vm_backups WHERE id = $1`, theirs).Scan(&status); err != nil || status != "running" {
		t.Fatalf("other node's backup must stay running: status=%s err=%v", status, err)
	}
	if _, err := os.Stat(stale); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale partial must be removed, stat err=%v", err)
	}
}

// TestVMBackupsDBRestoreRoundTrip backs up a real KVM disk and restores it as
// a new VM through the real KVM driver: the restored disk is a qcow2 built
// from the backup file (createDiskImage's `qemu-img convert` of the image).
func TestVMBackupsDBRestoreRoundTrip(t *testing.T) {
	requireQemuImg(t)
	db := openTestDB(t)
	ctx := context.Background()
	seedBackupOrg(t, db, backupOrgA)
	storage := t.TempDir()
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))

	vmCfg := core_vm.DefaultVMManagerConfig()
	vmCfg.Drivers[core_vm.VMTypeKVM] = core_vm.VMDriverConfigManager{Enabled: true, Config: map[string]interface{}{"vm_path": storage}}
	m, err := core_vm.NewVMManager(vmCfg)
	if err != nil {
		t.Skipf("skip: KVM driver unavailable: %v", err)
	}
	defer m.Shutdown()

	srcID, _, err := createVMLocal(ctx, db, m, clusterCreateSpec{Name: "src", VCPUs: 1, MemoryMB: 128, DiskSizeGB: 1, OrganizationID: backupOrgA})
	if err != nil {
		t.Skipf("skip: KVM create unavailable here: %v", err)
	}
	srcDisk := vmDiskImagePath(storage, srcID)
	if srcDisk == "" {
		t.Fatalf("source VM has no disk under %s", storage)
	}

	router, authMgr := newBackupRouter(t, db, m, storage)
	tok := orgScopeToken(t, authMgr, "u-a", backupOrgA, "operator")
	syncBackups(t)
	rec := doBackupRequest(t, router, tok, http.MethodPost, "/api/vms/"+srcID+"/backups", nil)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("backup: %d %s", rec.Code, rec.Body.String())
	}
	var created struct {
		BackupID string `json:"backup_id"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &created)
	if b := getBackup(t, router, tok, created.BackupID); b["status"] != "completed" {
		t.Fatalf("backup did not complete: %v", b)
	}

	rec = doBackupRequest(t, router, tok, http.MethodPost, "/api/backups/"+created.BackupID+"/restore", map[string]string{"name": "restored"})
	if rec.Code != http.StatusCreated {
		t.Fatalf("restore: %d %s", rec.Code, rec.Body.String())
	}
	var restored map[string]interface{}
	_ = json.Unmarshal(rec.Body.Bytes(), &restored)
	newID, _ := restored["id"].(string)
	newDisk := vmDiskImagePath(storage, newID)
	if newDisk == "" {
		t.Fatalf("restored VM %s has no disk", newID)
	}
	qemuImg(t, "check", newDisk)
	qemuImg(t, "compare", backupFilePath(storage, created.BackupID), newDisk)

	var name, org string
	var cores int
	if err := db.QueryRow(`SELECT name, organization_id, cpu_cores FROM vms WHERE id = $1`, newID).Scan(&name, &org, &cores); err != nil {
		t.Fatalf("restored vms row: %v", err)
	}
	if name != "restored" || org != backupOrgA || cores != 1 {
		t.Fatalf("restored row: name=%s org=%s cores=%d", name, org, cores)
	}
}

// TestVMBackupStatementsAgainstPostgres runs each vm_backups statement on a
// migrated database: the scoped list honours every scope and VM filter, the
// node listing only this node's completed rows, and completion its RETURNING.
func TestVMBackupStatementsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	seedBackupOrg(t, db, backupOrgA)
	seedBackupOrg(t, db, backupOrgB)
	const vmX, vmY = "eeeeeeee-1111-4000-8000-000000000001", "eeeeeeee-1111-4000-8000-000000000002"
	insert := func(vmID string, org interface{}, node, status string) string {
		t.Helper()
		var id string
		if err := db.QueryRow(`INSERT INTO vm_backups (vm_id, vm_name, organization_id, node_id, path, vm_config, status)
			VALUES ($1, 'v', $2, $3, '/p', '{}', $4) RETURNING id`, vmID, org, node, status).Scan(&id); err != nil {
			t.Fatalf("seed backup: %v", err)
		}
		return id
	}
	idA := insert(vmX, backupOrgA, selfNodeID(), "completed")
	insert(vmX, backupOrgB, "node-far", "completed")
	idNull := insert(vmY, nil, selfNodeID(), "completed")
	running := insert(vmY, nil, selfNodeID(), "running")

	scoped := func(isAdmin bool, org, vm interface{}, limit int) []string {
		t.Helper()
		rows, err := db.Query(sqlScopedVMBackups, isAdmin, org, vm, limit)
		if err != nil {
			t.Fatalf("scoped list: %v", err)
		}
		defer rows.Close()
		var ids []string
		for rows.Next() {
			b, err := scanVMBackup(rows)
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, b.ID)
		}
		return ids
	}
	for _, tc := range []struct {
		name    string
		isAdmin bool
		org, vm interface{}
		limit   int
		want    int
	}{
		{"admin", true, nil, nil, 10, 4},
		{"admin one vm", true, nil, vmX, 10, 2},
		{"admin limit", true, nil, nil, 1, 1},
		{"org A", false, backupOrgA, nil, 10, 1},
		{"org A other vm", false, backupOrgA, vmY, 10, 0},
		{"claim-less", false, nil, nil, 10, 2},
		{"claim-less one vm", false, nil, vmY, 10, 2},
		{"claim-less org A's vm", false, nil, vmX, 10, 0},
	} {
		if got := scoped(tc.isAdmin, tc.org, tc.vm, tc.limit); len(got) != tc.want {
			t.Fatalf("%s: got %d rows %v, want %d", tc.name, len(got), got, tc.want)
		}
	}
	if got := scoped(false, backupOrgA, nil, 10); got[0] != idA {
		t.Fatalf("org A sees %v, want only %s", got, idA)
	}

	rows, err := db.Query(sqlCompletedVMBackupsOnNode, selfNodeID())
	if err != nil {
		t.Fatal(err)
	}
	var onNode []string
	for rows.Next() {
		b, err := scanVMBackup(rows)
		if err != nil {
			t.Fatal(err)
		}
		onNode = append(onNode, b.ID)
	}
	rows.Close()
	sort.Strings(onNode)
	want := []string{idA, idNull}
	sort.Strings(want)
	if strings.Join(onNode, ",") != strings.Join(want, ",") {
		t.Fatalf("completed on this node = %v, want %v", onNode, want)
	}

	if b, err := scanVMBackup(db.QueryRow(sqlVMBackupByID, idA)); err != nil || b.OrgID.String != backupOrgA {
		t.Fatalf("by id: %+v %v", b, err)
	}
	b, err := scanVMBackup(db.QueryRow(sqlCompleteVMBackup, running, int64(42), "abc"))
	if err != nil || b.Status != "completed" || b.SizeBytes != 42 || b.SHA256 != "abc" || !b.CompletedAt.Valid {
		t.Fatalf("complete: %+v %v", b, err)
	}
}
