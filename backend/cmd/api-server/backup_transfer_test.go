//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

const transferSecret = "transfer-test-secret"

// randomFile writes n random bytes to path and returns their hex SHA-256.
func randomFile(t *testing.T, path string, n int) string {
	t.Helper()
	data := make([]byte, n)
	if _, err := rand.Read(data); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// dirEntries lists a directory's names; a missing directory is empty.
func dirEntries(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	return names
}

func backupRowWith(org, path string, size int64, sum string) *sqlmock.Rows {
	return sqlmock.NewRows([]string{"id", "vm_id", "vm_name", "organization_id", "node_id", "path", "size_bytes", "sha256", "vm_config", "status", "error", "created_at", "completed_at"}).
		AddRow(backupID, backupVMID, "web-01", org, selfNodeID(), path, size, sum,
			[]byte(`{"vcpus":2,"cpu_shares":512,"memory_mb":256,"disk_size_gb":1}`), "completed", "", time.Now(), time.Now())
}

// fileHolder serves GET /internal/backups/{id}/file from a fixed handler.
func fileHolder(t *testing.T, h http.HandlerFunc) (addr string) {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return strings.TrimPrefix(srv.URL, "http://")
}

func TestFetchBackupFile(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", transferSecret)
	payload := bytes.Repeat([]byte("backup-bytes-"), 4096)
	sum := sha256.Sum256(payload)
	goodSum := hex.EncodeToString(sum[:])

	serve := func(body []byte, status int) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("X-Migration-Secret") != transferSecret {
				http.Error(w, "forbidden", http.StatusForbidden)
				return
			}
			if r.URL.Path != "/internal/backups/"+backupID+"/file" {
				http.NotFound(w, r)
				return
			}
			w.WriteHeader(status)
			_, _ = w.Write(body)
		}
	}
	cases := []struct {
		name    string
		handler http.HandlerFunc
		size    int64
		sum     string
		wantErr string
	}{
		{name: "verified copy", handler: serve(payload, http.StatusOK), size: int64(len(payload)), sum: goodSum},
		{name: "hash mismatch", handler: serve(payload, http.StatusOK), size: int64(len(payload)), sum: strings.Repeat("0", 64), wantErr: "sha256"},
		{name: "short stream", handler: serve(payload[:100], http.StatusOK), size: int64(len(payload)), sum: goodSum, wantErr: "received 100 bytes"},
		{name: "oversized stream", handler: serve(append(append([]byte{}, payload...), 'x'), http.StatusOK), size: int64(len(payload)), sum: goodSum, wantErr: "expected"},
		{name: "holder refuses", handler: serve([]byte(`{"error":"backup file is missing on this node"}`), http.StatusNotFound), size: 1, sum: goodSum, wantErr: "missing on this node"},
		{name: "stream cut mid-transfer", handler: func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Length", fmt.Sprint(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload[:1000])
			w.(http.Flusher).Flush()
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
		}, size: int64(len(payload)), sum: goodSum, wantErr: "interrupted"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			addr := fileHolder(t, tc.handler)
			dst := filepath.Join(t.TempDir(), "incoming", "copy.qcow2")
			if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
				t.Fatal(err)
			}
			err := fetchBackupFile(context.Background(), "holder", addr, backupID, tc.size, tc.sum, dst)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("fetch: %v", err)
				}
				got, rerr := os.ReadFile(dst)
				if rerr != nil || !bytes.Equal(got, payload) {
					t.Fatalf("fetched copy differs (err %v, %d bytes)", rerr, len(got))
				}
			} else {
				var re *backupRestoreError
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) || !errors.As(err, &re) || re.status != http.StatusBadGateway {
					t.Fatalf("err = %v, want a 502 mentioning %q", err, tc.wantErr)
				}
				if names := dirEntries(t, filepath.Dir(dst)); len(names) != 0 {
					t.Fatalf("a failed transfer must leave no file, found %v", names)
				}
			}
		})
	}
	t.Run("no credential for the holder", func(t *testing.T) {
		t.Setenv("NOVACRON_MIGRATION_SECRET", "")
		err := fetchBackupFile(context.Background(), "holder", "127.0.0.1:1", backupID, 1, goodSum, filepath.Join(t.TempDir(), "x"))
		var re *backupRestoreError
		if !errors.As(err, &re) || re.status != http.StatusServiceUnavailable {
			t.Fatalf("err = %v, want 503", err)
		}
	})
}

// crossNodeFixture is a holder api-server (JWT routes + internal routes on a
// sqlmock database) and a target that serves only the internal routes.
type crossNodeFixture struct {
	holder      *httptest.Server
	holderMock  sqlmock.Sqlmock
	authMgr     *auth.SimpleAuthManager
	backupFile  string
	backupDir   string
	createCalls int
	createSpec  clusterCreateSpec
	createImage []byte
	mu          sync.Mutex
}

func newCrossNodeFixture(t *testing.T, createErr error) *crossNodeFixture {
	t.Helper()
	t.Setenv("NOVACRON_MIGRATION_SECRET", transferSecret)
	f := &crossNodeFixture{backupDir: filepath.Join(t.TempDir(), "backups")}
	t.Setenv("NOVACRON_BACKUP_PATH", f.backupDir)
	storage := t.TempDir()

	orig := restoreCreateVM
	restoreCreateVM = func(_ context.Context, _ *sql.DB, _ *core_vm.VMManager, spec clusterCreateSpec) (string, string, error) {
		f.mu.Lock()
		defer f.mu.Unlock()
		f.createCalls++
		f.createSpec = spec
		f.createImage, _ = os.ReadFile(spec.TrustedImagePath)
		if createErr != nil {
			return "", "", createErr
		}
		return "eeeeeeee-5555-5555-5555-eeeeeeeeeeee", "running", nil
	}
	t.Cleanup(func() { restoreCreateVM = orig })

	// Target: internal routes only, no database (the fake create needs none).
	targetMgr, err := core_vm.NewVMManager(core_vm.VMManagerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	targetRouter := mux.NewRouter()
	registerBackupInternalRoutes(targetRouter, nil, targetMgr, storage)
	target := httptest.NewServer(targetRouter)
	t.Cleanup(target.Close)

	// Holder.
	db, mock := newBackupMock(t)
	f.holderMock = mock
	holderMgr, err := core_vm.NewVMManager(core_vm.VMManagerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	holderMgr.RegisterMigrationPeer("node-b", strings.TrimPrefix(target.URL, "http://"))
	router, authMgr := newBackupRouter(t, db, holderMgr, storage)
	registerBackupInternalRoutes(router, db, holderMgr, storage)
	f.authMgr = authMgr
	f.holder = httptest.NewServer(router)
	t.Cleanup(f.holder.Close)
	// Both nodes run in this process under one NOVACRON_NODE_ID, so the
	// target knows the holder by that id.
	targetMgr.RegisterMigrationPeer(selfNodeID(), strings.TrimPrefix(f.holder.URL, "http://"))
	f.backupFile = filepath.Join(f.backupDir, backupID+".qcow2")
	return f
}

func (f *crossNodeFixture) restore(t *testing.T, body map[string]string) (int, map[string]interface{}) {
	t.Helper()
	data, _ := json.Marshal(body)
	req, _ := http.NewRequest(http.MethodPost, f.holder.URL+"/api/backups/"+backupID+"/restore", bytes.NewReader(data))
	req.Header.Set("Authorization", "Bearer "+orgScopeToken(t, f.authMgr, "u-1", backupOrgA, "operator"))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var out map[string]interface{}
	_ = json.Unmarshal(raw, &out)
	return resp.StatusCode, out
}

func TestCrossNodeRestore(t *testing.T) {
	t.Run("restores on the peer and removes the fetched copy", func(t *testing.T) {
		f := newCrossNodeFixture(t, nil)
		sum := randomFile(t, f.backupFile, 3<<20+17)
		size := int64(3<<20 + 17)
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, size, sum)) // restore route
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, size, sum)) // file RPC
		code, out := f.restore(t, map[string]string{"name": "restored", "node_id": "node-b"})
		if code != http.StatusCreated {
			t.Fatalf("restore: %d %v", code, out)
		}
		if out["restored_from"] != backupID || out["id"] != "eeeeeeee-5555-5555-5555-eeeeeeeeeeee" {
			t.Fatalf("answer: %v", out)
		}
		want, _ := os.ReadFile(f.backupFile)
		if f.createCalls != 1 || !bytes.Equal(f.createImage, want) {
			t.Fatalf("create calls %d, image %d bytes (want the backup's %d)", f.createCalls, len(f.createImage), len(want))
		}
		s := f.createSpec
		if s.Name != "restored" || s.VCPUs != 2 || s.CPUShares != 512 || s.MemoryMB != 256 || s.DiskSizeGB != 1 || s.OrganizationID != backupOrgA || s.OwnerID != "u-1" {
			t.Fatalf("create spec = %+v", s)
		}
		if names := dirEntries(t, filepath.Join(f.backupDir, "incoming")); len(names) != 0 {
			t.Fatalf("fetched copy must be removed, found %v", names)
		}
		if err := f.holderMock.ExpectationsWereMet(); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("hash mismatch is a 502 and leaves nothing", func(t *testing.T) {
		f := newCrossNodeFixture(t, nil)
		randomFile(t, f.backupFile, 4096)
		bad := strings.Repeat("a", 64)
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, bad))
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, bad))
		code, out := f.restore(t, map[string]string{"name": "restored", "node_id": "node-b"})
		if code != http.StatusBadGateway || !strings.Contains(fmt.Sprint(out["error"]), "sha256") {
			t.Fatalf("restore: %d %v", code, out)
		}
		if f.createCalls != 0 {
			t.Fatal("no VM may be created from an unverified copy")
		}
		if names := dirEntries(t, filepath.Join(f.backupDir, "incoming")); len(names) != 0 {
			t.Fatalf("a rejected transfer must leave no file, found %v", names)
		}
	})

	t.Run("failed create on the peer is a 502 and the copy is removed", func(t *testing.T) {
		f := newCrossNodeFixture(t, errors.New("qemu-img convert: disk full"))
		sum := randomFile(t, f.backupFile, 4096)
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, sum))
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, sum))
		code, out := f.restore(t, map[string]string{"name": "restored", "node_id": "node-b"})
		if code != http.StatusBadGateway || !strings.Contains(fmt.Sprint(out["error"]), "node-b") {
			t.Fatalf("restore: %d %v", code, out)
		}
		if f.createCalls != 1 {
			t.Fatalf("create calls %d", f.createCalls)
		}
		if names := dirEntries(t, filepath.Join(f.backupDir, "incoming")); len(names) != 0 {
			t.Fatalf("fetched copy must be removed after a failed create, found %v", names)
		}
	})

	t.Run("unknown target node is a 400", func(t *testing.T) {
		f := newCrossNodeFixture(t, nil)
		sum := randomFile(t, f.backupFile, 4096)
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, sum))
		code, out := f.restore(t, map[string]string{"name": "restored", "node_id": "node-zz"})
		if code != http.StatusBadRequest || !strings.Contains(fmt.Sprint(out["error"]), "node-zz") {
			t.Fatalf("restore: %d %v", code, out)
		}
	})

	t.Run("own node id restores locally from the held file", func(t *testing.T) {
		f := newCrossNodeFixture(t, nil)
		sum := randomFile(t, f.backupFile, 4096)
		expectLoadBackup(f.holderMock, backupRowWith(backupOrgA, f.backupFile, 4096, sum))
		code, out := f.restore(t, map[string]string{"name": "restored", "node_id": selfNodeID()})
		if code != http.StatusCreated || out["node_id"] != selfNodeID() || f.createCalls != 1 || f.createSpec.TrustedImagePath != f.backupFile || f.createSpec.Image != "" {
			t.Fatalf("local restore: %d %v (creates %d, image %q)", code, out, f.createCalls, f.createSpec.TrustedImagePath)
		}
		if names := dirEntries(t, filepath.Join(f.backupDir, "incoming")); len(names) != 0 {
			t.Fatalf("a local restore transfers nothing, found %v", names)
		}
		if _, err := os.Stat(f.backupFile); err != nil {
			t.Fatalf("a local restore must keep the backup file: %v", err)
		}
	})
}

func TestBackupInternalRoutesRequireNodeCredential(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", transferSecret)
	router := mux.NewRouter()
	registerBackupInternalRoutes(router, nil, nil, t.TempDir())
	for _, tc := range []struct{ method, path string }{
		{http.MethodGet, "/internal/backups/" + backupID + "/file"},
		{http.MethodPost, "/internal/backups/restore"},
	} {
		for _, secret := range []string{"", "wrong"} {
			req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(`{}`))
			if secret != "" {
				req.Header.Set("X-Migration-Secret", secret)
			}
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusForbidden {
				t.Fatalf("%s %s with secret %q: got %d", tc.method, tc.path, secret, rec.Code)
			}
		}
	}
}

func TestBackupFileRouteServesOnlyCompletedLocalBackups(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", transferSecret)
	file := filepath.Join(t.TempDir(), "b.qcow2")
	sum := randomFile(t, file, 8192)
	cases := []struct {
		name string
		rows *sqlmock.Rows
		want int
	}{
		{name: "completed and local", rows: backupRowWith(backupOrgA, file, 8192, sum), want: http.StatusOK},
		{name: "running", rows: backupRow(backupOrgA, selfNodeID(), "running", file), want: http.StatusConflict},
		{name: "held elsewhere", rows: backupRow(backupOrgA, "node-far", "completed", file), want: http.StatusConflict},
		{name: "file gone", rows: backupRowWith(backupOrgA, file+".gone", 8192, sum), want: http.StatusNotFound},
		{name: "unknown backup", rows: sqlmock.NewRows([]string{"id"}), want: http.StatusNotFound},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			db, mock, err := sqlmock.New()
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			expectLoadBackup(mock, tc.rows)
			router := mux.NewRouter()
			registerBackupInternalRoutes(router, db, nil, t.TempDir())
			req := httptest.NewRequest(http.MethodGet, "/internal/backups/"+backupID+"/file", nil)
			req.Header.Set("X-Migration-Secret", transferSecret)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != tc.want {
				t.Fatalf("got %d want %d: %s", rec.Code, tc.want, rec.Body.String())
			}
			if tc.want == http.StatusOK {
				got := sha256.Sum256(rec.Body.Bytes())
				if hex.EncodeToString(got[:]) != sum || rec.Header().Get("X-Backup-SHA256") != sum {
					t.Fatal("served bytes or checksum header differ from the backup")
				}
			}
		})
	}
}

func TestBackupTransferTimeoutEnv(t *testing.T) {
	for raw, want := range map[string]time.Duration{"": 30 * time.Minute, "2h": 2 * time.Hour, "garbage": 30 * time.Minute, "-1s": 30 * time.Minute} {
		t.Setenv("NOVACRON_BACKUP_TRANSFER_TIMEOUT", raw)
		if got := backupTransferTimeout(); got != want {
			t.Fatalf("%q: got %v want %v", raw, got, want)
		}
	}
}

func TestRemoveStaleIncoming(t *testing.T) {
	t.Setenv("NOVACRON_BACKUP_PATH", filepath.Join(t.TempDir(), "backups"))
	storage := t.TempDir()
	in := incomingBackupDir(storage)
	for _, n := range []string{"a.qcow2.partial", "b.qcow2"} {
		randomFile(t, filepath.Join(in, n), 10)
	}
	keep := filepath.Join(backupDir(storage), backupID+".qcow2")
	randomFile(t, keep, 10)
	removeStaleIncoming(storage)
	if names := dirEntries(t, in); len(names) != 0 {
		t.Fatalf("stale incoming files left: %v", names)
	}
	if _, err := os.Stat(keep); err != nil {
		t.Fatalf("a held backup must not be touched: %v", err)
	}
}
