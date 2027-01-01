package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// pciCreate posts body to POST /api/vms as a caller with the given role.
func pciCreate(h http.Handler, role string, body map[string]interface{}) *httptest.ResponseRecorder {
	raw, _ := json.Marshal(body)
	req := httptest.NewRequest(http.MethodPost, "/api/vms", bytes.NewReader(raw))
	req = req.WithContext(context.WithValue(req.Context(), "role", role))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

// managerVMDevices are the PCI devices of the only VM the manager holds.
func managerVMDevices(t *testing.T, m *core_vm.VMManager) []string {
	t.Helper()
	vms := m.ListVMs()
	if len(vms) != 1 {
		t.Fatalf("manager holds %d VMs, want 1", len(vms))
	}
	for _, vm := range vms {
		return vm.Config().PCIPassthroughDevices
	}
	return nil
}

func TestCreateVMRefusesPCIDevices(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	h := clusteredCreateHandler(db, mgr, t.TempDir())
	body := map[string]interface{}{"name": "gpu", "memory_mb": 128, "pci_devices": []string{"0000:01:00.0"}}

	for _, tc := range []struct {
		name, role, allowlist, want string
		code                        int
	}{
		{"operator", "operator", "0000:01:00.0", "admin role", http.StatusForbidden},
		{"viewer", "viewer", "0000:01:00.0", "admin role", http.StatusForbidden},
		{"empty allowlist", "admin", "", "disabled", http.StatusBadRequest},
		{"not listed", "super-admin", "0000:02:00.0", "not in this node's NOVACRON_PCI_ALLOWLIST", http.StatusBadRequest},
	} {
		t.Setenv("NOVACRON_PCI_ALLOWLIST", tc.allowlist)
		rec := pciCreate(h, tc.role, body)
		if rec.Code != tc.code || !strings.Contains(rec.Body.String(), tc.want) {
			t.Errorf("%s: %d %s, want %d %q", tc.name, rec.Code, rec.Body.String(), tc.code, tc.want)
		}
	}
	if n := len(mgr.ListVMs()); n != 0 {
		t.Fatalf("a refused request created %d VM(s)", n)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("a refused request touched the database: %v", err)
	}
}

// Auto placement keeps a passthrough guest on this node (a BDF names this
// host's hardware) and the normalized list reaches the VMConfig.
func TestCreateVMPassesAllowlistedPCIDevicesToVMConfig(t *testing.T) {
	t.Setenv("NOVACRON_PCI_ALLOWLIST", "0000:0a:00.0,0000:0a:00.1")
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	expectDrainState(mock, selfNodeID(), "")
	mock.ExpectExec("INSERT INTO vms").WillReturnResult(sqlmock.NewResult(0, 1))
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	peer := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("auto placement dispatched a passthrough VM to a peer")
	}))
	defer peer.Close()
	mgr.RegisterMigrationPeer("peer-b", strings.TrimPrefix(peer.URL, "http://"))

	rec := pciCreate(clusteredCreateHandler(db, mgr, t.TempDir()), "admin", map[string]interface{}{
		"name": "gpu", "memory_mb": 128, "pci_devices": []string{"0000:0A:00.0", " 0000:0a:00.1"},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("create = %d %s", rec.Code, rec.Body.String())
	}
	if got := managerVMDevices(t, mgr); !slices.Equal(got, []string{"0000:0a:00.0", "0000:0a:00.1"}) {
		t.Fatalf("VMConfig pci devices = %v", got)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// An explicit peer gets the device list; that node applies its own allowlist
// (the coordinator's is empty here) through /internal/vms/create.
func TestCreateVMDispatchesPCIDevicesToPeerAllowlist(t *testing.T) {
	const secret = "test-fabric-secret-0123456789abcdef"
	t.Setenv("NOVACRON_MIGRATION_SECRET", secret)
	t.Setenv("NOVACRON_PCI_ALLOWLIST", "")

	var forwarded []byte
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		forwarded, _ = io.ReadAll(r.Body)
		writeJSON(w, http.StatusCreated, map[string]interface{}{"id": "vm-peer"})
	}))
	defer peer.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-b", strings.TrimPrefix(peer.URL, "http://"))

	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	rec := pciCreate(clusteredCreateHandler(db, mgr, t.TempDir()), "admin", map[string]interface{}{
		"name": "gpu", "memory_mb": 128, "node_id": "peer-b", "pci_devices": []string{"0000:03:00.0"},
	})
	if rec.Code != http.StatusCreated {
		t.Fatalf("create = %d %s", rec.Code, rec.Body.String())
	}

	// What the peer received is what its own create RPC is given.
	root := mux.NewRouter()
	registerClusterRoutes(root, root.PathPrefix("/api").Subrouter(), db, mgr, t.TempDir())
	deliver := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/internal/vms/create", bytes.NewReader(forwarded))
		req.Header.Set("X-Migration-Secret", secret)
		rec := httptest.NewRecorder()
		root.ServeHTTP(rec, req)
		return rec
	}
	if rec := deliver(); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "disabled") {
		t.Fatalf("peer with an empty allowlist = %d %s, want 400", rec.Code, rec.Body.String())
	}
	t.Setenv("NOVACRON_PCI_ALLOWLIST", "0000:03:00.0")
	expectDrainState(mock, selfNodeID(), "")
	mock.ExpectExec("INSERT INTO vms").WillReturnResult(sqlmock.NewResult(0, 1))
	if rec := deliver(); rec.Code != http.StatusCreated {
		t.Fatalf("peer with the device listed = %d %s", rec.Code, rec.Body.String())
	}
	if got := managerVMDevices(t, mgr); !slices.Equal(got, []string{"0000:03:00.0"}) {
		t.Fatalf("peer VMConfig pci devices = %v", got)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}
