package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// Each node has its own organizations table and self-registration creates a
// per-account organization on the node that served it. These tests run two
// real, independently migrated databases (node A and node B) and prove that a
// VM of an organization only A knows stays in that organization's scope on B
// -- for a migration, a dispatched create and boot adoption -- and that B's
// usage for it lands on the organization's invoice on A.

const orgLearnSecret = "org-learning-test-secret-0123456789abcdef"

// seedRegisteredOrg creates an organization the way self-registration does,
// on one node only.
func seedRegisteredOrg(t *testing.T, db *sql.DB) string {
	t.Helper()
	org := uuid.NewString()
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, $2, $3)`, org, "acct "+org[:8], "acct-"+org); err != nil {
		t.Fatalf("seed organization: %v", err)
	}
	return org
}

// orgScopeCtx is a non-admin caller whose token names org.
func orgScopeCtx(org string) context.Context {
	ctx := context.WithValue(context.Background(), "role", "viewer")
	return context.WithValue(ctx, "organization_id", org)
}

// assertVMInOrgOnNode checks the VM row carries org, that a caller of org
// sees it and a caller of another org does not, that the organization row
// was learned with a name saying how, and that usage is attributed to org.
func assertVMInOrgOnNode(t *testing.T, db *sql.DB, vmID, org, via string) {
	t.Helper()
	var rowOrg sql.NullString
	if err := db.QueryRow(`SELECT organization_id::text FROM vms WHERE id = $1`, vmID).Scan(&rowOrg); err != nil {
		t.Fatalf("read VM row: %v", err)
	}
	if rowOrg.String != org {
		t.Fatalf("vms.organization_id = %q, want %s", rowOrg.String, org)
	}
	if _, _, visible := requireOrgScope(orgScopeCtx(org), db, vmID); !visible {
		t.Fatal("the VM is not visible to its own organization's scope")
	}
	if _, _, visible := requireOrgScope(orgScopeCtx(uuid.NewString()), db, vmID); visible {
		t.Fatal("the VM is visible to another organization's scope")
	}
	var name string
	if err := db.QueryRow(`SELECT name FROM organizations WHERE id = $1`, org).Scan(&name); err != nil {
		t.Fatalf("learned organization row: %v", err)
	}
	if !strings.Contains(name, "learned via "+via) {
		t.Fatalf("learned organization name = %q, want it to say %q", name, via)
	}
	if got := usageOrgForVM(context.Background(), db, vmID); got != org {
		t.Fatalf("usageOrgForVM = %s, want %s", got, org)
	}
}

// TestOrgLearnedOnMigrationAndInvoicedOnHomeNode: a VM of an organization
// that exists only on node A migrates to node B. B registers it in that
// organization (learning the row), meters usage to it, and A collects that
// usage onto the organization's invoice.
func TestOrgLearnedOnMigrationAndInvoicedOnHomeNode(t *testing.T) {
	sqlA := openTestDBNamed(t, "orglearn_mig_a")
	sqlB := openTestDBNamed(t, "orglearn_mig_b")
	ctx := context.Background()
	t.Setenv("NOVACRON_MIGRATION_SECRET", orgLearnSecret)
	org := seedRegisteredOrg(t, sqlA)

	t.Setenv("NOVACRON_NODE_ID", "node-a")
	managerA := newStubVMManager(t)
	defer managerA.Stop()
	vmID, _, err := createVMLocal(ctx, sqlA, managerA, clusterCreateSpec{Name: "tenant-vm", MemoryMB: 128, VCPUs: 2, OrganizationID: org})
	if err != nil {
		t.Fatalf("create on node A: %v", err)
	}

	t.Setenv("NOVACRON_NODE_ID", "node-b")
	managerB := newStubVMManager(t)
	defer managerB.Stop()
	cfg := core_vm.VMConfig{ID: vmID, Name: "tenant-vm", Type: core_vm.VMTypeKVM, MemoryMB: 128, VCPUs: 2, OrganizationID: org}
	if err := registerMigratedDest(sqlB, managerB, vmID, cfg, "node-b", org, "migration"); err != nil {
		t.Fatalf("register the migrated VM on node B: %v", err)
	}
	assertVMInOrgOnNode(t, sqlB, vmID, org, "migration")

	// Node B meters an hour of 2 vCPUs for the guest, attributed as the
	// vCPU meter does.
	occurred := time.Now().UTC().Add(-time.Minute)
	recordUsageEvent(ctx, sqlB, usageEvent{
		OrganizationID: usageOrgForVM(ctx, sqlB, vmID), EventType: "vcpu_seconds", VMID: vmID,
		SourceNodeID: "node-b", Quantity: 7200, Unit: "vcpu_seconds", OccurredAt: occurred,
	})
	var onB int
	if err := sqlB.QueryRow(`SELECT count(*) FROM usage_events WHERE organization_id = $1 AND vm_id = $2`, org, vmID).Scan(&onB); err != nil || onB != 1 {
		t.Fatalf("usage on node B for the organization = %d (%v), want 1", onB, err)
	}

	// Node A collects B's usage and invoices the organization.
	router := mux.NewRouter()
	registerBillingInternalRoutes(router, sqlB)
	peerB := httptest.NewServer(router)
	defer peerB.Close()
	t.Setenv("NOVACRON_NODE_ID", "node-a")
	res := collectPeerUsage(ctx, sqlA, map[string]string{"node-b": strings.TrimPrefix(peerB.URL, "http://")})
	if res["node-b"].Error != "" || res["node-b"].Imported != 1 {
		t.Fatalf("collect from node B = %+v, want 1 imported", res["node-b"])
	}
	start, end := occurred.Add(-time.Hour), occurred.Add(time.Hour)
	invoiceID, created, err := generateInvoice(ctx, sqlA, org, start, end, usageRates{PerVCPUHour: 0.5})
	if err != nil || !created {
		t.Fatalf("generate invoice on node A: id=%q created=%v err=%v", invoiceID, created, err)
	}
	var total int64
	var invoiceOrg string
	if err := sqlA.QueryRow(`SELECT total_cents, organization_id::text FROM invoices WHERE id = $1`, invoiceID).Scan(&total, &invoiceOrg); err != nil {
		t.Fatalf("read invoice: %v", err)
	}
	// 7200 vCPU seconds = 2 vCPU hours at $0.50.
	if invoiceOrg != org || total != 100 {
		t.Fatalf("invoice org=%s total=%d, want org %s and 100 cents", invoiceOrg, total, org)
	}
}

// TestOrgLearnedOnDispatchedCreate: a create dispatched to node B for an
// organization only node A knows lands in that organization on B.
func TestOrgLearnedOnDispatchedCreate(t *testing.T) {
	sqlA := openTestDBNamed(t, "orglearn_disp_a")
	sqlB := openTestDBNamed(t, "orglearn_disp_b")
	t.Setenv("NOVACRON_MIGRATION_SECRET", orgLearnSecret)
	org := seedRegisteredOrg(t, sqlA)

	t.Setenv("NOVACRON_NODE_ID", "node-b")
	managerB := newStubVMManager(t)
	defer managerB.Stop()
	root := mux.NewRouter()
	registerClusterRoutes(root, root.PathPrefix("/api").Subrouter(), sqlB, managerB, t.TempDir())
	body, _ := json.Marshal(clusterCreateSpec{Name: "dispatched-vm", MemoryMB: 128, VCPUs: 1, OrganizationID: org})
	req := httptest.NewRequest(http.MethodPost, "/internal/vms/create", bytes.NewReader(body))
	req.Header.Set("X-Migration-Secret", orgLearnSecret)
	rec := httptest.NewRecorder()
	root.ServeHTTP(rec, req)
	if rec.Code != http.StatusCreated {
		t.Fatalf("dispatched create = %d %s", rec.Code, rec.Body.String())
	}
	var out struct {
		ID             string `json:"id"`
		OrganizationID string `json:"organization_id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil || out.ID == "" {
		t.Fatalf("decode create answer %s: %v", rec.Body.String(), err)
	}
	if out.OrganizationID != org {
		t.Fatalf("create answer organization_id = %q, want %s", out.OrganizationID, org)
	}
	assertVMInOrgOnNode(t, sqlB, out.ID, org, "a create dispatched by a fabric peer")
}

// TestOrgLearnedOnBootAdoption: node B restarts with a live migrated guest
// whose registration never ran; boot adoption registers it in its
// organization, which node B has never seen.
func TestOrgLearnedOnBootAdoption(t *testing.T) {
	sqlA := openTestDBNamed(t, "orglearn_adopt_a")
	sqlB := openTestDBNamed(t, "orglearn_adopt_b")
	org := seedRegisteredOrg(t, sqlA)
	t.Setenv("NOVACRON_NODE_ID", "node-b")
	managerB := newStubVMManager(t)
	defer managerB.Stop()

	vmBase := t.TempDir()
	vmID := uuid.NewString()
	dir := filepath.Join(vmBase, vmID)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	cfg, _ := json.Marshal(core_vm.VMConfig{ID: vmID, Name: "adopted-vm", Type: core_vm.VMTypeKVM, MemoryMB: 128, VCPUs: 1, OrganizationID: org})
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	// A live process whose command line names qemu and the VM, as the
	// adoption check (pidFileAlive) requires.
	proc := exec.Command("sh", "-c", "sleep 60", "qemu-"+vmID)
	if err := proc.Start(); err != nil {
		t.Fatalf("start stand-in guest: %v", err)
	}
	t.Cleanup(func() { _ = proc.Process.Kill(); _ = proc.Wait() })
	if err := os.WriteFile(filepath.Join(dir, "qemu.pid"), []byte(strconv.Itoa(proc.Process.Pid)), 0o600); err != nil {
		t.Fatal(err)
	}

	reconcileOrphanedMigrationDests(sqlB, vmBase, managerB)
	assertVMInOrgOnNode(t, sqlB, vmID, org, "boot adoption")
	if o, ok := migratedDestRegistrations.get(vmID); !ok || o.Status != migratedDestRegistered {
		t.Fatalf("registration outcome = %+v %v, want registered", o, ok)
	}
}
