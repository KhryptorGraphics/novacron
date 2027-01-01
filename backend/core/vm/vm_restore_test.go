package vm

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// After a restart the manager and the KVM driver start empty. A VM that was
// stopped must be reloaded from its directory so it can be started and deleted
// again; before Restore it 404'd and a delete left its disk behind.
func TestRestoreStoppedVMAfterRestart(t *testing.T) {
	base := t.TempDir()
	// The driver struct is built directly: its constructor requires a qemu
	// binary, which CI runners do not have and this path never runs.
	driver := &KVMDriverEnhanced{vmBasePath: base, vms: map[string]*KVMVMInfo{}}
	manager := &VMManager{
		vms:           map[string]*VM{},
		tenantUsage:   map[string]*tenantResourceUsage{},
		driverFactory: func(VMConfig) (VMDriver, error) { return driver, nil },
	}

	config := VMConfig{ID: "vm-1", Name: "restored", Type: VMTypeKVM, CPUShares: 2048, MemoryMB: 768, TenantID: "org-1"}
	vmDir := filepath.Join(base, config.ID)
	if err := os.MkdirAll(vmDir, 0o755); err != nil {
		t.Fatal(err)
	}
	disk := filepath.Join(vmDir, "disk.qcow2")
	if err := os.WriteFile(disk, []byte("disk"), 0o600); err != nil {
		t.Fatal(err)
	}

	if err := manager.Restore(config, false); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	vm, err := manager.GetVM(config.ID)
	if err != nil {
		t.Fatalf("GetVM after Restore: %v", err)
	}
	if vm.State() != StateStopped {
		t.Fatalf("state = %s, want stopped", vm.State())
	}
	if state, err := driver.GetStatus(context.Background(), config.ID); err != nil || state != StateStopped {
		t.Fatalf("driver status = %q, %v; want stopped", state, err)
	}
	if got := driver.vms[config.ID].DiskPath; got != disk {
		t.Fatalf("disk path = %s, want %s", got, disk)
	}
	// A second restore (startup calls it per row) must not double-count.
	if err := manager.Restore(config, false); err != nil {
		t.Fatalf("second Restore: %v", err)
	}
	if _, memory := manager.GetCurrentAllocations(); memory != 768 {
		t.Fatalf("allocated memory = %d, want 768", memory)
	}
	if usage := manager.tenantUsage["org-1"]; usage == nil || usage.VMCount != 1 || usage.MemoryMB != 768 {
		t.Fatalf("tenant usage = %+v, want one VM of 768 MB", usage)
	}

	if err := manager.DeleteVM(context.Background(), config.ID); err != nil {
		t.Fatalf("DeleteVM: %v", err)
	}
	if _, err := os.Stat(vmDir); !os.IsNotExist(err) {
		t.Fatalf("VM directory survived delete: %v", err)
	}
	if _, memory := manager.GetCurrentAllocations(); memory != 0 {
		t.Fatalf("allocated memory after delete = %d, want 0", memory)
	}
}

// A shared-storage migration destination keeps its disk outside its own VM
// directory; the recorded path must survive a restart, and a VM whose disk is
// gone must not be registered at all.
func TestRestoreUsesRecordedDiskPath(t *testing.T) {
	base := t.TempDir()
	driver := &KVMDriverEnhanced{vmBasePath: base, vms: map[string]*KVMVMInfo{}}
	manager := &VMManager{
		vms:           map[string]*VM{},
		tenantUsage:   map[string]*tenantResourceUsage{},
		driverFactory: func(VMConfig) (VMDriver, error) { return driver, nil },
	}
	shared := filepath.Join(t.TempDir(), "shared.qcow2")
	if err := os.WriteFile(shared, []byte("disk"), 0o600); err != nil {
		t.Fatal(err)
	}

	if err := manager.Restore(VMConfig{ID: "migrated", Name: "m", Type: VMTypeKVM, DiskPath: shared}, false); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	info := driver.vms["migrated"]
	if info.DiskPath != shared || driver.runtimeDir(info) != filepath.Join(base, "migrated") {
		t.Fatalf("disk = %s, runtime dir = %s", info.DiskPath, driver.runtimeDir(info))
	}

	err := manager.Restore(VMConfig{ID: "gone", Name: "g", Type: VMTypeKVM}, false)
	if err == nil {
		t.Fatal("Restore of a VM without a disk succeeded")
	}
	if _, gerr := manager.GetVM("gone"); gerr == nil {
		t.Fatal("VM without a disk was registered")
	}
}
