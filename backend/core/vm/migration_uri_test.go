package vm

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

// Migration URIs that must never reach QMP: QEMU would run a shell (exec:),
// or open host sockets, fds and files (unix:, fd:, file:).
var rejectedMigrationURIs = []string{
	"",
	"exec:sh -c 'touch /tmp/pwned'",
	"exec:cat > /etc/shadow",
	"unix:/var/run/libvirt/libvirt-sock",
	"fd:3",
	"file:/etc/passwd",
	"rdma:127.0.0.1:4444",
	"TCP:127.0.0.1:4444",
	"tcp:127.0.0.1",
	"tcp:127.0.0.1:",
	"tcp::4444",
	"tcp:127.0.0.1:abc",
	"tcp:127.0.0.1:+4444",
	"tcp:127.0.0.1:65536",
	"tcp:127.0.0.1:4444,ipv6=on",
	"tcp:127.0.0.1:4444 ; reboot",
	"tcp:exec:sh:4444",
	"tcp:host_name:4444",
	"tcp:::1:4444",
	"tcp:[::1:4444",
	"tcp:[127.0.0.1]:4444",
	"tcp:user@host:4444",
	" tcp:127.0.0.1:4444",
}

var acceptedMigrationURIs = []string{
	"tcp:127.0.0.1:4444",
	"tcp:10.0.0.5:49152",
	"tcp:node-b.fabric.internal:65535",
	"tcp:[::1]:4444",
	"tcp:[fd00::5]:1",
}

func TestValidateMigrationURITable(t *testing.T) {
	for _, uri := range acceptedMigrationURIs {
		if err := ValidateMigrationURI(uri); err != nil {
			t.Errorf("ValidateMigrationURI(%q) = %v, want accepted", uri, err)
		}
		if err := ValidateIncomingMigrationURI(uri); err != nil {
			t.Errorf("ValidateIncomingMigrationURI(%q) = %v, want accepted", uri, err)
		}
	}
	for _, uri := range rejectedMigrationURIs {
		if err := ValidateMigrationURI(uri); err == nil {
			t.Errorf("ValidateMigrationURI(%q) accepted, want rejected", uri)
		}
		if err := ValidateIncomingMigrationURI(uri); err == nil {
			t.Errorf("ValidateIncomingMigrationURI(%q) accepted, want rejected", uri)
		}
	}
	// Port 0 (ephemeral listener) is valid only for the incoming side.
	if err := ValidateIncomingMigrationURI("tcp:0.0.0.0:0"); err != nil {
		t.Errorf("incoming tcp:0.0.0.0:0 rejected: %v", err)
	}
	if err := ValidateMigrationURI("tcp:127.0.0.1:0"); err == nil {
		t.Error("outgoing migrate to port 0 accepted")
	}
	if err := ValidateMigrationURI("exec:id"); err == nil || !strings.Contains(err.Error(), `scheme "exec"`) {
		t.Errorf("exec: error should name the refused scheme, got %v", err)
	}
}

func TestValidateNBDMirrorTargetTable(t *testing.T) {
	for _, uri := range []string{
		"nbd://127.0.0.1:10809/" + kvmMigDiskNode,
		"nbd://[::1]:10809/disk0",
		"nbd://node-b:10809/mig-disk_0",
	} {
		if err := ValidateNBDMirrorTarget(uri); err != nil {
			t.Errorf("ValidateNBDMirrorTarget(%q) = %v, want accepted", uri, err)
		}
	}
	for _, uri := range []string{
		"",
		"/etc/passwd",
		"json:{\"driver\":\"file\",\"filename\":\"/etc/shadow\"}",
		"nbd+unix:///disk?socket=/run/x.sock",
		"nbd://127.0.0.1/disk",
		"nbd://127.0.0.1:10809",
		"nbd://127.0.0.1:10809/",
		"nbd://127.0.0.1:10809/../../etc",
		"nbd://127.0.0.1:10809/disk?socket=/tmp/s",
		"ssh://127.0.0.1:22/disk",
	} {
		if err := ValidateNBDMirrorTarget(uri); err == nil {
			t.Errorf("ValidateNBDMirrorTarget(%q) accepted, want rejected", uri)
		}
	}
}

// uriRecordingDriver records whether Migrate was reached.
type uriRecordingDriver struct {
	CoreStubDriver
	calls int32
}

func (d *uriRecordingDriver) SupportsMigrate() bool { return true }
func (d *uriRecordingDriver) Migrate(ctx context.Context, vmID, target string, params map[string]string) error {
	atomic.AddInt32(&d.calls, 1)
	return nil
}

// Entry point 1: VMManager.migrateVM must refuse a caller-supplied URI before
// the driver is called, and leave the VM in its previous state.
func TestMigrateVMRejectsNonTCPURIBeforeDriver(t *testing.T) {
	m, err := NewVMManager(VMManagerConfig{
		DefaultDriver: VMTypeKVM,
		Drivers: map[VMType]VMDriverConfigManager{
			VMTypeKVM: {Enabled: true, Config: map[string]interface{}{}},
		},
		Scheduler: VMSchedulerConfig{Type: "default", Config: map[string]interface{}{}},
	})
	if err != nil {
		t.Fatalf("NewVMManager: %v", err)
	}
	defer m.Shutdown()

	for i, uri := range rejectedMigrationURIs[1:] { // "" means "resolve from the target node"
		cfg := VMConfig{ID: "mig-uri-" + string(rune('a'+i)), Name: "mu", Type: VMTypeKVM, CPUShares: 1000, MemoryMB: 512}
		vm, err := NewVM(cfg)
		if err != nil {
			t.Fatalf("NewVM: %v", err)
		}
		vm.mutex.Lock()
		vm.state = StateRunning
		vm.mutex.Unlock()

		drv := &uriRecordingDriver{}
		resp, err := m.migrateVM(context.Background(), vm, drv, map[string]string{"target_node": "node-b", "uri": uri})
		if err == nil || resp == nil || resp.Success {
			t.Errorf("uri %q: resp=%+v err=%v, want rejection", uri, resp, err)
		}
		if n := atomic.LoadInt32(&drv.calls); n != 0 {
			t.Errorf("uri %q: driver.Migrate called %d times", uri, n)
		}
		if st := vm.State(); st != StateRunning {
			t.Errorf("uri %q: VM state %s after rejection, want running", uri, st)
		}
	}

	// A valid URI still reaches the driver.
	vm, _ := NewVM(VMConfig{ID: "mig-uri-ok", Name: "mu", Type: VMTypeKVM, CPUShares: 1000, MemoryMB: 512})
	vm.mutex.Lock()
	vm.state = StateRunning
	vm.mutex.Unlock()
	drv := &uriRecordingDriver{}
	if _, err := m.migrateVM(context.Background(), vm, drv, map[string]string{"target_node": "node-b", "uri": "tcp:127.0.0.1:59998"}); err != nil {
		t.Fatalf("valid uri: %v", err)
	}
	if atomic.LoadInt32(&drv.calls) != 1 {
		t.Fatal("valid uri did not reach driver.Migrate")
	}
}

// There is no cold migration: asking for "offline" must not run a live one.
func TestMigrateVMRejectsUnknownMigrationType(t *testing.T) {
	m, err := NewVMManager(VMManagerConfig{
		DefaultDriver: VMTypeKVM,
		Drivers: map[VMType]VMDriverConfigManager{
			VMTypeKVM: {Enabled: true, Config: map[string]interface{}{}},
		},
		Scheduler: VMSchedulerConfig{Type: "default", Config: map[string]interface{}{}},
	})
	if err != nil {
		t.Fatalf("NewVMManager: %v", err)
	}
	defer m.Shutdown()
	vm, err := NewVM(VMConfig{ID: "mig-offline", Name: "mo", Type: VMTypeKVM, CPUShares: 1000, MemoryMB: 512})
	if err != nil {
		t.Fatalf("NewVM: %v", err)
	}
	vm.mutex.Lock()
	vm.state = StateRunning
	vm.mutex.Unlock()

	drv := &uriRecordingDriver{}
	resp, err := m.migrateVM(context.Background(), vm, drv, map[string]string{
		"target_node": "node-b", "uri": "tcp:127.0.0.1:59998", "migration_type": "offline",
	})
	if err == nil || resp == nil || resp.Success {
		t.Fatalf("resp=%+v err=%v, want rejection", resp, err)
	}
	if n := atomic.LoadInt32(&drv.calls); n != 0 {
		t.Fatalf("driver.Migrate called %d times", n)
	}
	if st := vm.State(); st != StateRunning {
		t.Fatalf("VM state %s after rejection, want running", st)
	}
}

// Entry point 2: the KVM driver itself refuses bad URIs before dialing QMP
// (there is no QMP socket here, so reaching QMP would fail with a dial error,
// not a validation error).
func TestKVMDriverMigrationEntryPointsRejectBadURIs(t *testing.T) {
	dir := t.TempDir()
	d := &KVMDriverEnhanced{vms: map[string]*KVMVMInfo{
		"src": {ID: "src", State: StateRunning, RuntimeDir: dir},
	}}
	ctx := context.Background()

	for _, uri := range rejectedMigrationURIs[1:] {
		err := d.Migrate(ctx, "src", "tcp:127.0.0.1:4444", map[string]string{"uri": uri})
		if err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Errorf("Migrate uri %q: err = %v, want validation rejection", uri, err)
		}
		if _, _, err := d.migrateBlockWithStats(ctx, "src", uri, "nbd://127.0.0.1:10809/"+kvmMigDiskNode, nil); err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Errorf("block ram uri %q: err = %v, want validation rejection", uri, err)
		}
		destDir := filepath.Join(dir, "dest")
		if _, err := d.StartIncomingWithDisk(ctx, "dst", destDir, uri, "/nonexistent/disk.qcow2", VMConfig{}); err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Errorf("StartIncomingWithDisk uri %q: err = %v, want validation rejection", uri, err)
		}
		if _, _, err := d.StartIncomingBlock(ctx, "dst", destDir, uri, "127.0.0.1", 1<<20, VMConfig{}); err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Errorf("StartIncomingBlock uri %q: err = %v, want validation rejection", uri, err)
		}
		if _, err := os.Stat(destDir); err == nil {
			t.Fatalf("incoming uri %q: dest dir created before validation", uri)
		}
		if err := d.completeDeferredIncoming(&KVMVMInfo{ID: "dst", IncomingURI: uri, RuntimeDir: dir}); err == nil || !strings.Contains(err.Error(), "rejected") {
			t.Errorf("completeDeferredIncoming uri %q: err = %v, want validation rejection", uri, err)
		}
	}

	if _, _, err := d.migrateBlockWithStats(ctx, "src", "tcp:127.0.0.1:4444", "json:{\"driver\":\"file\",\"filename\":\"/etc/shadow\"}", nil); err == nil || !strings.Contains(err.Error(), "rejected") {
		t.Errorf("bad nbd target: err = %v", err)
	}
	if _, _, err := d.StartIncomingBlock(ctx, "dst", filepath.Join(dir, "d2"), "tcp:0.0.0.0:0", "evil/host", 1<<20, VMConfig{}); err == nil || !strings.Contains(err.Error(), "rejected") {
		t.Errorf("bad advertise host: err = %v", err)
	}

	// A valid URI passes validation and only then fails on the missing QMP socket.
	err := d.Migrate(ctx, "src", "tcp:127.0.0.1:4444", nil)
	if err == nil || !strings.Contains(err.Error(), "QMP") {
		t.Errorf("valid uri: err = %v, want a QMP dial error", err)
	}
}
