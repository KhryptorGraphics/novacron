package vm

import (
	"fmt"
	"net"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

// The guest console (VNC) is unauthenticated: qemu must be told to listen on
// loopback only, never on 0.0.0.0/[::] as a bare "-vnc :N" does.
func TestBuildQEMUArgsVNCLoopbackOnly(t *testing.T) {
	d := &KVMDriverEnhanced{qemuBinaryPath: "/usr/bin/qemu-system-x86_64", vmBasePath: t.TempDir()}
	tmp := t.TempDir()
	args := d.buildQEMUArgs(&KVMVMInfo{
		ID: "vnc", DiskPath: filepath.Join(tmp, "disk.qcow2"),
		MonitorPath: filepath.Join(tmp, "mon.sock"), VNCPort: 5907,
		Config: VMConfig{MemoryMB: 128, CPUShares: 1},
	})
	if got := argValue(args, "-vnc"); got != "127.0.0.1:7" {
		t.Fatalf("-vnc = %q, want 127.0.0.1:7", got)
	}
}

// Real qemu: the VNC listener exists only on 127.0.0.1.
func TestKVMVNCListensOnLoopbackOnlyRealQEMU(t *testing.T) {
	qemuBin, _ := findQemuAndCirros()
	if qemuBin == "" {
		t.Skip("skip: no qemu-system for this arch")
	}
	if _, err := exec.LookPath("qemu-img"); err != nil {
		t.Skip("skip: qemu-img not installed")
	}
	base := t.TempDir()
	drv, err := newKVMDriverEnhanced(qemuBin, filepath.Join(base, "vms"), realQEMUStartupTimeout)
	if err != nil {
		t.Skipf("skip: KVM driver init failed: %v", err)
	}
	d := drv.(*KVMDriverEnhanced)
	ctx := t.Context()
	const id = "vnc-real"
	if _, err := d.Create(ctx, VMConfig{ID: id, Name: id, Type: VMTypeKVM, MemoryMB: 128, CPUShares: 1, DiskSizeGB: 1}); err != nil {
		t.Fatalf("create: %v", err)
	}
	defer func() { _ = d.Delete(t.Context(), id) }()
	if err := d.Start(ctx, id); err != nil {
		t.Fatalf("start: %v", err)
	}
	defer func() { _ = d.Stop(t.Context(), id) }()

	d.vmLock.RLock()
	port := d.vms[id].VNCPort
	d.vmLock.RUnlock()
	addrs := listenAddrsForPort(t, port)
	if len(addrs) == 0 {
		t.Fatalf("qemu has no VNC listener on %d", port)
	}
	for _, a := range addrs {
		if a != fmt.Sprintf("0100007F:%04X", port) {
			t.Fatalf("VNC listens on %s, want only 127.0.0.1:%d", a, port)
		}
	}
	c, err := net.DialTimeout("tcp", fmt.Sprintf("127.0.0.1:%d", port), time.Second)
	if err != nil {
		t.Fatalf("loopback VNC dial: %v", err)
	}
	c.Close()
}
