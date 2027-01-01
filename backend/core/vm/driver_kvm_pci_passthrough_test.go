package vm

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
)

func fakePCISysfs(t *testing.T, devices map[string]string) (string, string) {
	t.Helper()
	root := t.TempDir()
	bus := filepath.Join(root, "sys", "bus", "pci")
	groups := filepath.Join(root, "sys", "kernel", "iommu_groups")
	for _, path := range []string{
		filepath.Join(bus, "drivers", "vfio-pci"),
		filepath.Join(bus, "drivers", "nvidia"),
		filepath.Join(bus, "devices"),
		filepath.Join(groups, "7", "devices"),
	} {
		if err := os.MkdirAll(path, 0755); err != nil {
			t.Fatal(err)
		}
	}
	for bdf, class := range devices {
		devDir := filepath.Join(bus, "devices", bdf)
		if err := os.MkdirAll(devDir, 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(devDir, "class"), []byte(class), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(devDir, "vendor"), []byte("0x10de\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(devDir, "device"), []byte("0x1db6\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(groups, "7", "devices", bdf), nil, 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(groups, "7"), filepath.Join(devDir, "iommu_group")); err != nil {
			t.Fatal(err)
		}
		if class != pciClassNVMe {
			if err := os.Symlink(filepath.Join(bus, "drivers", "nvidia"), filepath.Join(devDir, "driver")); err != nil {
				t.Fatal(err)
			}
		}
	}
	return bus, groups
}

func withFakePCISysfs(t *testing.T, devices map[string]string, write func(string, string) error) *KVMDriverEnhanced {
	t.Helper()
	oldBus, oldGroups, oldKVM, oldWrite := pciSysfsBusDir, pciIOMMUGroupsDir, pciKVMDevicePath, pciWriteSys
	bus, groups := fakePCISysfs(t, devices)
	pciSysfsBusDir, pciIOMMUGroupsDir = bus, groups
	pciKVMDevicePath = filepath.Join(t.TempDir(), "kvm")
	if err := os.WriteFile(pciKVMDevicePath, nil, 0644); err != nil {
		t.Fatal(err)
	}
	pciWriteSys = write
	bdfs := make([]string, 0, len(devices))
	for bdf := range devices {
		bdfs = append(bdfs, bdf)
	}
	t.Setenv("NOVACRON_PCI_ALLOWLIST", strings.Join(bdfs, ","))
	t.Cleanup(func() {
		pciSysfsBusDir, pciIOMMUGroupsDir, pciKVMDevicePath, pciWriteSys = oldBus, oldGroups, oldKVM, oldWrite
	})
	base := t.TempDir()
	return &KVMDriverEnhanced{vmBasePath: filepath.Join(base, "vms"), pciOwnerNonce: "owner-test"}
}

// readPCILedger decodes the ledger into a NEW map every call: json.Unmarshal
// into a reused map keeps stale keys, which is exactly what produced the
// false "release left ledger entries" reading in the first cut of this file.
func readPCILedger(t *testing.T, d *KVMDriverEnhanced) map[string]pciBindingRecord {
	t.Helper()
	raw, err := os.ReadFile(d.pciStateFile())
	if err != nil {
		t.Fatal(err)
	}
	ledger := map[string]pciBindingRecord{}
	if err := json.Unmarshal(raw, &ledger); err != nil {
		t.Fatal(err)
	}
	return ledger
}

func TestBindPCIDevicesBindsWholeNonNVMeGroupAndReleases(t *testing.T) {
	const requested = "0000:01:00.0"
	const peer = "0000:01:00.1"
	const nvme = "0000:01:00.2"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{requested: "0x030000", peer: "0x030000", nvme: pciClassNVMe}, func(path, value string) error {
		writes = append(writes, filepath.Base(filepath.Dir(path))+"/"+filepath.Base(path)+"="+value)
		return nil
	})
	if err := d.bindPCIDevices("vm-a", []string{requested}); err != nil {
		t.Fatalf("bindPCIDevices: %v", err)
	}
	// Verify the bind wrote vfio-pci devices for both requested and non-NVMe peer.
	if !containsWrite(writes, "vfio-pci/bind="+requested) || !containsWrite(writes, "vfio-pci/bind="+peer) {
		t.Fatalf("bind should emit vfio-pci devices for requested and non-NVMe peer: %#v", writes)
	}
	// NVMe peer must NOT be bound.
	if containsWrite(writes, "vfio-pci/bind="+nvme) {
		t.Fatalf("NVMe peer must not be bound to vfio-pci: %#v", writes)
	}
	ledger := readPCILedger(t, d)
	if len(ledger) != 2 || ledger[requested].VMID != "vm-a" || ledger[peer].VMID != "vm-a" ||
		ledger[requested].PreviousDriver != "nvidia" || ledger[peer].IOMMUGroup != "7" {
		t.Fatalf("ledger after bind should hold requested+peer for vm-a with driver/group detail: %#v", ledger)
	}
	if _, ok := ledger[nvme]; ok {
		t.Fatal("NVMe group peer must never enter the vfio ledger")
	}
	d.releasePCIDevices("vm-a")
	// Verify release emits unbind + original driver restore for both non-NVMe devices.
	releaseWrites := writes[len(writes)-4:]
	if !containsWrite(releaseWrites, "vfio-pci/unbind="+requested) ||
		!containsWrite(releaseWrites, "nvidia/bind="+requested) ||
		!containsWrite(releaseWrites, "vfio-pci/unbind="+peer) ||
		!containsWrite(releaseWrites, "nvidia/bind="+peer) {
		t.Fatalf("release should unbind and restore both non-NVMe devices; release writes=%#v", releaseWrites)
	}
	if got := readPCILedger(t, d); len(got) != 0 {
		t.Fatalf("release must forget every ledger entry it owned: %#v", got)
	}
}

func TestBindPCIDevicesRollsBackWholeGroupAfterPeerFailure(t *testing.T) {
	const requested = "0000:02:00.0"
	const peer = "0000:02:00.1"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{requested: "0x030000", peer: "0x030000"}, func(path, value string) error {
		writes = append(writes, filepath.Base(filepath.Dir(path))+"/"+filepath.Base(path)+"="+value)
		if strings.HasSuffix(path, "/vfio-pci/bind") && value == peer {
			return errors.New("injected peer bind failure")
		}
		return nil
	})
	if err := d.bindPCIDevices("vm-fail", []string{requested}); err == nil {
		t.Fatal("group bind should fail when one peer cannot bind")
	}
	// Both group members were detached from nvidia before the peer's vfio bind
	// failed; rollback must hand BOTH back, not just the one that fully bound.
	if !containsWrite(writes, "nvidia/bind="+requested) || !containsWrite(writes, "nvidia/bind="+peer) {
		t.Fatalf("rollback must restore the original driver for every detached group member: %#v", writes)
	}
	if got := readPCILedger(t, d); len(got) != 0 {
		t.Fatalf("failed group bind left ledger entries: %#v", got)
	}
}

// The peer sorts first in the IOMMU group listing, so it fully binds and
// enriches the ledger before the requested device's vfio bind fails. Rollback
// must both rebind the peer to nvidia AND drop its ledger entry -- the old
// rollback swept only the requested BDFs, so the peer stayed "already bound for
// VM vm-late" and poisoned every later launch touching that group.
func TestBindPCIDevicesRollbackForgetsPeerLedgerEntries(t *testing.T) {
	const peer = "0000:03:00.0"      // sorts first -> binds first
	const requested = "0000:03:00.1" // fails
	var writes []string
	failed := false // one-shot: the retry below must be able to bind requested
	d := withFakePCISysfs(t, map[string]string{requested: "0x030000", peer: "0x030000"}, func(path, value string) error {
		writes = append(writes, filepath.Base(filepath.Dir(path))+"/"+filepath.Base(path)+"="+value)
		if !failed && strings.HasSuffix(path, "/vfio-pci/bind") && value == requested {
			failed = true
			return errors.New("injected requested-device bind failure")
		}
		return nil
	})
	if err := d.bindPCIDevices("vm-late", []string{requested}); err == nil {
		t.Fatal("group bind should fail when the requested device cannot bind")
	}
	// The peer's own bind succeeded before the failure (proves ordering).
	if !containsWrite(writes, "vfio-pci/bind="+peer) {
		t.Fatalf("peer should have bound before the requested device failed: %#v", writes)
	}
	for _, want := range []string{"vfio-pci/unbind=" + peer, "nvidia/bind=" + peer, "nvidia/bind=" + requested} {
		if !containsWrite(writes, want) {
			t.Fatalf("rollback missing %q: %#v", want, writes)
		}
	}
	if got := readPCILedger(t, d); len(got) != 0 {
		t.Fatalf("rollback left ledger entries (peer enrichment not swept): %#v", got)
	}
	// A second launch on the same group must not be refused by a stale entry.
	writes = nil
	if err := d.bindPCIDevices("vm-retry", []string{peer}); err != nil {
		t.Fatalf("group should be bindable again after rollback: %v", err)
	}
}

func TestBuildQEMUArgsIncludesRequestedPCIDevices(t *testing.T) {
	d := &KVMDriverEnhanced{qemuBinaryPath: "/usr/bin/qemu-system-x86_64", vmBasePath: t.TempDir()}
	args := d.buildQEMUArgs(&KVMVMInfo{ID: "vm-pci", Config: VMConfig{
		PCIPassthroughDevices: []string{"0000:03:00.0", "0000:04:00.0"},
	}})
	want := []string{"-device", "vfio-pci,host=0000:03:00.0", "-device", "vfio-pci,host=0000:04:00.0"}
	for _, part := range want {
		if !containsWrite(args, part) {
			t.Fatalf("QEMU args missing %q: %#v", part, args)
		}
	}
}

func containsWrite(writes []string, want string) bool {
	for _, got := range writes {
		if got == want {
			return true
		}
	}
	return false
}

func TestAllowedPCIDevices(t *testing.T) {
	t.Setenv("NOVACRON_PCI_ALLOWLIST", " 0000:0A:00.0, 0000:0a:00.1 ")
	got, err := AllowedPCIDevices([]string{" 0000:0a:00.0", "0000:0A:00.1"})
	if err != nil || !slices.Equal(got, []string{"0000:0a:00.0", "0000:0a:00.1"}) {
		t.Fatalf("allowlisted devices = %v, %v", got, err)
	}
	if got, err := AllowedPCIDevices(nil); err != nil || got != nil {
		t.Fatalf("no devices = %v, %v", got, err)
	}
	for name, devices := range map[string][]string{
		"not listed": {"0000:0b:00.0"},
		"bad BDF":    {"0a:00.0"},
		"duplicate":  {"0000:0a:00.0", "0000:0A:00.0"},
	} {
		if _, err := AllowedPCIDevices(devices); !errors.Is(err, ErrPCIPassthrough) {
			t.Errorf("%s: err = %v, want ErrPCIPassthrough", name, err)
		}
	}
	t.Setenv("NOVACRON_PCI_ALLOWLIST", "")
	if _, err := AllowedPCIDevices([]string{"0000:0a:00.0"}); !errors.Is(err, ErrPCIPassthrough) || !strings.Contains(err.Error(), "disabled") {
		t.Fatalf("empty allowlist: err = %v, want passthrough disabled", err)
	}
}

// A device sharing the IOMMU group with a requested one is taken from its host
// driver too, so it needs the allowlist as well -- and nothing may be unbound
// before every group member passed.
func TestBindPCIDevicesRefusesGroupPeerOutsideAllowlist(t *testing.T) {
	const requested = "0000:04:00.0"
	const peer = "0000:04:00.1"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{requested: "0x030000", peer: "0x020000"}, func(path, value string) error {
		writes = append(writes, path+"="+value)
		return nil
	})
	t.Setenv("NOVACRON_PCI_ALLOWLIST", requested)
	err := d.bindPCIDevices("vm-peer", []string{requested})
	if !errors.Is(err, ErrPCIPassthrough) || !strings.Contains(err.Error(), peer) {
		t.Fatalf("err = %v, want a refusal naming %s", err, peer)
	}
	if len(writes) != 0 {
		t.Fatalf("refused bind touched sysfs: %v", writes)
	}
	if got := readPCILedger(t, d); len(got) != 0 {
		t.Fatalf("refused bind left ledger entries: %#v", got)
	}
}

func TestBindPCIDevicesLeavesBridgesOnTheHost(t *testing.T) {
	const requested = "0000:05:00.0"
	const bridge = "0000:05:00.1"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{requested: "0x030000", bridge: "0x060400"}, func(path, value string) error {
		writes = append(writes, filepath.Base(filepath.Dir(path))+"/"+filepath.Base(path)+"="+value)
		return nil
	})
	t.Setenv("NOVACRON_PCI_ALLOWLIST", requested)
	if err := d.bindPCIDevices("vm-bridge", []string{requested}); err != nil {
		t.Fatalf("bindPCIDevices: %v", err)
	}
	if !containsWrite(writes, "vfio-pci/bind="+requested) {
		t.Fatalf("requested device not bound: %v", writes)
	}
	for _, w := range writes {
		if strings.HasSuffix(w, "="+bridge) {
			t.Fatalf("bridge must stay on its host driver, got write %q", w)
		}
	}
}

// A device the operator bound to vfio-pci before the VM started is not ours to
// take away when it stops.
func TestReleaseLeavesPreBoundDeviceOnVFIO(t *testing.T) {
	const bdf = "0000:06:00.0"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{bdf: "0x030000"}, func(path, value string) error {
		writes = append(writes, path+"="+value)
		return nil
	})
	link := filepath.Join(pciSysfsBusDir, "devices", bdf, "driver")
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci"), link); err != nil {
		t.Fatal(err)
	}
	if err := d.bindPCIDevices("vm-prebound", []string{bdf}); err != nil {
		t.Fatalf("bindPCIDevices: %v", err)
	}
	d.releasePCIDevices("vm-prebound")
	if len(writes) != 0 {
		t.Fatalf("a pre-bound device was rebound: %v", writes)
	}
	if got := readPCILedger(t, d); len(got) != 0 {
		t.Fatalf("release left ledger entries: %#v", got)
	}
}

// After an api-server restart the new driver process takes the old one's ledger
// records: a re-adopted VM's devices are released when it stops, a dead VM's
// devices go back to their host driver at once.
func TestReclaimPCIBindingsAfterRestart(t *testing.T) {
	const adopted = "0000:07:00.0"
	const dead = "0000:07:00.1"
	var writes []string
	d := withFakePCISysfs(t, map[string]string{adopted: "0x030000", dead: "0x030000"}, func(path, value string) error {
		writes = append(writes, filepath.Base(filepath.Dir(path))+"/"+filepath.Base(path)+"="+value)
		return nil
	})
	for _, vmID := range []string{"vm-adopted", "vm-dead"} {
		if err := os.MkdirAll(filepath.Join(d.vmBasePath, vmID), 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := d.withPCILedger(func(rec map[string]pciBindingRecord) (map[string]pciBindingRecord, error) {
		rec[adopted] = pciBindingRecord{BDF: adopted, VMID: "vm-adopted", Owner: "previous", PreviousDriver: "nvidia", IOMMUGroup: "7"}
		rec[dead] = pciBindingRecord{BDF: dead, VMID: "vm-dead", Owner: "previous", PreviousDriver: "nvidia", IOMMUGroup: "7"}
		return rec, nil
	}); err != nil {
		t.Fatal(err)
	}
	d.vms = map[string]*KVMVMInfo{"vm-adopted": {ID: "vm-adopted"}}

	d.reclaimPCIBindings()
	if !containsWrite(writes, "nvidia/bind="+dead) || containsWrite(writes, "nvidia/bind="+adopted) {
		t.Fatalf("reclaim must release only the dead VM's device: %v", writes)
	}
	ledger := readPCILedger(t, d)
	if len(ledger) != 1 || ledger[adopted].Owner != d.pciOwnerNonce {
		t.Fatalf("adopted VM's record must be taken over: %#v", ledger)
	}

	d.releasePCIDevices("vm-adopted")
	if !containsWrite(writes, "nvidia/bind="+adopted) {
		t.Fatalf("stopping the adopted VM must release its device: %v", writes)
	}
}

func TestMigrateVMRefusesPCIPassthroughGuest(t *testing.T) {
	m, err := NewVMManager(VMManagerConfig{})
	if err != nil {
		t.Fatalf("NewVMManager: %v", err)
	}
	defer m.Shutdown()
	vm, err := NewVM(VMConfig{ID: "mig-pci", Name: "mp", Type: VMTypeKVM, PCIPassthroughDevices: []string{"0000:01:00.0"}})
	if err != nil {
		t.Fatalf("NewVM: %v", err)
	}
	vm.SetState(StateRunning)
	drv := &uriRecordingDriver{}
	_, err = m.migrateVM(context.Background(), vm, drv, map[string]string{"target_node": "node-b", "uri": "tcp:127.0.0.1:59998"})
	if !errors.Is(err, ErrPCIPassthrough) {
		t.Fatalf("err = %v, want ErrPCIPassthrough", err)
	}
	if drv.calls != 0 || vm.State() != StateRunning {
		t.Fatalf("refused migration reached the driver (%d calls) or changed state %s", drv.calls, vm.State())
	}
}

// The device list is part of config.json, which is what a restarted api-server
// re-adopts the VM from.
func TestKVMCreatePersistsPCIDevices(t *testing.T) {
	if _, err := os.Stat(netutil.FixedPath("qemu-img")); err != nil {
		t.Skip("qemu-img is not installed")
	}
	d := &KVMDriverEnhanced{vmBasePath: t.TempDir(), vms: map[string]*KVMVMInfo{}}
	if _, err := d.Create(context.Background(), VMConfig{ID: "pci-cfg", Name: "p", DiskSizeGB: 1, PCIPassthroughDevices: []string{"0000:0A:00.0"}}); err != nil {
		t.Fatalf("Create: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(d.vmBasePath, "pci-cfg", "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg VMConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cfg.PCIPassthroughDevices, []string{"0000:0a:00.0"}) {
		t.Fatalf("config.json pci_devices = %v", cfg.PCIPassthroughDevices)
	}
}