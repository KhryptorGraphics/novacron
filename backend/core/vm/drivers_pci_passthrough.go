package vm

// PCI passthrough for the KVM driver: validate VMConfig.PCIPassthroughDevices
// (BDF list, max 8) at Create, bind every requested BDF — plus its IOMMU-group
// peers, except NVMe controllers and PCI bridges — to vfio-pci at launch
// (all-or-none; only devices in NOVACRON_PCI_ALLOWLIST), emit one
// `-device vfio-pci,host=<BDF>` per requested device, release the bindings on
// VM stop, and keep a cross-process in-use ledger (pci-inuse.json, flock'ed)
// so Teardown only unbinds what this driver, or the earlier process whose VMs
// it took over, moved.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"syscall"
	"time"
)

// maxPCIPassthroughDevices caps how many BDFs a single VM may pass through;
// enforced at Create (see normalizePCIPassthroughDevices).
const maxPCIPassthroughDevices = 8

// pciAllowlistEnv names, comma-separated, the host BDFs this node may move to
// vfio-pci. Taking a device away from its host driver can take the host down,
// so an empty list means passthrough is disabled.
const pciAllowlistEnv = "NOVACRON_PCI_ALLOWLIST"

// ErrPCIPassthrough marks a passthrough request that is refused: a bad BDF, a
// device outside the allowlist, or migrating a VM that holds host devices.
var ErrPCIPassthrough = errors.New("pci passthrough")

// Sysfs/host layout. Package vars so tests can point them at a copied fake
// tree under t.TempDir() (real sysfs is read-mostly + write-to-bind, neither
// mockable nor safe to poke in a unit test).
var (
	pciSysfsBusDir    = "/sys/bus/pci"
	pciIOMMUGroupsDir = "/sys/kernel/iommu_groups"
	pciKVMDevicePath  = "/dev/kvm"
)

// pciWriteSys performs one sysfs write. A package var so tests can record the
// exact write ordering (unbind-before-bind, group-wide rollback, ...).
var pciWriteSys = func(path, data string) error {
	return os.WriteFile(path, []byte(data), 0)
}

// pciBDFRe matches a canonical PCI bus/device/function address, 0000:01:00.0.
var pciBDFRe = regexp.MustCompile(`^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$`)

// pciClassNVMe is the PCI class code for NVMe storage controllers and
// pciClassBridge the class prefix of PCI bridges. Group members of either kind
// are NEVER unbound from the host: an NVMe controller may be the boot disk, and
// vfio-pci cannot claim a bridge (VFIO accepts a group whose bridges stay on
// their host driver). The all-or-none group rule applies to every other device.
const (
	pciClassNVMe   = "0x010802"
	pciClassBridge = "0x06"
)

// gpuPassthroughOverrideEnv lets an operator force the GPU/passthrough
// capability advertisement off (any of 0/false/no/off/disabled).
const gpuPassthroughOverrideEnv = "NOVACRON_GPU_PASSTHROUGH"

// pciBindingRecord is one entry of the host-level pci-inuse.json ledger.
type pciBindingRecord struct {
	BDF            string    `json:"bdf"`
	VMID           string    `json:"vm_id"`
	Owner          string    `json:"owner"` // per-process driver nonce; only the owner may release
	PreviousDriver string    `json:"previous_driver,omitempty"`
	IOMMUGroup     string    `json:"iommu_group"`
	BoundAt        time.Time `json:"bound_at"`
}

// newPCIOwnerNonce returns the per-process token stamped into ledger records.
func newPCIOwnerNonce() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("pid%d-%d", os.Getpid(), time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}

// normalizePCIPassthroughDevices validates and canonicalizes the requested
// BDF list: lowercase, strict BDF format, no duplicates, at most
// maxPCIPassthroughDevices. Called at Create so a misconfigured VM can never
// reach launch.
func normalizePCIPassthroughDevices(devices []string) ([]string, error) {
	if len(devices) == 0 {
		return nil, nil
	}
	if len(devices) > maxPCIPassthroughDevices {
		return nil, fmt.Errorf("%w: %d devices requested, max is %d", ErrPCIPassthrough, len(devices), maxPCIPassthroughDevices)
	}
	seen := make(map[string]bool, len(devices))
	out := make([]string, 0, len(devices))
	for _, raw := range devices {
		bdf := strings.ToLower(strings.TrimSpace(raw))
		if !pciBDFRe.MatchString(bdf) {
			return nil, fmt.Errorf("%w: %q is not a valid BDF (want dddd:bb:dd.f, e.g. 0000:01:00.0)", ErrPCIPassthrough, raw)
		}
		if seen[bdf] {
			return nil, fmt.Errorf("%w: duplicate device %s", ErrPCIPassthrough, bdf)
		}
		seen[bdf] = true
		out = append(out, bdf)
	}
	return out, nil
}

// pciAllowlist is the set of BDFs NOVACRON_PCI_ALLOWLIST names.
func pciAllowlist() map[string]bool {
	allowed := map[string]bool{}
	for _, entry := range strings.Split(os.Getenv(pciAllowlistEnv), ",") {
		if bdf := strings.ToLower(strings.TrimSpace(entry)); bdf != "" {
			allowed[bdf] = true
		}
	}
	return allowed
}

// AllowedPCIDevices canonicalizes a requested passthrough list
// (normalizePCIPassthroughDevices) and requires every BDF to be in this node's
// NOVACRON_PCI_ALLOWLIST. An empty request is nil; errors wrap
// ErrPCIPassthrough.
func AllowedPCIDevices(devices []string) ([]string, error) {
	out, err := normalizePCIPassthroughDevices(devices)
	if err != nil || len(out) == 0 {
		return out, err
	}
	allowed := pciAllowlist()
	if len(allowed) == 0 {
		return nil, fmt.Errorf("%w: disabled on this node (%s is empty)", ErrPCIPassthrough, pciAllowlistEnv)
	}
	for _, bdf := range out {
		if !allowed[bdf] {
			return nil, fmt.Errorf("%w: device %s is not in this node's %s", ErrPCIPassthrough, bdf, pciAllowlistEnv)
		}
	}
	return out, nil
}

// pciDriver is the kernel driver bound to a device, "" when none is.
func pciDriver(bdf string) string {
	link, err := os.Readlink(filepath.Join(pciSysfsBusDir, "devices", bdf, "driver"))
	if err != nil {
		return ""
	}
	return filepath.Base(link)
}

// gpuPassthroughSupported reports the capability advertisement: true unless an
// operator explicitly disabled it via the override env var.
func gpuPassthroughSupported() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(gpuPassthroughOverrideEnv))) {
	case "0", "false", "no", "off", "disabled":
		return false
	}
	return true
}

// pciHostCheck verifies the host can pass PCI devices to a guest: vfio-pci
// driver present, IOMMU groups populated, and on arm64 a usable /dev/kvm
// (VFIO-PCI requires KVM acceleration; TCG cannot serve it).
func pciHostCheck() error {
	if runtime.GOARCH == "arm64" {
		if _, err := os.Stat(pciKVMDevicePath); err != nil {
			return fmt.Errorf("pci passthrough on arm64 requires KVM, but %s is unavailable: %w (load the kvm module / fix host privileges, or drop the PCI device request)", pciKVMDevicePath, err)
		}
	}
	vfioDir := filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci")
	if _, err := os.Stat(vfioDir); err != nil {
		return fmt.Errorf("vfio-pci driver not available at %s: %w (modprobe vfio-pci and enable IOMMU)", vfioDir, err)
	}
	entries, err := os.ReadDir(pciIOMMUGroupsDir)
	if err != nil || len(entries) == 0 {
		return fmt.Errorf("no IOMMU groups under %s (enable IOMMU/SMMU in firmware and kernel cmdline)", pciIOMMUGroupsDir)
	}
	return nil
}

// pciStateFile / pciLockFile locate the host-level ledger next to the VM base
// dir (default /var/lib/novacron/pci-inuse.json).
func (d *KVMDriverEnhanced) pciStateFile() string {
	return filepath.Join(filepath.Dir(d.vmBasePath), "pci-inuse.json")
}
func (d *KVMDriverEnhanced) pciLockFile() string {
	return filepath.Join(filepath.Dir(d.vmBasePath), "pci-inuse.lock")
}

// withPCILedger runs fn under an exclusive flock on the ledger lock file, with
// the current ledger passed in and (when fn returns a non-nil map) atomically
// persisted back. This is what makes the ledger verify between processes.
func (d *KVMDriverEnhanced) withPCILedger(fn func(map[string]pciBindingRecord) (map[string]pciBindingRecord, error)) error {
	lockPath := d.pciLockFile()
	if err := os.MkdirAll(filepath.Dir(lockPath), 0755); err != nil {
		return err
	}
	lf, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0644)
	if err != nil {
		return err
	}
	defer lf.Close()
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)

	records := map[string]pciBindingRecord{}
	if raw, err := os.ReadFile(d.pciStateFile()); err == nil && len(raw) > 0 {
		_ = json.Unmarshal(raw, &records) // corrupt ledger -> start fresh, sysfs is the truth
	}
	out, err := fn(records)
	if err != nil || out == nil {
		return err
	}
	data, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return err
	}
	tmp := d.pciStateFile() + ".tmp"
	if err := os.WriteFile(tmp, data, 0644); err != nil {
		return err
	}
	return os.Rename(tmp, d.pciStateFile())
}

// bindPCIDevices binds every requested BDF (and the other devices of its IOMMU
// group, except NVMe controllers and bridges) to vfio-pci, recording ownership
// in the ledger. Atomic: any failure unbinds/undoes everything this call did —
// a VM launches with its full groups passthrough-ready or not at all. The
// returned error names the offending BDF.
func (d *KVMDriverEnhanced) bindPCIDevices(vmID string, devices []string) error {
	if len(devices) == 0 {
		return nil
	}
	// Checked again at every launch: the allowlist may have changed since
	// Create, and not every VMConfig reaches the driver through the API.
	if _, err := AllowedPCIDevices(devices); err != nil {
		return err
	}
	allowed := pciAllowlist()
	if err := pciHostCheck(); err != nil {
		return err
	}

	// Reserve the BDFs in the ledger first (cross-process double-bind guard);
	// rolled back below on any bind failure.
	if err := d.withPCILedger(func(rec map[string]pciBindingRecord) (map[string]pciBindingRecord, error) {
		for _, bdf := range devices {
			if existing, ok := rec[bdf]; ok {
				return nil, fmt.Errorf("pci passthrough: device %s already bound for VM %s", bdf, existing.VMID)
			}
		}
		for _, bdf := range devices {
			rec[bdf] = pciBindingRecord{BDF: bdf, VMID: vmID, Owner: d.pciOwnerNonce, BoundAt: time.Now()}
		}
		return rec, nil
	}); err != nil {
		return err
	}

	var bound []pciBindingRecord // what THIS call must roll back on failure
	rollback := func(cause error) error {
		for i := len(bound) - 1; i >= 0; i-- {
			b := bound[i]
			_ = pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci", "unbind"), b.BDF)
			if b.PreviousDriver != "" {
				_ = pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", b.PreviousDriver, "bind"), b.BDF)
			}
		}
		// Forget EVERY ledger entry this call made for the VM -- the requested
		// BDFs' reservations and the group peers bindOnePCIDevice enriched. The
		// old per-`devices` loop left peer entries behind, so the next launch
		// touching that group failed "already bound for VM <this same vm>".
		_, _ = d.sweepPCILedger(vmID)
		return cause
	}

	for _, bdf := range devices {
		devDir := filepath.Join(pciSysfsBusDir, "devices", bdf)
		if _, err := os.Stat(devDir); err != nil {
			return rollback(fmt.Errorf("pci passthrough: device %s not present: %w", bdf, err))
		}
		// IOMMU group of the device (symlink <dev>/iommu_group -> ../../../kernel/iommu_groups/<N>).
		link, err := os.Readlink(filepath.Join(devDir, "iommu_group"))
		if err != nil {
			return rollback(fmt.Errorf("pci passthrough: device %s has no IOMMU group (IOMMU off?): %w", bdf, err))
		}
		group := filepath.Base(link)
		entries, err := os.ReadDir(filepath.Join(pciIOMMUGroupsDir, group, "devices"))
		if err != nil {
			return rollback(fmt.Errorf("pci passthrough: cannot list IOMMU group %s for %s: %w", group, bdf, err))
		}

		// Bind the WHOLE group (all-or-none) except the classes that must stay
		// on the host (see pciClassNVMe). Every device this would take from its
		// host driver is checked against the allowlist before any is touched.
		var members []string
		for _, e := range entries {
			peer := e.Name()
			if raw, err := os.ReadFile(filepath.Join(pciSysfsBusDir, "devices", peer, "class")); err == nil {
				class := strings.ToLower(strings.TrimSpace(string(raw)))
				if class == pciClassNVMe || strings.HasPrefix(class, pciClassBridge) {
					continue
				}
			}
			if !allowed[peer] && pciDriver(peer) != "vfio-pci" {
				return rollback(fmt.Errorf("%w: %s shares IOMMU group %s with %s and is not in %s", ErrPCIPassthrough, peer, group, bdf, pciAllowlistEnv))
			}
			members = append(members, peer)
		}
		for _, peer := range members {
			if err := d.bindOnePCIDevice(vmID, peer, group, &bound); err != nil {
				return rollback(fmt.Errorf("pci passthrough: failed to bind %s (group %s, requested by %s): %w", peer, group, bdf, err))
			}
		}
	}
	return nil
}

// bindOnePCIDevice moves one BDF to vfio-pci. It appends the device to bound (the caller's
// rollback trail) the moment the device is detached from its original driver, not after a
// successful vfio-pci bind.
func (d *KVMDriverEnhanced) bindOnePCIDevice(vmID, bdf, group string, bound *[]pciBindingRecord) error {
	devDir := filepath.Join(pciSysfsBusDir, "devices", bdf)

	prev := pciDriver(bdf)
	if prev == "vfio-pci" {
		// Already on vfio-pci: recorded in the ledger by our reservation step;
		// already-bound is a stable state, not a bind we must roll back.
		return nil
	}

	// Teach vfio-pci the vendor/device IDs so it claims the device on bind.
	vendor, _ := os.ReadFile(filepath.Join(devDir, "vendor"))
	device, _ := os.ReadFile(filepath.Join(devDir, "device"))
	ids := strings.TrimSpace(fmt.Sprintf("%s %s", strings.TrimSpace(string(vendor)), strings.TrimSpace(string(device))))
	if ids != "" {
		if err := pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci", "new_id"), ids); err != nil &&
			!strings.Contains(strings.ToLower(err.Error()), "exist") {
			return err
		}
	}
	if prev != "" {
		if err := pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", prev, "unbind"), bdf); err != nil {
			return err
		}
	}
	// The device is now detached from its original driver: put it on the
	// rollback trail BEFORE attempting the vfio-pci bind, so a failed bind or
	// post-bind check is rebound to prev by the caller's rollback instead of
	// being left driver-less (observed live: peer unbound from nvidia, vfio
	// bind failed, rollback restored only the devices that had fully bound).
	*bound = append(*bound, pciBindingRecord{
		BDF: bdf, VMID: vmID, Owner: d.pciOwnerNonce,
		PreviousDriver: prev, IOMMUGroup: group, BoundAt: time.Now(),
	})
	if err := pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci", "bind"), bdf); err != nil {
		return err
	}

	// On the real sysfs the kernel moves the driver symlink; verify the bind
	// actually took. Skipped against a fake tree (which cannot move links).
	if pciSysfsBusDir == "/sys/bus/pci" {
		if link, err := os.Readlink(filepath.Join(devDir, "driver")); err != nil || filepath.Base(link) != "vfio-pci" {
			return fmt.Errorf("post-bind check: driver is not vfio-pci")
		}
	}

	// Enrich the reservation with driver/group detail.
	return d.withPCILedger(func(rec map[string]pciBindingRecord) (map[string]pciBindingRecord, error) {
		rec[bdf] = (*bound)[len(*bound)-1]
		return rec, nil
	})
}

// sweepPCILedger removes and returns every ledger record for vmID that THIS
// driver process owns (Owner == d.pciOwnerNonce). Shared by releasePCIDevices
// and bindPCIDevices' rollback so both forget exactly the same set: the
// requested BDFs' reservations AND every IOMMU-group peer bindOnePCIDevice
// enriched. Records owned by another process (adopted VMs) are left alone.
func (d *KVMDriverEnhanced) sweepPCILedger(vmID string) ([]pciBindingRecord, error) {
	var owned []pciBindingRecord
	err := d.withPCILedger(func(rec map[string]pciBindingRecord) (map[string]pciBindingRecord, error) {
		for bdf, r := range rec {
			if r.VMID == vmID && r.Owner == d.pciOwnerNonce {
				owned = append(owned, r)
				delete(rec, bdf)
			}
		}
		return rec, nil
	})
	return owned, err
}

// reclaimPCIBindings takes over the ledger records an earlier driver process
// left for VMs of this directory (an api-server restart). A re-adopted VM's
// devices are then released by this process when it stops; a VM whose qemu is
// gone gives them back now, since a kept record would refuse them to every later
// launch.
func (d *KVMDriverEnhanced) reclaimPCIBindings() {
	if _, err := os.Stat(d.pciStateFile()); err != nil {
		return
	}
	dead := map[string]bool{}
	if err := d.withPCILedger(func(rec map[string]pciBindingRecord) (map[string]pciBindingRecord, error) {
		for bdf, r := range rec {
			if _, err := os.Stat(filepath.Join(d.vmBasePath, r.VMID)); err != nil {
				continue // not a VM of this driver
			}
			r.Owner = d.pciOwnerNonce
			rec[bdf] = r
			if _, adopted := d.vms[r.VMID]; !adopted {
				dead[r.VMID] = true
			}
		}
		return rec, nil
	}); err != nil {
		log.Printf("PCI passthrough: cannot take over the ledger after a restart: %v", err)
		return
	}
	for vmID := range dead {
		d.releasePCIDevices(vmID)
	}
}

// releasePCIDevices unbinds every ledger entry for vmID — but ONLY those this
// driver process owns (it bound them, or took them over with the VM, see
// reclaimPCIBindings). Errors are logged, never fatal to VM stop.
func (d *KVMDriverEnhanced) releasePCIDevices(vmID string) {
	owned, err := d.sweepPCILedger(vmID)
	if err != nil {
		log.Printf("PCI passthrough: cannot open ledger to release VM %s: %v", vmID, err)
		return
	}
	for _, r := range owned {
		if r.IOMMUGroup == "" {
			continue // a bare reservation: the device was on vfio-pci before, so it stays there
		}
		if err := pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", "vfio-pci", "unbind"), r.BDF); err != nil {
			log.Printf("PCI passthrough: unbind %s (VM %s) failed: %v", r.BDF, vmID, err)
			continue
		}
		if r.PreviousDriver != "" && r.PreviousDriver != "vfio-pci" {
			if err := pciWriteSys(filepath.Join(pciSysfsBusDir, "drivers", r.PreviousDriver, "bind"), r.BDF); err != nil {
				log.Printf("PCI passthrough: rebind %s to %s failed: %v", r.BDF, r.PreviousDriver, err)
			}
		}
	}
}
