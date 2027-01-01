package vm

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	"golang.org/x/sys/unix"
)

// KVMDriverEnhanced implements the VMDriver interface for KVM-based VMs
type KVMDriverEnhanced struct {
	qemuBinaryPath    string
	vmBasePath        string
	qmpStartupTimeout time.Duration
	vms               map[string]*KVMVMInfo
	vmLock            sync.RWMutex
	// pciOwnerNonce is a random per-process token stamped into pci-inuse.json
	// records so Teardown only unbinds what THIS api-server run bound.
	pciOwnerNonce string
}

// KVMVMInfo stores information about a KVM VM
type KVMVMInfo struct {
	ID          string
	Config      VMConfig
	Process     *os.Process
	PID         int
	State       State
	DiskPath    string
	ConfigPath  string
	MonitorPath string
	VNCPort     int
	StartTime   time.Time
	StoppedTime *time.Time

	// Migration fields (empty/false for normal VMs). RuntimeDir decouples the
	// per-process sockets/pidfile/console from DiskPath so a migration dest can
	// share the source's disk+UEFI vars while keeping its own runtime dir.
	// ShareStorage adds file.locking=off to the writable disk and UEFI vars so
	// source and dest can open the same files (memory-only migration over
	// shared storage). IncomingURI, when set, launches qemu with -incoming.
	RuntimeDir   string
	ShareStorage bool
	IncomingURI  string

	// NUMA, when non-nil, makes buildQEMUArgs emit a -numa topology at launch.
	// QEMU fixes NUMA at machine init, so ConfigureNUMA stores it here for the
	// next boot (and refuses a running VM) rather than pretending live reconfig.
	// ConfigureNUMA also JSON-encodes the topology into Config.Tags["numa.topology"]
	// and persists config.json, so it survives a driver restart between
	// ConfigureNUMA and Start (adopt/reload rehydrates Config, not this field);
	// buildQEMUArgs falls back to that tag via effectiveNUMA when this field is nil.
	NUMA *NUMATopology
}

// NewKVMDriver creates a new KVM driver (main entry point)
func NewKVMDriver(config map[string]interface{}) (VMDriver, error) {
	// 15s, as the hypervisor agent sets: a loaded host (or a TCG boot) can
	// take well over 3s to create the QMP socket, and a healthy qemu that
	// answers sooner returns at once.
	qmpStartupTimeout := 15 * time.Second
	if raw, ok := config["qmp_startup_timeout"].(string); ok && raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			qmpStartupTimeout = d
		}
	}
	qemuPath := ""
	if path, ok := config["qemu_path"].(string); ok {
		qemuPath = path
	}
	// Explicit qemu_path wins; otherwise pick the binary for the configured
	// target arch, falling back to the host arch inside newKVMDriverEnhanced.
	if qemuPath == "" {
		if arch, ok := config["arch"].(string); ok && arch != "" {
			qemuPath = defaultQEMUBinary(arch)
		}
	}

	vmBasePath := "/var/lib/novacron/vms"
	if path, ok := config["vm_path"].(string); ok && path != "" {
		vmBasePath = path
	}
	if path, ok := config["base_path"].(string); ok && path != "" {
		vmBasePath = path
	}

	return newKVMDriverEnhanced(qemuPath, vmBasePath, qmpStartupTimeout)
}

// NewKVMDriverEnhanced creates a new enhanced KVM driver
func NewKVMDriverEnhanced(qemuPath string) (VMDriver, error) {
	return newKVMDriverEnhanced(qemuPath, "/var/lib/novacron/vms", 3*time.Second)
}

// defaultQEMUBinary returns the qemu-system binary name for the target
// architecture, defaulting to the host architecture (runtime.GOARCH) when arch
// is empty. This is what makes the driver resolve to qemu-system-aarch64 on
// arm64 hosts instead of the previously hardcoded x86_64 binary.
func defaultQEMUBinary(arch string) string {
	if arch == "" {
		arch = runtime.GOARCH
	}
	switch arch {
	case "arm64", "aarch64":
		return "qemu-system-aarch64"
	case "amd64", "x86_64", "x86", "386":
		return "qemu-system-x86_64"
	default:
		return "qemu-system-" + arch
	}
}

// kvmAccessible reports whether /dev/kvm is usable for hardware acceleration.
// When false, callers fall back to TCG so qemu still launches (e.g. when the
// running user is not in the kvm group).
func kvmAccessible() bool {
	f, err := os.OpenFile("/dev/kvm", os.O_RDWR, 0)
	if err != nil {
		return false
	}
	_ = f.Close()
	return true
}

// freeVNCPort probes for a free VNC port (display :N == 5900+N). qemu binds this
// at Start; a taken port makes qemu exit while Start looks successful, so we
// bind-test instead of the old `5900+len(vms)` guess (which collided with any
// external VNC on :0). ponytail: a tiny probe->bind TOCTOU race remains; if it
// is lost, launchVM's liveness confirm detects the dead qemu and retries with a
// fresh port (see isPortBindError), so a lost race self-heals rather than
// silently leaving the VM StateRunning-on-dead-qemu.
func freeVNCPort() int {
	for port := 5900; port < 6000; port++ {
		ln, err := net.Listen("tcp", fmt.Sprintf(":%d", port))
		if err != nil {
			continue
		}
		_ = ln.Close()
		return port
	}
	return 5900 // fall back; qemu will surface the bind error
}

func newKVMDriverEnhanced(qemuPath, vmBasePath string, qmpStartupTimeout time.Duration) (VMDriver, error) {
	if qemuPath == "" {
		qemuPath = defaultQEMUBinary("")
	}
	if vmBasePath == "" {
		vmBasePath = "/var/lib/novacron/vms"
	}

	if !filepath.IsAbs(qemuPath) {
		resolvedPath, err := exec.LookPath(qemuPath)
		if err != nil {
			return nil, fmt.Errorf("QEMU binary %q not found in PATH: %w", qemuPath, err)
		}
		qemuPath = resolvedPath
	}

	// Check if QEMU binary exists
	if _, err := os.Stat(qemuPath); err != nil {
		return nil, fmt.Errorf("QEMU binary not found at %s: %w", qemuPath, err)
	}

	if err := os.MkdirAll(vmBasePath, 0755); err != nil {
		return nil, fmt.Errorf("failed to create VM base directory: %w", err)
	}

	d := &KVMDriverEnhanced{
		qemuBinaryPath:    qemuPath,
		vmBasePath:        vmBasePath,
		qmpStartupTimeout: qmpStartupTimeout,
		vms:               make(map[string]*KVMVMInfo),
		pciOwnerNonce:     newPCIOwnerNonce(),
	}
	// Re-adopt any qemu processes that outlived a previous driver instance
	// (e.g. a server restart) so their in-memory state is not orphaned.
	d.adoptRunningVMs()
	d.reclaimPCIBindings()
	return d, nil
}

// adoptRunningVMs repopulates d.vms from qemu processes that survived a restart
// of this driver. For each VM directory under vmBasePath it reads qemu.pid and,
// if that process is still alive, reconstructs a StateRunning KVMVMInfo so the
// restarted driver manages the live qemu instead of losing track of it.
// ponytail: called only from construction (single goroutine) so it takes no lock.
// An adopted qemu is not our child, so it gets monitorAdoptedVM (polling)
// instead of monitorVM (cmd.Wait) to observe it exiting on its own.
func (d *KVMDriverEnhanced) adoptRunningVMs() {
	entries, err := os.ReadDir(d.vmBasePath)
	if err != nil {
		return
	}
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		vmID := e.Name()
		vmDir := filepath.Join(d.vmBasePath, vmID)

		pidData, err := os.ReadFile(filepath.Join(vmDir, "qemu.pid"))
		if err != nil {
			continue // no pidfile: VM was never started or already cleaned up
		}
		pid, err := strconv.Atoi(strings.TrimSpace(string(pidData)))
		if err != nil || pid <= 0 {
			continue
		}
		if syscall.Kill(pid, 0) != nil {
			continue // process is dead
		}
		// Guard against a recycled PID: after a host reboot the pidfile can name a
		// live process that is NOT our qemu (PID reuse). Only adopt when the
		// process cmdline is actually this VM's qemu, else a later Stop would
		// signal an unrelated process.
		if cmdline, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid)); err != nil || !containsQEMUAndVMID(string(cmdline), vmID) {
			log.Printf("Skipping adoption of PID %d for VM %s: not this VM's qemu (stale/recycled pidfile)", pid, vmID)
			continue
		}

		proc, _ := os.FindProcess(pid) // never errors on Unix
		vmInfo := &KVMVMInfo{
			ID:          vmID,
			Process:     proc,
			PID:         pid,
			State:       StateRunning,
			ConfigPath:  filepath.Join(vmDir, "config.json"),
			MonitorPath: filepath.Join(vmDir, "monitor.sock"),
			StartTime:   time.Now(), // real start time is unknown; approximate
		}
		if data, err := os.ReadFile(vmInfo.ConfigPath); err == nil {
			_ = json.Unmarshal(data, &vmInfo.Config)
		}
		vmInfo.setDisk(vmDir, vmInfo.Config.DiskPath)
		d.vms[vmID] = vmInfo
		// Adopted qemu is not our child, so cmd.Wait is unavailable; poll instead
		// so an adopted VM that dies is noticed (previously only seen on next op).
		go d.monitorAdoptedVM(vmID, pid)
		log.Printf("Adopted running KVM VM %s (PID %d) on driver restart", vmID, pid)
	}
}

// setDisk points a VM loaded from vmDir at its disk: disk.qcow2 there, or the
// recorded path of a shared-storage disk, whose runtime files stay in vmDir.
func (i *KVMVMInfo) setDisk(vmDir, recorded string) {
	i.DiskPath = filepath.Join(vmDir, "disk.qcow2")
	if recorded != "" && recorded != i.DiskPath {
		i.DiskPath, i.RuntimeDir = recorded, vmDir
	}
}

// LoadStopped resumes managing a VM that was stopped when this process started:
// its directory keeps config.json and the disk, and without this the VM could
// be neither started nor deleted after a restart. A VM already tracked (a live
// qemu adopted at construction) is left as it is. The caller decides which VMs
// this node owns; a directory alone does not prove that.
func (d *KVMDriverEnhanced) LoadStopped(config VMConfig) error {
	if config.ID == "" {
		return fmt.Errorf("VM ID is required")
	}
	vmDir := filepath.Join(d.vmBasePath, config.ID)
	vmInfo := &KVMVMInfo{
		ID:          config.ID,
		Config:      config,
		State:       StateStopped,
		ConfigPath:  filepath.Join(vmDir, "config.json"),
		MonitorPath: filepath.Join(vmDir, "monitor.sock"),
		VNCPort:     freeVNCPort(),
	}
	vmInfo.setDisk(vmDir, config.DiskPath)

	d.vmLock.Lock()
	defer d.vmLock.Unlock()
	if _, tracked := d.vms[config.ID]; tracked {
		return nil
	}
	if _, err := os.Stat(vmInfo.DiskPath); err != nil {
		return fmt.Errorf("VM %s disk: %w", config.ID, err)
	}
	d.vms[config.ID] = vmInfo
	return nil
}

// monitorAdoptedVM polls an adopted qemu (a non-child process, so cmd.Wait can't
// be used) and marks the VM stopped once its process exits -- in any state
// (running or paused), as long as the VM still tracks THAT pid; once Stop has
// already recorded the exit (PID=0) or a relaunch took over, it is a no-op.
// Its PCI bindings (taken over by reclaimPCIBindings) are released then.
func (d *KVMDriverEnhanced) monitorAdoptedVM(vmID string, pid int) {
	for {
		time.Sleep(3 * time.Second)
		if syscall.Kill(pid, 0) == nil {
			continue // still alive
		}
		d.vmLock.Lock()
		if vmInfo, ok := d.vms[vmID]; ok && vmInfo.PID == pid {
			markStopped(vmInfo)
			log.Printf("Adopted KVM VM %s (PID %d) exited; marked stopped", vmID, pid)
			d.releasePCIDevices(vmID)
		}
		d.vmLock.Unlock()
		return
	}
}

// Create creates a new KVM VM
func (d *KVMDriverEnhanced) Create(ctx context.Context, config VMConfig) (string, error) {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmID := config.ID
	if vmID == "" {
		return "", fmt.Errorf("VM ID is required")
	}

	// PCI passthrough: validate + normalize BDFs and enforce the max-8-device
	// cap at construction so a misconfigured VM can never reach launch.
	normPCI, err := normalizePCIPassthroughDevices(config.PCIPassthroughDevices)
	if err != nil {
		return "", err
	}
	config.PCIPassthroughDevices = normPCI
	// Only a migration destination records a disk elsewhere (see setDisk): a
	// caller-supplied path must never be opened after a restart.
	config.DiskPath = ""

	// The seed ISO is attached as a qemu -drive file=<path>,...: it must be an
	// absolute clean path without option separators.
	if config.CloudInitISO != "" {
		if err := validateQEMUHostPath("cloud-init ISO", config.CloudInitISO); err != nil {
			return "", err
		}
	}

	log.Printf("Creating KVM VM %s (%s)", config.Name, vmID)

	// Create VM directory
	vmDir := filepath.Join(d.vmBasePath, vmID)
	if err := os.MkdirAll(vmDir, 0755); err != nil {
		return "", fmt.Errorf("failed to create VM directory: %w", err)
	}

	// Roll back the freshly-created VM dir on any failure before the VM is
	// registered in d.vms, so a partial create (disk-image or config-save
	// failure) leaves no orphaned STORAGE_PATH/vms/<id>/ with no manager entry.
	created := false
	defer func() {
		if !created {
			os.RemoveAll(vmDir)
		}
	}()

	// Create disk image
	diskPath := filepath.Join(vmDir, "disk.qcow2")
	if err := d.createDiskImage(ctx, config, diskPath); err != nil {
		return "", err
	}

	// Create VM info
	vmInfo := &KVMVMInfo{
		ID:          vmID,
		Config:      config,
		State:       StateCreated,
		DiskPath:    diskPath,
		ConfigPath:  filepath.Join(vmDir, "config.json"),
		MonitorPath: filepath.Join(vmDir, "monitor.sock"),
		VNCPort:     freeVNCPort(), // probed free display; refreshed at Start
		StartTime:   time.Now(),
	}

	// Save config
	if err := d.saveVMConfig(vmInfo); err != nil {
		return "", fmt.Errorf("failed to save VM config: %w", err)
	}

	d.vms[vmID] = vmInfo
	created = true

	log.Printf("Created KVM VM %s with disk %s", vmID, diskPath)
	return vmID, nil
}

// Start starts a KVM VM
func (d *KVMDriverEnhanced) Start(ctx context.Context, vmID string) error {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return fmt.Errorf("VM %s not found", vmID)
	}

	if vmInfo.State == StateRunning {
		return fmt.Errorf("VM %s is already running", vmID)
	}

	log.Printf("Starting KVM VM %s", vmID)

	// Refresh the VNC display to a currently-free port right before qemu binds.
	vmInfo.VNCPort = freeVNCPort()

	return d.launchVM(vmID, vmInfo)
}

// persistLaunchHints writes the accel/CPU pair this VM is being launched with
// into its runtime dir (launch.json), so a later migration can ask the source
// what the destination must match.
func (d *KVMDriverEnhanced) persistLaunchHints(vmInfo *KVMVMInfo) {
	accel, cpu := d.launchAccelCPU(vmInfo)
	payload, err := json.Marshal(map[string]string{"accel": accel, "cpu_model": cpu})
	if err != nil {
		return
	}
	_ = os.WriteFile(filepath.Join(d.runtimeDir(vmInfo), "launch.json"), payload, 0644)
}

// MigrationCPUHints reports the accel/CPU pair this VM was launched with, for
// building an incoming-migration request whose destination must match it.
// launch.json is the fast path (every VM launched since novacron-z59's
// parent fix writes one); accelCPUFromLiveProcess is the fallback for a VM
// started before that -- it reads the ACTUAL running qemu's own -machine/-cpu
// args from /proc/<pid>/cmdline, so it is exact, not a guess, and needs
// nothing to have been recorded ahead of time. Only a VM with no launch.json
// AND no live, readable process (already stopped, or /proc is inaccessible)
// returns nil -- the destination then falls back to its own host default,
// same as before this fix, and the caller (migrationDestConfig) is the
// right place to decide whether that is acceptable.
func (d *KVMDriverEnhanced) MigrationCPUHints(vmID string) map[string]string {
	d.vmLock.RLock()
	vmInfo, ok := d.vms[vmID]
	d.vmLock.RUnlock()
	if !ok {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(d.runtimeDir(vmInfo), "launch.json"))
	if err == nil {
		var hints map[string]string
		if json.Unmarshal(raw, &hints) == nil && hints["accel"] != "" {
			return hints
		}
	}
	pid := vmInfo.PID
	if pid <= 0 && vmInfo.Process != nil {
		pid = vmInfo.Process.Pid
	}
	if pid <= 0 {
		return nil
	}
	accel, cpu, ok := accelCPUFromLiveProcess(pid)
	if !ok {
		return nil
	}
	log.Printf("migration CPU hints for %s: no launch.json (pre-fix VM); recovered accel=%s cpu_model=%s from the live process (pid %d)", vmID, accel, cpu, pid)
	return map[string]string{"accel": accel, "cpu_model": cpu}
}

// accelCPUFromLiveProcess reads pid's own qemu -machine/-cpu arguments
// straight from /proc/<pid>/cmdline (NUL-separated argv). Returns ok=false
// if the process is gone, unreadable, or does not look like a qemu launched
// by buildQEMUArgs (-machine <type>,accel=<accel> -cpu <cpu>, see there).
func accelCPUFromLiveProcess(pid int) (accel, cpu string, ok bool) {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
	if err != nil {
		return "", "", false
	}
	args := strings.Split(strings.TrimRight(string(raw), "\x00"), "\x00")
	for i, a := range args {
		switch a {
		case "-machine":
			if i+1 < len(args) {
				for _, kv := range strings.Split(args[i+1], ",") {
					if v, found := strings.CutPrefix(kv, "accel="); found {
						accel = v
					}
				}
			}
		case "-cpu":
			if i+1 < len(args) {
				cpu = args[i+1]
			}
		}
	}
	return accel, cpu, accel != "" && cpu != ""
}

// launchAccelCPU is the single source of truth for the accel/CPU pair a launch
// will use: the VM's migrate.* tags (set on a destination so it matches its
// source) win, else the host default.
func (d *KVMDriverEnhanced) launchAccelCPU(vmInfo *KVMVMInfo) (string, string) {
	accel, cpu := "tcg", "max"
	if strings.Contains(d.qemuBinaryPath, "aarch64") {
		cpu = "cortex-a72"
	}
	if kvmAccessible() {
		accel, cpu = "kvm", "host"
	}
	if v := strings.TrimSpace(vmInfo.Config.Tags["migrate.accel"]); v != "" {
		accel = v
	}
	if v := strings.TrimSpace(vmInfo.Config.Tags["migrate.cpu_model"]); v != "" {
		cpu = v
	}
	return accel, cpu
}

// launchVM builds the QEMU command for vmInfo and starts the process. The
// caller must hold d.vmLock. Shared by Start and the migration entry points
// (StartMigrationSource / StartIncoming) so the dest mirrors the source args.
func (d *KVMDriverEnhanced) launchVM(vmID string, vmInfo *KVMVMInfo) error {
	// PCI passthrough: bind every requested BDF (plus its IOMMU-group peers,
	// all-or-none) to vfio-pci BEFORE qemu starts; abort — naming the offending
	// BDF — on any failure, leaving no half-bound group behind.
	pciBound := false
	if len(vmInfo.Config.PCIPassthroughDevices) > 0 {
		if err := d.bindPCIDevices(vmID, vmInfo.Config.PCIPassthroughDevices); err != nil {
			return err
		}
		pciBound = true
	}
	if err := d.launchVMProcess(vmID, vmInfo); err != nil {
		if pciBound {
			d.releasePCIDevices(vmID)
		}
		return err
	}
	return nil
}

// launchVMProcess builds the QEMU command for vmInfo and starts the process.
// The caller must hold d.vmLock. Shared by Start and the migration entry points
// (StartMigrationSource / StartIncoming) so the dest mirrors the source args.
// PCI bindings, when requested, are handled by launchVM before this runs.
func (d *KVMDriverEnhanced) launchVMProcess(vmID string, vmInfo *KVMVMInfo) error {
	const maxAttempts = 3
	var lastErr error
	// Record the accel/CPU this launch actually uses, so a migration source can
	// tell its destination which pair to match (see MigrationCPUHints).
	d.persistLaunchHints(vmInfo)
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		sockDir := d.runtimeDir(vmInfo)
		qmpSock := filepath.Join(sockDir, "qmp.sock")
		_ = os.Remove(qmpSock) // drop any stale socket from a prior dead qemu

		cmd := exec.Command(d.qemuBinaryPath, d.buildQEMUArgs(vmInfo)...)
		cmd.Dir = sockDir
		// Capture qemu's stderr; otherwise a dead-on-arrival qemu is a silent
		// exit-status-1 (its error goes to /dev/null). The child inherits its own
		// dup of the fd at Start, so closing our copy afterward is safe.
		if f, err := os.Create(filepath.Join(cmd.Dir, "qemu-stderr.log")); err == nil {
			cmd.Stderr = f
			defer f.Close()
		}

		if err := cmd.Start(); err != nil {
			return fmt.Errorf("failed to start QEMU: %w", err)
		}
		vmInfo.Process = cmd.Process
		vmInfo.PID = cmd.Process.Pid
		go d.monitorVM(vmID, vmInfo, cmd)

		// Liveness confirm before declaring StateRunning. A qemu that dies on
		// arrival (bad args, missing firmware, or a VNC-port clash from the
		// freeVNCPort probe->bind TOCTOU) still returns success from cmd.Start();
		// only a live qemu opens its QMP socket. This replaces the old optimistic
		// StateRunning that masked dead-on-arrival launches.
		if err := waitQMPUp(qmpSock, d.qmpStartupTimeout); err == nil {
			vmInfo.State = StateRunning
			vmInfo.StartTime = time.Now()
			log.Printf("Started KVM VM %s with PID %d", vmID, vmInfo.PID)
			return nil
		} else {
			lastErr = err
			// Never leave the abandoned qemu behind. One that is merely slow to
			// open QMP (a loaded host) would otherwise keep the disk locked and
			// its runtime dir busy while the driver reports StateFailed -- and a
			// migration dest's caller drops it from d.vms, orphaning it for good
			// (novacron-c0p). Killed first so its stderr log is complete.
			if kerr := killAbandonedLaunch(vmInfo); kerr != nil {
				now := time.Now()
				vmInfo.State = StateFailed
				vmInfo.StoppedTime = &now
				return fmt.Errorf("QEMU for VM %s failed to come up: %w; %v", vmID, err, kerr)
			}
			stderr := tailQEMUStderr(cmd.Dir)
			// A lost VNC-port race is recoverable: pick a fresh display and retry.
			if attempt < maxAttempts && isPortBindError(stderr) {
				log.Printf("KVM VM %s qemu failed to bind (attempt %d/%d), retrying with fresh VNC port: %s",
					vmID, attempt, maxAttempts, firstLine(stderr))
				vmInfo.VNCPort = freeVNCPort()
				continue
			}
			now := time.Now()
			vmInfo.State = StateFailed
			vmInfo.StoppedTime = &now
			return fmt.Errorf("QEMU for VM %s failed to come up: %w; stderr: %s", vmID, err, stderr)
		}
	}
	return fmt.Errorf("QEMU for VM %s failed to come up after %d attempts: %w", vmID, maxAttempts, lastErr)
}

// killAbandonedLaunch SIGKILLs the qemu of a launch being abandoned, waits
// until monitorVM has reaped it, and clears the VM's process fields so that
// monitorVM treats the exit as already handled. Signalled via os.Process
// (pidfd-backed), so a qemu that already died and was reaped is reported as
// ErrProcessDone rather than a recycled PID being killed. Caller holds d.vmLock
// (monitorVM reaps before taking it, so the wait cannot deadlock).
func killAbandonedLaunch(vmInfo *KVMVMInfo) error {
	if p := vmInfo.Process; p != nil {
		if err := p.Signal(syscall.SIGKILL); !errors.Is(err, os.ErrProcessDone) && !awaitProcessGone(p.Pid, 5*time.Second) {
			return fmt.Errorf("abandoned qemu PID %d still alive after SIGKILL", p.Pid)
		}
	}
	vmInfo.Process = nil
	vmInfo.PID = 0
	return nil
}

// waitQMPUp waits until qemu answers a QMP command (proof it finished
// initialising and runs its main loop) or the timeout elapses. qemu listens on
// the QMP socket, and may even send the greeting from its monitor I/O thread,
// before it initialises the rest of the machine (VNC display, -incoming): a
// connect or a greeting alone is not enough, a qemu that then dies on a
// VNC-port clash would pass, and the next launch would probe the same "free"
// display. Commands are dispatched by the main loop, so the reply to
// qmp_capabilities is the proof. The probe closes afterwards so the real QMP
// clients connect cleanly.
func waitQMPUp(qmpSock string, timeout time.Duration) error {
	// A unix socket address is limited to 107 bytes (sun_path). A longer
	// path can NEVER come up — qemu (and any probe) would fail to bind it —
	// so report that as the actual defect instead of burning the timeout and
	// reporting a misleading liveness failure.
	if len(qmpSock) > 107 {
		return fmt.Errorf("QMP socket path %s is %d bytes, exceeding the 107-byte unix socket limit; shorten the VM runtime directory", qmpSock, len(qmpSock))
	}
	deadline := time.Now().Add(timeout)
	for {
		if c, err := net.DialTimeout("unix", qmpSock, 500*time.Millisecond); err == nil {
			handshakeDeadline := deadline
			if min := time.Now().Add(2 * time.Second); handshakeDeadline.Before(min) {
				handshakeDeadline = min
			}
			_ = c.SetDeadline(handshakeDeadline)
			q := &qmpConn{c: c, r: bufio.NewReader(c)}
			_, gerr := q.readObject()
			if gerr == nil {
				_, gerr = q.execute("qmp_capabilities", nil)
			}
			q.Close()
			if gerr == nil {
				return nil
			}
			return fmt.Errorf("qemu QMP socket %s did not complete the handshake (qemu died or hung during startup): %w", qmpSock, gerr)
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("QMP socket %s not up within %s", qmpSock, timeout)
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// tailQEMUStderr returns the tail of a VM's captured qemu stderr for diagnostics.
func tailQEMUStderr(dir string) string {
	data, err := os.ReadFile(filepath.Join(dir, "qemu-stderr.log"))
	if err != nil {
		return "(no stderr)"
	}
	if len(data) > 600 {
		data = data[len(data)-600:]
	}
	return strings.TrimSpace(string(data))
}

// isPortBindError reports whether qemu stderr indicates a socket/port bind
// failure (e.g. a VNC display already taken), which a fresh port can recover.
func isPortBindError(stderr string) bool {
	s := strings.ToLower(stderr)
	return strings.Contains(s, "could not bind") ||
		strings.Contains(s, "failed to bind") ||
		strings.Contains(s, "address already in use") ||
		(strings.Contains(s, "vnc") && strings.Contains(s, "bind"))
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// Stop stops a KVM VM. It is idempotent: a VM with no qemu process -- never
// started, already stopped, a failed launch (whose qemu launchVMProcess
// killed), or one whose qemu exited on its own (monitorVM / monitorAdoptedVM
// recorded the exit) -- is already stopped, so Stop succeeds without
// signalling anything instead of failing "not running" (novacron-3pw). A
// crashed VM (StateFailed) is acknowledged as StateStopped, matching the
// manager, which records the VM stopped once Stop succeeds. A VM that still
// has a qemu process -- running or paused -- is terminated.
func (d *KVMDriverEnhanced) Stop(ctx context.Context, vmID string) error {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return fmt.Errorf("VM %s not found", vmID)
	}

	if vmInfo.Process == nil && vmInfo.PID <= 0 {
		if vmInfo.State == StateFailed {
			vmInfo.State = StateStopped
		}
		return nil
	}

	log.Printf("Stopping KVM VM %s", vmID)

	// Terminate via the shared poll-based path (reliable for adopted VMs).
	if err := d.stopVMInternal(vmInfo); err != nil {
		return err
	}

	log.Printf("Stopped KVM VM %s", vmID)
	return nil
}

// Delete deletes a KVM VM
func (d *KVMDriverEnhanced) Delete(ctx context.Context, vmID string) error {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return fmt.Errorf("VM %s not found", vmID)
	}

	// Stop any qemu still tracked -- running or paused -- before removing its
	// files. One whose exit monitorVM already recorded (Process=nil) has
	// nothing left to stop. A qemu that cannot be stopped fails the delete and
	// stays tracked rather than being forgotten while it still runs.
	if vmInfo.Process != nil || vmInfo.PID > 0 {
		if err := d.stopVMInternal(vmInfo); err != nil {
			return fmt.Errorf("failed to stop VM %s before deletion: %w", vmID, err)
		}
	}

	log.Printf("Deleting KVM VM %s", vmID)

	// A stopped VM may still hold vfio-pci bindings (e.g. a crash left state);
	// release-only-ours makes this safe for adopted/foreign bindings.
	d.releasePCIDevices(vmID)

	// Remove VM directory
	vmDir := filepath.Dir(vmInfo.DiskPath)
	if err := os.RemoveAll(vmDir); err != nil {
		return fmt.Errorf("failed to remove VM directory %s: %w", vmDir, err)
	}

	delete(d.vms, vmID)

	log.Printf("Deleted KVM VM %s", vmID)
	return nil
}

// GetStatus returns the status of a VM
func (d *KVMDriverEnhanced) GetStatus(ctx context.Context, vmID string) (VMState, error) {
	d.vmLock.RLock()
	defer d.vmLock.RUnlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return VMState(""), fmt.Errorf("VM %s not found", vmID)
	}

	return VMState(vmInfo.State), nil
}

// GetInfo returns information about a VM
func (d *KVMDriverEnhanced) GetInfo(ctx context.Context, vmID string) (*VMInfo, error) {
	d.vmLock.RLock()
	defer d.vmLock.RUnlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return nil, fmt.Errorf("VM %s not found", vmID)
	}

	info := &VMInfo{
		ID:        vmInfo.ID,
		Name:      vmInfo.Config.Name,
		State:     vmInfo.State,
		PID:       vmInfo.PID,
		CPUShares: vmInfo.Config.CPUShares,
		MemoryMB:  vmInfo.Config.MemoryMB,
		CreatedAt: vmInfo.StartTime,
		StartedAt: &vmInfo.StartTime,
		StoppedAt: vmInfo.StoppedTime,
		Tags:      vmInfo.Config.Tags,
		NetworkID: vmInfo.Config.NetworkID,
		RootFS:    vmInfo.DiskPath,
	}

	return info, nil
}

// GetMetrics returns performance metrics for a VM
func (d *KVMDriverEnhanced) GetMetrics(ctx context.Context, vmID string) (*VMInfo, error) {
	// For now, return the same as GetInfo
	// In a real implementation, this would collect real-time metrics
	return d.GetInfo(ctx, vmID)
}

// ListVMs returns a list of all VMs
func (d *KVMDriverEnhanced) ListVMs(ctx context.Context) ([]VMInfo, error) {
	d.vmLock.RLock()
	defer d.vmLock.RUnlock()

	vms := make([]VMInfo, 0, len(d.vms))
	for _, vmInfo := range d.vms {
		info := VMInfo{
			ID:        vmInfo.ID,
			Name:      vmInfo.Config.Name,
			State:     vmInfo.State,
			PID:       vmInfo.PID,
			CPUShares: vmInfo.Config.CPUShares,
			MemoryMB:  vmInfo.Config.MemoryMB,
			CreatedAt: vmInfo.StartTime,
			StartedAt: &vmInfo.StartTime,
			StoppedAt: vmInfo.StoppedTime,
			Tags:      vmInfo.Config.Tags,
			NetworkID: vmInfo.Config.NetworkID,
			RootFS:    vmInfo.DiskPath,
		}
		vms = append(vms, info)
	}

	return vms, nil
}

// Optional operation support
func (d *KVMDriverEnhanced) SupportsPause() bool    { return true }
func (d *KVMDriverEnhanced) SupportsResume() bool   { return true }
func (d *KVMDriverEnhanced) SupportsSnapshot() bool { return true }
func (d *KVMDriverEnhanced) SupportsMigrate() bool  { return true }

// Pause pauses a VM
func (d *KVMDriverEnhanced) Pause(ctx context.Context, vmID string) error {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return fmt.Errorf("VM %s not found", vmID)
	}

	if vmInfo.State != StateRunning {
		return fmt.Errorf("VM %s is not running", vmID)
	}

	// Send SIGSTOP to pause the QEMU process
	if err := vmInfo.Process.Signal(os.Signal(syscall.SIGSTOP)); err != nil {
		return fmt.Errorf("failed to pause VM: %w", err)
	}

	vmInfo.State = StatePaused
	log.Printf("Paused KVM VM %s", vmID)
	return nil
}

// Resume resumes a paused VM
func (d *KVMDriverEnhanced) Resume(ctx context.Context, vmID string) error {
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return fmt.Errorf("VM %s not found", vmID)
	}

	if vmInfo.State != StatePaused {
		return fmt.Errorf("VM %s is not paused", vmID)
	}

	// Send SIGCONT to resume the QEMU process
	if err := vmInfo.Process.Signal(os.Signal(syscall.SIGCONT)); err != nil {
		return fmt.Errorf("failed to resume VM: %w", err)
	}

	vmInfo.State = StateRunning
	log.Printf("Resumed KVM VM %s", vmID)
	return nil
}

// Snapshot creates a snapshot of a VM
func (d *KVMDriverEnhanced) Snapshot(ctx context.Context, vmID, name string, params map[string]string) (string, error) {
	d.vmLock.RLock()
	defer d.vmLock.RUnlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return "", fmt.Errorf("VM %s not found", vmID)
	}

	snapshotID := fmt.Sprintf("%s-%s-%d", vmID, name, time.Now().Unix())

	if vmInfo.State == StateRunning {
		// The running qemu holds the image's write lock, so qemu-img cannot
		// open it: take the internal qcow2 snapshot through qemu itself.
		q, err := qmpDial(filepath.Join(d.runtimeDir(vmInfo), "qmp.sock"), 10*time.Second)
		if err != nil {
			return "", fmt.Errorf("failed to create snapshot: connect QMP: %w", err)
		}
		defer q.Close()
		if _, err := q.execute("blockdev-snapshot-internal-sync", map[string]interface{}{
			"device": kvmMigDiskNode,
			"name":   snapshotID,
		}); err != nil {
			return "", fmt.Errorf("failed to create snapshot: %w", err)
		}
	} else {
		cmd := exec.CommandContext(ctx, netutil.FixedPath("qemu-img"), "snapshot", "-f", "qcow2", "-c", snapshotID, vmInfo.DiskPath)
		if output, err := cmd.CombinedOutput(); err != nil {
			return "", fmt.Errorf("failed to create snapshot: %w, output: %s", err, string(output))
		}
	}

	log.Printf("Created snapshot %s for VM %s", snapshotID, vmID)
	return snapshotID, nil
}

// Migrate, StartMigrationSource, StartIncoming and the QMP client live in
// driver_kvm_migrate.go.

// Private helper methods

func (d *KVMDriverEnhanced) buildQEMUArgs(vmInfo *KVMVMInfo) []string {
	// Machine type is arch-specific: aarch64 uses "virt", x86 uses "pc".
	machine := "pc"
	if strings.Contains(d.qemuBinaryPath, "aarch64") {
		machine = "virt"
	}
	// -cpu host only works under KVM. Under TCG use a concrete model: on aarch64
	// "max"/"cortex-a57" fault stock kernels here (Synchronous Exception at the
	// EFI stub); cortex-a72 boots stock cloud images (verified with cirros).
	// A migration DESTINATION must match the source's CPU model and accel
	// exactly: the incoming state carries cpreg_vmstate_array_len etc., and a
	// TCG cortex-a72 source into a KVM host dest fails the load with
	// "Invalid value 270 expecting positive value <= 269 / load of migration
	// failed" (observed live). The source advertises its actual launch choice
	// via the migrate.* tags (see MigrationCPUHints); when present they win
	// over the local default. Absent tags = unchanged behaviour.
	accel, cpu := d.launchAccelCPU(vmInfo)
	mem := vmInfo.Config.MemoryMB
	if mem <= 0 {
		mem = 128 // qemu rejects -m 0
	}
	// CPUShares is a scheduling weight (NewVM defaults it to 1024), not a vCPU
	// count. VCPUs (when set) is the real guest vCPU count; a legacy VM with
	// VCPUs == 0 keeps the old CPUShares-derivation (clamped to the host's
	// logical CPUs so a default create still starts; a verbatim 1024 would make
	// qemu reject the boot: "max CPUs supported by machine 'virt' is 512").
	cpus := vmInfo.Config.VCPUs
	if cpus <= 0 {
		cpus = vmInfo.Config.CPUShares // legacy
	}
	if cpus <= 0 {
		cpus = 1 // qemu rejects -smp 0
	} else if maxCPUs := runtime.NumCPU(); cpus > maxCPUs {
		cpus = maxCPUs
	}

	// vCPU/memory hotplug headroom is OPT-IN via the typed Config fields (MaxVCPUs/
	// MaxMemoryMB/MemSlots), falling back to the legacy string tags, so a default VM
	// emits the EXACT same -smp/-m as before (Gate-1 boot / Gate-2 migration must
	// stay byte-for-byte unaffected). Zero/absent -> smpArg/memArg are just the
	// plain counts. MaxVCPUs > cpus adds ,maxcpus=N (query-hotpluggable-cpus +
	// device_add a vCPU later); MaxMemoryMB > mem adds ,slots=S,maxmem=M (object_add
	// memory-backend-ram + device_add pc-dimm later).
	smpArg := strconv.Itoa(cpus)
	if maxVCPUs := cfgInt(vmInfo.Config.MaxVCPUs, vmInfo.Config.Tags, "hotplug.maxvcpus"); maxVCPUs > cpus {
		smpArg = fmt.Sprintf("%d,maxcpus=%d", cpus, maxVCPUs)
	}
	memArg := strconv.Itoa(mem)
	if maxMem := cfgInt(vmInfo.Config.MaxMemoryMB, vmInfo.Config.Tags, "hotplug.maxmem_mb"); maxMem > mem {
		slots := cfgInt(vmInfo.Config.MemSlots, vmInfo.Config.Tags, "hotplug.mem_slots")
		if slots <= 0 {
			slots = 2 // ponytail: default 2 DIMM slots when only maxmem is requested
		}
		memArg = fmt.Sprintf("%d,slots=%d,maxmem=%dM", mem, slots, maxMem)
	}

	// ponytail: no -daemonize — keeps qemu as a tracked child so cmd.Wait()
	// in monitorVM and driver.Stop reflect the real process; -pidfile still
	// lets a restarted server rediscover the running qemu.
	// Per-process runtime dir (sockets/console/pidfile). Defaults to the disk's
	// dir; a migration dest overrides it so it can share the source disk while
	// keeping its own sockets. lock disables the qcow2/pflash write-lock for
	// shared-storage migration so source and dest can open the same files.
	sockDir := d.runtimeDir(vmInfo)
	lock := ""
	if vmInfo.ShareStorage {
		lock = ",file.locking=off"
	}

	args := []string{
		"-machine", machine + ",accel=" + accel,
		"-cpu", cpu,
		"-m", memArg,
		"-smp", smpArg,
	}
	// Primary NIC: bridged onto the VM's catalog network, else the isolated
	// user-mode NIC (see kvmNICArgs).
	args = append(args, kvmNICArgs(vmInfo.ID, vmInfo.Config.NetworkID)...)
	args = append(args,
		// VNC has no authentication: listen on loopback only (an operator
		// reaches it through an SSH tunnel), never on every interface.
		"-vnc", fmt.Sprintf("127.0.0.1:%d", vmInfo.VNCPort-5900),
		"-monitor", fmt.Sprintf("unix:%s,server,nowait", vmInfo.MonitorPath),
		// Dedicated QMP socket for programmatic control (migration handshake).
		"-qmp", fmt.Sprintf("unix:%s,server,nowait", filepath.Join(sockDir, "qmp.sock")),
		// Guest serial console: an interactive unix socket the api-server's
		// console service bridges to, with guest output also logged so boot
		// stays observable when no client is attached (see consoleChardevSpec).
		"-chardev", consoleChardevSpec(sockDir),
		"-serial", "chardev:ncserial",
		"-pidfile", filepath.Join(sockDir, "qemu.pid"),
	)

	// NUMA topology (opt-in; set via ConfigureNUMA before Start). Emitted at
	// launch because QEMU fixes NUMA at machine init. Nil topology -> no args, so
	// a default VM is unaffected. effectiveNUMA reads the typed Config.NUMA field
	// (persisted in config.json) so it survives a driver restart between
	// ConfigureNUMA and Start.
	args = append(args, numaArgs(effectiveNUMA(vmInfo))...)

	// IOThreads (opt-in via typed Config.IOThreads, falling back to the legacy
	// Config.Tags["iothreads"]=N). Emit N iothread objects (iothread0..iothreadN-1)
	// so query-iothreads returns them and ConfigureCPUPinning can actually pin their
	// host threads; the primary disk below runs its virtio-blk dataplane on
	// iothread0. Absent/zero -> no args AND the disk device string is unchanged, so
	// a default VM (and any migration cutover, which never sets this) is
	// byte-for-byte unaffected.
	iothreads := cfgInt(vmInfo.Config.IOThreads, vmInfo.Config.Tags, "iothreads")
	args = append(args, iothreadArgs(iothreads)...)

	// PCIe hotplug slots: the aarch64 "virt" root bus (pcie.0) refuses
	// hot-plugging, so pre-provision a few pcie-root-ports for HotPlugDevice to
	// attach disks/NICs onto. x86 "pc" (i440fx) hot-plugs onto pci.0 natively and
	// needs none, so this is virt-only (pcie-root-port is invalid on i440fx).
	// ponytail: hotplugRootPortCount fixed ports -> that many concurrent
	// hot-plugs; raise it (or device_add ports on demand) if more are needed.
	if machine == "virt" {
		for i := 0; i < hotplugRootPortCount; i++ {
			args = append(args, "-device",
				fmt.Sprintf("pcie-root-port,id=%s%d,chassis=%d", hotplugRootPortPrefix, i, i))
		}
	}

	// Primary boot disk as a named -blockdev (not -drive if=virtio) so ANY running
	// VM can be drive-mirror'd (block-migration source) and NBD-exported (dest) by
	// node name -- block migration must work on normally-created VMs, and the
	// source/dest device topology must match for the RAM stream. file.locking=off
	// (shared-storage migration) rides the file child. Boot with this form is
	// verified on arm64 virt+UEFI and x86 KVM.
	// Attach the primary disk to iothread0 ONLY when iothreads were requested; the
	// -device string is otherwise byte-for-byte identical to before (migration
	// cutover depends on the exact source/dest device topology).
	blkDev := "virtio-blk-pci,drive=" + kvmMigDiskNode
	if iothreads > 0 {
		blkDev += ",iothread=iothread0"
	}
	args = append(args,
		"-blockdev", fmt.Sprintf("node-name=%s,driver=qcow2,file.driver=file,file.filename=%s%s", kvmMigDiskNode, vmInfo.DiskPath, lock),
		"-device", blkDev)

	// aarch64 "virt" needs UEFI firmware (pflash) to boot a disk image.
	if machine == "virt" {
		if code, vars, ok := d.ensureUEFI(filepath.Dir(vmInfo.DiskPath)); ok {
			args = append(args,
				"-drive", "if=pflash,format=raw,unit=0,file="+code+",readonly=on",
				"-drive", "if=pflash,format=raw,unit=1,file="+vars+lock,
			)
		}
	}

	if vmInfo.Config.CloudInitISO != "" {
		args = append(
			args,
			"-drive",
			fmt.Sprintf("file=%s,format=raw,media=cdrom,readonly=on", vmInfo.Config.CloudInitISO),
		)
	}

	// Add memory balloon
	args = append(args, "-device", "virtio-balloon-pci")

	// Add virtio-rng for entropy
	args = append(args, "-device", "virtio-rng-pci")

	// PCI passthrough (opt-in, validated at Create, bound to vfio-pci by
	// launchVM before qemu starts): one vfio-pci device per requested BDF.
	// Empty for a default VM -> args unchanged.
	for _, bdf := range vmInfo.Config.PCIPassthroughDevices {
		args = append(args, "-device", "vfio-pci,host="+bdf)
	}

	// Migration destination: start paused waiting for the incoming stream.
	// ALWAYS deferred (never a plain auto-accepting -incoming URI): a plain
	// listener starts accepting the moment qemu launches, before the driver
	// has even returned the dest's address to the source, so the FIRST
	// connection anything makes to that port (a stray probe, a health check,
	// a leftover client) gets consumed as the migration stream and the real
	// source's connections are rejected with "Extra incoming migration
	// connection; ignoring" — observed live on the shared-storage path
	// (novacron-hgc). It also mishandles compression: QEMU only negotiates
	// multifd/xbzrle when the destination enables the same capability BEFORE
	// the stream arrives (observed live as "Unable to write to socket: Broken
	// pipe" on the source, nothing logged on the dest). "-incoming defer" +
	// QMP capability setup + migrate-incoming, issued only once the driver
	// has finished standing up the dest (completeDeferredIncoming), is the
	// QEMU-documented order that closes both windows.
	if vmInfo.IncomingURI != "" {
		args = append(args, "-incoming", "defer")
	}

	return args
}

// tagInt reads an integer opt-in flag from a VM's Config.Tags map, returning 0
// when the key is absent or unparseable.
func tagInt(tags map[string]string, key string) int {
	if tags == nil {
		return 0
	}
	n, err := strconv.Atoi(strings.TrimSpace(tags[key]))
	if err != nil {
		return 0
	}
	return n
}

// cfgInt resolves an opt-in integer knob: the typed VMConfig field wins when
// non-zero, otherwise it falls back to the legacy string tag. A default VM (typed
// field zero, tag absent) yields 0, so buildQEMUArgs emits identical args.
// ponytail: deprecated string-tag fallback; drop once all callers set the typed field.
func cfgInt(typed int, tags map[string]string, key string) int {
	if typed != 0 {
		return typed
	}
	return tagInt(tags, key)
}

// numaArgs builds the -numa launch args for a topology, one memory-backend-ram +
// -numa node per NUMANode. Returns nil for a nil/empty topology (default VM).
// ponytail: the caller's node memory must sum to the VM's -m size and its node
// cpus must fall within -smp; QEMU rejects a mismatch at launch (surfaced by
// launchVM's stderr capture) rather than silently booting wrong.
func numaArgs(topo *NUMATopology) []string {
	if topo == nil || len(topo.Nodes) == 0 {
		return nil
	}
	var out []string
	for _, n := range topo.Nodes {
		memMB := n.MemoryMB
		if memMB <= 0 {
			memMB = 128 // ponytail: qemu rejects a zero-sized memory-backend
		}
		backend := fmt.Sprintf("numaram%d", n.ID)
		out = append(out, "-object", fmt.Sprintf("memory-backend-ram,id=%s,size=%dM", backend, memMB))
		node := fmt.Sprintf("node,nodeid=%d,memdev=%s", n.ID, backend)
		if n.CPUs != "" {
			node += ",cpus=" + n.CPUs
		}
		out = append(out, "-numa", node)
	}
	return out
}

// numaTopologyTag is the legacy Config.Tags key under which older ConfigureNUMA
// JSON-encoded the topology. Kept only as a read fallback (decodeNUMATag) so VMs
// whose config.json predates the typed Config.NUMA field still get their topology.
const numaTopologyTag = "numa.topology"

// effectiveNUMA returns the topology to emit at launch, in precedence order:
//  1. the in-memory KVMVMInfo.NUMA field (same-process fast path set by ConfigureNUMA);
//  2. the typed Config.NUMA field (persisted in config.json, survives a driver restart);
//  3. the legacy Config.Tags["numa.topology"] JSON (deprecated back-compat).
//
// Returns nil when none is present, so a default VM emits no -numa.
func effectiveNUMA(vmInfo *KVMVMInfo) *NUMATopology {
	if vmInfo.NUMA != nil {
		return vmInfo.NUMA
	}
	if vmInfo.Config.NUMA != nil && len(vmInfo.Config.NUMA.Nodes) > 0 {
		return vmInfo.Config.NUMA
	}
	return decodeNUMATag(vmInfo.Config.Tags)
}

// decodeNUMATag decodes the JSON topology persisted under numaTopologyTag, or nil
// when the tag is absent/empty/unparseable (logged) or has no nodes.
// ponytail: deprecated string-tag fallback; drop once all callers set the typed field.
func decodeNUMATag(tags map[string]string) *NUMATopology {
	raw := tags[numaTopologyTag] // nil map read is "" — no need to nil-check
	if raw == "" {
		return nil
	}
	var topo NUMATopology
	if err := json.Unmarshal([]byte(raw), &topo); err != nil {
		log.Printf("ignoring unparseable %s tag: %v", numaTopologyTag, err)
		return nil
	}
	if len(topo.Nodes) == 0 {
		return nil
	}
	return &topo
}

// iothreadArgs emits N `-object iothread` objects with ids iothread0..iothreadN-1
// so query-iothreads returns them (see ConfigureCPUPinning / pinIOThreads) and the
// primary disk can run its dataplane on iothread0. Opt-in via Config.Tags
// ["iothreads"]; n<=0 (default) -> nil, so a default VM's args are unchanged.
func iothreadArgs(n int) []string {
	if n <= 0 {
		return nil
	}
	out := make([]string, 0, n*2)
	for i := 0; i < n; i++ {
		out = append(out, "-object", fmt.Sprintf("iothread,id=iothread%d", i))
	}
	return out
}

func (d *KVMDriverEnhanced) createDiskImage(ctx context.Context, config VMConfig, diskPath string) error {
	baseImagePath := config.Image
	if baseImagePath == "" {
		baseImagePath = config.RootFS
	}

	if baseImagePath != "" {
		resolved, err := d.resolveBootImage(ctx, baseImagePath)
		if err != nil {
			return err
		}
		// Absolute clean regular file, qcow2 or raw, no backing/data file.
		format, err := inspectBootImage(ctx, resolved)
		if err != nil {
			return err
		}

		// Copy the base into a fresh qcow2 boot disk with the inspected input
		// format named explicitly (no probing), leaving no backing-file
		// dependency.
		// ponytail: full copy, not COW backing — fine for small cloud images.
		createCmd := exec.CommandContext(ctx, netutil.FixedPath("qemu-img"), "convert", "-f", format, "-O", "qcow2", resolved, diskPath)
		if output, err := createCmd.CombinedOutput(); err != nil {
			return fmt.Errorf("failed to create disk image from base image: %w, output: %s", err, string(output))
		}

		if config.DiskSizeGB > 0 {
			resizeCmd := exec.CommandContext(ctx, netutil.FixedPath("qemu-img"), "resize", "-f", "qcow2", diskPath, fmt.Sprintf("%dG", config.DiskSizeGB))
			if output, err := resizeCmd.CombinedOutput(); err != nil {
				return fmt.Errorf("failed to resize boot disk: %w, output: %s", err, string(output))
			}
		}

		return nil
	}

	diskSizeMB := 8192 // Default 8GB
	if config.DiskSizeGB > 0 {
		diskSizeMB = config.DiskSizeGB * 1024
	} else if config.MemoryMB > 0 {
		diskSizeMB = config.MemoryMB * 10 // 10x memory size for disk
	}

	createCmd := exec.CommandContext(ctx, netutil.FixedPath("qemu-img"), "create",
		"-f", "qcow2",
		diskPath,
		fmt.Sprintf("%dM", diskSizeMB))

	if output, err := createCmd.CombinedOutput(); err != nil {
		return fmt.Errorf("failed to create disk image: %w, output: %s", err, string(output))
	}

	return nil
}

// imageCacheDir is a writable sibling of the VM base dir holding fetched boot
// images and the padded UEFI firmware.
func (d *KVMDriverEnhanced) imageCacheDir() string {
	return filepath.Join(filepath.Dir(d.vmBasePath), "images")
}

// resolveBootImage returns the local path for image. Only absolute, clean host
// paths are accepted: http(s) URLs are rejected (no fetching, no SSRF), and so
// are relative paths and qemu protocol strings such as json:, nbd: or ssh:.
func (d *KVMDriverEnhanced) resolveBootImage(ctx context.Context, image string) (string, error) {
	if strings.HasPrefix(image, "http://") || strings.HasPrefix(image, "https://") {
		return "", fmt.Errorf("http(s) boot images are not supported; use a local path or pre-seeded cache entry")
	}
	if err := validateQEMUHostPath("boot image", image); err != nil {
		return "", err
	}
	return image, nil
}

// aarch64 "virt" pflash banks are 64 MiB each; firmware must be padded to fit.
const uefiFlashSize = 64 * 1024 * 1024

// edk2CodePaths are the common locations of the aarch64 UEFI code image.
var edk2CodePaths = []string{
	"/usr/share/qemu-efi-aarch64/QEMU_EFI.fd",
	"/usr/share/AAVMF/AAVMF_CODE.fd",
	"/usr/share/edk2/aarch64/QEMU_EFI.fd",
	"/usr/share/edk2/aarch64/QEMU_EFI-silent.fd",
}

// ensureUEFI returns readonly CODE and per-VM writable VARS pflash images for an
// aarch64 guest. ok=false (firmware absent) means the caller should skip pflash;
// the VM still spawns but won't UEFI-boot.
func (d *KVMDriverEnhanced) ensureUEFI(vmDir string) (code, vars string, ok bool) {
	var src string
	for _, p := range edk2CodePaths {
		if _, err := os.Stat(p); err == nil {
			src = p
			break
		}
	}
	if src == "" {
		return "", "", false
	}

	cacheDir := d.imageCacheDir()
	if err := os.MkdirAll(cacheDir, 0755); err != nil {
		return "", "", false
	}
	code = filepath.Join(cacheDir, "edk2-aarch64-code-64m.fd")
	if fi, err := os.Stat(code); err != nil || fi.Size() != uefiFlashSize {
		if err := padFileTo(src, code, uefiFlashSize); err != nil {
			log.Printf("UEFI code pad failed: %v", err)
			return "", "", false
		}
	}

	vars = filepath.Join(vmDir, "efivars.fd")
	if fi, err := os.Stat(vars); err != nil || fi.Size() != uefiFlashSize {
		f, err := os.Create(vars)
		if err != nil {
			return "", "", false
		}
		if err := f.Truncate(uefiFlashSize); err != nil {
			f.Close()
			return "", "", false
		}
		f.Close()
	}
	return code, vars, true
}

// padFileTo copies src to dst and zero-pads it to size bytes.
func padFileTo(src, dst string, size int64) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	if int64(len(data)) > size {
		return fmt.Errorf("firmware %s (%d bytes) larger than flash size %d", src, len(data), size)
	}
	tmp := dst + ".part"
	if err := os.WriteFile(tmp, data, 0644); err != nil {
		return err
	}
	if err := os.Truncate(tmp, size); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}

func (d *KVMDriverEnhanced) saveVMConfig(vmInfo *KVMVMInfo) error {
	data, err := json.MarshalIndent(vmInfo.Config, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal config: %w", err)
	}

	if err := os.WriteFile(vmInfo.ConfigPath, data, 0644); err != nil {
		return fmt.Errorf("failed to write config file: %w", err)
	}

	return nil
}

// monitorVM waits for a launched qemu process to exit and records its
// terminal state -- but only while launchedInfo still tracks THAT process.
// launchedInfo is the EXACT *KVMVMInfo this goroutine was started for
// (captured at launch, not looked up again here): a retry that reuses the
// same vmID (e.g. evictStaleIncomingDestLocked stopping an orphaned
// migration dest before standing up a fresh one for the same id --
// novacron-nxy) replaces d.vms[vmID] with a NEW struct for the NEW process
// while this goroutine is still blocked in cmd.Wait() for the OLD one --
// observed live as a freshly-retried migration destination reported
// State=stopped, PID=0 seconds after a successful launch. The same struct
// can also move on to a different process: Stop -> Start relaunches into it,
// and launchVMProcess's VNC-port retry replaces Process in place. And once
// Stop/stopVMInternal has already recorded this exit (Process=nil), a late
// monitor must not flip the explicit stop to StateFailed nor redo the
// pci-inuse ledger writes after Stop returned -- those writes landed in a
// test's t.TempDir mid-RemoveAll ("directory not empty", novacron-c0p). The
// struct + process identity check makes a stale goroutine a no-op.
func (d *KVMDriverEnhanced) monitorVM(vmID string, launchedInfo *KVMVMInfo, cmd *exec.Cmd) {
	err := cmd.Wait()

	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	if vmInfo, exists := d.vms[vmID]; exists && vmInfo == launchedInfo && vmInfo.Process == cmd.Process {
		now := time.Now()
		vmInfo.StoppedTime = &now

		if err != nil {
			log.Printf("KVM VM %s exited with error: %v", vmID, err)
			vmInfo.State = StateFailed
		} else {
			log.Printf("KVM VM %s exited normally", vmID)
			vmInfo.State = StateStopped
		}

		vmInfo.Process = nil
		vmInfo.PID = 0

		// Release any vfio-pci bindings this run created for the VM (owner-checked
		// against the ledger, so an adopted VM bound by a previous process is
		// left untouched).
		d.releasePCIDevices(vmID)
	}
}

func (d *KVMDriverEnhanced) stopVMInternal(vmInfo *KVMVMInfo) error {
	pid := vmInfo.PID
	if pid <= 0 && vmInfo.Process != nil {
		pid = vmInfo.Process.Pid
	}
	if pid <= 0 {
		markStopped(vmInfo)
		d.releasePCIDevices(vmInfo.ID)
		return nil
	}

	// Confirm termination by polling /proc/<pid>, NOT Process.Wait(): a VM
	// re-adopted after a restart (Process set via os.FindProcess) is not our
	// child, so Wait() returns ECHILD immediately and falsely reports "exited"
	// without confirming death or escalating -- leaving a SIGTERM-ignoring qemu
	// alive while Delete forgets it (orphan). SIGTERM, then escalate to SIGKILL.
	// ponytail: kill by PID without a cmdline re-check -- same PID-reuse window
	// as the prior Process.Signal path; add containsQEMUAndVMID if it matters.
	_ = syscall.Kill(pid, syscall.SIGTERM)
	// A paused VM is SIGSTOPped and would only act on the pending SIGTERM once
	// continued; without this it always waited out the grace period for SIGKILL.
	_ = syscall.Kill(pid, syscall.SIGCONT)
	if !awaitProcessGone(pid, stopGracePeriod) {
		_ = syscall.Kill(pid, syscall.SIGKILL)
		if !awaitProcessGone(pid, 5*time.Second) {
			return fmt.Errorf("VM process %d still alive after SIGKILL", pid)
		}
	}

	markStopped(vmInfo)
	// Release any vfio-pci bindings this run created for the VM (owner-checked).
	d.releasePCIDevices(vmInfo.ID)
	return nil
}

// stopGracePeriod is how long to wait for a graceful SIGTERM exit before
// escalating to SIGKILL. A package var so tests can shorten it.
var stopGracePeriod = 15 * time.Second

// markStopped resets a VM's runtime fields once its process is confirmed gone.
func markStopped(vmInfo *KVMVMInfo) {
	now := time.Now()
	vmInfo.State = StateStopped
	vmInfo.StoppedTime = &now
	vmInfo.Process = nil
	vmInfo.PID = 0
}

// processAlive reports whether a PID is live via /proc -- works for any
// process, unlike Process.Wait() which only reaps our own children.
func processAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	_, err := os.Stat(fmt.Sprintf("/proc/%d", pid))
	return err == nil
}

// awaitProcessGone polls until the PID is gone or the timeout elapses.
func awaitProcessGone(pid int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for {
		if !processAlive(pid) {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// SupportsLiveMigration returns whether the driver supports live migration.
// Implemented via QEMU's own migrate command over QMP (see driver_kvm_migrate.go).
func (d *KVMDriverEnhanced) SupportsLiveMigration() bool {
	return true
}

// SupportsHotPlug returns whether the driver supports hot-plugging devices.
// Implemented for disk + network via QMP blockdev-add/netdev_add + device_add,
// and for vCPU (device_add into a query-hotpluggable-cpus slot) + memory
// (object-add memory-backend-ram + device_add pc-dimm) when the VM was launched
// with the opt-in "hotplug.maxvcpus" / "hotplug.maxmem_mb" headroom tags. Actual
// vCPU/DIMM hotplug also depends on the guest machine model (e.g. aarch64 "virt"
// on QEMU 8.2 does not support vCPU hot-plug).
func (d *KVMDriverEnhanced) SupportsHotPlug() bool {
	return true
}

// SupportsGPUPassthrough returns whether the driver supports GPU passthrough.
// True (vfio-pci binding implemented, see drivers_pci_passthrough.go) unless an
// operator explicitly disabled the advertisement via NOVACRON_GPU_PASSTHROUGH.
func (d *KVMDriverEnhanced) SupportsGPUPassthrough() bool {
	return gpuPassthroughSupported()
}

// SupportsSRIOV returns whether the driver supports SR-IOV
func (d *KVMDriverEnhanced) SupportsSRIOV() bool {
	return false // Not implemented yet
}

// SupportsNUMA returns whether the driver supports NUMA configuration. True: a
// NUMA topology set via ConfigureNUMA before Start is emitted at launch (-numa),
// verified booting a 2-node guest on aarch64 "virt". Live re-topology is not
// possible (QEMU fixes NUMA at machine init) and ConfigureNUMA says so.
func (d *KVMDriverEnhanced) SupportsNUMA() bool {
	return true
}

// GetCapabilities returns the capabilities of the KVM driver
func (d *KVMDriverEnhanced) GetCapabilities(ctx context.Context) (*HypervisorCapabilities, error) {
	return &HypervisorCapabilities{
		Type:                   VMTypeKVM,
		Version:                "QEMU/KVM",
		SupportsPause:          d.SupportsPause(),
		SupportsResume:         d.SupportsResume(),
		SupportsSnapshot:       d.SupportsSnapshot(),
		SupportsMigrate:        d.SupportsMigrate(),
		SupportsLiveMigration:  d.SupportsLiveMigration(),
		SupportsHotPlug:        d.SupportsHotPlug(),
		SupportsGPUPassthrough: d.SupportsGPUPassthrough(),
		SupportsSRIOV:          d.SupportsSRIOV(),
		SupportsNUMA:           d.SupportsNUMA(),
		MaxVCPUs:               256,
		MaxMemoryMB:            1024 * 1024, // 1TB
		SupportedFeatures:      []string{"kvm", "qemu", "x86_64"},
		HardwareExtensions:     []string{"vmx", "svm"},
	}, nil
}

// GetHypervisorInfo returns information about the KVM hypervisor
func (d *KVMDriverEnhanced) GetHypervisorInfo(ctx context.Context) (*HypervisorInfo, error) {
	capabilities, err := d.GetCapabilities(ctx)
	if err != nil {
		return nil, err
	}

	return &HypervisorInfo{
		Type:           VMTypeKVM,
		Version:        "QEMU/KVM",
		ConnectionURI:  "qemu:///system",
		Hostname:       "localhost",
		CPUModel:       "host",
		CPUCores:       8,    // Default
		MemoryMB:       8192, // Default 8GB
		Virtualization: "KVM",
		IOMMUEnabled:   false,
		NUMANodes:      1,
		GPUDevices:     []GPUDevice{},
		NetworkDevices: []NetworkDevice{},
		StorageDevices: []StorageDevice{},
		ActiveVMs:      len(d.vms),
		Capabilities:   capabilities,
		Metadata: map[string]interface{}{
			"qemu_path": d.qemuBinaryPath,
			"base_path": d.vmBasePath,
		},
	}, nil
}

// hotplug PCIe-root-port provisioning: buildQEMUArgs pre-adds this many
// pcie-root-ports (ids "hprp0".."hprpN-1") on the aarch64 "virt" machine so
// PCIe devices can be hot-plugged onto them (the root bus pcie.0 itself refuses
// hotplug). HotPlugDevice attaches onto the first free one.
const (
	hotplugRootPortPrefix = "hprp"
	hotplugRootPortCount  = 4
)

// HotPlugDevice hot-plugs a disk or network device into a running VM over QMP.
//   - disk:    blockdev-add a qcow2/raw node (path/file from device.Parameters)
//     then device_add virtio-blk-pci; the block node is rolled back if
//     device_add fails.
//   - network: netdev_add (type "user" unless device.Parameters["type"] says
//     otherwise) then device_add virtio-net-pci.
//
// On the "virt" machine the device lands on a free pcie-root-port; on x86 "pc"
// it lands on the natively-hotpluggable pci.0. The VM must be running.
func (d *KVMDriverEnhanced) HotPlugDevice(ctx context.Context, vmID string, device *DeviceConfig) error {
	if device == nil {
		return fmt.Errorf("nil device config")
	}
	if device.Name == "" {
		return fmt.Errorf("device name required (used as the qdev id for hot-unplug)")
	}

	// Look up + state-check under the lock, then release it before QMP I/O
	// (mirrors ConfigureCPUPinning / migrateWithStats).
	d.vmLock.RLock()
	vmInfo, ok := d.vms[vmID]
	d.vmLock.RUnlock()
	if !ok {
		return fmt.Errorf("VM %s not found", vmID)
	}
	if vmInfo.State != StateRunning {
		return fmt.Errorf("VM %s is not running (state %s); cannot hot-plug", vmID, vmInfo.State)
	}

	sock := filepath.Join(d.runtimeDir(vmInfo), "qmp.sock")
	q, err := qmpDial(sock, 10*time.Second)
	if err != nil {
		return fmt.Errorf("connect QMP %s: %w", sock, err)
	}
	defer q.Close()

	switch device.Type {
	case "disk":
		return hotPlugDisk(q, device)
	case "network":
		return hotPlugNetwork(q, device)
	case "cpu":
		return hotPlugCPU(q, device)
	case "memory":
		return hotPlugMemory(q, device)
	default:
		return fmt.Errorf("unsupported hot-plug device type %q", device.Type)
	}
}

// hotPlugDisk blockdev-adds the backing file then attaches a virtio-blk-pci
// device; the orphan block node is deleted if the device attach fails.
func hotPlugDisk(q *qmpConn, device *DeviceConfig) error {
	path := paramString(device.Parameters, "path", "file")
	if path == "" {
		return fmt.Errorf("disk hot-plug requires a \"path\" or \"file\" parameter")
	}
	format := paramString(device.Parameters, "format")
	if format == "" {
		format = "qcow2" // ponytail: qcow2 default; pass "format":"raw" for raw images
	}
	node := "blk-" + device.Name
	if _, err := q.execute("blockdev-add", map[string]interface{}{
		"node-name": node,
		"driver":    format,
		"file":      map[string]interface{}{"driver": "file", "filename": path},
	}); err != nil {
		return fmt.Errorf("blockdev-add %s: %w", path, err)
	}
	dev := map[string]interface{}{"driver": "virtio-blk-pci", "drive": node, "id": device.Name}
	if bus := resolveHotplugBus(q, device); bus != "" {
		dev["bus"] = bus
	}
	if _, err := q.execute("device_add", dev); err != nil {
		// Roll back the now-orphaned block node so its name is reusable on retry.
		_, _ = q.execute("blockdev-del", map[string]interface{}{"node-name": node})
		return fmt.Errorf("device_add virtio-blk-pci id=%s: %w", device.Name, err)
	}
	return nil
}

// hotPlugNetwork adds a netdev backend then attaches a virtio-net-pci device;
// the netdev is removed if the device attach fails.
func hotPlugNetwork(q *qmpConn, device *DeviceConfig) error {
	netType := paramString(device.Parameters, "type")
	if netType == "" {
		netType = "user" // ponytail: SLIRP user-net default; "tap"/etc. via params
	}
	id := "net-" + device.Name
	if _, err := q.execute("netdev_add", map[string]interface{}{"type": netType, "id": id}); err != nil {
		return fmt.Errorf("netdev_add %s: %w", netType, err)
	}
	dev := map[string]interface{}{"driver": "virtio-net-pci", "netdev": id, "id": device.Name}
	if bus := resolveHotplugBus(q, device); bus != "" {
		dev["bus"] = bus
	}
	if _, err := q.execute("device_add", dev); err != nil {
		_, _ = q.execute("netdev_del", map[string]interface{}{"id": id})
		return fmt.Errorf("device_add virtio-net-pci id=%s: %w", device.Name, err)
	}
	return nil
}

// hotPlugCPU hot-plugs a vCPU into the first free query-hotpluggable-cpus slot.
// It reads the machine's pluggable-CPU layout, picks a slot with no "qom-path"
// (unplugged), and device_add's device.Name onto it using the slot's own type
// and topology props (socket/core/thread/cluster ids), which are arch-specific.
// Requires launch-time headroom (-smp ...,maxcpus=N, opt-in via the
// "hotplug.maxvcpus" tag) so a free slot exists. Machines that cannot hot-plug
// CPUs (e.g. aarch64 "virt" on QEMU 8.2) make query-hotpluggable-cpus itself
// error, which is surfaced verbatim.
func hotPlugCPU(q *qmpConn, device *DeviceConfig) error {
	raw, err := q.execute("query-hotpluggable-cpus", nil)
	if err != nil {
		return fmt.Errorf("query-hotpluggable-cpus (this machine may not support vCPU hot-plug): %w", err)
	}
	var slots []struct {
		Type    string                 `json:"type"`
		QOMPath *string                `json:"qom-path"` // present == already plugged
		Props   map[string]interface{} `json:"props"`
	}
	if err := json.Unmarshal(raw, &slots); err != nil {
		return fmt.Errorf("parse query-hotpluggable-cpus: %w", err)
	}
	for _, s := range slots {
		if s.QOMPath != nil {
			continue // slot occupied
		}
		add := map[string]interface{}{"driver": s.Type, "id": device.Name}
		for k, v := range s.Props { // socket-id/core-id/thread-id[/cluster-id]
			add[k] = v
		}
		if _, err := q.execute("device_add", add); err != nil {
			return fmt.Errorf("device_add cpu %s id=%s: %w", s.Type, device.Name, err)
		}
		return nil
	}
	return fmt.Errorf("no free vCPU slot (all maxcpus in use); raise the \"hotplug.maxvcpus\" headroom")
}

// hotPlugMemory hot-plugs a pc-dimm backed by an anonymous memory-backend-ram of
// "size_mb" MiB. Requires launch-time headroom (-m ...,slots=S,maxmem=M, opt-in
// via the "hotplug.maxmem_mb" tag). The backend object is rolled back if the
// device attach fails. NOTE: on aarch64 "virt" this needs UEFI firmware loaded
// (the driver's ensureUEFI) so the machine has an acpi-ged for memory hotplug.
func hotPlugMemory(q *qmpConn, device *DeviceConfig) error {
	sizeMB := paramInt(device.Parameters, "size_mb", "size")
	if sizeMB <= 0 {
		return fmt.Errorf("memory hot-plug requires a positive \"size_mb\" parameter")
	}
	backend := "mem-" + device.Name
	if _, err := q.execute("object-add", map[string]interface{}{
		"qom-type": "memory-backend-ram",
		"id":       backend,
		"size":     int64(sizeMB) * 1024 * 1024,
	}); err != nil {
		return fmt.Errorf("object-add memory-backend-ram (%dMiB): %w", sizeMB, err)
	}
	if _, err := q.execute("device_add", map[string]interface{}{
		"driver": "pc-dimm",
		"id":     device.Name,
		"memdev": backend,
	}); err != nil {
		// Roll back the now-orphaned backend so its id is reusable on retry.
		_, _ = q.execute("object-del", map[string]interface{}{"id": backend})
		return fmt.Errorf("device_add pc-dimm id=%s: %w", device.Name, err)
	}
	return nil
}

// paramInt returns the first parameter present under keys as an int, coercing the
// JSON number (float64) / int / string forms; 0 if absent or unparseable.
func paramInt(params map[string]interface{}, keys ...string) int {
	for _, k := range keys {
		v, ok := params[k]
		if !ok {
			continue
		}
		switch n := v.(type) {
		case float64:
			return int(n)
		case int:
			return n
		case int64:
			return int(n)
		case string:
			if i, err := strconv.Atoi(strings.TrimSpace(n)); err == nil {
				return i
			}
		}
	}
	return 0
}

// HotUnplugDevice removes a hot-plugged device by its qdev id over QMP. It
// issues device_del, waits briefly for the guest to release the PCIe device
// (device_del is asynchronous), then best-effort deletes the backing block node
// / netdev HotPlugDevice created (named "blk-<id>" / "net-<id>"). The VM must be
// running.
func (d *KVMDriverEnhanced) HotUnplugDevice(ctx context.Context, vmID string, deviceID string) error {
	if deviceID == "" {
		return fmt.Errorf("device id required")
	}
	d.vmLock.RLock()
	vmInfo, ok := d.vms[vmID]
	d.vmLock.RUnlock()
	if !ok {
		return fmt.Errorf("VM %s not found", vmID)
	}
	if vmInfo.State != StateRunning {
		return fmt.Errorf("VM %s is not running (state %s); cannot hot-unplug", vmID, vmInfo.State)
	}

	sock := filepath.Join(d.runtimeDir(vmInfo), "qmp.sock")
	q, err := qmpDial(sock, 10*time.Second)
	if err != nil {
		return fmt.Errorf("connect QMP %s: %w", sock, err)
	}
	defer q.Close()

	if _, err := q.execute("device_del", map[string]interface{}{"id": deviceID}); err != nil {
		return fmt.Errorf("device_del %s: %w", deviceID, err)
	}
	// device_del is guest-driven and asynchronous; wait for the qdev id to leave
	// query-pci so the backend can be freed without an "in use" error.
	awaitDeviceGone(q, deviceID, 10*time.Second)
	// Best-effort backend cleanup: only one of these matches (disk vs nic); the
	// other simply errors because that name never existed. A device that never
	// released leaves its node to be reaped when the VM stops.
	_, _ = q.execute("blockdev-del", map[string]interface{}{"node-name": "blk-" + deviceID})
	_, _ = q.execute("netdev_del", map[string]interface{}{"id": "net-" + deviceID})
	return nil
}

// resolveHotplugBus returns the QMP bus= for a hot-plugged PCIe device. An
// explicit device.Bus wins; otherwise the first free pcie-root-port is used. It
// returns "" when no root port exists (x86 "pc" hot-plugs onto pci.0 natively)
// or none is free (device_add then fails with a clear "no hotplug bus" error).
func resolveHotplugBus(q *qmpConn, device *DeviceConfig) string {
	if device.Bus != "" {
		return device.Bus
	}
	for _, dv := range queryPCITopo(q) {
		if strings.HasPrefix(dv.qdevID, hotplugRootPortPrefix) && len(dv.children) == 0 {
			return dv.qdevID
		}
	}
	return ""
}

// awaitDeviceGone polls query-pci until no device carries qdevID, or timeout.
// A query error is treated as "gone" (stop waiting) -- the subsequent best-effort
// cleanup is harmless either way.
func awaitDeviceGone(q *qmpConn, qdevID string, timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	for {
		present := false
		for _, dv := range queryPCITopo(q) {
			if dv.qdevID == qdevID {
				present = true
				break
			}
			for _, c := range dv.children {
				if c == qdevID {
					present = true
					break
				}
			}
		}
		if !present || time.Now().After(deadline) {
			return
		}
		time.Sleep(200 * time.Millisecond)
	}
}

// pciTopoDev is one PCI device from query-pci plus, for a pci_bridge (root port),
// the qdev ids of the devices behind it.
type pciTopoDev struct {
	qdevID   string
	children []string
}

// queryPCITopo flattens query-pci into the root-bus devices and, for each
// pci_bridge, its downstream qdev ids. Returns nil on any error (callers treat
// nil as "nothing found").
func queryPCITopo(q *qmpConn) []pciTopoDev {
	raw, err := q.execute("query-pci", nil)
	if err != nil {
		return nil
	}
	var buses []struct {
		Devices []struct {
			QdevID    string `json:"qdev_id"`
			PCIBridge *struct {
				Devices []struct {
					QdevID string `json:"qdev_id"`
				} `json:"devices"`
			} `json:"pci_bridge"`
		} `json:"devices"`
	}
	if err := json.Unmarshal(raw, &buses); err != nil {
		return nil
	}
	var out []pciTopoDev
	for _, b := range buses {
		for _, dv := range b.Devices {
			pd := pciTopoDev{qdevID: dv.QdevID}
			if dv.PCIBridge != nil {
				for _, k := range dv.PCIBridge.Devices {
					pd.children = append(pd.children, k.QdevID)
				}
			}
			out = append(out, pd)
		}
	}
	return out
}

// paramString returns the first parameter present under keys as a non-empty
// string, else "".
func paramString(params map[string]interface{}, keys ...string) string {
	for _, k := range keys {
		if v, ok := params[k]; ok {
			if s, ok := v.(string); ok && s != "" {
				return s
			}
		}
	}
	return ""
}

// ConfigureCPUPinning pins a running VM's host threads to physical CPUs via
// sched_setaffinity(2). It maps each guest vCPU to its host thread-id over QMP
// (query-cpus-fast), then applies the requested cpuset to that thread; it can
// also pin the emulator (main qemu process) and any iothreads. The VM must be
// running (a paused/created VM has no vCPU threads to pin).
func (d *KVMDriverEnhanced) ConfigureCPUPinning(ctx context.Context, vmID string, pinning *CPUPinningConfig) error {
	if pinning == nil {
		return fmt.Errorf("nil CPU pinning config")
	}

	// Look up + state-check under the lock, then release it: QMP and affinity
	// syscalls must not run while holding vmLock (mirrors migrateWithStats).
	d.vmLock.RLock()
	vmInfo, ok := d.vms[vmID]
	d.vmLock.RUnlock()
	if !ok {
		return fmt.Errorf("VM %s not found", vmID)
	}
	if vmInfo.State != StateRunning {
		return fmt.Errorf("VM %s is not running (state %s); cannot pin vCPUs", vmID, vmInfo.State)
	}

	sock := filepath.Join(d.runtimeDir(vmInfo), "qmp.sock")
	q, err := qmpDial(sock, 10*time.Second)
	if err != nil {
		return fmt.Errorf("connect QMP %s: %w", sock, err)
	}
	defer q.Close()

	// Map guest vCPU index -> host thread-id (the kernel TID of that vCPU thread).
	raw, err := q.execute("query-cpus-fast", nil)
	if err != nil {
		return fmt.Errorf("query-cpus-fast: %w", err)
	}
	var cpus []struct {
		CPUIndex int `json:"cpu-index"`
		ThreadID int `json:"thread-id"`
	}
	if err := json.Unmarshal(raw, &cpus); err != nil {
		return fmt.Errorf("parse query-cpus-fast: %w", err)
	}
	vcpuThread := make(map[int]int, len(cpus))
	for _, c := range cpus {
		vcpuThread[c.CPUIndex] = c.ThreadID
	}

	// Pin each requested vCPU to its cpuset.
	for _, vp := range pinning.VCPUs {
		tid, ok := vcpuThread[vp.VCPU]
		if !ok {
			return fmt.Errorf("vcpu %d not present (guest has %d vcpus)", vp.VCPU, len(cpus))
		}
		if err := pinThreadToCPUSet(tid, vp.CPUSet); err != nil {
			return fmt.Errorf("pin vcpu %d (thread %d) to %q: %w", vp.VCPU, tid, vp.CPUSet, err)
		}
	}

	// Pin the emulator (the main qemu process) if requested.
	if pinning.EmulatorPin != "" {
		if vmInfo.PID <= 0 {
			return fmt.Errorf("emulator pin requested but VM %s has no PID", vmID)
		}
		if err := pinThreadToCPUSet(vmInfo.PID, pinning.EmulatorPin); err != nil {
			return fmt.Errorf("pin emulator (pid %d) to %q: %w", vmInfo.PID, pinning.EmulatorPin, err)
		}
	}

	// IOThreads: pinned by matching QEMU's "iothread<N>" id from query-iothreads.
	// buildQEMUArgs emits N iothread objects when a VM opts in via
	// Config.Tags["iothreads"]=N, so query-iothreads returns them and these pins
	// take effect. A VM launched WITHOUT that tag has no iothreads, so requested
	// pins are skipped (logged, not errored) rather than failing the call.
	if len(pinning.IOThreads) > 0 {
		if err := pinIOThreads(q, vmID, pinning.IOThreads); err != nil {
			return err
		}
	}

	return nil
}

// parseCPUList parses a CPU list string (e.g., "0-3,8,9").
func parseCPUList(cpuList string) []int {
	var cpus []int
	for _, part := range strings.Split(cpuList, ",") {
		part = strings.TrimSpace(part)
		if strings.Contains(part, "-") {
			rangeParts := strings.Split(part, "-")
			if len(rangeParts) != 2 {
				continue
			}
			start, err1 := strconv.Atoi(strings.TrimSpace(rangeParts[0]))
			end, err2 := strconv.Atoi(strings.TrimSpace(rangeParts[1]))
			if err1 == nil && err2 == nil {
				for i := start; i <= end; i++ {
					cpus = append(cpus, i)
				}
			}
			continue
		}
		if cpu, err := strconv.Atoi(part); err == nil {
			cpus = append(cpus, cpu)
		}
	}
	return cpus
}

// pinThreadToCPUSet sets the CPU affinity of one host thread (or process) named
// by tid to the cpus in a Linux cpulist ("0-3,8,9"). tid is a kernel thread id
// (QEMU's QMP thread-id) or a pid; Linux sched_setaffinity treats both alike.
func pinThreadToCPUSet(tid int, cpuset string) error {
	cpus := parseCPUList(cpuset)
	if len(cpus) == 0 {
		return fmt.Errorf("empty or unparseable cpuset %q", cpuset)
	}
	var set unix.CPUSet
	set.Zero()
	for _, c := range cpus {
		set.Set(c) // ponytail: CPUSet.Set silently ignores c>=1024; a bad cpuset then yields EINVAL below
	}
	if set.Count() == 0 {
		return fmt.Errorf("cpuset %q selected no representable cpus", cpuset)
	}
	if err := unix.SchedSetaffinity(tid, &set); err != nil {
		return fmt.Errorf("sched_setaffinity(%d): %w", tid, err)
	}
	return nil
}

// pinIOThreads pins requested iothreads to their cpusets, matched by QEMU's
// "iothread<N>" id convention against query-iothreads. iothreads absent from the
// running VM are skipped (logged), not treated as errors.
func pinIOThreads(q *qmpConn, vmID string, reqs []IOThreadPinning) error {
	raw, err := q.execute("query-iothreads", nil)
	if err != nil {
		return fmt.Errorf("query-iothreads: %w", err)
	}
	var iothreads []struct {
		ID       string `json:"id"`
		ThreadID int    `json:"thread-id"`
	}
	if err := json.Unmarshal(raw, &iothreads); err != nil {
		return fmt.Errorf("parse query-iothreads: %w", err)
	}
	byID := make(map[string]int, len(iothreads))
	for _, it := range iothreads {
		byID[it.ID] = it.ThreadID
	}
	for _, req := range reqs {
		id := fmt.Sprintf("iothread%d", req.IOThread)
		tid, ok := byID[id]
		if !ok {
			log.Printf("VM %s: iothread %s not present, skipping pin to %q", vmID, id, req.CPUSet)
			continue
		}
		if err := pinThreadToCPUSet(tid, req.CPUSet); err != nil {
			return fmt.Errorf("pin %s (thread %d) to %q: %w", id, tid, req.CPUSet, err)
		}
	}
	return nil
}

// ConfigureNUMA sets a VM's NUMA topology. QEMU fixes NUMA at machine init and
// CANNOT re-topologize a running guest, so this stores the topology for the next
// boot (buildQEMUArgs emits -object memory-backend-ram + -numa node per node) and
// refuses a running VM with a clear error rather than pretending live reconfig
// works. Configure it before Start (the topology is applied when launchVM runs).
func (d *KVMDriverEnhanced) ConfigureNUMA(ctx context.Context, vmID string, topology *NUMATopology) error {
	if topology == nil || len(topology.Nodes) == 0 {
		return fmt.Errorf("nil or empty NUMA topology")
	}
	d.vmLock.Lock()
	defer d.vmLock.Unlock()

	vmInfo, ok := d.vms[vmID]
	if !ok {
		return fmt.Errorf("VM %s not found", vmID)
	}
	if vmInfo.State == StateRunning {
		return fmt.Errorf("VM %s is running; NUMA topology is fixed at QEMU machine init and cannot be changed on a live VM — stop it and call ConfigureNUMA before Start (buildQEMUArgs applies it at launch)", vmID)
	}

	// Persist the topology into the typed Config.NUMA field and out to config.json so
	// it survives a driver restart between ConfigureNUMA and Start — adopt/reload
	// rehydrates Config from config.json but not the in-memory NUMA field, and
	// buildQEMUArgs reads Config.NUMA (effectiveNUMA) when that field is nil. The
	// in-memory field is kept too as the same-process fast path.
	vmInfo.Config.NUMA = topology
	vmInfo.NUMA = topology
	if err := d.saveVMConfig(vmInfo); err != nil {
		return fmt.Errorf("persist NUMA topology to config.json: %w", err)
	}
	log.Printf("Stored %d-node NUMA topology for VM %s (persisted to config.json; applied at next launch)", len(topology.Nodes), vmID)
	return nil
}

// GetProcessPID returns the hypervisor process PID for a given VM.
// For KVM/QEMU VMs, this reads from the PID file or falls back to process scanning.
func (d *KVMDriverEnhanced) GetProcessPID(vmID string) int {
	d.vmLock.RLock()
	defer d.vmLock.RUnlock()

	vmInfo, exists := d.vms[vmID]
	if !exists {
		return 0
	}

	// If we have a cached PID and the VM is running, return it
	if vmInfo.PID > 0 && vmInfo.State == StateRunning {
		return vmInfo.PID
	}

	// Try to read from PID file
	pidFilePath := filepath.Join(filepath.Dir(vmInfo.DiskPath), "qemu.pid")
	pidData, err := os.ReadFile(pidFilePath)
	if err == nil {
		pid, err := strconv.Atoi(string(pidData[:len(pidData)-1])) // Remove newline
		if err == nil && pid > 0 {
			// Verify process exists
			if _, err := os.Stat(fmt.Sprintf("/proc/%d", pid)); err == nil {
				return pid
			}
		}
	}

	// Fallback: try /var/run/libvirt/qemu pattern (for libvirt-managed VMs)
	libvirtPidPath := fmt.Sprintf("/var/run/libvirt/qemu/%s.pid", vmID)
	pidData, err = os.ReadFile(libvirtPidPath)
	if err == nil {
		pid, err := strconv.Atoi(string(pidData[:len(pidData)-1]))
		if err == nil && pid > 0 {
			if _, err := os.Stat(fmt.Sprintf("/proc/%d", pid)); err == nil {
				return pid
			}
		}
	}

	// Final fallback: scan /proc for qemu process with matching VM ID
	return d.findQEMUProcessByVMID(vmID)
}

// findQEMUProcessByVMID scans /proc to find a QEMU process associated with the given VM ID
func (d *KVMDriverEnhanced) findQEMUProcessByVMID(vmID string) int {
	// Read /proc directory
	procDir, err := os.Open("/proc")
	if err != nil {
		return 0
	}
	defer procDir.Close()

	entries, err := procDir.Readdirnames(-1)
	if err != nil {
		return 0
	}

	for _, entry := range entries {
		// Check if entry is a PID (numeric)
		pid, err := strconv.Atoi(entry)
		if err != nil {
			continue
		}

		// Read cmdline for this process
		cmdlinePath := fmt.Sprintf("/proc/%d/cmdline", pid)
		cmdlineData, err := os.ReadFile(cmdlinePath)
		if err != nil {
			continue
		}

		cmdline := string(cmdlineData)

		// Check if it's a QEMU process with our VM ID
		if containsQEMUAndVMID(cmdline, vmID) {
			return pid
		}
	}

	return 0
}

// containsQEMUAndVMID checks if a cmdline contains both qemu and the VM ID
func containsQEMUAndVMID(cmdline, vmID string) bool {
	hasQEMU := false
	hasVMID := false

	// cmdline has null-separated arguments
	for i := 0; i < len(cmdline); i++ {
		// Find next null or end of string
		j := i
		for j < len(cmdline) && cmdline[j] != 0 {
			j++
		}

		arg := cmdline[i:j]

		// Check for qemu in the argument
		if !hasQEMU {
			for k := 0; k <= len(arg)-4; k++ {
				if arg[k:k+4] == "qemu" {
					hasQEMU = true
					break
				}
			}
		}

		// Check for VM ID in the argument
		if !hasVMID && len(arg) >= len(vmID) {
			for k := 0; k <= len(arg)-len(vmID); k++ {
				if arg[k:k+len(vmID)] == vmID {
					hasVMID = true
					break
				}
			}
		}

		if hasQEMU && hasVMID {
			return true
		}

		i = j
	}

	return false
}

// GetNamespacePath returns the PID namespace path for a given VM's QEMU process.
// This is used for guest namespace eBPF injection.
func (d *KVMDriverEnhanced) GetNamespacePath(vmID string) string {
	pid := d.GetProcessPID(vmID)
	if pid <= 0 {
		return ""
	}
	return fmt.Sprintf("/proc/%d/ns/pid", pid)
}
