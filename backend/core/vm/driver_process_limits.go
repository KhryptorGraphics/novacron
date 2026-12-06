package vm

import (
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ProcessLimits are the resource limits of one process VM. A zero field means
// "use the driver's server-wide default" (NOVACRON_PROCESS_MEMORY_LIMIT_MB,
// NOVACRON_PROCESS_CPU_LIMIT, NOVACRON_PROCESS_PIDS_LIMIT); a zero default
// means unlimited.
//
// Enforcement (see processLimitBackend):
//   - cgroup v2, when the server's own cgroup is delegated to it: memory.max
//     (with memory.swap.max=0 and memory.oom.group=1, so the kernel kills the
//     whole unit at the limit), cpu.max and pids.max on a child group the
//     process is cloned straight into. All three are hard limits.
//   - watchdog fallback, when no delegated cgroup exists: the driver polls the
//     unit's process tree every 100ms and SIGKILLs it when its summed resident
//     memory passes the memory limit or its process count passes the process
//     limit. A burst between two polls can overshoot; a process that leaves
//     the tree (re-parented to init) escapes the count. CPU is NOT limited.
type ProcessLimits struct {
	MemoryMB int     `yaml:"memory_mb,omitempty" json:"memory_mb,omitempty"`
	CPUs     float64 `yaml:"cpus,omitempty" json:"cpus,omitempty"`
	PIDs     int     `yaml:"pids,omitempty" json:"pids,omitempty"`
}

// maxProcessCPUs bounds a CPU limit to a sane number of cores.
const maxProcessCPUs = 4096

// Validate rejects negative or non-finite limits.
func (l ProcessLimits) Validate() error {
	if l.MemoryMB < 0 {
		return fmt.Errorf("invalid config: memory limit %d MiB must not be negative", l.MemoryMB)
	}
	if l.PIDs < 0 {
		return fmt.Errorf("invalid config: process limit %d must not be negative", l.PIDs)
	}
	if math.IsNaN(l.CPUs) || math.IsInf(l.CPUs, 0) || l.CPUs < 0 || l.CPUs > maxProcessCPUs {
		return fmt.Errorf("invalid config: cpu limit %v must be between 0 and %d", l.CPUs, maxProcessCPUs)
	}
	return nil
}

// withDefaults fills every unset field of l from def.
func (l ProcessLimits) withDefaults(def ProcessLimits) ProcessLimits {
	if l.MemoryMB == 0 {
		l.MemoryMB = def.MemoryMB
	}
	if l.CPUs == 0 {
		l.CPUs = def.CPUs
	}
	if l.PIDs == 0 {
		l.PIDs = def.PIDs
	}
	return l
}

// IsZero reports whether no limit is set.
func (l ProcessLimits) IsZero() bool {
	return l.MemoryMB == 0 && l.CPUs == 0 && l.PIDs == 0
}

// Process limit enforcement modes (config key "limit_mode", env
// NOVACRON_PROCESS_LIMIT_MODE).
const (
	processLimitAuto     = "auto"     // cgroup v2 when delegated, else the watchdog
	processLimitCgroup   = "cgroup"   // cgroup v2 only; a start fails without it
	processLimitWatchdog = "watchdog" // never touch cgroups
)

// processLimitConfig reads the server-wide defaults and the enforcement mode
// from the driver config, falling back to the environment.
func processLimitConfig(config map[string]interface{}) (ProcessLimits, string, error) {
	var def ProcessLimits
	str := func(key, env string) string {
		if v, ok := config[key]; ok {
			return strings.TrimSpace(fmt.Sprint(v))
		}
		return strings.TrimSpace(os.Getenv(env))
	}
	if raw := str("memory_limit_mb", "NOVACRON_PROCESS_MEMORY_LIMIT_MB"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil {
			return def, "", fmt.Errorf("invalid NOVACRON_PROCESS_MEMORY_LIMIT_MB %q: %w", raw, err)
		}
		def.MemoryMB = n
	}
	if raw := str("cpu_limit", "NOVACRON_PROCESS_CPU_LIMIT"); raw != "" {
		f, err := strconv.ParseFloat(raw, 64)
		if err != nil {
			return def, "", fmt.Errorf("invalid NOVACRON_PROCESS_CPU_LIMIT %q: %w", raw, err)
		}
		def.CPUs = f
	}
	if raw := str("pids_limit", "NOVACRON_PROCESS_PIDS_LIMIT"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil {
			return def, "", fmt.Errorf("invalid NOVACRON_PROCESS_PIDS_LIMIT %q: %w", raw, err)
		}
		def.PIDs = n
	}
	if err := def.Validate(); err != nil {
		return def, "", err
	}
	mode := str("limit_mode", "NOVACRON_PROCESS_LIMIT_MODE")
	switch mode {
	case "":
		mode = processLimitAuto
	case processLimitAuto, processLimitCgroup, processLimitWatchdog:
	default:
		return def, "", fmt.Errorf("unknown process limit mode %q (auto, cgroup or watchdog)", mode)
	}
	return def, mode, nil
}

// --- cgroup v2 ---------------------------------------------------------------

const (
	cgroupMount      = "/sys/fs/cgroup"
	cgroup2Magic     = 0x63677270
	cgroupServerLeaf = "novacron-server"
	cgroupVMPrefix   = "novacron-vm-"
	cpuMaxPeriod     = 100000
)

// cgroupSupervisor owns a delegated cgroup v2 subtree: the server process
// lives in <base>/novacron-server (the no-internal-processes rule forbids
// processes in a group whose controllers are enabled for children) and each
// process VM in <base>/novacron-vm-<id>.
type cgroupSupervisor struct {
	base string
	cpu  bool  // the cpu controller is delegated
	err  error // non-nil: cgroup enforcement is unavailable, with the reason
}

var (
	processCgroupOnce sync.Once
	processCgroup     *cgroupSupervisor
)

// processCgroupSupervisor sets up (once per process) the delegated subtree.
func processCgroupSupervisor() *cgroupSupervisor {
	processCgroupOnce.Do(func() {
		self, err := os.ReadFile("/proc/self/cgroup")
		if err != nil {
			processCgroup = &cgroupSupervisor{err: fmt.Errorf("read /proc/self/cgroup: %w", err)}
			return
		}
		var st syscall.Statfs_t
		if err := syscall.Statfs(cgroupMount, &st); err != nil || int64(st.Type) != cgroup2Magic {
			processCgroup = &cgroupSupervisor{err: errors.New(cgroupMount + " is not a cgroup v2 mount")}
			return
		}
		processCgroup = setupCgroupSupervisor(cgroupMount, string(self), os.Getpid())
	})
	return processCgroup
}

// setupCgroupSupervisor claims the server's own cgroup for process VMs when it
// is delegated: writable, owned by this process alone, and offering the memory
// and pids controllers. The server then moves itself into a leaf child and
// enables the controllers for its children. A cgroup shared with other
// processes (a login session, a container's root) is never taken over.
func setupCgroupSupervisor(mount, procSelfCgroup string, pid int) *cgroupSupervisor {
	var rel string
	for _, line := range strings.Split(procSelfCgroup, "\n") {
		if strings.HasPrefix(line, "0::") {
			rel = strings.TrimPrefix(line, "0::")
		}
	}
	if rel == "" {
		return &cgroupSupervisor{err: errors.New("no cgroup v2 entry in /proc/self/cgroup")}
	}
	base := filepath.Join(mount, filepath.Clean("/"+rel))
	alreadyInLeaf := filepath.Base(base) == cgroupServerLeaf
	if alreadyInLeaf {
		base = filepath.Dir(base)
	}
	if base == filepath.Clean(mount) {
		return &cgroupSupervisor{err: errors.New("the server runs in the root cgroup, which is not delegated")}
	}
	ctrl, err := os.ReadFile(filepath.Join(base, "cgroup.controllers"))
	if err != nil {
		return &cgroupSupervisor{err: fmt.Errorf("read cgroup controllers: %w", err)}
	}
	have := map[string]bool{}
	for _, c := range strings.Fields(string(ctrl)) {
		have[c] = true
	}
	if !have["memory"] || !have["pids"] {
		return &cgroupSupervisor{err: fmt.Errorf("cgroup %s does not offer the memory and pids controllers (has %q)", base, strings.TrimSpace(string(ctrl)))}
	}
	if !alreadyInLeaf {
		procs, err := os.ReadFile(filepath.Join(base, "cgroup.procs"))
		if err != nil {
			return &cgroupSupervisor{err: fmt.Errorf("read cgroup.procs: %w", err)}
		}
		for _, f := range strings.Fields(string(procs)) {
			if f != strconv.Itoa(pid) {
				return &cgroupSupervisor{err: fmt.Errorf("cgroup %s is shared with other processes, so it is not delegated to this server", base)}
			}
		}
	}
	leaf := filepath.Join(base, cgroupServerLeaf)
	if err := os.Mkdir(leaf, 0o755); err != nil && !errors.Is(err, os.ErrExist) {
		return &cgroupSupervisor{err: fmt.Errorf("cgroup %s is not writable by this server: %w", base, err)}
	}
	if !alreadyInLeaf {
		if err := os.WriteFile(filepath.Join(leaf, "cgroup.procs"), []byte(strconv.Itoa(pid)), 0o644); err != nil {
			_ = os.Remove(leaf)
			return &cgroupSupervisor{err: fmt.Errorf("move the server into %s: %w", leaf, err)}
		}
	}
	enable := "+memory +pids"
	if have["cpu"] {
		enable += " +cpu"
	}
	if err := os.WriteFile(filepath.Join(base, "cgroup.subtree_control"), []byte(enable), 0o644); err != nil {
		return &cgroupSupervisor{err: fmt.Errorf("enable %q for children of %s: %w", enable, base, err)}
	}
	return &cgroupSupervisor{base: base, cpu: have["cpu"]}
}

func (s *cgroupSupervisor) vmDir(vmID string) string {
	return filepath.Join(s.base, cgroupVMPrefix+vmID)
}

// cpuMax renders a cpu.max value for a CPU limit in cores.
func cpuMax(cpus float64) string {
	if cpus <= 0 {
		return fmt.Sprintf("max %d", cpuMaxPeriod)
	}
	quota := int64(math.Round(cpus * cpuMaxPeriod))
	if quota < 1000 {
		quota = 1000 // the kernel's minimum quota is 1ms
	}
	return fmt.Sprintf("%d %d", quota, cpuMaxPeriod)
}

// cgroupLimitFiles is the interface-file content that enforces l.
func cgroupLimitFiles(l ProcessLimits) map[string]string {
	files := map[string]string{
		"memory.max":       "max",
		"pids.max":         "max",
		"memory.oom.group": "1",
	}
	if l.MemoryMB > 0 {
		files["memory.max"] = strconv.FormatInt(int64(l.MemoryMB)<<20, 10)
		files["memory.swap.max"] = "0"
	}
	if l.PIDs > 0 {
		files["pids.max"] = strconv.Itoa(l.PIDs)
	}
	if l.CPUs > 0 {
		files["cpu.max"] = cpuMax(l.CPUs)
	}
	return files
}

// prepare creates (or reuses) the VM's child group and writes its limits.
func (s *cgroupSupervisor) prepare(vmID string, l ProcessLimits) (string, error) {
	if l.CPUs > 0 && !s.cpu {
		return "", fmt.Errorf("process limits: a cpu limit needs the cgroup v2 cpu controller, which is not delegated to %s", s.base)
	}
	dir := s.vmDir(vmID)
	if err := os.Mkdir(dir, 0o755); err != nil && !errors.Is(err, os.ErrExist) {
		return "", fmt.Errorf("create cgroup for %s: %w", vmID, err)
	}
	for name, value := range cgroupLimitFiles(l) {
		err := os.WriteFile(filepath.Join(dir, name), []byte(value), 0o644)
		if err == nil {
			continue
		}
		// memory.swap.max is absent on hosts without swap accounting; there is
		// no swap to escape into there.
		if name == "memory.swap.max" && errors.Is(err, os.ErrNotExist) {
			continue
		}
		return "", fmt.Errorf("set %s for %s: %w", name, vmID, err)
	}
	return dir, nil
}

// cgroupEventCount reads one counter from a flat-keyed events file.
func cgroupEventCount(path, key string) int {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		f := strings.Fields(line)
		if len(f) == 2 && f[0] == key {
			n, _ := strconv.Atoi(f[1])
			return n
		}
	}
	return 0
}

// cgroupExitReason explains a run that hit its limits, or "" when it did not.
func cgroupExitReason(dir string, l ProcessLimits, code int) string {
	if n := cgroupEventCount(filepath.Join(dir, "memory.events"), "oom_kill"); n > 0 && l.MemoryMB > 0 {
		return fmt.Sprintf("memory limit exceeded: killed by the kernel OOM killer at the %d MiB limit (cgroup v2)", l.MemoryMB)
	}
	if n := cgroupEventCount(filepath.Join(dir, "pids.events"), "max"); n > 0 && l.PIDs > 0 && code != 0 {
		return fmt.Sprintf("process limit reached: %d fork(s) refused at the %d-process limit (cgroup v2)", n, l.PIDs)
	}
	return ""
}

// killCgroup kills every process left in a VM's group (cgroup.kill).
func killCgroup(dir string) {
	_ = os.WriteFile(filepath.Join(dir, "cgroup.kill"), []byte("1"), 0o644)
}

// releaseCgroup kills what is left in the group and removes it. A group whose
// processes take long to die is left behind; prepare reuses it.
func releaseCgroup(dir string) {
	killCgroup(dir)
	deadline := time.Now().Add(2 * time.Second)
	for {
		err := os.Remove(dir)
		if err == nil || errors.Is(err, os.ErrNotExist) || time.Now().After(deadline) {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// --- startup reporting -----------------------------------------------------

// ReportProcessIsolation logs, at server start, how native commands will be
// isolated and limited (the process driver itself is built lazily on the
// first job). It reads the same environment as NewProcessDriver; a setting
// that would make the driver refuse to start is reported as a warning.
func ReportProcessIsolation() {
	sandbox := os.Getenv("NOVACRON_PROCESS_SANDBOX")
	switch sandbox {
	case "", "none":
		sandbox = ""
	case processSandboxBwrap:
	default:
		log.Printf("WARNING: process driver: unknown NOVACRON_PROCESS_SANDBOX %q; fabric jobs and work units will fail to start", sandbox)
		return
	}
	def, mode, err := processLimitConfig(map[string]interface{}{})
	if err != nil {
		log.Printf("WARNING: process driver: %v; fabric jobs and work units will fail to start", err)
		return
	}
	reportProcessIsolation(sandbox, mode, def)
}

var processDriverWarnOnce sync.Once

// reportProcessIsolation logs, once per server process, how native commands
// are isolated and limited: a warning when they run with no sandbox, and which
// limit backend is in force.
func reportProcessIsolation(sandbox, mode string, def ProcessLimits) {
	processDriverWarnOnce.Do(func() {
		if sandbox == "" {
			log.Printf("WARNING: process driver: native commands (fabric jobs, work units) run WITHOUT a sandbox, " +
				"with the api-server's account, network and filesystem; set NOVACRON_PROCESS_SANDBOX=bwrap")
		}
		switch {
		case mode == processLimitWatchdog:
			log.Printf("process driver: resource limits use the watchdog (NOVACRON_PROCESS_LIMIT_MODE=watchdog): memory and process count are polled and killed, CPU is not limited")
		default:
			cg := processCgroupSupervisor()
			if cg.err == nil {
				log.Printf("process driver: resource limits enforced by cgroup v2 under %s (cpu controller: %v)", cg.base, cg.cpu)
				if def.CPUs > 0 && !cg.cpu {
					log.Printf("WARNING: process driver: NOVACRON_PROCESS_CPU_LIMIT is set but the cpu controller is not delegated; process VMs will not start")
				}
			} else if mode == processLimitCgroup {
				log.Printf("WARNING: process driver: NOVACRON_PROCESS_LIMIT_MODE=cgroup but cgroup v2 is unavailable (%v); process VMs will not start", cg.err)
			} else {
				log.Printf("process driver: cgroup v2 limits unavailable (%v); resource limits fall back to the watchdog: memory and process count are polled and killed, CPU is not limited", cg.err)
			}
		}
		if def.CPUs > 0 && (mode == processLimitWatchdog || (mode == processLimitAuto && processCgroupSupervisor().err != nil)) {
			log.Printf("WARNING: process driver: NOVACRON_PROCESS_CPU_LIMIT=%v is not enforced without a delegated cgroup v2", def.CPUs)
		}
	})
}

// prepareLimits picks the limit backend for one start. It returns the VM's
// cgroup directory and an open descriptor for clone3 when cgroup v2 enforces
// the limits, or ("", nil, nil) when the watchdog (or nothing) does.
func (d *ProcessDriver) prepareLimits(vmID string, l ProcessLimits) (string, *os.File, error) {
	if d.limitMode == processLimitWatchdog {
		return "", nil, nil
	}
	cg := processCgroupSupervisor()
	if cg.err != nil {
		if d.limitMode == processLimitCgroup {
			return "", nil, fmt.Errorf("process limits unavailable: %w", cg.err)
		}
		return "", nil, nil
	}
	dir, err := cg.prepare(vmID, l)
	if err != nil {
		return "", nil, err
	}
	f, err := os.Open(dir)
	if err != nil {
		releaseCgroup(dir)
		return "", nil, fmt.Errorf("open cgroup for %s: %w", vmID, err)
	}
	return dir, f, nil
}

// recordExitReason stores why the driver ended a run and appends it to the
// run's stderr log, where the job and work-unit log views show it.
func (d *ProcessDriver) recordExitReason(vmID, reason string) {
	_ = os.WriteFile(d.exitReasonFile(vmID), []byte(reason), 0o644)
	if f, err := os.OpenFile(filepath.Join(d.vmDir(vmID), "stderr.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		_, _ = fmt.Fprintf(f, "\nnovacron: %s\n", reason)
		_ = f.Close()
	}
	log.Printf("process VM %s ended: %s", vmID, reason)
}
