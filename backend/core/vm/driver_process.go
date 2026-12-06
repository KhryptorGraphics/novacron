package vm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/google/uuid"
)

// processIDUnsafe matches any character not allowed in a VM id. We validate the
// id before joining it onto the driver base path, so a caller-supplied id can
// never escape basePath via "../" or absolute paths.
var processIDUnsafe = regexp.MustCompile(`[^a-zA-Z0-9._-]`)

const defaultProcessBasePath = "/var/lib/novacron/processes"

// ProcessDriver implements VMDriver by running each "VM" as a native OS process
// via os/exec — no hypervisor or container runtime involved. It mirrors the
// shell-out shape of ContainerDriver, but manages processes directly instead of
// delegating to docker.
//
// Per-VM state lives on disk under basePath/<vmID>/ (metadata.json + vm.pid) so
// that Start (which only receives a vmID) can recover the command to run, and so
// status/list survive a manager restart.
//
// ponytail: liveness is a pid-file + kill(pid,0) check. Known ceiling — a pid
// can be reused by an unrelated process after a hard restart; acceptable for a
// process driver. Upgrade path: record a start timestamp and cross-check
// /proc/<pid>/stat starttime if reuse ever bites.
type ProcessDriver struct {
	nodeID   string
	basePath string
	// sandbox is "" (run the command directly) or "bwrap" (run it inside
	// bubblewrap: no network, a cleared environment, and a filesystem view
	// limited to /usr, the declared paths and the work directory).
	sandbox   string
	bwrapPath string
	// limitDefaults are the server-wide limits a process VM gets for every
	// field it does not set; limitMode picks how they are enforced
	// (processLimitAuto, processLimitCgroup or processLimitWatchdog).
	limitDefaults ProcessLimits
	limitMode     string
}

const (
	processSandboxBwrap = "bwrap"
	defaultBwrapPath    = "/usr/bin/bwrap"
)

// processMetadata is the persisted description of a process VM.
type processMetadata struct {
	ID        string            `json:"id"`
	Name      string            `json:"name"`
	Command   string            `json:"command"`
	Args      []string          `json:"args"`
	Env       map[string]string `json:"env"`
	WorkDir   string            `json:"work_dir"`
	CPUShares int               `json:"cpu_shares"`
	MemoryMB  int               `json:"memory_mb"`
	// ROPaths / RWPaths are host paths a sandboxed process sees read-only /
	// read-write at the same location. Ignored without a sandbox.
	ROPaths []string `json:"ro_paths,omitempty"`
	RWPaths []string `json:"rw_paths,omitempty"`
	// Limits are the effective resource limits (the VM's own values merged
	// with the driver defaults at Create), enforced on every Start.
	Limits    ProcessLimits `json:"limits,omitempty"`
	CreatedAt time.Time     `json:"created_at"`
}

// NewProcessDriver creates a real process driver. Recognised config keys:
// "node_id" (string), "base_path" (string, defaults to
// /var/lib/novacron/processes), "sandbox" (string; falls back to the
// NOVACRON_PROCESS_SANDBOX environment variable; "" or "none" runs commands
// directly, "bwrap" runs them under bubblewrap) and "bwrap_path" (string,
// defaults to /usr/bin/bwrap), plus the resource limit defaults
// "memory_limit_mb", "cpu_limit", "pids_limit" and "limit_mode" (falling back
// to NOVACRON_PROCESS_MEMORY_LIMIT_MB, NOVACRON_PROCESS_CPU_LIMIT,
// NOVACRON_PROCESS_PIDS_LIMIT and NOVACRON_PROCESS_LIMIT_MODE; see
// ProcessLimits).
func NewProcessDriver(config map[string]interface{}) (VMDriver, error) {
	nodeID, _ := config["node_id"].(string)
	basePath, _ := config["base_path"].(string)
	if strings.TrimSpace(basePath) == "" {
		basePath = defaultProcessBasePath
	}
	sandbox, ok := config["sandbox"].(string)
	if !ok {
		sandbox = os.Getenv("NOVACRON_PROCESS_SANDBOX")
	}
	switch sandbox {
	case "", "none":
		sandbox = ""
	case processSandboxBwrap:
	default:
		return nil, fmt.Errorf("unknown process sandbox %q", sandbox)
	}
	bwrapPath, _ := config["bwrap_path"].(string)
	if strings.TrimSpace(bwrapPath) == "" {
		bwrapPath = defaultBwrapPath
	}
	limitDefaults, limitMode, err := processLimitConfig(config)
	if err != nil {
		return nil, err
	}
	if err := makeDirectoryIfNotExists(basePath); err != nil {
		return nil, fmt.Errorf("failed to create process base path %s: %w", basePath, err)
	}
	reportProcessIsolation(sandbox, limitMode, limitDefaults)
	return &ProcessDriver{nodeID: nodeID, basePath: basePath, sandbox: sandbox, bwrapPath: bwrapPath,
		limitDefaults: limitDefaults, limitMode: limitMode}, nil
}

func (d *ProcessDriver) vmDir(vmID string) string   { return filepath.Join(d.basePath, vmID) }
func (d *ProcessDriver) pidFile(vmID string) string { return filepath.Join(d.vmDir(vmID), "vm.pid") }

// exitCodeFile records the reaped child's exit status (written once by the
// Wait goroutine; absent while the process runs and for VMs never started).
func (d *ProcessDriver) exitCodeFile(vmID string) string {
	return filepath.Join(d.vmDir(vmID), "exit.code")
}

// exitReasonFile records why the driver ended a run (a resource limit), next
// to exit.code; absent when the process ended on its own.
func (d *ProcessDriver) exitReasonFile(vmID string) string {
	return filepath.Join(d.vmDir(vmID), "exit.reason")
}

// ExitReason reports why the last run was ended by the driver, e.g. "memory
// limit exceeded: ...". ok is false when the process ended on its own.
func (d *ProcessDriver) ExitReason(vmID string) (reason string, ok bool) {
	if !validProcessID(vmID) {
		return "", false
	}
	data, err := os.ReadFile(d.exitReasonFile(vmID))
	if err != nil || len(data) == 0 {
		return "", false
	}
	return string(data), true
}

// ExitCode reports the recorded exit status for a finished process VM.
// ok is false when the process has not exited (or never ran).
func (d *ProcessDriver) ExitCode(vmID string) (code int, ok bool) {
	b, err := os.ReadFile(d.exitCodeFile(vmID))
	if err != nil {
		return 0, false
	}
	n, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil {
		return 0, false
	}
	return n, true
}
func (d *ProcessDriver) metaFile(vmID string) string {
	return filepath.Join(d.vmDir(vmID), "metadata.json")
}

// processStartTimeTicks returns the kernel-tracked start time of pid (field
// 22 of /proc/<pid>/stat, in clock ticks since boot) and true, or (0, false)
// if the process is gone or /proc is unreadable. Combined with the pid, this
// uniquely identifies a process instance: the kernel never reuses a pid
// without also advancing its own clock, so a pid whose CURRENT starttime
// differs from the one recorded at launch is provably a different, unrelated
// process -- the pid-reuse false positive novacron-k8p describes.
//
// comm (the second field) is parenthesized and may itself contain spaces or
// parens, so this finds the LAST ")" before splitting the remainder by
// whitespace; starttime is then the 20th field after comm (state, ppid,
// pgrp, session, tty_nr, tpgid, flags, minflt, cminflt, majflt, cmajflt,
// utime, stime, cutime, cstime, priority, nice, num_threads, itrealvalue,
// starttime -- see proc(5)).
func processStartTimeTicks(pid int) (uint64, bool) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0, false
	}
	line := string(data)
	closeParen := strings.LastIndexByte(line, ')')
	if closeParen < 0 || closeParen+2 >= len(line) {
		return 0, false
	}
	fields := strings.Fields(line[closeParen+2:])
	const starttimeIdx = 19 // 0-indexed field after comm; see doc comment above
	if len(fields) <= starttimeIdx {
		return 0, false
	}
	ticks, err := strconv.ParseUint(fields[starttimeIdx], 10, 64)
	if err != nil {
		return 0, false
	}
	return ticks, true
}

// pidStillMatches reports whether pid is alive AND is the same process
// instance that startTicks was recorded for. startTicks == 0 means the pid
// file predates this check (old format, no recorded start time) -- falls
// back to a plain liveness check rather than treating every pre-upgrade VM
// as dead.
func pidStillMatches(pid int, startTicks uint64) bool {
	if !processAlive(pid) {
		return false
	}
	if startTicks == 0 {
		return true
	}
	current, ok := processStartTimeTicks(pid)
	if !ok {
		return false // pid vanished between the alive check and the stat read
	}
	return current == startTicks
}

func validProcessID(vmID string) bool {
	return vmID != "" && !processIDUnsafe.MatchString(vmID)
}

// validSandboxPaths checks that every declared sandbox path is absolute and
// already in canonical form, so a bind mount names exactly the host path the
// caller meant ("/a/../b" or "rel" are refused, not silently rewritten).
func validSandboxPaths(paths []string) error {
	for _, p := range paths {
		if !filepath.IsAbs(p) || filepath.Clean(p) != p {
			return fmt.Errorf("invalid config: sandbox path %q must be absolute and clean", p)
		}
	}
	return nil
}

// Host-layout probes used by sandboxArgv; variables so a test can pin the
// layout of /bin, /sbin, /lib and /lib64 for a golden argument list.
var (
	sandboxLstat    = os.Lstat
	sandboxReadlink = os.Readlink
)

// sandboxArgv returns the bubblewrap arguments that run meta's command with
// no network, a cleared environment, read-only /usr, the declared RO/RW paths
// and a private work directory. There is deliberately no --new-session or
// --die-with-parent: the sandbox stays in the driver's process group (so Stop
// signals the whole tree) and outlives the request that started it.
func (d *ProcessDriver) sandboxArgv(vmID string, meta processMetadata) ([]string, error) {
	workDir := meta.WorkDir
	if workDir == "" {
		workDir = filepath.Join(d.vmDir(vmID), "work")
		if err := os.MkdirAll(workDir, 0700); err != nil {
			return nil, fmt.Errorf("failed to create sandbox work dir for %s: %w", vmID, err)
		}
	}
	argv := []string{
		"--unshare-all",
		"--clearenv",
		"--ro-bind", "/usr", "/usr",
		"--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
		"--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
	}
	for _, p := range []string{"/bin", "/sbin", "/lib", "/lib64"} {
		fi, err := sandboxLstat(p)
		if err != nil {
			continue
		}
		if fi.Mode()&os.ModeSymlink != 0 {
			target, err := sandboxReadlink(p)
			if err != nil {
				return nil, fmt.Errorf("failed to read host symlink %s: %w", p, err)
			}
			argv = append(argv, "--symlink", target, p)
		} else if fi.IsDir() {
			argv = append(argv, "--ro-bind", p, p)
		}
	}
	argv = append(argv, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp")
	for _, p := range meta.ROPaths {
		argv = append(argv, "--ro-bind", p, p)
	}
	for _, p := range meta.RWPaths {
		argv = append(argv, "--bind", p, p)
	}
	argv = append(argv, "--bind", workDir, workDir, "--chdir", workDir,
		"--setenv", "PATH", "/usr/bin:/bin")
	keys := make([]string, 0, len(meta.Env))
	for k := range meta.Env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		argv = append(argv, "--setenv", k, meta.Env[k])
	}
	argv = append(argv, "--", meta.Command)
	return append(argv, meta.Args...), nil
}

// Create records a process VM on disk. Like `docker create`, it does not start
// anything — the VM lands in the stopped state and Start spawns it.
func (d *ProcessDriver) Create(ctx context.Context, config VMConfig) (string, error) {
	if strings.TrimSpace(config.Command) == "" {
		return "", fmt.Errorf("invalid config: process VM requires a command")
	}

	vmID := config.ID
	if vmID == "" {
		vmID = uuid.New().String()
	}
	if !validProcessID(vmID) {
		return "", fmt.Errorf("invalid vm id %q: must match [a-zA-Z0-9._-]", vmID)
	}

	if err := validSandboxPaths(config.SandboxROPaths); err != nil {
		return "", err
	}
	if err := validSandboxPaths(config.SandboxRWPaths); err != nil {
		return "", err
	}
	var limits ProcessLimits
	if config.ProcessLimits != nil {
		limits = *config.ProcessLimits
	}
	if err := limits.Validate(); err != nil {
		return "", err
	}
	limits = limits.withDefaults(d.limitDefaults)

	dir := d.vmDir(vmID)
	if err := makeDirectoryIfNotExists(dir); err != nil {
		return "", fmt.Errorf("failed to create vm dir for %s: %w", vmID, err)
	}

	meta := processMetadata{
		ID:        vmID,
		Name:      config.Name,
		Command:   config.Command,
		Args:      config.Args,
		Env:       config.Env,
		WorkDir:   config.WorkDir,
		CPUShares: config.CPUShares,
		MemoryMB:  config.MemoryMB,
		ROPaths:   config.SandboxROPaths,
		RWPaths:   config.SandboxRWPaths,
		Limits:    limits,
		CreatedAt: time.Now(),
	}
	if err := d.writeMetadata(vmID, meta); err != nil {
		_ = os.RemoveAll(dir)
		return "", err
	}

	log.Printf("Created process VM %s (command: %s)", vmID, config.Command)
	return vmID, nil
}

// Start spawns the process recorded by Create. It is idempotent: starting an
// already-running VM is a no-op.
func (d *ProcessDriver) Start(ctx context.Context, vmID string) error {
	if !validProcessID(vmID) {
		return fmt.Errorf("invalid vm id %q", vmID)
	}
	if st, _ := d.GetStatus(ctx, vmID); st == StateRunning {
		return nil
	}

	meta, err := d.readMetadata(vmID)
	if err != nil {
		return err
	}

	// The sandbox is resolved before anything is spawned or opened: a missing
	// bwrap must fail the start, never fall back to an unsandboxed run.
	var sandboxArgs []string
	if d.sandbox == processSandboxBwrap {
		if _, err := os.Stat(d.bwrapPath); err != nil {
			return fmt.Errorf("process sandbox unavailable: %w", err)
		}
		if sandboxArgs, err = d.sandboxArgv(vmID, meta); err != nil {
			return err
		}
	}

	// Resource limits are resolved before anything is spawned too: in cgroup
	// mode the process is cloned straight into its limited group, so it never
	// runs a single instruction outside it.
	cgroupDir, cgroupFD, err := d.prepareLimits(vmID, meta.Limits)
	if err != nil {
		return err
	}
	if cgroupFD != nil {
		defer cgroupFD.Close()
	}
	var watchdog *processWatchdog
	if cgroupDir == "" && (meta.Limits.MemoryMB > 0 || meta.Limits.PIDs > 0) {
		watchdog = &processWatchdog{limits: meta.Limits}
	}
	if cgroupDir == "" && meta.Limits.CPUs > 0 {
		log.Printf("process VM %s: cpu limit %v is not enforced without a delegated cgroup v2", vmID, meta.Limits.CPUs)
	}

	// A restart (work-unit retry) must not let status readers observe the
	// PREVIOUS run's exit status during the window before the new process is
	// reaped; the Wait goroutine writes the fresh code on exit.
	_ = os.Remove(d.exitCodeFile(vmID))
	_ = os.Remove(d.exitReasonFile(vmID))

	stdout, err := os.OpenFile(filepath.Join(d.vmDir(vmID), "stdout.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return fmt.Errorf("failed to open stdout log for %s: %w", vmID, err)
	}
	defer stdout.Close()
	stderr, err := os.OpenFile(filepath.Join(d.vmDir(vmID), "stderr.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return fmt.Errorf("failed to open stderr log for %s: %w", vmID, err)
	}
	defer stderr.Close()

	// ponytail: exec.Command, not CommandContext — the process must outlive the
	// request ctx passed to Start. Its lifetime is bounded by Stop/Delete.
	var cmd *exec.Cmd
	if sandboxArgs != nil {
		// bwrap sets the working directory (--chdir) and the environment
		// (--clearenv/--setenv); bwrap itself gets an empty environment.
		cmd = exec.Command(d.bwrapPath, sandboxArgs...)
		cmd.Env = []string{}
	} else {
		cmd = exec.Command(meta.Command, meta.Args...)
		cmd.Dir = meta.WorkDir
		cmd.Env = processEnv(meta.Env)
	}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	// Own process group so Stop can signal the whole tree (kill -pgid).
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if cgroupFD != nil {
		// clone3(CLONE_INTO_CGROUP): the child starts inside its group.
		cmd.SysProcAttr.UseCgroupFD = true
		cmd.SysProcAttr.CgroupFD = int(cgroupFD.Fd())
	}

	if err := cmd.Start(); err != nil {
		if cgroupDir != "" {
			releaseCgroup(cgroupDir)
		}
		return fmt.Errorf("failed to start process VM %s: %w", vmID, err)
	}
	pid := cmd.Process.Pid
	// Record starttime alongside the pid: this is the pid-reuse defence
	// (novacron-k8p). ticks==0 (proc read raced the just-spawned process) is
	// written as-is -- pidStillMatches treats 0 as "unknown, fall back to a
	// plain liveness check", which is strictly no worse than before this fix.
	ticks, _ := processStartTimeTicks(pid)
	if err := os.WriteFile(d.pidFile(vmID), []byte(fmt.Sprintf("%d %d", pid, ticks)), 0644); err != nil {
		_ = cmd.Process.Kill()
		if cgroupDir != "" {
			releaseCgroup(cgroupDir)
		}
		return fmt.Errorf("failed to write pid file for %s: %w", vmID, err)
	}
	// Reap the child when it exits so it doesn't linger as a zombie, and record
	// its exit status so callers can distinguish success from failure (the
	// pid file alone only says "finished"). One atomic write; the file is
	// removed with the VM directory on Delete. A run ended by a resource limit
	// also gets exit.reason (written first, so a reader that sees the code
	// sees the reason) and a closing line in stderr.log.
	done := make(chan struct{})
	if watchdog != nil {
		watchdog.root = pid
		go watchdog.run(done)
	}
	go func() {
		waitErr := cmd.Wait()
		close(done)
		code := 0
		if waitErr != nil {
			var exitErr *exec.ExitError
			if errors.As(waitErr, &exitErr) {
				code = exitErr.ExitCode()
			} else {
				code = -1 // failed to wait / not started
			}
		}
		reason := ""
		if watchdog != nil {
			reason = watchdog.exitReason()
		}
		if cgroupDir != "" {
			reason = cgroupExitReason(cgroupDir, meta.Limits, code)
			releaseCgroup(cgroupDir)
		}
		if reason != "" {
			d.recordExitReason(vmID, reason)
		}
		_ = os.WriteFile(d.exitCodeFile(vmID), []byte(strconv.Itoa(code)), 0644)
	}()

	log.Printf("Started process VM %s (pid %d)", vmID, pid)
	return nil
}

// Stop terminates the process (SIGTERM, then SIGKILL after a grace period) and
// removes the pid file. It is idempotent.
func (d *ProcessDriver) Stop(ctx context.Context, vmID string) error {
	pid, startTicks, ok := d.readPIDRecord(vmID)
	if !ok {
		return nil // nothing recorded as running
	}

	// Only signal if this is still the SAME process instance -- pid reuse
	// after a restart must never let Stop() kill an unrelated process that
	// happens to have inherited the recorded pid (novacron-k8p).
	if pidStillMatches(pid, startTicks) {
		// Wait for the whole process group, not just its leader: under the
		// sandbox the leader (bwrap) can die of SIGTERM while the namespace's
		// pid 1, which ignores signals from outside its namespace, and the
		// command it forks live on in the group.
		signalProcess(pid, syscall.SIGTERM)
		if !awaitProcessGroupGone(pid, 5*time.Second) {
			signalProcess(pid, syscall.SIGKILL)
			awaitProcessGroupGone(pid, 2*time.Second)
		}
	}
	// Anything of the run that left the process group (setsid, double fork)
	// is still in its cgroup.
	if d.limitMode != processLimitWatchdog {
		if cg := processCgroupSupervisor(); cg.err == nil {
			killCgroup(cg.vmDir(vmID))
		}
	}

	_ = os.Remove(d.pidFile(vmID))
	log.Printf("Stopped process VM %s (pid %d)", vmID, pid)
	return nil
}

// Delete stops the process and removes all of its on-disk state.
func (d *ProcessDriver) Delete(ctx context.Context, vmID string) error {
	if !validProcessID(vmID) {
		return fmt.Errorf("invalid vm id %q", vmID)
	}
	_ = d.Stop(ctx, vmID)
	if err := os.RemoveAll(d.vmDir(vmID)); err != nil {
		return fmt.Errorf("failed to delete process VM %s: %w", vmID, err)
	}
	log.Printf("Deleted process VM %s", vmID)
	return nil
}

// GetStatus reports the current lifecycle state of a process VM.
func (d *ProcessDriver) GetStatus(ctx context.Context, vmID string) (State, error) {
	if _, err := os.Stat(d.metaFile(vmID)); err != nil {
		if os.IsNotExist(err) {
			return StateUnknown, fmt.Errorf("process VM %s not found", vmID)
		}
		return StateUnknown, err
	}

	pid, startTicks, ok := d.readPIDRecord(vmID)
	if !ok {
		return StateStopped, nil // created but not started, or already stopped
	}
	if pidStillMatches(pid, startTicks) {
		return StateRunning, nil
	}
	// Stale pid file: the process exited (or the pid was reused by an
	// unrelated process -- novacron-k8p). Clean it up either way.
	_ = os.Remove(d.pidFile(vmID))
	return StateStopped, nil
}

// GetInfo returns metadata + current state for a process VM.
func (d *ProcessDriver) GetInfo(ctx context.Context, vmID string) (*VMInfo, error) {
	meta, err := d.readMetadata(vmID)
	if err != nil {
		return nil, err
	}
	status, err := d.GetStatus(ctx, vmID)
	if err != nil {
		return nil, err
	}

	info := &VMInfo{
		ID:        vmID,
		Name:      meta.Name,
		State:     status,
		CPUShares: meta.CPUShares,
		MemoryMB:  meta.MemoryMB,
		CreatedAt: meta.CreatedAt,
	}
	if pid, _, ok := d.readPIDRecord(vmID); ok && status == StateRunning {
		info.PID = pid
	}
	return info, nil
}

// GetMetrics returns the same payload as GetInfo (process VMs have no separate
// metrics source), matching the container driver's behaviour.
func (d *ProcessDriver) GetMetrics(ctx context.Context, vmID string) (*VMInfo, error) {
	return d.GetInfo(ctx, vmID)
}

// ListVMs enumerates every process VM recorded under the base path.
func (d *ProcessDriver) ListVMs(ctx context.Context) ([]VMInfo, error) {
	entries, err := os.ReadDir(d.basePath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to list process VMs: %w", err)
	}

	var vms []VMInfo
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		info, err := d.GetInfo(ctx, e.Name())
		if err != nil {
			continue // skip dirs without valid metadata
		}
		vms = append(vms, *info)
	}
	return vms, nil
}

func (d *ProcessDriver) writeMetadata(vmID string, meta processMetadata) error {
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal metadata for %s: %w", vmID, err)
	}
	if err := os.WriteFile(d.metaFile(vmID), data, 0644); err != nil {
		return fmt.Errorf("failed to write metadata for %s: %w", vmID, err)
	}
	return nil
}

func (d *ProcessDriver) readMetadata(vmID string) (processMetadata, error) {
	var meta processMetadata
	data, err := os.ReadFile(d.metaFile(vmID))
	if err != nil {
		if os.IsNotExist(err) {
			return meta, fmt.Errorf("process VM %s not found", vmID)
		}
		return meta, fmt.Errorf("failed to read metadata for %s: %w", vmID, err)
	}
	if err := json.Unmarshal(data, &meta); err != nil {
		return meta, fmt.Errorf("failed to parse metadata for %s: %w", vmID, err)
	}
	return meta, nil
}

// readPIDRecord parses the pid file, which holds "pid starttime" (current
// format) or a bare "pid" (format written before novacron-k8p's fix --
// startTicks is 0 in that case, meaning "unknown", see pidStillMatches).
func (d *ProcessDriver) readPIDRecord(vmID string) (pid int, startTicks uint64, ok bool) {
	data, err := os.ReadFile(d.pidFile(vmID))
	if err != nil {
		return 0, 0, false
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return 0, 0, false
	}
	pid, err = strconv.Atoi(fields[0])
	if err != nil || pid <= 0 {
		return 0, 0, false
	}
	if len(fields) >= 2 {
		startTicks, _ = strconv.ParseUint(fields[1], 10, 64) // unparseable -> 0 (unknown), not an error
	}
	return pid, startTicks, true
}

// processEnv builds the child environment: the parent env plus any overrides.
// Returns nil (inherit parent env) when no overrides are set.
func processEnv(env map[string]string) []string {
	if len(env) == 0 {
		return nil
	}
	out := os.Environ()
	for k, v := range env {
		out = append(out, k+"="+v)
	}
	return out
}

// signalProcess sends sig to the whole process group, falling back to the bare
// pid if the group signal fails (e.g. Setpgid didn't take).
func signalProcess(pid int, sig syscall.Signal) {
	if err := syscall.Kill(-pid, sig); err != nil {
		_ = syscall.Kill(pid, sig)
	}
}

// awaitProcessGroupGone waits until no process of group pgid is left, or the
// timeout passes.
func awaitProcessGroupGone(pgid int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for {
		if err := syscall.Kill(-pgid, 0); errors.Is(err, syscall.ESRCH) {
			return awaitProcessGone(pgid, time.Until(deadline))
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// --- Capability reporting -------------------------------------------------

func (d *ProcessDriver) SupportsPause() bool          { return false }
func (d *ProcessDriver) SupportsResume() bool         { return false }
func (d *ProcessDriver) SupportsSnapshot() bool       { return false }
func (d *ProcessDriver) SupportsMigrate() bool        { return false }
func (d *ProcessDriver) SupportsLiveMigration() bool  { return false }
func (d *ProcessDriver) SupportsHotPlug() bool        { return false }
func (d *ProcessDriver) SupportsGPUPassthrough() bool { return false }
func (d *ProcessDriver) SupportsSRIOV() bool          { return false }
func (d *ProcessDriver) SupportsNUMA() bool           { return false }

func (d *ProcessDriver) GetCapabilities(ctx context.Context) (*HypervisorCapabilities, error) {
	return &HypervisorCapabilities{
		Type:               VMTypeProcess,
		Version:            "1.0.0",
		MaxVCPUs:           1,
		MaxMemoryMB:        0, // no enforced ceiling; bounded by the host
		SupportedFeatures:  []string{"process", "exec"},
		HardwareExtensions: []string{},
	}, nil
}

func (d *ProcessDriver) GetHypervisorInfo(ctx context.Context) (*HypervisorInfo, error) {
	capabilities, err := d.GetCapabilities(ctx)
	if err != nil {
		return nil, err
	}
	return &HypervisorInfo{
		Type:           VMTypeProcess,
		Version:        "1.0.0",
		Virtualization: "None (native process)",
		NUMANodes:      1,
		GPUDevices:     []GPUDevice{},
		NetworkDevices: []NetworkDevice{},
		StorageDevices: []StorageDevice{},
		Capabilities:   capabilities,
		Metadata: map[string]interface{}{
			"driver":    "process",
			"node_id":   d.nodeID,
			"base_path": d.basePath,
		},
	}, nil
}

// --- Unsupported operations (honest errors) -------------------------------

func (d *ProcessDriver) Pause(ctx context.Context, vmID string) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) Resume(ctx context.Context, vmID string) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) Snapshot(ctx context.Context, vmID, name string, params map[string]string) (string, error) {
	return "", ErrOperationNotSupported
}

func (d *ProcessDriver) Migrate(ctx context.Context, vmID, target string, params map[string]string) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) HotPlugDevice(ctx context.Context, vmID string, device *DeviceConfig) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) HotUnplugDevice(ctx context.Context, vmID string, deviceID string) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) ConfigureCPUPinning(ctx context.Context, vmID string, pinning *CPUPinningConfig) error {
	return ErrOperationNotSupported
}

func (d *ProcessDriver) ConfigureNUMA(ctx context.Context, vmID string, topology *NUMATopology) error {
	return ErrOperationNotSupported
}
