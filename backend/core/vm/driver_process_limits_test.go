package vm

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestProcessLimitConfig(t *testing.T) {
	t.Setenv("NOVACRON_PROCESS_MEMORY_LIMIT_MB", "512")
	t.Setenv("NOVACRON_PROCESS_CPU_LIMIT", "1.5")
	t.Setenv("NOVACRON_PROCESS_PIDS_LIMIT", "64")
	t.Setenv("NOVACRON_PROCESS_LIMIT_MODE", "")
	def, mode, err := processLimitConfig(map[string]interface{}{})
	if err != nil {
		t.Fatalf("env defaults: %v", err)
	}
	if def != (ProcessLimits{MemoryMB: 512, CPUs: 1.5, PIDs: 64}) || mode != processLimitAuto {
		t.Fatalf("env defaults: got %+v mode %q", def, mode)
	}

	// Driver config keys win over the environment.
	def, mode, err = processLimitConfig(map[string]interface{}{"memory_limit_mb": 128, "limit_mode": "watchdog"})
	if err != nil || def.MemoryMB != 128 || mode != processLimitWatchdog {
		t.Fatalf("config override: %+v %q %v", def, mode, err)
	}

	for name, env := range map[string][2]string{
		"unparsable memory": {"NOVACRON_PROCESS_MEMORY_LIMIT_MB", "lots"},
		"negative memory":   {"NOVACRON_PROCESS_MEMORY_LIMIT_MB", "-1"},
		"unparsable cpu":    {"NOVACRON_PROCESS_CPU_LIMIT", "half"},
		"infinite cpu":      {"NOVACRON_PROCESS_CPU_LIMIT", "+Inf"},
		"negative pids":     {"NOVACRON_PROCESS_PIDS_LIMIT", "-3"},
		"unknown mode":      {"NOVACRON_PROCESS_LIMIT_MODE", "ulimit"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv(env[0], env[1])
			if _, _, err := processLimitConfig(map[string]interface{}{}); err == nil {
				t.Fatalf("%s=%s must be refused", env[0], env[1])
			}
			if _, err := NewProcessDriver(map[string]interface{}{"base_path": t.TempDir()}); err == nil {
				t.Fatalf("NewProcessDriver must refuse %s=%s", env[0], env[1])
			}
		})
	}
}

func clearProcessLimitEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{"NOVACRON_PROCESS_MEMORY_LIMIT_MB", "NOVACRON_PROCESS_CPU_LIMIT", "NOVACRON_PROCESS_PIDS_LIMIT", "NOVACRON_PROCESS_LIMIT_MODE"} {
		t.Setenv(k, "")
	}
}

func newLimitedDriver(t *testing.T, cfg map[string]interface{}) *ProcessDriver {
	t.Helper()
	clearProcessLimitEnv(t)
	cfg["base_path"] = t.TempDir()
	if _, ok := cfg["sandbox"]; !ok {
		cfg["sandbox"] = "none"
	}
	d, err := NewProcessDriver(cfg)
	if err != nil {
		t.Fatalf("NewProcessDriver: %v", err)
	}
	return d.(*ProcessDriver)
}

func TestProcessLimitsMergeWithDefaults(t *testing.T) {
	d := newLimitedDriver(t, map[string]interface{}{"memory_limit_mb": 64, "pids_limit": 16, "limit_mode": "watchdog"})
	ctx := context.Background()

	id, err := d.Create(ctx, VMConfig{Command: "/bin/true", ProcessLimits: &ProcessLimits{PIDs: 4, CPUs: 0.5}})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	meta, err := d.readMetadata(id)
	if err != nil {
		t.Fatal(err)
	}
	if want := (ProcessLimits{MemoryMB: 64, CPUs: 0.5, PIDs: 4}); meta.Limits != want {
		t.Fatalf("effective limits: got %+v want %+v", meta.Limits, want)
	}

	id, err = d.Create(ctx, VMConfig{Command: "/bin/true"})
	if err != nil {
		t.Fatal(err)
	}
	if meta, _ := d.readMetadata(id); meta.Limits != (ProcessLimits{MemoryMB: 64, PIDs: 16}) {
		t.Fatalf("defaults only: got %+v", meta.Limits)
	}

	if _, err := d.Create(ctx, VMConfig{Command: "/bin/true", ProcessLimits: &ProcessLimits{MemoryMB: -1}}); err == nil {
		t.Fatal("a negative per-VM memory limit must be refused")
	}
}

func TestCgroupLimitFiles(t *testing.T) {
	cases := []struct {
		cpus float64
		want string
	}{{0.5, "50000 100000"}, {2, "200000 100000"}, {0.001, "1000 100000"}, {0, "max 100000"}}
	for _, c := range cases {
		if got := cpuMax(c.cpus); got != c.want {
			t.Fatalf("cpuMax(%v) = %q, want %q", c.cpus, got, c.want)
		}
	}

	got := cgroupLimitFiles(ProcessLimits{MemoryMB: 64, CPUs: 1.25, PIDs: 32})
	want := map[string]string{
		"memory.max": "67108864", "memory.swap.max": "0", "memory.oom.group": "1",
		"pids.max": "32", "cpu.max": "125000 100000",
	}
	if len(got) != len(want) {
		t.Fatalf("limit files: got %v want %v", got, want)
	}
	for k, v := range want {
		if got[k] != v {
			t.Fatalf("%s = %q, want %q (all: %v)", k, got[k], v, got)
		}
	}

	unlimited := cgroupLimitFiles(ProcessLimits{})
	if unlimited["memory.max"] != "max" || unlimited["pids.max"] != "max" {
		t.Fatalf("no limits must write max: %v", unlimited)
	}
	if _, ok := unlimited["cpu.max"]; ok {
		t.Fatalf("no cpu limit must leave cpu.max alone: %v", unlimited)
	}
}

// fakeCgroup builds a cgroup v2 directory layout under a temp "mount" so the
// supervisor's file protocol can be checked without a delegated cgroup.
func fakeCgroup(t *testing.T, rel, controllers string, procs ...int) (mount, base string) {
	t.Helper()
	mount = t.TempDir()
	base = filepath.Join(mount, rel)
	if err := os.MkdirAll(base, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(name, content string) {
		if err := os.WriteFile(filepath.Join(base, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("cgroup.controllers", controllers+"\n")
	var lines []string
	for _, p := range procs {
		lines = append(lines, strconv.Itoa(p))
	}
	write("cgroup.procs", strings.Join(lines, "\n"))
	write("cgroup.subtree_control", "")
	return mount, base
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return string(b)
}

func TestSetupCgroupSupervisor(t *testing.T) {
	const pid = 4242
	t.Run("delegated cgroup is claimed", func(t *testing.T) {
		mount, base := fakeCgroup(t, "user.slice/novacron.service", "cpuset cpu io memory pids", pid)
		s := setupCgroupSupervisor(mount, "0::/user.slice/novacron.service\n", pid)
		if s.err != nil {
			t.Fatalf("setup: %v", s.err)
		}
		if s.base != base || !s.cpu {
			t.Fatalf("supervisor: base=%s cpu=%v", s.base, s.cpu)
		}
		if got := readFile(t, filepath.Join(base, cgroupServerLeaf, "cgroup.procs")); got != strconv.Itoa(pid) {
			t.Fatalf("server must move into the leaf, cgroup.procs=%q", got)
		}
		if got := readFile(t, filepath.Join(base, "cgroup.subtree_control")); got != "+memory +pids +cpu" {
			t.Fatalf("subtree_control = %q", got)
		}

		dir, err := s.prepare("vm-1", ProcessLimits{MemoryMB: 32, CPUs: 0.5, PIDs: 8})
		if err != nil {
			t.Fatalf("prepare: %v", err)
		}
		if dir != filepath.Join(base, "novacron-vm-vm-1") {
			t.Fatalf("vm cgroup dir = %s", dir)
		}
		for name, want := range map[string]string{"memory.max": "33554432", "memory.oom.group": "1", "pids.max": "8", "cpu.max": "50000 100000"} {
			if got := readFile(t, filepath.Join(dir, name)); got != want {
				t.Fatalf("%s = %q, want %q", name, got, want)
			}
		}
	})
	t.Run("restart inside the leaf keeps the parent as base", func(t *testing.T) {
		mount, base := fakeCgroup(t, "svc.service", "memory pids", 1, 2)
		if err := os.Mkdir(filepath.Join(base, cgroupServerLeaf), 0o755); err != nil {
			t.Fatal(err)
		}
		s := setupCgroupSupervisor(mount, "0::/svc.service/"+cgroupServerLeaf+"\n", pid)
		if s.err != nil || s.base != base || s.cpu {
			t.Fatalf("setup from leaf: base=%s cpu=%v err=%v", s.base, s.cpu, s.err)
		}
		if _, err := s.prepare("vm-2", ProcessLimits{CPUs: 1}); err == nil || !strings.Contains(err.Error(), "cpu controller") {
			t.Fatalf("a cpu limit without the cpu controller must be refused, got %v", err)
		}
	})
	t.Run("shared cgroup is not taken over", func(t *testing.T) {
		mount, base := fakeCgroup(t, "user.slice/session-1.scope", "memory pids", pid, pid+1)
		s := setupCgroupSupervisor(mount, "0::/user.slice/session-1.scope\n", pid)
		if s.err == nil || !strings.Contains(s.err.Error(), "shared") {
			t.Fatalf("shared cgroup must be refused, got %v", s.err)
		}
		if _, err := os.Stat(filepath.Join(base, cgroupServerLeaf)); !os.IsNotExist(err) {
			t.Fatalf("nothing may be created in a shared cgroup, stat=%v", err)
		}
	})
	t.Run("missing controllers", func(t *testing.T) {
		mount, _ := fakeCgroup(t, "a.service", "cpu io", pid)
		if s := setupCgroupSupervisor(mount, "0::/a.service\n", pid); s.err == nil || !strings.Contains(s.err.Error(), "memory and pids") {
			t.Fatalf("got %v", s.err)
		}
	})
	t.Run("root cgroup", func(t *testing.T) {
		mount := t.TempDir()
		if s := setupCgroupSupervisor(mount, "0::/\n", pid); s.err == nil {
			t.Fatal("the root cgroup must not be claimed")
		}
	})
}

func TestCgroupExitReason(t *testing.T) {
	dir := t.TempDir()
	limits := ProcessLimits{MemoryMB: 64, PIDs: 8}
	if r := cgroupExitReason(dir, limits, 0); r != "" {
		t.Fatalf("no events must give no reason, got %q", r)
	}
	if err := os.WriteFile(filepath.Join(dir, "pids.events"), []byte("max 3\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if r := cgroupExitReason(dir, limits, 1); !strings.Contains(r, "process limit reached") || !strings.Contains(r, "8-process") {
		t.Fatalf("pids reason: %q", r)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.events"), []byte("low 0\nhigh 0\nmax 12\noom 1\noom_kill 1\noom_group_kill 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if r := cgroupExitReason(dir, limits, -1); !strings.Contains(r, "memory limit exceeded") || !strings.Contains(r, "64 MiB") {
		t.Fatalf("memory reason: %q", r)
	}
}

func requirePython(t *testing.T) string {
	t.Helper()
	p, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not installed")
	}
	return p
}

// memoryHog allocates and touches mib MiB, then idles so only a kill ends it
// early.
func memoryHog(python string, mib int) VMConfig {
	return VMConfig{Command: python, Args: []string{"-c",
		"import time\nb = b'x' * (" + strconv.Itoa(mib) + " << 20)\nprint('allocated', flush=True)\ntime.sleep(20)\n"}}
}

func assertKilledForMemory(t *testing.T, d *ProcessDriver, cfg VMConfig, wantIn string) string {
	t.Helper()
	code, id := runToExit(t, d, cfg)
	if code == 0 {
		t.Fatalf("a unit past its memory limit must not exit 0 (stdout %q)", readLog(t, d, id, "stdout.log"))
	}
	reason, ok := d.ExitReason(id)
	if !ok || !strings.Contains(reason, "memory limit exceeded") || !strings.Contains(reason, wantIn) {
		t.Fatalf("exit reason = %q (ok=%v), want a memory-limit reason mentioning %q", reason, ok, wantIn)
	}
	if logs := readLog(t, d, id, "stderr.log"); !strings.Contains(logs, "novacron: memory limit exceeded") {
		t.Fatalf("stderr.log must carry the reason, got %q", logs)
	}
	return id
}

func TestProcessWatchdogKillsMemoryHog(t *testing.T) {
	python := requirePython(t)
	d := newLimitedDriver(t, map[string]interface{}{"limit_mode": "watchdog"})
	cfg := memoryHog(python, 256)
	cfg.ProcessLimits = &ProcessLimits{MemoryMB: 48}
	assertKilledForMemory(t, d, cfg, "watchdog")

	// The same program inside its limit runs to completion with no reason.
	small := VMConfig{Command: python, Args: []string{"-c", "b = b'x' * (8 << 20)"}, ProcessLimits: &ProcessLimits{MemoryMB: 128}}
	code, id := runToExit(t, d, small)
	if code != 0 {
		t.Fatalf("a unit inside its limit must succeed, code %d stderr %q", code, readLog(t, d, id, "stderr.log"))
	}
	if r, ok := d.ExitReason(id); ok {
		t.Fatalf("a unit inside its limit must have no exit reason, got %q", r)
	}
}

func TestProcessWatchdogKillsForkSpree(t *testing.T) {
	d := newLimitedDriver(t, map[string]interface{}{"limit_mode": "watchdog"})
	cfg := VMConfig{Command: "/bin/sh", Args: []string{"-c", "for i in 1 2 3 4 5 6 7 8; do sleep 20 & done; wait"},
		ProcessLimits: &ProcessLimits{PIDs: 4}}
	code, id := runToExit(t, d, cfg)
	if code == 0 {
		t.Fatal("a unit past its process limit must not exit 0")
	}
	if reason, _ := d.ExitReason(id); !strings.Contains(reason, "process limit exceeded") {
		t.Fatalf("exit reason = %q", reason)
	}
}

func TestProcessWatchdogKillsSandboxedMemoryHog(t *testing.T) {
	requireBwrap(t)
	// The sandbox shows only /usr of the host, so the interpreter must live
	// there (a python3 first on PATH may come from a home-directory install).
	python := "/usr/bin/python3"
	if _, err := os.Stat(python); err != nil {
		t.Skip("/usr/bin/python3 not installed; the sandbox cannot see another interpreter")
	}
	bwrap, _ := exec.LookPath("bwrap")
	d := newLimitedDriver(t, map[string]interface{}{"limit_mode": "watchdog", "sandbox": "bwrap", "bwrap_path": bwrap, "memory_limit_mb": 48})
	assertKilledForMemory(t, d, memoryHog(python, 256), "watchdog")
}

// TestProcessCgroupKillsMemoryHog needs a delegated cgroup v2 (the server's
// own cgroup, writable and holding only this process): run the compiled test
// binary under `systemd-run --user -p Delegate=yes`.
func TestProcessCgroupKillsMemoryHog(t *testing.T) {
	python := requirePython(t)
	if cg := processCgroupSupervisor(); cg.err != nil {
		t.Skipf("no delegated cgroup v2 for this process: %v", cg.err)
	}
	d := newLimitedDriver(t, map[string]interface{}{"limit_mode": "cgroup"})
	cfg := memoryHog(python, 256)
	cfg.ProcessLimits = &ProcessLimits{MemoryMB: 48, PIDs: 16, CPUs: 0.5}
	id := assertKilledForMemory(t, d, cfg, "OOM killer")
	// The group is removed once the run has been reaped.
	if _, err := os.Stat(processCgroupSupervisor().vmDir(id)); !os.IsNotExist(err) {
		t.Fatalf("vm cgroup must be removed after the run, stat=%v", err)
	}
}
