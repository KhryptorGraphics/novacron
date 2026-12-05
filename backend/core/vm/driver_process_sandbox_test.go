package vm

import (
	"context"
	"errors"
	"io/fs"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// requireBwrap skips unless bubblewrap can create the namespaces the sandbox
// uses on this host (it cannot inside many containers and CI runners).
func requireBwrap(t *testing.T) {
	t.Helper()
	out, err := exec.Command("bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr",
		"--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
		"--proc", "/proc", "--dev", "/dev", "true").CombinedOutput()
	if err != nil {
		t.Skipf("bubblewrap cannot create namespaces here: %v: %s", err, out)
	}
}

func newSandboxedDriver(t *testing.T) *ProcessDriver {
	t.Helper()
	bwrap, err := exec.LookPath("bwrap")
	if err != nil {
		t.Skip("bwrap not installed")
	}
	d, err := NewProcessDriver(map[string]interface{}{
		"base_path": t.TempDir(), "sandbox": "bwrap", "bwrap_path": bwrap,
	})
	if err != nil {
		t.Fatalf("NewProcessDriver: %v", err)
	}
	return d.(*ProcessDriver)
}

// runToExit creates and starts cfg, waits for the process to exit and returns
// its exit code and the VM id.
func runToExit(t *testing.T, d *ProcessDriver, cfg VMConfig) (int, string) {
	t.Helper()
	ctx := context.Background()
	id, err := d.Create(ctx, cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	t.Cleanup(func() { _ = d.Delete(context.Background(), id) })
	if err := d.Start(ctx, id); err != nil {
		t.Fatalf("Start: %v", err)
	}
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if code, ok := d.ExitCode(id); ok {
			return code, id
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("process VM %s did not exit", id)
	return 0, ""
}

func readLog(t *testing.T, d *ProcessDriver, id, name string) string {
	t.Helper()
	b, _ := os.ReadFile(filepath.Join(d.vmDir(id), name))
	return string(b)
}

func TestProcessSandboxReadsROPath(t *testing.T) {
	requireBwrap(t)
	d := newSandboxedDriver(t)
	ro := t.TempDir()
	if err := os.WriteFile(filepath.Join(ro, "in.txt"), []byte("hello-sandbox"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, id := runToExit(t, d, VMConfig{
		Name: "ro-read", Command: "sh", Args: []string{"-c", "cat " + ro + "/in.txt"},
		SandboxROPaths: []string{ro},
	})
	if code != 0 {
		t.Fatalf("exit code %d, stderr %q", code, readLog(t, d, id, "stderr.log"))
	}
	if got := readLog(t, d, id, "stdout.log"); !strings.Contains(got, "hello-sandbox") {
		t.Fatalf("stdout %q does not hold the RO file's content", got)
	}
}

func TestProcessSandboxROPathIsReadOnlyWorkDirWritable(t *testing.T) {
	requireBwrap(t)
	d := newSandboxedDriver(t)
	ro := t.TempDir()

	code, _ := runToExit(t, d, VMConfig{
		Name: "ro-write", Command: "sh", Args: []string{"-c", "echo x > " + ro + "/f"},
		SandboxROPaths: []string{ro},
	})
	if code == 0 {
		t.Fatal("write into a read-only sandbox path succeeded")
	}
	if _, err := os.Stat(filepath.Join(ro, "f")); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("file appeared in the RO path: %v", err)
	}

	code, id := runToExit(t, d, VMConfig{
		Name: "work-write", Command: "sh", Args: []string{"-c", "echo x > ./f"},
		SandboxROPaths: []string{ro},
	})
	if code != 0 {
		t.Fatalf("write into the work dir failed: exit %d, stderr %q", code, readLog(t, d, id, "stderr.log"))
	}
	if _, err := os.Stat(filepath.Join(d.vmDir(id), "work", "f")); err != nil {
		t.Fatalf("work-dir file missing on the host: %v", err)
	}
}

func TestProcessSandboxHasNoNetwork(t *testing.T) {
	requireBwrap(t)
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not installed")
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			_ = c.Close()
		}
	}()
	port := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
	probe := VMConfig{Name: "net-probe", Command: "bash", Args: []string{"-c", "exec 3<>/dev/tcp/127.0.0.1/" + port}}

	// Control: the same probe connects when unsandboxed, so a failure below
	// is the sandbox's doing.
	plain, err := NewProcessDriver(map[string]interface{}{"base_path": t.TempDir(), "sandbox": "none"})
	if err != nil {
		t.Fatal(err)
	}
	if code, _ := runToExit(t, plain.(*ProcessDriver), probe); code != 0 {
		t.Fatalf("unsandboxed probe could not connect (exit %d); the test cannot tell", code)
	}

	if code, _ := runToExit(t, newSandboxedDriver(t), probe); code == 0 {
		t.Fatal("sandboxed process opened a TCP connection to the host")
	}
}

func TestProcessSandboxClearsEnvironment(t *testing.T) {
	requireBwrap(t)
	t.Setenv("NOVACRON_SECRET_PROBE", "x")
	d := newSandboxedDriver(t)
	code, id := runToExit(t, d, VMConfig{
		Name: "env", Command: "sh",
		Args: []string{"-c", `test -z "$NOVACRON_SECRET_PROBE" && test "$UNIT_VAR" = "v 1"`},
		Env:  map[string]string{"UNIT_VAR": "v 1"},
	})
	if code != 0 {
		t.Fatalf("the parent's environment leaked or the VM env was lost: exit %d, stderr %q",
			code, readLog(t, d, id, "stderr.log"))
	}
}

func TestProcessSandboxStopKillsTree(t *testing.T) {
	requireBwrap(t)
	d := newSandboxedDriver(t)
	ctx := context.Background()
	id, err := d.Create(ctx, VMConfig{Name: "sleeper", Command: "sleep", Args: []string{"300"}})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Delete(ctx, id)
	if err := d.Start(ctx, id); err != nil {
		t.Fatal(err)
	}
	info, err := d.GetInfo(ctx, id)
	if err != nil || info.State != StateRunning || info.PID <= 0 {
		t.Fatalf("GetInfo = %+v, %v; want running", info, err)
	}
	if err := d.Stop(ctx, id); err != nil {
		t.Fatal(err)
	}
	// Every process of the group (bwrap, its pid-1 reaper and sleep) is gone.
	deadline := time.Now().Add(5 * time.Second)
	for syscall.Kill(-info.PID, 0) == nil {
		if time.Now().After(deadline) {
			t.Fatalf("process group %d survived Stop", info.PID)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if st, _ := d.GetStatus(ctx, id); st != StateStopped {
		t.Fatalf("status after Stop = %v", st)
	}
}

func TestProcessSandboxMissingBwrapFailsStart(t *testing.T) {
	d, err := NewProcessDriver(map[string]interface{}{
		"base_path": t.TempDir(), "sandbox": "bwrap", "bwrap_path": filepath.Join(t.TempDir(), "no-bwrap"),
	})
	if err != nil {
		t.Fatal(err)
	}
	pd := d.(*ProcessDriver)
	ctx := context.Background()
	id, err := pd.Create(ctx, VMConfig{Name: "x", Command: "true"})
	if err != nil {
		t.Fatal(err)
	}
	err = pd.Start(ctx, id)
	if err == nil || !strings.Contains(err.Error(), "process sandbox unavailable") {
		t.Fatalf("Start error = %v, want process sandbox unavailable", err)
	}
	if _, err := os.Stat(pd.pidFile(id)); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("pid file exists after a refused start: %v", err)
	}
}

func TestProcessSandboxUnknownValue(t *testing.T) {
	_, err := NewProcessDriver(map[string]interface{}{"base_path": t.TempDir(), "sandbox": "firejail"})
	if err == nil || !strings.Contains(err.Error(), `unknown process sandbox "firejail"`) {
		t.Fatalf("err = %v", err)
	}
	t.Setenv("NOVACRON_PROCESS_SANDBOX", "nsjail")
	if _, err := NewProcessDriver(map[string]interface{}{"base_path": t.TempDir()}); err == nil {
		t.Fatal("unknown NOVACRON_PROCESS_SANDBOX value accepted")
	}
}

func TestProcessSandboxRejectsUncleanPaths(t *testing.T) {
	d, err := NewProcessDriver(map[string]interface{}{"base_path": t.TempDir(), "sandbox": "none"})
	if err != nil {
		t.Fatal(err)
	}
	for _, cfg := range []VMConfig{
		{Command: "true", SandboxROPaths: []string{"relative/dir"}},
		{Command: "true", SandboxRWPaths: []string{"/a/../etc"}},
		{Command: "true", SandboxRWPaths: []string{"/a/b/"}},
	} {
		if _, err := d.Create(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "invalid config") {
			t.Fatalf("Create(%v) err = %v, want invalid config", cfg, err)
		}
	}
}

type fakeFileInfo struct{ mode fs.FileMode }

func (f fakeFileInfo) Name() string       { return "" }
func (f fakeFileInfo) Size() int64        { return 0 }
func (f fakeFileInfo) Mode() fs.FileMode  { return f.mode }
func (f fakeFileInfo) ModTime() time.Time { return time.Time{} }
func (f fakeFileInfo) IsDir() bool        { return f.mode.IsDir() }
func (f fakeFileInfo) Sys() any           { return nil }

func TestSandboxArgvGolden(t *testing.T) {
	layout := map[string]fs.FileMode{"/bin": fs.ModeSymlink, "/sbin": fs.ModeDir, "/lib": fs.ModeSymlink}
	targets := map[string]string{"/bin": "usr/bin", "/lib": "usr/lib"}
	oldLstat, oldReadlink := sandboxLstat, sandboxReadlink
	sandboxLstat = func(p string) (os.FileInfo, error) {
		m, ok := layout[p]
		if !ok {
			return nil, fs.ErrNotExist
		}
		return fakeFileInfo{mode: m}, nil
	}
	sandboxReadlink = func(p string) (string, error) { return targets[p], nil }
	t.Cleanup(func() { sandboxLstat, sandboxReadlink = oldLstat, oldReadlink })

	base := t.TempDir()
	d := &ProcessDriver{basePath: base, sandbox: "bwrap", bwrapPath: "/usr/bin/bwrap"}
	work := filepath.Join(base, "vm-1", "work")
	got, err := d.sandboxArgv("vm-1", processMetadata{
		Command: "/usr/bin/python3", Args: []string{"run.py", "--n", "2"},
		Env:     map[string]string{"ZED": "z", "ALPHA": "a b"},
		ROPaths: []string{"/srv/artifacts"}, RWPaths: []string{"/srv/units/u1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"--unshare-all", "--clearenv",
		"--ro-bind", "/usr", "/usr",
		"--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
		"--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
		"--symlink", "usr/bin", "/bin",
		"--ro-bind", "/sbin", "/sbin",
		"--symlink", "usr/lib", "/lib",
		"--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
		"--ro-bind", "/srv/artifacts", "/srv/artifacts",
		"--bind", "/srv/units/u1", "/srv/units/u1",
		"--bind", work, work, "--chdir", work,
		"--setenv", "PATH", "/usr/bin:/bin",
		"--setenv", "ALPHA", "a b",
		"--setenv", "ZED", "z",
		"--", "/usr/bin/python3", "run.py", "--n", "2",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("argv mismatch\n got: %q\nwant: %q", got, want)
	}
	if fi, err := os.Stat(work); err != nil || !fi.IsDir() || fi.Mode().Perm() != 0o700 {
		t.Fatalf("work dir not created 0700: %v %v", fi, err)
	}
}
