package vm

import (
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestConsoleChardevSpec(t *testing.T) {
	got := consoleChardevSpec("/tmp/rt")
	for _, want := range []string{
		"socket", "id=ncserial", "path=/tmp/rt/console.sock",
		"server=on", "wait=off", "logfile=/tmp/rt/console.log",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("consoleChardevSpec(%q) = %q, missing %q", "/tmp/rt", got, want)
		}
	}
}

func TestConsoleSocketPath(t *testing.T) {
	driver, err := newKVMDriverEnhanced("qemu-system-x86_64", t.TempDir(), time.Second)
	if err != nil {
		t.Fatalf("newKVMDriverEnhanced: %v", err)
	}
	kd, ok := driver.(*KVMDriverEnhanced)
	if !ok {
		t.Fatalf("driver type %T", driver)
	}
	if kd.vms == nil {
		kd.vms = make(map[string]*KVMVMInfo)
	}

	if _, err := kd.ConsoleSocketPath("missing"); err == nil {
		t.Fatal("missing VM: want error")
	}

	kd.vms["vm-1"] = &KVMVMInfo{ID: "vm-1", State: StateStopped, DiskPath: "/srv/vms/vm-1/disk.qcow2"}
	if _, err := kd.ConsoleSocketPath("vm-1"); err == nil {
		t.Fatal("stopped VM: want error")
	}

	kd.vms["vm-1"].State = StateRunning
	got, err := kd.ConsoleSocketPath("vm-1")
	if err != nil {
		t.Fatalf("running VM: %v", err)
	}
	if want := filepath.Join("/srv/vms/vm-1", "console.sock"); got != want {
		t.Fatalf("got %q want %q", got, want)
	}

	// A migration destination overrides RuntimeDir; the console follows it.
	kd.vms["vm-1"].RuntimeDir = "/run/migration/vm-1"
	got, err = kd.ConsoleSocketPath("vm-1")
	if err != nil {
		t.Fatalf("runtime-dir VM: %v", err)
	}
	if want := filepath.Join("/run/migration/vm-1", "console.sock"); got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}
