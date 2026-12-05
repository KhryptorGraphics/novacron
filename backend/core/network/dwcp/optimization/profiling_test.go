package optimization

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// TestProfilerRequiresOptIn: no profile is written unless NOVACRON_PPROF=1.
func TestProfilerRequiresOptIn(t *testing.T) {
	dir := t.TempDir()
	p := NewProfiler()

	t.Setenv("NOVACRON_PPROF", "")
	off := filepath.Join(dir, "off.prof")
	if err := p.WriteMemProfile(off); !errors.Is(err, errPprofDisabled) {
		t.Fatalf("WriteMemProfile without opt-in: got %v, want errPprofDisabled", err)
	}
	if err := p.StartCPUProfile(filepath.Join(dir, "cpu.prof")); !errors.Is(err, errPprofDisabled) {
		t.Fatalf("StartCPUProfile without opt-in: got %v, want errPprofDisabled", err)
	}
	if _, err := os.Stat(off); !os.IsNotExist(err) {
		t.Fatalf("profile file created without opt-in: %v", err)
	}

	t.Setenv("NOVACRON_PPROF", "1")
	on := filepath.Join(dir, "on.prof")
	if err := p.WriteMemProfile(on); err != nil {
		t.Fatalf("WriteMemProfile with NOVACRON_PPROF=1: %v", err)
	}
	if info, err := os.Stat(on); err != nil || info.Size() == 0 {
		t.Fatalf("expected a non-empty heap profile, stat err %v", err)
	}
}
