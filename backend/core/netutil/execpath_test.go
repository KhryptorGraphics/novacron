package netutil

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFixedPath(t *testing.T) {
	saved := fixedCommandDirs
	t.Cleanup(func() { fixedCommandDirs = saved })

	first, second := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(second, "tool"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(first, "both"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(second, "both"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(first, "dironly"), 0o755); err != nil {
		t.Fatal(err)
	}
	fixedCommandDirs = []string{first, second}

	if got, want := FixedPath("tool"), filepath.Join(second, "tool"); got != want {
		t.Errorf("FixedPath(tool) = %q, want %q", got, want)
	}
	if got, want := FixedPath("both"), filepath.Join(first, "both"); got != want {
		t.Errorf("FixedPath(both) = %q, want first directory %q", got, want)
	}
	if got := FixedPath("missing"); got != "missing" {
		t.Errorf("FixedPath(missing) = %q, want the bare name", got)
	}
	if got := FixedPath("dironly"); got != "dironly" {
		t.Errorf("FixedPath(dironly) = %q, a directory must not match", got)
	}
}
