package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestSafeJoin(t *testing.T) {
	base := t.TempDir()
	cases := []struct {
		elem string
		ok   bool
	}{
		{"0b7c6f1e-9a2d-4c3b-8e5f-1a2b3c4d5e6f", true},
		{"vm-1", true},
		{"", false},
		{".", false},
		{"..", false},
		{"../etc", false},
		{"a/b", false},
		{"/etc", false},
		{"a/..", false},
	}
	for _, tc := range cases {
		got, err := safeJoin(base, tc.elem)
		if tc.ok {
			if err != nil || got != filepath.Join(base, tc.elem) {
				t.Errorf("safeJoin(%q) = %q, %v; want %q", tc.elem, got, err, filepath.Join(base, tc.elem))
			}
			continue
		}
		if err == nil {
			t.Errorf("safeJoin(%q) = %q, want an error", tc.elem, got)
		}
	}
	if got, err := safeJoin("/", "x"); err != nil || got != "/x" {
		t.Errorf(`safeJoin("/", "x") = %q, %v; want "/x"`, got, err)
	}
}

func TestLogSafeFlattensLineBreaks(t *testing.T) {
	if got := logSafe("a@b.c\r\n2026 forged line\nx"); got != "a@b.c  2026 forged line x" {
		t.Fatalf("logSafe = %q", got)
	}
}

// TestVMDiskImagePathRejectsTraversal: an id that climbs out of the storage
// root must not resolve, even when the file it points at exists.
func TestVMDiskImagePathRejectsTraversal(t *testing.T) {
	root := t.TempDir()
	storage := filepath.Join(root, "vms")
	for _, dir := range []string{filepath.Join(storage, "vm-1"), filepath.Join(root, "outside")} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "disk.qcow2"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if got := vmDiskImagePath(storage, "vm-1"); got != filepath.Join(storage, "vm-1", "disk.qcow2") {
		t.Fatalf("own disk: %q", got)
	}
	if got := vmDiskImagePath(storage, "../outside"); got != "" {
		t.Fatalf("traversal resolved to %q", got)
	}
}

func TestIsFiniteFloat(t *testing.T) {
	for _, f := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if isFiniteFloat(f) {
			t.Errorf("isFiniteFloat(%v) = true", f)
		}
	}
	for _, f := range []float64{0, -1.5, 1e300} {
		if !isFiniteFloat(f) {
			t.Errorf("isFiniteFloat(%v) = false", f)
		}
	}
}
