package onnxinfer

import (
	"errors"
	"path/filepath"
	"sync"
	"testing"
)

// loadOrSkip loads a fixture model, skipping when this process cannot use
// ONNX Runtime (no cgo, or no libonnxruntime 1.31 or newer at LibraryPath()).
func loadOrSkip(t *testing.T, name string) *Model {
	t.Helper()
	m, err := Load(filepath.Join("testdata", name))
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("ONNX Runtime not usable here (set %s to libonnxruntime.so.1.31.x): %v", LibraryEnv, err)
	}
	if err != nil {
		t.Fatalf("Load(%s): %v", name, err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestRunDiscoversNamesAndKeepsLayout(t *testing.T) {
	m := loadOrSkip(t, "last_step_10x6.onnx")
	if m.InputName() != "input" || m.OutputName() != "output_layer" {
		t.Fatalf("names = %q/%q, want input/output_layer", m.InputName(), m.OutputName())
	}

	in := make([]float32, 10*6)
	for i := range in {
		in[i] = float32(i)
	}
	out, shape, err := m.Run(in, []int64{1, 10, 6})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(shape) != 2 || shape[0] != 1 || shape[1] != 4 {
		t.Fatalf("output shape = %v, want [1 4]", shape)
	}
	// The fixture returns the first four features of the last timestep, so a
	// transposed or truncated input layout shows up here.
	want := []float32{54, 55, 56, 57}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("output = %v, want %v", out, want)
		}
	}
}

func TestRunRejectsShapeMismatch(t *testing.T) {
	m := loadOrSkip(t, "last_step_10x6.onnx")
	if _, _, err := m.Run(make([]float32, 59), []int64{1, 10, 6}); err == nil {
		t.Fatal("Run accepted 59 values for shape [1 10 6]")
	}
}

func TestRunAfterCloseFails(t *testing.T) {
	m := loadOrSkip(t, "dqn_bias_20x15.onnx")
	if err := m.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, _, err := m.Run(make([]float32, 20), []int64{1, 20}); err == nil {
		t.Fatal("Run on a closed model succeeded")
	}
}

func TestConcurrentRunsAndClose(t *testing.T) {
	m := loadOrSkip(t, "dqn_bias_20x15.onnx")
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				out, _, err := m.Run(make([]float32, 20), []int64{1, 20})
				if err != nil {
					return // closed underneath us: allowed
				}
				if len(out) != 15 || out[7] != 0.9 {
					t.Errorf("q-values = %v, want 15 values with 0.9 at index 7", out)
					return
				}
			}
		}()
	}
	_ = m.Close()
	wg.Wait()
}

func TestLoadMissingModel(t *testing.T) {
	_, err := Load(filepath.Join(t.TempDir(), "absent.onnx"))
	if err == nil {
		t.Fatal("Load of a missing file succeeded")
	}
}

func TestLibraryPathEnvWins(t *testing.T) {
	t.Setenv(LibraryEnv, "/opt/ort/libonnxruntime.so.1.22.0")
	if got := LibraryPath(); got != "/opt/ort/libonnxruntime.so.1.22.0" {
		t.Fatalf("LibraryPath() = %q", got)
	}
}
