//go:build !cgo

package onnxinfer

import "fmt"

// Model is unusable without cgo; Load never returns one.
type Model struct{}

// Load always fails: the ONNX Runtime bindings need cgo.
func Load(path string) (*Model, error) {
	return nil, fmt.Errorf("%w: built without cgo, cannot load %s", ErrUnavailable, path)
}

// Path returns an empty string.
func (m *Model) Path() string { return "" }

// InputName returns an empty string.
func (m *Model) InputName() string { return "" }

// OutputName returns an empty string.
func (m *Model) OutputName() string { return "" }

// Run always fails without cgo.
func (m *Model) Run(input []float32, shape []int64) ([]float32, []int64, error) {
	return nil, nil, ErrUnavailable
}

// Close is a no-op without cgo.
func (m *Model) Close() error { return nil }
