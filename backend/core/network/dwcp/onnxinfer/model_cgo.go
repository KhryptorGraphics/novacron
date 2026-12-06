//go:build cgo

package onnxinfer

import (
	"errors"
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

var (
	envOnce sync.Once
	envErr  error
)

// initEnvironment loads the shared library and creates the process-wide ONNX
// Runtime environment exactly once. Every model shares it, so it is never
// destroyed while the process runs.
func initEnvironment() error {
	envOnce.Do(func() {
		lib := LibraryPath()
		ort.SetSharedLibraryPath(lib)
		if err := ort.InitializeEnvironment(); err != nil {
			envErr = fmt.Errorf("%w: loading %s: %v", ErrUnavailable, lib, err)
		}
	})
	return envErr
}

// Model is a loaded ONNX model with one float32 input and one float32 output.
// Run is safe for concurrent use; Close waits for in-flight runs.
type Model struct {
	mu         sync.RWMutex
	session    *ort.DynamicAdvancedSession
	path       string
	inputName  string
	outputName string
}

// Load opens the model at path. The input and output names are read from the
// model, so exporters that name their output after the last layer work.
func Load(path string) (*Model, error) {
	if err := initEnvironment(); err != nil {
		return nil, err
	}
	inputs, outputs, err := ort.GetInputOutputInfo(path)
	if err != nil {
		return nil, fmt.Errorf("reading model %s: %w", path, err)
	}
	if len(inputs) != 1 || len(outputs) != 1 {
		return nil, fmt.Errorf("model %s has %d inputs and %d outputs, want 1 and 1",
			path, len(inputs), len(outputs))
	}
	for _, io := range []ort.InputOutputInfo{inputs[0], outputs[0]} {
		if io.OrtValueType != ort.ONNXTypeTensor || io.DataType != ort.TensorElementDataTypeFloat {
			return nil, fmt.Errorf("model %s: %q is not a float32 tensor", path, io.Name)
		}
	}

	options, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("creating session options: %w", err)
	}
	defer options.Destroy()
	if err := options.SetGraphOptimizationLevel(ort.GraphOptimizationLevelEnableAll); err != nil {
		return nil, fmt.Errorf("setting optimization level: %w", err)
	}
	session, err := ort.NewDynamicAdvancedSession(path,
		[]string{inputs[0].Name}, []string{outputs[0].Name}, options)
	if err != nil {
		return nil, fmt.Errorf("creating session for %s: %w", path, err)
	}
	return &Model{
		session:    session,
		path:       path,
		inputName:  inputs[0].Name,
		outputName: outputs[0].Name,
	}, nil
}

// Path returns the file the model was loaded from.
func (m *Model) Path() string { return m.path }

// InputName returns the model's input tensor name.
func (m *Model) InputName() string { return m.inputName }

// OutputName returns the model's output tensor name.
func (m *Model) OutputName() string { return m.outputName }

// Run feeds input, laid out row-major with the given shape, and returns a
// copy of the output tensor's data and its shape.
func (m *Model) Run(input []float32, shape []int64) ([]float32, []int64, error) {
	n := int64(1)
	for _, d := range shape {
		n *= d
	}
	if n != int64(len(input)) {
		return nil, nil, fmt.Errorf("input has %d values, shape %v needs %d", len(input), shape, n)
	}

	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.session == nil {
		return nil, nil, errors.New("model is closed")
	}

	in, err := ort.NewTensor(ort.NewShape(shape...), input)
	if err != nil {
		return nil, nil, fmt.Errorf("creating input tensor: %w", err)
	}
	defer in.Destroy()

	outputs := []ort.Value{nil}
	if err := m.session.Run([]ort.Value{in}, outputs); err != nil {
		return nil, nil, fmt.Errorf("running %s: %w", m.path, err)
	}
	defer outputs[0].Destroy()

	out, ok := outputs[0].(*ort.Tensor[float32])
	if !ok {
		return nil, nil, fmt.Errorf("output %q is %T, want a float32 tensor", m.outputName, outputs[0])
	}
	data := append([]float32(nil), out.GetData()...)
	return data, append([]int64(nil), out.GetShape()...), nil
}

// Close releases the session. Further runs fail.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.session == nil {
		return nil
	}
	err := m.session.Destroy()
	m.session = nil
	return err
}
