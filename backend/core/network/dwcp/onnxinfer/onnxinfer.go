// Package onnxinfer runs the single-input, single-output float32 ONNX models
// that DWCP uses for bandwidth prediction and task partitioning.
//
// The ONNX Runtime shared library is loaded at run time (dlopen) the first
// time a model is loaded. Its location comes from NOVACRON_ONNXRUNTIME_LIB,
// else the first existing well-known path. The bindings need cgo; a build
// without cgo still compiles and every Load reports ErrUnavailable, so callers
// fall back to their heuristic paths.
package onnxinfer

import (
	"errors"
	"os"
)

// LibraryEnv names the environment variable that points at libonnxruntime.
// The bindings are built against the ONNX Runtime 1.31 C API (API version 31);
// an older library fails to load and Load reports ErrUnavailable.
const LibraryEnv = "NOVACRON_ONNXRUNTIME_LIB"

// ErrUnavailable reports that ONNX Runtime cannot be used in this process:
// the binary was built without cgo or the shared library could not be loaded.
var ErrUnavailable = errors.New("onnx runtime unavailable")

var libraryCandidates = []string{
	"/usr/local/lib/libonnxruntime.so",
	"/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
	"/usr/lib/aarch64-linux-gnu/libonnxruntime.so",
	"/usr/lib64/libonnxruntime.so",
	"/usr/lib/libonnxruntime.so",
}

// LibraryPath returns the ONNX Runtime library this process will load.
func LibraryPath() string {
	if p := os.Getenv(LibraryEnv); p != "" {
		return p
	}
	for _, p := range libraryCandidates {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	// Leave the lookup to the dynamic loader's search path.
	return "libonnxruntime.so"
}
