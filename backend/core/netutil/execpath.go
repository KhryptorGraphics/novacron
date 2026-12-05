package netutil

import (
	"os"
	"path/filepath"
)

// fixedCommandDirs are the root-owned system directories searched, in order,
// for an external command. PATH is not consulted, so a writable directory
// placed early in PATH cannot substitute a different binary.
var fixedCommandDirs = []string{"/usr/sbin", "/usr/bin", "/sbin", "/bin", "/usr/local/sbin", "/usr/local/bin"}

// FixedPath returns the first existing <dir>/<name> over fixedCommandDirs, or
// name unchanged when none exists (exec then falls back to its PATH lookup and
// reports the usual "executable file not found" error).
func FixedPath(name string) string {
	for _, dir := range fixedCommandDirs {
		p := filepath.Join(dir, name)
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			return p
		}
	}
	return name
}
