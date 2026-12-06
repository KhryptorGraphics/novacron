package vm

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
)

// Boot images are copied into a VM's own disk with `qemu-img convert`. The
// source must never let a caller reach other files: qemu-img also accepts
// protocol strings (json:, nbd:, ssh:, ...) as file names, a qcow2 can name a
// backing file or an external data file anywhere on the host (another
// tenant's disk, /etc/shadow), and option strings are comma separated. The
// api-server resolves image names inside the node's image directory; this is
// the driver's own check that does not trust that.

// validateQEMUHostPath requires an absolute, clean host path without a comma
// (qemu option separator) or control characters.
func validateQEMUHostPath(what, p string) error {
	if !filepath.IsAbs(p) || p != filepath.Clean(p) {
		return fmt.Errorf("%s %q must be an absolute, clean host path", what, p)
	}
	if strings.ContainsAny(p, ",\x00\n\r") {
		return fmt.Errorf("%s %q contains a character qemu treats as an option separator", what, p)
	}
	return nil
}

// qemuImgInfo is the subset of `qemu-img info --output=json` checked here.
type qemuImgInfo struct {
	Format              string `json:"format"`
	BackingFilename     string `json:"backing-filename"`
	FullBackingFilename string `json:"full-backing-filename"`
	FormatSpecific      struct {
		Type string `json:"type"`
		Data struct {
			DataFile string `json:"data-file"`
		} `json:"data"`
	} `json:"format-specific"`
}

// inspectBootImage validates a boot image source and returns its format
// ("qcow2" or "raw") for an explicit `qemu-img convert -f`.
func inspectBootImage(ctx context.Context, src string) (string, error) {
	if err := validateQEMUHostPath("boot image", src); err != nil {
		return "", err
	}
	fi, err := os.Lstat(src)
	if err != nil {
		return "", fmt.Errorf("boot image %q: %w", src, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("boot image %q is not a regular file", src)
	}

	out, err := exec.CommandContext(ctx, netutil.FixedPath("qemu-img"), "info", "--output=json", "-U", src).Output()
	if err != nil {
		detail := ""
		if ee, ok := err.(*exec.ExitError); ok {
			detail = strings.TrimSpace(string(ee.Stderr))
		}
		return "", fmt.Errorf("qemu-img info %q: %w %s", src, err, detail)
	}
	var info qemuImgInfo
	if err := json.Unmarshal(out, &info); err != nil {
		return "", fmt.Errorf("parse qemu-img info for %q: %w", src, err)
	}
	switch info.Format {
	case "qcow2":
		if info.BackingFilename != "" || info.FullBackingFilename != "" {
			return "", fmt.Errorf("boot image %q rejected: qcow2 with a backing file (%q) is not allowed", src, firstNonEmpty(info.FullBackingFilename, info.BackingFilename))
		}
		if info.FormatSpecific.Data.DataFile != "" {
			return "", fmt.Errorf("boot image %q rejected: qcow2 with an external data file (%q) is not allowed", src, info.FormatSpecific.Data.DataFile)
		}
	case "raw":
	default:
		return "", fmt.Errorf("boot image %q rejected: format %q is not allowed (qcow2 or raw only)", src, info.Format)
	}
	return info.Format, nil
}
