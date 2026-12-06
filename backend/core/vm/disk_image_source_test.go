package vm

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func requireQemuImg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("qemu-img"); err != nil {
		t.Skip("qemu-img not on PATH")
	}
}

func qemuImg(t *testing.T, args ...string) {
	t.Helper()
	if out, err := exec.Command("qemu-img", args...).CombinedOutput(); err != nil {
		t.Fatalf("qemu-img %v: %v: %s", args, err, out)
	}
}

// TestCreateDiskImageSourceContract drives createDiskImage (the path every KVM
// Create takes) with real qemu-img over accepted and rejected boot images.
func TestCreateDiskImageSourceContract(t *testing.T) {
	requireQemuImg(t)
	dir := t.TempDir()
	d := &KVMDriverEnhanced{vmBasePath: filepath.Join(dir, "vms"), vms: map[string]*KVMVMInfo{}}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	raw := filepath.Join(dir, "base.raw")
	qemuImg(t, "create", "-f", "raw", raw, "4M")
	qcow := filepath.Join(dir, "base.qcow2")
	qemuImg(t, "create", "-f", "qcow2", qcow, "4M")
	// A crafted image whose backing file is another tenant's disk.
	victim := filepath.Join(dir, "victim-disk.qcow2")
	qemuImg(t, "create", "-f", "qcow2", victim, "4M")
	backed := filepath.Join(dir, "backed.qcow2")
	qemuImg(t, "create", "-f", "qcow2", "-b", victim, "-F", "qcow2", backed)
	// A qcow2 whose guest data lives in an external host file.
	dataFile := filepath.Join(dir, "host-file.bin")
	dataQcow := filepath.Join(dir, "datafile.qcow2")
	qemuImg(t, "create", "-f", "qcow2", "-o", "data_file="+dataFile, dataQcow, "4M")
	vmdk := filepath.Join(dir, "base.vmdk")
	qemuImg(t, "create", "-f", "vmdk", vmdk, "4M")
	link := filepath.Join(dir, "link.qcow2")
	if err := os.Symlink(victim, link); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name, image, wantErr string
	}{
		{"raw ok", raw, ""},
		{"qcow2 ok", qcow, ""},
		{"qcow2 with backing file", backed, "backing file"},
		{"qcow2 with external data file", dataQcow, "external data file"},
		{"vmdk", vmdk, `format "vmdk" is not allowed`},
		{"relative path", "base.raw", "absolute, clean host path"},
		{"unclean path", dir + "/x/../base.raw", "absolute, clean host path"},
		{"json protocol", `json:{"driver":"file","filename":"` + victim + `"}`, "absolute, clean host path"},
		{"nbd protocol", "nbd://127.0.0.1:10809/disk", "absolute, clean host path"},
		{"comma option injection", dir + "/a,driver=file", "option separator"},
		{"symlink", link, "not a regular file"},
		{"directory", dir, "not a regular file"},
		{"http", "http://127.0.0.1:1/x.img", "http(s) boot images are not supported"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "disk.qcow2")
			err := d.createDiskImage(ctx, VMConfig{Image: tc.image}, out)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("createDiskImage(%s): %v", tc.image, err)
				}
				info, ierr := exec.Command("qemu-img", "info", "--output=json", out).Output()
				if ierr != nil || !strings.Contains(string(info), `"format": "qcow2"`) || strings.Contains(string(info), "backing-filename") {
					t.Fatalf("converted disk is not a standalone qcow2: %v %s", ierr, info)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("createDiskImage(%q) err = %v, want %q", tc.image, err, tc.wantErr)
			}
			if _, serr := os.Stat(out); !os.IsNotExist(serr) {
				t.Fatalf("rejected image still produced %s", out)
			}
		})
	}
}

func TestKVMCreateRejectsUnsafeCloudInitISO(t *testing.T) {
	d := &KVMDriverEnhanced{vmBasePath: t.TempDir(), vms: map[string]*KVMVMInfo{}}
	for _, iso := range []string{"seed.iso", "/tmp/seed.iso,format=qcow2", "/tmp/../etc/seed.iso"} {
		if _, err := d.Create(context.Background(), VMConfig{ID: "ci-" + filepath.Base(iso), Name: "ci", CloudInitISO: iso}); err == nil {
			t.Errorf("Create accepted cloud-init ISO %q", iso)
		}
	}
}
