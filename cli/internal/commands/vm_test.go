package commands

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
)

// runServiceCommand runs `novacron vm|backup <args...>` against server.
func runServiceCommand(t *testing.T, server *httptest.Server, args ...string) (string, error) {
	t.Helper()
	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	oldVM, oldBackup := newVMService, newBackupService
	newVMService = func() (*service.VMService, error) { return service.NewVMService(client), nil }
	newBackupService = func() (*service.BackupService, error) { return service.NewBackupService(client), nil }
	t.Cleanup(func() { newVMService, newBackupService = oldVM, oldBackup })

	return runRoot(t, "", args...)
}

func TestVMListTableAndJSON(t *testing.T) {
	server, req := startFabricServer(t, http.StatusOK, `{"vms":[
		{"id":"vm-1","name":"web","state":"running","status":"running","vcpus":2,"memory_mb":1024,"disk_gb":10,
		 "node_id":"fab-a","organization_id":null,"created_at":"2026-12-05T10:00:00Z","updated_at":"2026-12-05T10:00:00Z"},
		{"id":"vm-2","name":"db","state":"stopped","status":"stopped","vcpus":1,"memory_mb":512,"disk_gb":5,
		 "node_id":null,"organization_id":"org-1","created_at":"2026-12-04T10:00:00Z","updated_at":"2026-12-04T10:00:00Z"}],
		"limit":1000,"offset":0,"has_more":false}`)

	out, err := runServiceCommand(t, server, "vm", "list")
	if err != nil {
		t.Fatal(err)
	}
	if req.Method != http.MethodGet || req.Path != "/api/v1/vms" {
		t.Errorf("request = %s %s", req.Method, req.Path)
	}
	for _, want := range []string{"vm-1", "web", "running", "1024 MiB", "fab-a", "vm-2", "db"} {
		if !strings.Contains(out, want) {
			t.Errorf("table lacks %q:\n%s", want, out)
		}
	}
	// An unplaced VM shows a dash, not an empty column.
	if !strings.Contains(out, "5 GiB   -") {
		t.Errorf("unplaced VM must show '-' as node:\n%s", out)
	}

	out, err = runServiceCommand(t, server, "vm", "list", "-o", "json")
	if err != nil {
		t.Fatal(err)
	}
	var vms []api.VM
	if err := json.Unmarshal([]byte(out), &vms); err != nil || len(vms) != 2 || vms[1].NodeID != nil {
		t.Fatalf("json output = %q (%v)", out, err)
	}
}

func TestVMCreateRequestBody(t *testing.T) {
	server, req := startFabricServer(t, http.StatusCreated, `{"id":"vm-9","name":"api","state":"running","status":"running",
		"vcpus":2,"memory_mb":2048,"disk_gb":20,"node_id":"fab-b","placed_on":"fab-b","placed_by":"bandwidth"}`)

	out, err := runServiceCommand(t, server, "vm", "create", "api", "--vcpus", "2", "--memory-mb", "2048", "--disk-gb", "20", "--image", "cirros.qcow2")
	if err != nil {
		t.Fatal(err)
	}
	if req.Method != http.MethodPost || req.Path != "/api/v1/vms" {
		t.Errorf("request = %s %s", req.Method, req.Path)
	}
	var body map[string]interface{}
	if err := json.Unmarshal(req.Body, &body); err != nil {
		t.Fatal(err)
	}
	want := map[string]interface{}{"name": "api", "vcpus": 2.0, "memory_mb": 2048.0, "disk_size_gb": 20.0, "image": "cirros.qcow2"}
	for k, v := range want {
		if body[k] != v {
			t.Errorf("body[%s] = %v, want %v (body %v)", k, body[k], v, body)
		}
	}
	if _, ok := body["node_id"]; ok {
		t.Errorf("no --node must leave placement to the scheduler, body %v", body)
	}
	if !strings.Contains(out, "fab-b") || !strings.Contains(out, "bandwidth") {
		t.Errorf("output = %q", out)
	}
}

func TestVMCreatePCIDeviceFlag(t *testing.T) {
	server, req := startFabricServer(t, http.StatusCreated, `{"id":"vm-9","name":"gpu","state":"stopped"}`)
	if _, err := runServiceCommand(t, server, "vm", "create", "gpu", "--pci-device", "0000:01:00.0", "--pci-device", "0000:01:00.1"); err != nil {
		t.Fatal(err)
	}
	var body struct {
		PCIDevices []string `json:"pci_devices"`
	}
	if err := json.Unmarshal(req.Body, &body); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(body.PCIDevices, []string{"0000:01:00.0", "0000:01:00.1"}) {
		t.Errorf("pci_devices = %v (body %s)", body.PCIDevices, req.Body)
	}
}

func TestVMCreateRejectsBadInputBeforeRequest(t *testing.T) {
	server, req := startFabricServer(t, http.StatusCreated, `{}`)
	for _, args := range [][]string{
		{"vm", "create", "x", "--vcpus", "0"},
		{"vm", "create", "x", "--memory-mb", "10"},
		{"vm", "create", "x", "--disk-gb", "-1"},
	} {
		if _, err := runServiceCommand(t, server, args...); err == nil {
			t.Errorf("%v: expected an error", args)
		}
	}
	if req.Method != "" {
		t.Errorf("invalid input reached the server: %s %s", req.Method, req.Path)
	}
}

func TestVMActionAndNotFound(t *testing.T) {
	server, req := startFabricServer(t, http.StatusOK, `{"id":"vm-1","state":"paused","status":"paused"}`)
	out, err := runServiceCommand(t, server, "vm", "pause", "vm-1")
	if err != nil || !strings.Contains(out, "VM vm-1 is paused") {
		t.Fatalf("pause = %q, %v", out, err)
	}
	if req.Method != http.MethodPost || req.Path != "/api/v1/vms/vm-1/pause" {
		t.Errorf("request = %s %s", req.Method, req.Path)
	}

	missing, _ := startFabricServer(t, http.StatusNotFound, `{"error":"vm not found"}`)
	if _, err := runServiceCommand(t, missing, "vm", "stop", "vm-x"); err == nil || !strings.Contains(err.Error(), "vm not found") {
		t.Errorf("err = %v, want the server's reason", err)
	}
}

func TestVMMigratePrintsArchitectureWarning(t *testing.T) {
	server, req := startFabricServer(t, http.StatusOK, `{"id":"vm-1","state":"migrated","status":"migrated","node_id":"fab-b",
		"warnings":["target node fab-b is aarch64, source is x86_64"]}`)
	out, err := runServiceCommand(t, server, "vm", "migrate", "vm-1", "--to", "fab-b")
	if err != nil {
		t.Fatal(err)
	}
	if string(req.Body) != `{"target_node":"fab-b"}` {
		t.Errorf("body = %q", req.Body)
	}
	if !strings.Contains(out, "migrated to fab-b") || !strings.Contains(out, "warning: target node fab-b is aarch64") {
		t.Errorf("output = %q", out)
	}
	if _, err := runServiceCommand(t, server, "vm", "migrate", "vm-1"); err == nil || !strings.Contains(err.Error(), "--to") {
		t.Errorf("migrate without --to: %v", err)
	}
}

func TestVMMetricsNoSampleYet(t *testing.T) {
	server, _ := startFabricServer(t, http.StatusNoContent, ``)
	out, err := runServiceCommand(t, server, "vm", "metrics", "vm-1")
	if err != nil || !strings.Contains(out, "No metrics recorded for VM vm-1 yet") {
		t.Fatalf("metrics = %q, %v", out, err)
	}
}

func TestBackupListByVMAndRestore(t *testing.T) {
	server, req := startFabricServer(t, http.StatusOK, `{"backups":[{"id":"b-1","vm_id":"vm-1","vm_name":"web","organization_id":null,
		"node_id":"fab-a","size_bytes":1048576,"sha256":"ab","status":"completed","error":"","created_at":"2026-12-05T10:00:00Z","completed_at":"2026-12-05T10:01:00Z"}]}`)

	out, err := runServiceCommand(t, server, "backup", "list", "--vm", "vm-1")
	if err != nil {
		t.Fatal(err)
	}
	if req.Path != "/api/v1/vms/vm-1/backups" || req.Query != "limit=10000" {
		t.Errorf("request = %s?%s", req.Path, req.Query)
	}
	if !strings.Contains(out, "b-1") || !strings.Contains(out, "completed") || !strings.Contains(out, "1.0 MiB") || strings.Contains(out, "Warning") {
		t.Errorf("output = %q", out)
	}

	if _, err := runServiceCommand(t, server, "backup", "list"); err != nil || req.Path != "/api/v1/backups" {
		t.Errorf("unfiltered list path = %s, %v", req.Path, err)
	}

	full, _ := startFabricServer(t, http.StatusOK, `{"backups":[{"id":"b-1","status":"completed"}],"limit":10000,"truncated":true}`)
	out, err = runServiceCommand(t, full, "backup", "list")
	if err != nil || !strings.Contains(out, "Warning: more backups exist; only the newest 1 are listed") {
		t.Errorf("truncated list = %q, %v", out, err)
	}

	if _, err := runServiceCommand(t, server, "backup", "restore", "b-1"); err == nil || !strings.Contains(err.Error(), "--name") {
		t.Errorf("restore without --name: %v", err)
	}

	restore, rreq := startFabricServer(t, http.StatusConflict, `{"error":"backup lives on node fab-b"}`)
	if _, err := runServiceCommand(t, restore, "backup", "restore", "b-1", "--name", "copy"); err == nil || !strings.Contains(err.Error(), "backup lives on node fab-b") {
		t.Errorf("restore conflict: %v", err)
	}
	if rreq.Path != "/api/v1/backups/b-1/restore" || !bytes.Contains(rreq.Body, []byte(`"name":"copy"`)) || bytes.Contains(rreq.Body, []byte("node_id")) {
		t.Errorf("restore request = %s %q", rreq.Path, rreq.Body)
	}
	if _, err := runServiceCommand(t, restore, "backup", "restore", "b-1", "--name", "copy", "--node", "fab-c"); err == nil {
		t.Errorf("expected the conflict again")
	}
	if !bytes.Contains(rreq.Body, []byte(`"node_id":"fab-c"`)) {
		t.Errorf("--node not sent: %q", rreq.Body)
	}
}

func TestEveryCommandHasHelp(t *testing.T) {
	paths := commandPaths(NewRootCommand("test", "none", "never"), nil)
	if len(paths) < 40 {
		t.Fatalf("only %d commands found", len(paths))
	}
	for _, args := range paths {
		out, err := runRoot(t, "", append(args, "--help")...)
		if err != nil || !strings.Contains(out, "Usage:") {
			t.Errorf("%v --help: %v\n%s", args, err, out)
		}
	}
}

// commandPaths lists the argument path of every command below c.
func commandPaths(c *cobra.Command, prefix []string) [][]string {
	var out [][]string
	for _, sub := range c.Commands() {
		path := append(append([]string(nil), prefix...), sub.Name())
		out = append(out, path)
		out = append(out, commandPaths(sub, path)...)
	}
	return out
}

func TestImagesListsNodeImages(t *testing.T) {
	server, req := startFabricServer(t, http.StatusOK, `{"images":[{"name":"cirros.qcow2","size_bytes":21430272,"format":"qcow2"}]}`)
	client, err := api.NewClient(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	old := newImageService
	newImageService = func() (*service.ImageService, error) { return service.NewImageService(client), nil }
	t.Cleanup(func() { newImageService = old })

	out, err := runRoot(t, "", "images", "--node", "fab-b")
	if err != nil {
		t.Fatal(err)
	}
	if req.Path != "/api/images" || req.Query != "node_id=fab-b" {
		t.Errorf("request = %s?%s", req.Path, req.Query)
	}
	if !strings.Contains(out, "cirros.qcow2") || !strings.Contains(out, "qcow2") || !strings.Contains(out, "20.4 MiB") {
		t.Errorf("output = %q", out)
	}
}

func TestForbiddenMutationShowsServerReason(t *testing.T) {
	server, _ := startFabricServer(t, http.StatusForbidden, `{"error":"insufficient permissions: operator role required"}`)
	out, err := runServiceCommand(t, server, "vm", "start", "vm-1")
	if err == nil || !strings.Contains(err.Error(), "operator role required") {
		t.Fatalf("err = %v", err)
	}
	if strings.Contains(out, "Usage:") {
		t.Errorf("a server refusal must not print usage:\n%s", out)
	}
}
