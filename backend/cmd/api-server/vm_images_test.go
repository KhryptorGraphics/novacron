package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// imageFixture lays out <root>/vms (the VM base) and <root>/images with one
// qcow2 image, one raw image, a directory, a symlink pointing outside the
// directory and a file outside it (standing in for another tenant's disk).
func imageFixture(t *testing.T) (vmBase, images, outside string) {
	t.Helper()
	root := t.TempDir()
	vmBase = filepath.Join(root, "vms")
	images = filepath.Join(root, "images")
	for _, d := range []string{vmBase, images, filepath.Join(images, "adir")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	outside = filepath.Join(vmBase, "other-tenant-disk.qcow2")
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(os.WriteFile(outside, append([]byte{'Q', 'F', 'I', 0xfb}, make([]byte, 60)...), 0o600))
	must(os.WriteFile(filepath.Join(images, "cirros.qcow2"), append([]byte{'Q', 'F', 'I', 0xfb}, make([]byte, 60)...), 0o644))
	must(os.WriteFile(filepath.Join(images, "plain.img"), make([]byte, 512), 0o644))
	must(os.Symlink(outside, filepath.Join(images, "link.qcow2")))
	return vmBase, images, outside
}

// TestResolveImageFileRefusesEverythingButAFileInTheImagesDir: traversal,
// absolute paths, QEMU protocol strings, a symlink leaving the directory, a
// directory and a missing name are all refused; a valid name resolves to the
// absolute path of the file in the images directory.
func TestResolveImageFileRefusesEverythingButAFileInTheImagesDir(t *testing.T) {
	vmBase, images, outside := imageFixture(t)
	for _, bad := range []string{
		"../vms/other-tenant-disk.qcow2", outside, "/etc/passwd",
		`json:{"file.driver":"file","file.filename":"/etc/shadow"}`, "nbd:127.0.0.1:10809", "ssh://host/disk",
		"link.qcow2", "adir", "missing.qcow2", ".hidden", "a/b", "..",
	} {
		if _, err := resolveImageFile(vmBase, bad); !errors.Is(err, errInvalidImage) {
			t.Errorf("resolveImageFile(%q) err = %v, want errInvalidImage", bad, err)
		}
	}
	got, err := resolveImageFile(vmBase, "cirros.qcow2")
	if err != nil || got != filepath.Join(images, "cirros.qcow2") || !filepath.IsAbs(got) {
		t.Fatalf("valid name resolved to %q, %v", got, err)
	}

	spec := clusterCreateSpec{Name: "vm", Image: " cirros.qcow2 "}
	if err := resolveSpecImage(vmBase, &spec); err != nil || spec.TrustedImagePath != got {
		t.Fatalf("resolveSpecImage: path %q err %v, want %q", spec.TrustedImagePath, err, got)
	}
	blank := clusterCreateSpec{Name: "vm"}
	if err := resolveSpecImage(vmBase, &blank); err != nil || blank.TrustedImagePath != "" {
		t.Fatalf("empty image must stay a blank disk: %q %v", blank.TrustedImagePath, err)
	}
}

// TestTrustedImagePathIsNotSettableFromJSON: neither a client nor a peer can
// smuggle a disk source past the name check through the wire format.
func TestTrustedImagePathIsNotSettableFromJSON(t *testing.T) {
	var spec clusterCreateSpec
	body := `{"name":"x","TrustedImagePath":"/etc/passwd","trusted_image_path":"/etc/passwd","trustedImagePath":"/etc/passwd"}`
	if err := json.Unmarshal([]byte(body), &spec); err != nil {
		t.Fatal(err)
	}
	if spec.TrustedImagePath != "" {
		t.Fatalf("TrustedImagePath decoded from JSON: %q", spec.TrustedImagePath)
	}
	out, _ := json.Marshal(clusterCreateSpec{Name: "x", TrustedImagePath: "/srv/backup.qcow2"})
	if strings.Contains(string(out), "backup.qcow2") {
		t.Fatalf("TrustedImagePath leaked onto the wire: %s", out)
	}
}

// TestCreateVMLocalRefusesUnresolvedImage: a spec carrying an image name that
// no node resolved never reaches the manager or the database.
func TestCreateVMLocalRefusesUnresolvedImage(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, _, err := createVMLocal(context.Background(), db, nil, clusterCreateSpec{Name: "x", Image: "/var/lib/novacron/vms/victim/disk.qcow2"}); !errors.Is(err, errInvalidImage) {
		t.Fatalf("err = %v, want errInvalidImage", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestCreateRoutesRefuseHostImagePaths: POST /vms and the peer create RPC
// answer 400 for an image that is not a file in the node's images directory,
// before any VM, disk or row is created.
func TestCreateRoutesRefuseHostImagePaths(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", "test-fabric-secret-0123456789abcdef")
	vmBase, _, outside := imageFixture(t)
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	root := mux.NewRouter()
	api := root.PathPrefix("/api").Subrouter()
	api.HandleFunc("/vms", clusteredCreateHandler(db, mgr, vmBase)).Methods(http.MethodPost)
	registerClusterRoutes(root, api, db, mgr, vmBase)

	for _, image := range []string{outside, "../vms/other-tenant-disk.qcow2", `json:{"file.filename":"/etc/shadow"}`, "nbd:127.0.0.1:10809", "link.qcow2", "adir"} {
		body, _ := json.Marshal(map[string]interface{}{"name": "evil", "image": image, "node_id": selfNodeID(), "memory_mb": 128})
		rec := httptest.NewRecorder()
		root.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/vms", bytes.NewReader(body)))
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), errInvalidImage.Error()) {
			t.Fatalf("POST /api/vms image=%q: %d %s, want 400", image, rec.Code, rec.Body.String())
		}
		req := httptest.NewRequest(http.MethodPost, "/internal/vms/create", bytes.NewReader(body))
		req.Header.Set("X-Migration-Secret", "test-fabric-secret-0123456789abcdef")
		rec = httptest.NewRecorder()
		root.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), errInvalidImage.Error()) {
			t.Fatalf("POST /internal/vms/create image=%q: %d %s, want 400", image, rec.Code, rec.Body.String())
		}
	}
	if n := len(mgr.ListVMs()); n != 0 {
		t.Fatalf("a refused image created %d VM(s)", n)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("a refused image touched the database: %v", err)
	}
}

// TestImagesRouteListsLocalAndPeerImages: GET /images lists this node's
// image directory (regular files with valid names only, with format), asks a
// registered peer over /internal/images with that peer's credential, and
// answers 404 for a node that is not registered without dialing anything.
func TestImagesRouteListsLocalAndPeerImages(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", "test-fabric-secret-0123456789abcdef")
	t.Setenv("NOVACRON_NODE_ID", "node-self")
	vmBase, _, _ := imageFixture(t)
	mgr := newStubVMManager(t)
	defer mgr.Stop()

	var peerHits atomic.Int32
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		peerHits.Add(1)
		if r.URL.Path != "/internal/images" || r.Header.Get("X-Migration-Secret") != "test-fabric-secret-0123456789abcdef" {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		_, _ = w.Write([]byte(`{"node_id":"peer-b","images":[{"name":"debian.qcow2","size_bytes":1024,"format":"qcow2"}]}`))
	}))
	defer peer.Close()
	mgr.RegisterMigrationPeer("peer-b", strings.TrimPrefix(peer.URL, "http://"))

	root := mux.NewRouter()
	api := root.PathPrefix("/api").Subrouter()
	registerImageRoutes(root, api, mgr, vmBase)
	get := func(path string) (int, map[string]interface{}) {
		rec := httptest.NewRecorder()
		root.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		var out map[string]interface{}
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		return rec.Code, out
	}

	code, out := get("/api/images")
	images, _ := out["images"].([]interface{})
	if code != http.StatusOK || len(images) != 2 {
		t.Fatalf("local images: %d %v, want 2 files (no dir, no symlink)", code, out)
	}
	first := images[0].(map[string]interface{})
	second := images[1].(map[string]interface{})
	if first["name"] != "cirros.qcow2" || first["format"] != "qcow2" || second["name"] != "plain.img" || second["format"] != "raw" || second["size_bytes"].(float64) != 512 {
		t.Fatalf("local images listed wrongly: %v", images)
	}

	code, out = get("/api/images?node_id=peer-b")
	images, _ = out["images"].([]interface{})
	if code != http.StatusOK || len(images) != 1 || images[0].(map[string]interface{})["name"] != "debian.qcow2" {
		t.Fatalf("peer images: %d %v", code, out)
	}

	hitsBefore := peerHits.Load()
	if code, _ := get("/api/images?node_id=ghost"); code != http.StatusNotFound {
		t.Fatalf("unregistered node: %d, want 404", code)
	}
	if peerHits.Load() != hitsBefore {
		t.Fatal("an unregistered node id caused a peer request")
	}

	// The peer RPC itself is secret-gated.
	rec := httptest.NewRecorder()
	root.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/internal/images", nil))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("/internal/images without the secret: %d, want 403", rec.Code)
	}
}
