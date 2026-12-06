//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

// VM boot images.
//
// A client never names a host path for a guest disk. The public "image" value
// (POST /vms, the /internal/vms/create dispatch, marketplace orders) is the
// bare file name of an image an operator placed in the node's images
// directory, <vm base>/../images (the KVM driver's image cache). The node that
// builds the disk resolves the name there and refuses anything that is not a
// regular file in that directory: before this rule any logged-in user could
// make another tenant's disk, a host file, or a QEMU protocol string
// ("json:", "nbd:", "ssh:") the source of their guest disk.
//
// Server code that already holds a trusted path (backup restores) sets
// clusterCreateSpec.TrustedImagePath, which JSON can never fill.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/gorilla/mux"
	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// errInvalidImage is the 400 answer for an image value that is not the name
// of a regular file in the node's images directory.
var errInvalidImage = errors.New("image must be the name of a file in the node's image directory")

var imageNamePattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

// validImageName reports whether name has the shape of an image file name:
// no separators, no "..", no protocol prefix.
func validImageName(name string) bool {
	return imageNamePattern.MatchString(name) && !strings.Contains(name, "..")
}

// imagesDir is the node's boot image directory for a VM base path (the KVM
// driver's imageCacheDir).
func imagesDir(vmBase string) string {
	return filepath.Join(filepath.Dir(filepath.Clean(vmBase)), "images")
}

// resolveImageFile maps an image name to the absolute path of a regular file
// in the images directory of vmBase, or errInvalidImage.
func resolveImageFile(vmBase, name string) (string, error) {
	if !validImageName(name) {
		return "", errInvalidImage
	}
	dir, err := filepath.Abs(imagesDir(vmBase))
	if err != nil {
		return "", errInvalidImage
	}
	path, err := safeJoin(dir, name)
	if err != nil {
		return "", errInvalidImage
	}
	fi, err := os.Lstat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return "", errInvalidImage
	}
	return path, nil
}

// resolveSpecImage resolves spec.Image on the node that builds the disk and
// stores the result as the trusted disk source. A spec that already carries a
// server-set TrustedImagePath, or no image (a blank disk), is left as is.
func resolveSpecImage(vmBase string, spec *clusterCreateSpec) error {
	spec.Image = strings.TrimSpace(spec.Image)
	if spec.TrustedImagePath != "" || spec.Image == "" {
		return nil
	}
	path, err := resolveImageFile(vmBase, spec.Image)
	if err != nil {
		return err
	}
	spec.TrustedImagePath = path
	return nil
}

// imageInfo is one entry of GET /images.
type imageInfo struct {
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	Format    string `json:"format"`
}

// qcow2Magic opens every qcow2 file ("QFI\xfb").
var qcow2Magic = []byte{'Q', 'F', 'I', 0xfb}

// imageFormat reads the file's first bytes: qcow2 by its magic, else raw.
func imageFormat(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return "unknown"
	}
	defer f.Close()
	head := make([]byte, len(qcow2Magic))
	if _, err := io.ReadFull(f, head); err != nil {
		return "raw"
	}
	if bytes.Equal(head, qcow2Magic) {
		return "qcow2"
	}
	return "raw"
}

// listLocalImages lists the regular files with valid image names in this
// node's images directory, sorted by name. A missing directory is an empty
// list (no image placed yet).
func listLocalImages(vmBase string) ([]imageInfo, error) {
	entries, err := os.ReadDir(imagesDir(vmBase))
	if errors.Is(err, os.ErrNotExist) {
		return []imageInfo{}, nil
	}
	if err != nil {
		return nil, err
	}
	out := make([]imageInfo, 0, len(entries))
	for _, e := range entries {
		if !e.Type().IsRegular() || !validImageName(e.Name()) {
			continue
		}
		fi, err := e.Info()
		if err != nil {
			continue
		}
		path := filepath.Join(imagesDir(vmBase), e.Name())
		out = append(out, imageInfo{Name: e.Name(), SizeBytes: fi.Size(), Format: imageFormat(path)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// fetchPeerImages asks the registered peer nodeID for its image list over the
// secret-gated /internal/images RPC.
func fetchPeerImages(ctx context.Context, peers map[string]string, nodeID string) ([]imageInfo, error) {
	addr := peers[nodeID]
	if registered, ok := registeredPeerAt(peers, addr); !ok || registered == "" {
		return nil, fmt.Errorf("%w: %s", errUnregisteredPeerAddr, addr)
	}
	secret, ok := nodeCredential(nodeID)
	if !ok {
		return nil, fmt.Errorf("no credential configured for node %s", nodeID)
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, netutil.PeerURL(addr, "/internal/images"), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("X-Migration-Secret", secret)
	resp, err := netutil.PeerHTTPClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("images RPC %s: %s", nodeID, resp.Status)
	}
	var body struct {
		Images []imageInfo `json:"images"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&body); err != nil {
		return nil, err
	}
	if body.Images == nil {
		body.Images = []imageInfo{}
	}
	return body.Images, nil
}

// registerImageRoutes wires GET /images (any authenticated user; ?node_id=
// selects a registered peer, default this node) on the authed router and the
// node-to-node GET /internal/images on the root router.
func registerImageRoutes(root, apiRouter *mux.Router, vmManager *core_vm.VMManager, vmBase string) {
	apiRouter.HandleFunc("/images", func(w http.ResponseWriter, r *http.Request) {
		nodeID := strings.TrimSpace(r.URL.Query().Get("node_id"))
		if nodeID == "" || nodeID == selfNodeID() {
			images, err := listLocalImages(vmBase)
			if err != nil {
				writeInternalError(w, "image directory could not be read", err)
				return
			}
			writeJSON(w, http.StatusOK, map[string]interface{}{"node_id": selfNodeID(), "images": images})
			return
		}
		var peers map[string]string
		if vmManager != nil {
			peers = vmManager.MigrationPeers()
		}
		if _, known := peers[nodeID]; !known {
			writeJSONError(w, http.StatusNotFound, "node not found")
			return
		}
		images, err := fetchPeerImages(r.Context(), peers, nodeID)
		if err != nil {
			log.Printf("images: listing node %s failed: %s", logSafe(nodeID), logSafe(err.Error()))
			writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("node %s did not answer its image list", nodeID))
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"node_id": nodeID, "images": images})
	}).Methods(http.MethodGet)

	root.HandleFunc("/internal/images", func(w http.ResponseWriter, r *http.Request) {
		if !internalSecretOK(r) {
			writeJSONError(w, http.StatusForbidden, "forbidden")
			return
		}
		images, err := listLocalImages(vmBase)
		if err != nil {
			writeInternalError(w, "image directory could not be read", err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{"node_id": selfNodeID(), "images": images})
	}).Methods(http.MethodGet)
}
