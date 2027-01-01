package graphql

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	corestorage "github.com/khryptorgraphics/novacron/backend/core/storage"
)

func TestNewVolumeHTTPHandlerSupportsVolumeLifecycle(t *testing.T) {
	t.Parallel()

	store, err := corestorage.NewStorageManager(corestorage.StorageManagerConfig{
		BasePath: t.TempDir(),
	})
	if err != nil {
		t.Fatalf("create storage manager: %v", err)
	}

	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(store)))

	createBody := requestEnvelope{
		Query: "mutation CreateVolume($input: CreateVolumeInput!) { createVolume(input: $input) { id name size tier } }",
		Variables: map[string]interface{}{
			"input": map[string]interface{}{
				"name": "phase3-volume",
				"size": 8,
				"tier": "HOT",
			},
		},
	}

	createReq := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, createBody))
	createRec := httptest.NewRecorder()
	handler.ServeHTTP(createRec, createReq)

	if createRec.Code != http.StatusOK {
		t.Fatalf("expected create volume 200, got %d (%s)", createRec.Code, createRec.Body.String())
	}

	var createResp responseEnvelope
	if err := json.NewDecoder(createRec.Body).Decode(&createResp); err != nil {
		t.Fatalf("decode create response: %v", err)
	}

	created, ok := createResp.Data["createVolume"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected createVolume object, got %#v", createResp.Data["createVolume"])
	}

	createdID, ok := created["id"].(string)
	if !ok || createdID == "" {
		t.Fatalf("expected created volume id, got %#v", created["id"])
	}

	listBody := requestEnvelope{
		Query: "query Volumes { volumes { id name tier } }",
	}

	listReq := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, listBody))
	listRec := httptest.NewRecorder()
	handler.ServeHTTP(listRec, listReq)

	if listRec.Code != http.StatusOK {
		t.Fatalf("expected list volumes 200, got %d (%s)", listRec.Code, listRec.Body.String())
	}

	var listResp responseEnvelope
	if err := json.NewDecoder(listRec.Body).Decode(&listResp); err != nil {
		t.Fatalf("decode list response: %v", err)
	}

	volumes, ok := listResp.Data["volumes"].([]interface{})
	if !ok || len(volumes) != 1 {
		t.Fatalf("expected one listed volume, got %#v", listResp.Data["volumes"])
	}

	volumeEntry, ok := volumes[0].(map[string]interface{})
	if !ok || volumeEntry["id"] != createdID {
		t.Fatalf("expected listed volume %s, got %#v", createdID, volumes[0])
	}

	changeBody := requestEnvelope{
		Query: "mutation ChangeVolumeTier($id: ID!, $tier: StorageTier!) { changeVolumeTier(id: $id, tier: $tier) { id tier } }",
		Variables: map[string]interface{}{
			"id":   createdID,
			"tier": "COLD",
		},
	}

	changeReq := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, changeBody))
	changeRec := httptest.NewRecorder()
	handler.ServeHTTP(changeRec, changeReq)

	if changeRec.Code != http.StatusOK {
		t.Fatalf("expected change volume tier 200, got %d (%s)", changeRec.Code, changeRec.Body.String())
	}

	var changeResp responseEnvelope
	if err := json.NewDecoder(changeRec.Body).Decode(&changeResp); err != nil {
		t.Fatalf("decode change response: %v", err)
	}

	updated, ok := changeResp.Data["changeVolumeTier"].(map[string]interface{})
	if !ok || updated["tier"] != "COLD" {
		t.Fatalf("expected changeVolumeTier tier COLD, got %#v", changeResp.Data["changeVolumeTier"])
	}
}

func TestVolumeListHonorsOptionalPagination(t *testing.T) {
	t.Parallel()

	store, err := corestorage.NewStorageManager(corestorage.StorageManagerConfig{
		BasePath: t.TempDir(),
	})
	if err != nil {
		t.Fatalf("create storage manager: %v", err)
	}

	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(store)))
	createBody := requestEnvelope{
		Query: "mutation CreateVolume($input: CreateVolumeInput!) { createVolume(input: $input) { id } }",
		Variables: map[string]interface{}{
			"input": map[string]interface{}{
				"name": "paged-volume",
				"size": 4,
				"tier": "HOT",
			},
		},
	}
	createReq := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, createBody))
	createRec := httptest.NewRecorder()
	handler.ServeHTTP(createRec, createReq)
	if createRec.Code != http.StatusOK {
		t.Fatalf("expected create volume 200, got %d (%s)", createRec.Code, createRec.Body.String())
	}

	for _, variables := range []map[string]interface{}{
		{"pagination": map[string]interface{}{}},
		{"pagination": map[string]interface{}{"page": 1}},
		{"pagination": map[string]interface{}{"page": 1, "pageSize": 10}},
	} {
		listBody := requestEnvelope{
			Query:     "query Volumes($pagination: PaginationInput) { volumes(pagination: $pagination) { id } }",
			Variables: variables,
		}
		listReq := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, listBody))
		listRec := httptest.NewRecorder()
		handler.ServeHTTP(listRec, listReq)
		if listRec.Code != http.StatusOK {
			t.Fatalf("pagination %#v: expected 200, got %d (%s)", variables, listRec.Code, listRec.Body.String())
		}
		var listResp responseEnvelope
		if err := json.NewDecoder(listRec.Body).Decode(&listResp); err != nil {
			t.Fatalf("decode list response: %v", err)
		}
		volumes, ok := listResp.Data["volumes"].([]interface{})
		if !ok || len(volumes) != 1 {
			t.Fatalf("pagination %#v: expected one volume, got %#v", variables, listResp.Data["volumes"])
		}
	}
}

func TestDeleteVolumeRemovesVolumeAndFiles(t *testing.T) {
	t.Parallel()

	dir := t.TempDir()
	store, err := corestorage.NewStorageManager(corestorage.StorageManagerConfig{BasePath: dir})
	if err != nil {
		t.Fatalf("create storage manager: %v", err)
	}
	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(store)))

	rec := postEnvelope(t, handler, createEnvelope("doomed", 1))
	var created struct {
		Data struct {
			CreateVolume StorageVolume `json:"createVolume"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &created); err != nil || created.Data.CreateVolume.ID == "" {
		t.Fatalf("create: %d %s", rec.Code, rec.Body)
	}
	id := created.Data.CreateVolume.ID
	deleteBody := requestEnvelope{
		Query:     "mutation DeleteVolume($id: ID!) { deleteVolume(id: $id) }",
		Variables: map[string]interface{}{"id": id},
	}

	rec = postEnvelope(t, handler, deleteBody)
	var deleted responseEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &deleted); err != nil || rec.Code != http.StatusOK || deleted.Data["deleteVolume"] != id {
		t.Fatalf("delete: %d %s", rec.Code, rec.Body)
	}
	// Gone from the very next list, and from disk.
	if vols, _ := store.ListVolumes(t.Context()); len(vols) != 0 {
		t.Fatalf("deleted volume still listed: %+v", vols)
	}
	if left, err := os.ReadDir(dir); err != nil || len(left) != 0 {
		t.Fatalf("files left after delete: %v (%v)", left, err)
	}

	// Unknown id (here: already deleted).
	if rec := postEnvelope(t, handler, deleteBody); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "not found") {
		t.Fatalf("delete unknown: %d %s, want 400 not found", rec.Code, rec.Body)
	}
}

func TestCreateVolumeRefusesVMAttachment(t *testing.T) {
	t.Parallel()

	store := newSecurityTestStore(t)
	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(store)))
	env := createEnvelope("attached", 1)
	env.Variables["input"].(map[string]interface{})["vmId"] = "vm-42"

	if rec := postEnvelope(t, handler, env); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "vmId is not supported") {
		t.Fatalf("create with vmId: %d %s, want 400", rec.Code, rec.Body)
	}
	if vols, _ := store.ListVolumes(t.Context()); len(vols) != 0 {
		t.Fatalf("refused create left %d volumes", len(vols))
	}
}

func TestNewVolumeHTTPHandlerRejectsUnsupportedOperations(t *testing.T) {
	t.Parallel()

	handler := asRole("admin", NewVolumeHTTPHandler(NewResolver()))

	body := requestEnvelope{
		Query: "query Unsupported { vm(id: \"1\") { id } }",
	}

	req := httptest.NewRequest(http.MethodPost, "/graphql", marshalEnvelope(t, body))
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for unsupported operation, got %d", rec.Code)
	}

	var resp responseEnvelope
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode unsupported response: %v", err)
	}
	if len(resp.Errors) == 0 {
		t.Fatalf("expected graphql errors, got %#v", resp)
	}
}

func TestVolumeSchemaSnapshotDocumentsReleaseContract(t *testing.T) {
	t.Parallel()

	schemaPath := filepath.Join("schema.volume.graphql")
	raw, err := os.ReadFile(schemaPath)
	if err != nil {
		t.Fatalf("read volume schema snapshot: %v", err)
	}

	schema := string(raw)
	for _, expected := range []string{
		"type Query",
		"type Mutation",
		"volumes(",
		"createVolume(",
		"changeVolumeTier(",
		"deleteVolume(",
		"enum StorageTier",
	} {
		if !strings.Contains(schema, expected) {
			t.Fatalf("expected schema snapshot to contain %q", expected)
		}
	}
}

func marshalEnvelope(t *testing.T, payload requestEnvelope) *bytes.Reader {
	t.Helper()

	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal request envelope: %v", err)
	}
	return bytes.NewReader(raw)
}

// asRole stands in for the server's auth middleware: it puts the role claim
// on every request's context.
func asRole(role string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), "role", role)))
	})
}
