package graphql

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	corestorage "github.com/khryptorgraphics/novacron/backend/core/storage"
)

func newSecurityTestStore(t *testing.T) *corestorage.StorageManager {
	t.Helper()
	store, err := corestorage.NewStorageManager(corestorage.StorageManagerConfig{BasePath: t.TempDir()})
	if err != nil {
		t.Fatalf("create storage manager: %v", err)
	}
	return store
}

func postRaw(handler http.Handler, body []byte) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/graphql", bytes.NewReader(body)))
	return rec
}

func postEnvelope(t *testing.T, handler http.Handler, env requestEnvelope) *httptest.ResponseRecorder {
	t.Helper()
	raw, err := json.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	return postRaw(handler, raw)
}

func createEnvelope(name string, size interface{}) requestEnvelope {
	return requestEnvelope{
		Query:     "mutation CreateVolume($input: CreateVolumeInput!) { createVolume(input: $input) { id } }",
		Variables: map[string]interface{}{"input": map[string]interface{}{"name": name, "size": size, "tier": "HOT"}},
	}
}

func listEnvelope(pagination map[string]interface{}) requestEnvelope {
	return requestEnvelope{
		Query:     "query Volumes($pagination: PaginationInput) { volumes(pagination: $pagination) { id } }",
		Variables: map[string]interface{}{"pagination": pagination},
	}
}

// M5: volumes carry no organization, so every operation is admin-only; a
// non-admin caller can neither list, create, retier nor delete a volume.
func TestVolumeAPIIsAdminOnly(t *testing.T) {
	t.Parallel()
	store := newSecurityTestStore(t)
	resolver := NewResolverWithVolumeStore(store)

	admin := asRole("admin", NewVolumeHTTPHandler(resolver))
	rec := postEnvelope(t, admin, createEnvelope("admin-volume", 1))
	if rec.Code != http.StatusOK {
		t.Fatalf("admin create: %d %s", rec.Code, rec.Body)
	}
	vols, err := store.ListVolumes(t.Context())
	if err != nil || len(vols) != 1 {
		t.Fatalf("list after admin create: %v (%v)", vols, err)
	}
	adminVolumeID := vols[0].ID

	for _, role := range []string{"viewer", "user", "operator", ""} {
		handler := asRole(role, NewVolumeHTTPHandler(resolver))
		for name, env := range map[string]requestEnvelope{
			"list":   listEnvelope(nil),
			"create": createEnvelope("intruder-"+role, 1),
			"tier": {
				Query:     "mutation ChangeVolumeTier($id: ID!, $tier: StorageTier!) { changeVolumeTier(id: $id, tier: $tier) { id } }",
				Variables: map[string]interface{}{"id": "any", "tier": "COLD"},
			},
			"delete": {
				Query:     "mutation DeleteVolume($id: ID!) { deleteVolume(id: $id) }",
				Variables: map[string]interface{}{"id": adminVolumeID},
			},
		} {
			rec := postEnvelope(t, handler, env)
			if rec.Code != http.StatusForbidden || strings.Contains(rec.Body.String(), "admin-volume") {
				t.Fatalf("role %q %s: %d %s, want 403", role, name, rec.Code, rec.Body)
			}
		}
	}
	if vols, _ := store.ListVolumes(t.Context()); len(vols) != 1 {
		t.Fatalf("non-admin requests changed the store: %d volumes", len(vols))
	}
	if rec := postEnvelope(t, asRole("super-admin", NewVolumeHTTPHandler(resolver)), listEnvelope(nil)); rec.Code != http.StatusOK {
		t.Fatalf("super-admin list: %d %s", rec.Code, rec.Body)
	}
}

// M5: a huge page used to overflow page*pageSize into a negative slice index
// (panic -> 500); pages are now bounded and 1-based.
func TestVolumePaginationIsBounded(t *testing.T) {
	t.Parallel()
	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(newSecurityTestStore(t))))
	if rec := postEnvelope(t, handler, createEnvelope("v1", 1)); rec.Code != http.StatusOK {
		t.Fatalf("create: %d %s", rec.Code, rec.Body)
	}
	for _, p := range []map[string]interface{}{
		{"page": float64(1 << 62), "pageSize": 3},
		{"page": 0},
		{"page": -1},
		{"page": 1.5},
		{"page": 1, "pageSize": maxPageSize + 1},
		{"page": 1, "pageSize": 0},
		{"page": "1"},
	} {
		rec := postEnvelope(t, handler, listEnvelope(p))
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("pagination %v: %d %s, want 400", p, rec.Code, rec.Body)
		}
	}
	rec := postEnvelope(t, handler, listEnvelope(map[string]interface{}{"page": maxPage, "pageSize": maxPageSize}))
	var resp responseEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil || rec.Code != http.StatusOK {
		t.Fatalf("last allowed page: %d %s", rec.Code, rec.Body)
	}
	if vols, _ := resp.Data["volumes"].([]interface{}); len(vols) != 0 {
		t.Fatalf("page %d returned %v", maxPage, vols)
	}
}

func TestCreateVolumeSizeIsBounded(t *testing.T) {
	t.Parallel()
	store := newSecurityTestStore(t)
	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(store)))
	for _, size := range []interface{}{0, -1, 1.5, maxVolumeSizeGiB + 1, 1e18, "10"} {
		if rec := postEnvelope(t, handler, createEnvelope("big", size)); rec.Code != http.StatusBadRequest {
			t.Fatalf("size %v: %d %s, want 400", size, rec.Code, rec.Body)
		}
	}
	if rec := postEnvelope(t, handler, createEnvelope(strings.Repeat("n", maxVolumeNameLength+1), 1)); rec.Code != http.StatusBadRequest {
		t.Fatalf("long name: %d", rec.Code)
	}
	if vols, _ := store.ListVolumes(t.Context()); len(vols) != 0 {
		t.Fatalf("refused creates left %d volumes", len(vols))
	}
}

func TestVolumeRequestIsBounded(t *testing.T) {
	t.Parallel()
	handler := asRole("admin", NewVolumeHTTPHandler(NewResolverWithVolumeStore(newSecurityTestStore(t))))

	big := []byte(`{"query":"query Volumes { volumes { id } }","variables":{"pad":"` + strings.Repeat("x", maxRequestBytes) + `"}}`)
	if rec := postRaw(handler, big); rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized body: %d %s, want 413", rec.Code, rec.Body)
	}
	batch := []byte(`[{"query":"query Volumes { volumes { id } }"},{"query":"query Volumes { volumes { id } }"}]`)
	if rec := postRaw(handler, batch); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "batched") {
		t.Fatalf("batch: %d %s, want 400", rec.Code, rec.Body)
	}
	deep := "query Volumes { volumes " + strings.Repeat("{ a ", maxSelectionDepth) + strings.Repeat("} ", maxSelectionDepth) + "}"
	if rec := postEnvelope(t, handler, requestEnvelope{Query: deep}); rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "depth") {
		t.Fatalf("deep query: %d %s, want 400", rec.Code, rec.Body)
	}
	long := "query Volumes { volumes { id } } #" + strings.Repeat("c", maxQueryBytes)
	if rec := postEnvelope(t, handler, requestEnvelope{Query: long}); rec.Code != http.StatusBadRequest {
		t.Fatalf("long query: %d %s, want 400", rec.Code, rec.Body)
	}
	// Braces inside strings and comments do not count as nesting.
	if d := selectionDepth("query { a(s: \"{{{{\") # {{{{\n }"); d != 1 {
		t.Fatalf("selectionDepth = %d, want 1", d)
	}
}
