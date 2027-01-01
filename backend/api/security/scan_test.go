package handlers

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

// TestStartScanRejectsBadRequests: a target that is not an existing server
// path, or a scan type the scanner lacks, is refused and records no scan.
func TestStartScanRejectsBadRequests(t *testing.T) {
	router := mux.NewRouter()
	NewSecurityHandlers(nil).RegisterRoutes(router)
	do := func(method, path, body string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest(method, path, strings.NewReader(body)))
		return rec
	}
	dir := t.TempDir()
	quoted, _ := json.Marshal(dir)

	for body, want := range map[string]string{
		`{"targets":["production-cluster"],"scan_types":["secrets"]}`: "not an absolute path",
		`{"targets":["/nonexistent-novacron-scan-target"]}`:           "not accessible",
		`{"targets":[` + string(quoted) + `,"/nonexistent-target"]}`:  "not accessible",
		`{"targets":[""]}`: "not an absolute path",
		`{"targets":[]}`:   "at least one target",
		`{}`:               "at least one target",
		`{"targets":[` + string(quoted) + `],"scan_types":["network"]}`: "unsupported scan type",
		`{"targets":[` + string(quoted) + `],"scan_types":["full"]}`:    "unsupported scan type",
	} {
		rec := do(http.MethodPost, "/api/security/scan", body)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), want) {
			t.Errorf("%s: %d %q, want 400 mentioning %q", body, rec.Code, rec.Body.String(), want)
		}
	}
	var vulnerabilities struct {
		Scans []json.RawMessage `json:"scans"`
	}
	rec := do(http.MethodGet, "/api/security/vulnerabilities", "")
	if err := json.Unmarshal(rec.Body.Bytes(), &vulnerabilities); err != nil || len(vulnerabilities.Scans) != 0 {
		t.Fatalf("refused scans were recorded: %s", rec.Body.String())
	}

	rec = do(http.MethodPost, "/api/security/scan", `{"targets":[`+string(quoted)+`],"scan_types":["Dependencies"]}`)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("valid scan: %d %s", rec.Code, rec.Body.String())
	}
	var listed struct {
		Scans []struct {
			Status    string   `json:"status"`
			Targets   []string `json:"targets"`
			ScanTypes []string `json:"scan_types"`
		} `json:"scans"`
	}
	for deadline := time.Now().Add(2 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		rec = do(http.MethodGet, "/api/security/vulnerabilities", "")
		if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if len(listed.Scans) == 1 && listed.Scans[0].Status == "completed" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("scan not completed: %s", rec.Body.String())
		}
	}
	if got := listed.Scans[0]; got.Targets[0] != dir || len(got.ScanTypes) != 1 || got.ScanTypes[0] != "dependencies" {
		t.Fatalf("scan record: %#v", got)
	}
}

// TestScanTargetReportsOnlyRequestedTypes: world-writable permissions are a
// filesystem finding, not part of a secrets scan.
func TestScanTargetReportsOnlyRequestedTypes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, ".env")
	if err := os.WriteFile(path, []byte("TOKEN=x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o666); err != nil {
		t.Fatal(err)
	}
	findings, err := scanTarget(dir, []ScanType{ScanTypeSecrets})
	if err != nil {
		t.Fatal(err)
	}
	if len(findings) != 1 || findings[0].Category != "secrets" {
		t.Fatalf("secrets scan findings: %#v", findings)
	}
	findings, err = scanTarget(dir, []ScanType{ScanTypeFilesystem})
	if err != nil {
		t.Fatal(err)
	}
	if len(findings) != 1 || findings[0].Title != "World-writable path detected" {
		t.Fatalf("filesystem scan findings: %#v", findings)
	}
}
