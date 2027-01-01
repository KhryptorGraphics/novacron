package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

type vulnerabilityBody struct {
	Vulnerabilities []SecurityFinding `json:"vulnerabilities"`
	Summary         map[string]int    `json:"summary"`
	Scans           []scanRecord      `json:"scans"`
}

// scanAndWait runs a scan of dir and returns once its outcome is stored.
func scanAndWait(t *testing.T, do func(method, path, body string) *httptest.ResponseRecorder, dir string) {
	t.Helper()
	var started struct {
		ScanID string `json:"scan_id"`
	}
	decodeBody(t, do(http.MethodPost, "/api/security/scan", `{"targets":["`+dir+`"]}`), http.StatusAccepted, &started)
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		var record scanRecord
		decodeBody(t, do(http.MethodGet, "/api/security/scan/"+started.ScanID, ""), http.StatusOK, &record)
		if record.Status == "completed" {
			return
		}
		if record.Status != "started" || time.Now().After(deadline) {
			t.Fatalf("scan %s: %#v", started.ScanID, record)
		}
	}
}

// TestScanHistoryPersistsAcrossRestart: a fresh process lists the scans and
// rates the same compliance score; a clean rescan clears the finding from the
// posture while history keeps both scans.
func TestScanHistoryPersistsAcrossRestart(t *testing.T) {
	db, _ := openSecurityTestDB(t, "scans")
	adminID := insertTestUser(t, db, "root", "admin")
	dir := t.TempDir()
	key := filepath.Join(dir, "id_rsa")
	if err := os.WriteFile(key, []byte("k"), 0o600); err != nil {
		t.Fatal(err)
	}
	posture := func(do func(method, path, body string) *httptest.ResponseRecorder) (vulnerabilityBody, int) {
		t.Helper()
		var body vulnerabilityBody
		decodeBody(t, do(http.MethodGet, "/api/security/vulnerabilities", ""), http.StatusOK, &body)
		var compliance struct {
			Score int `json:"score"`
		}
		decodeBody(t, do(http.MethodGet, "/api/security/compliance", ""), http.StatusOK, &compliance)
		return body, compliance.Score
	}

	first := securityServer(db, adminID)
	scanAndWait(t, first, dir)
	before, scoreBefore := posture(first)
	if len(before.Vulnerabilities) != 1 || before.Summary["critical"] != 1 || scoreBefore >= 100 {
		t.Fatalf("first scan: %#v, score %d", before.Summary, scoreBefore)
	}

	restarted := securityServer(db, adminID)
	after, scoreAfter := posture(restarted)
	if len(after.Scans) != 1 || len(after.Vulnerabilities) != 1 || after.Vulnerabilities[0].Target != key || scoreAfter != scoreBefore {
		t.Fatalf("after restart: %d scans, %#v, score %d (was %d)", len(after.Scans), after.Vulnerabilities, scoreAfter, scoreBefore)
	}

	if err := os.Remove(key); err != nil {
		t.Fatal(err)
	}
	scanAndWait(t, restarted, dir)
	fixed, score := posture(restarted)
	if len(fixed.Scans) != 2 || len(fixed.Vulnerabilities) != 0 || fixed.Summary["total"] != 0 || score != 100 {
		t.Fatalf("after fixing: %d scans, %#v, score %d", len(fixed.Scans), fixed.Vulnerabilities, score)
	}
	var threats struct {
		Count int `json:"count"`
	}
	decodeBody(t, restarted(http.MethodGet, "/api/security/threats", ""), http.StatusOK, &threats)
	if threats.Count != 0 {
		t.Fatalf("%d threats after fixing", threats.Count)
	}
}

// TestFailInterruptedScans: a scan a previous process left running is failed
// at startup; other nodes' scans are neither touched nor shown.
func TestFailInterruptedScans(t *testing.T) {
	db, _ := openSecurityTestDB(t, "interrupted")
	for _, node := range []string{"node-a", "node-b"} {
		if _, err := db.Exec(`INSERT INTO security_scans (id, node_id, status, targets, scan_types, started_at)
			VALUES ($1, $1, 'started', '["/srv"]', '["secrets"]', NOW())`, node); err != nil {
			t.Fatal(err)
		}
	}
	failed, err := NewSecurityHandlers(nil).WithScanHistory(db, "node-a").FailInterruptedScans(context.Background())
	if err != nil || failed != 1 {
		t.Fatalf("failed %d, err %v", failed, err)
	}
	do := securityServer(db, insertTestUser(t, db, "root", "admin"))
	var record scanRecord
	decodeBody(t, do(http.MethodGet, "/api/security/scan/node-a", ""), http.StatusOK, &record)
	if record.Status != "failed" || !strings.Contains(record.Error, "interrupted") || record.CompletedAt == nil {
		t.Fatalf("interrupted scan: %#v", record)
	}
	if rec := do(http.MethodGet, "/api/security/scan/node-b", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("another node's scan: %d %s", rec.Code, rec.Body.String())
	}
	var other string
	if err := db.QueryRow(`SELECT status FROM security_scans WHERE id = 'node-b'`).Scan(&other); err != nil || other != "started" {
		t.Fatalf("another node's scan status %q, err %v", other, err)
	}
}

// TestCurrentPostureDropsReplacedFindings: a newer scan of a target replaces
// the findings of the types it covers; overlapping targets list a finding once.
func TestCurrentPostureDropsReplacedFindings(t *testing.T) {
	finding := func(category, path string) SecurityFinding {
		return SecurityFinding{Category: category, Target: path, Title: category}
	}
	record := func(id, target string, types []ScanType, findings ...SecurityFinding) *scanRecord {
		return &scanRecord{ScanID: id, Status: "completed", Targets: []string{target}, ScanTypes: types,
			Results: &ScanResults{Findings: findings}}
	}
	secrets := []ScanType{ScanTypeSecrets}
	records := []*scanRecord{ // newest first
		record("subdirectory", "/srv/app", []ScanType{ScanTypeFilesystem}, finding("filesystem", "/srv/app/open")),
		record("data-rescan", "/data", secrets),
		record("rescan", "/srv", secrets),
		record("first", "/srv", []ScanType{ScanTypeSecrets, ScanTypeFilesystem},
			finding("secrets", "/srv/id_rsa"), finding("filesystem", "/srv/app/open"), finding("filesystem", "/srv/tmp")),
		// An unreadable path is a filesystem finding even in a secrets scan.
		record("data", "/data", secrets, finding("filesystem", "/data/locked")),
	}

	got := map[string][]string{}
	for _, current := range currentPosture(records) {
		for _, f := range current.Results.Findings {
			got[current.ScanID] = append(got[current.ScanID], f.Target)
		}
	}
	want := map[string][]string{"subdirectory": {"/srv/app/open"}, "first": {"/srv/tmp"}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("current findings %v, want %v", got, want)
	}
	if len(records[3].Results.Findings) != 3 {
		t.Fatal("currentPosture changed a stored record")
	}
}
