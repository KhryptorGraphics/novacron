package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
)

type vmListBody struct {
	VMs     []vmListItem `json:"vms"`
	Limit   int          `json:"limit"`
	Offset  int          `json:"offset"`
	HasMore bool         `json:"has_more"`
}

func vmListRequest(target, role, org string) *http.Request {
	req := httptest.NewRequest(http.MethodGet, target, nil)
	ctx := context.WithValue(req.Context(), "role", role)
	if org != "" {
		ctx = context.WithValue(ctx, "organization_id", org)
	}
	return req.WithContext(ctx)
}

func vmListRows(n int) *sqlmock.Rows {
	rows := sqlmock.NewRows([]string{"id", "name", "state", "node_id", "organization_id", "cpu_cores", "memory_mb", "disk_gb", "created_at", "updated_at"})
	now := time.Now().UTC()
	for i := range n {
		rows.AddRow(fmt.Sprintf("vm-%d", i), fmt.Sprintf("vm %d", i), "stopped", "node-a", "11111111-1111-1111-1111-111111111111", 1, 512, 10, now, now)
	}
	return rows
}

// A tenant page asks for limit+1 rows of the caller's organization at the
// requested offset; the extra row only sets has_more, it is never returned.
func TestListVMsPagesTenantList(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	const org = "11111111-1111-1111-1111-111111111111"

	mock.ExpectQuery(regexp.QuoteMeta(sqlListVMsOrg)).WithArgs(org, 3, 6).WillReturnRows(vmListRows(3))
	rec := httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest("/vms?limit=2&offset=6", "user", org))
	if rec.Code != http.StatusOK {
		t.Fatalf("want 200, got %d (%s)", rec.Code, rec.Body.String())
	}
	var body vmListBody
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if len(body.VMs) != 2 || body.VMs[1].ID != "vm-1" || !body.HasMore || body.Limit != 2 || body.Offset != 6 {
		t.Fatalf("page: got %d vms, limit=%d offset=%d has_more=%v", len(body.VMs), body.Limit, body.Offset, body.HasMore)
	}

	// The last page: fewer rows than limit+1 means no further page.
	mock.ExpectQuery(regexp.QuoteMeta(sqlListVMsOrg)).WithArgs(org, 3, 8).WillReturnRows(vmListRows(1))
	rec = httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest("/vms?limit=2&offset=8", "user", org))
	body = vmListBody{}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if len(body.VMs) != 1 || body.HasMore {
		t.Fatalf("last page: got %d vms, has_more=%v", len(body.VMs), body.HasMore)
	}

	// A claim-less caller pages the unattributed rows, never another org's.
	mock.ExpectQuery(regexp.QuoteMeta(sqlListVMsNullOrg)).WithArgs(vmListDefaultLimit+1, 0).WillReturnRows(vmListRows(0))
	rec = httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest("/vms", "user", ""))
	if rec.Code != http.StatusOK {
		t.Fatalf("legacy scope: want 200, got %d (%s)", rec.Code, rec.Body.String())
	}

	// Admins page every VM, up to the maximum limit.
	mock.ExpectQuery(regexp.QuoteMeta(sqlListVMsAll)).WithArgs(vmListMaxLimit+1, 0).WillReturnRows(vmListRows(0))
	rec = httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest(fmt.Sprintf("/vms?limit=%d", vmListMaxLimit), "admin", ""))
	if rec.Code != http.StatusOK {
		t.Fatalf("admin max limit: want 200, got %d (%s)", rec.Code, rec.Body.String())
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// Out-of-range paging answers 400 before any query runs.
func TestListVMsRejectsBadPaging(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, q := range []string{"limit=0", "limit=1001", "limit=x", "offset=-1", "offset=y"} {
		rec := httptest.NewRecorder()
		listVMsHandler(db, nil)(rec, vmListRequest("/vms?"+q, "admin", ""))
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%s: want 400, got %d (%s)", q, rec.Code, rec.Body.String())
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// Filters narrow the page in SQL: ?state= on the stored state, ?q= on a
// literal, case-insensitive substring of the name (LIKE wildcards escaped).
func TestListVMsFilters(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	const org = "11111111-1111-1111-1111-111111111111"
	mock.ExpectQuery(regexp.QuoteMeta(vmListColumns+` WHERE organization_id = $1 AND state = $2 AND name ILIKE $3 ESCAPE '\'`+vmListOrder+` LIMIT $4 OFFSET $5`)).
		WithArgs(org, "running", `%web\_1\%%`, vmListDefaultLimit+1, 0).WillReturnRows(vmListRows(0))
	rec := httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest("/vms?state=running&q=web_1%25", "user", org))
	if rec.Code != http.StatusOK {
		t.Fatalf("want 200, got %d (%s)", rec.Code, rec.Body.String())
	}
	for _, q := range []string{"state=creating", "q=" + strings.Repeat("a", vmListMaxQuery+1)} {
		rec := httptest.NewRecorder()
		listVMsHandler(db, nil)(rec, vmListRequest("/vms?"+q, "user", org))
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%.20s: want 400, got %d", q, rec.Code)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// Against Postgres: tenant pages walk every row of the organization exactly
// once in created_at, id order (ties included), and ?q= matches '_' literally.
func TestListVMsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	const orgA = "00000000-0000-0000-0000-000000000001"
	same := time.Now().UTC().Truncate(time.Second)
	names := []string{"web_1", "webX1", "db-1", "db-2", "db-3"}
	for _, n := range names {
		if _, err := db.Exec(`INSERT INTO vms (name, state, cpu_cores, memory_mb, disk_gb, node_id, organization_id, created_at) VALUES ($1, 'stopped', 1, 512, 1, 'itest-node', $2, $3)`, n, orgA, same); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.Exec(`INSERT INTO vms (name, state, cpu_cores, memory_mb, disk_gb, node_id) VALUES ('legacy', 'stopped', 1, 512, 1, 'itest-node')`); err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	for offset := 0; ; offset += 2 {
		rec := httptest.NewRecorder()
		listVMsHandler(db, nil)(rec, vmListRequest(fmt.Sprintf("/vms?limit=2&offset=%d", offset), "user", orgA))
		if rec.Code != http.StatusOK {
			t.Fatalf("offset %d: %d %s", offset, rec.Code, rec.Body.String())
		}
		var body vmListBody
		if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		for _, v := range body.VMs {
			seen[v.Name]++
		}
		if !body.HasMore {
			break
		}
	}
	if len(seen) != len(names) {
		t.Fatalf("pages returned %v, want each of %v once", seen, names)
	}
	for n, c := range seen {
		if c != 1 {
			t.Fatalf("%s returned %d times across pages", n, c)
		}
	}

	rec := httptest.NewRecorder()
	listVMsHandler(db, nil)(rec, vmListRequest("/vms?q=WEB_", "user", orgA))
	var body vmListBody
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if rec.Code != http.StatusOK || len(body.VMs) != 1 || body.VMs[0].Name != "web_1" {
		t.Fatalf("q=WEB_: %d %+v, want only web_1", rec.Code, body.VMs)
	}
}
