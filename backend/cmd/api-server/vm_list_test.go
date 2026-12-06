package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"sort"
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
	mock.ExpectQuery(regexp.QuoteMeta(sqlListVMsOrgFiltered)).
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

// Against Postgres: every list and /monitoring/vms statement runs with each
// scope and filter combination and returns exactly the rows its predicate
// names (NULL filter arguments disable the filter).
func TestVMListStatementsAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	const orgB = "bbbbbbbb-7777-4000-8000-00000000000b"
	if _, err := db.Exec(`INSERT INTO organizations (id, name, slug) VALUES ($1, 'org-b', 'org-b')`, orgB); err != nil {
		t.Fatal(err)
	}
	for _, v := range []struct {
		name, state string
		org         interface{}
	}{
		{"a-web_1", "running", defaultOrganizationID},
		{"a-webX1", "stopped", defaultOrganizationID},
		{"a-db", "running", defaultOrganizationID},
		{"b-web_1", "running", orgB},
		{"legacy-web_1", "running", nil},
		{"legacy-db", "stopped", nil},
	} {
		if _, err := db.Exec(`INSERT INTO vms (name, state, cpu_cores, memory_mb, disk_gb, node_id, organization_id) VALUES ($1, $2, 1, 512, 1, 'itest-node', $3)`,
			v.name, v.state, v.org); err != nil {
			t.Fatal(err)
		}
	}
	web := "%" + likeEscaper.Replace("web_1") + "%"
	for _, tc := range []struct {
		name  string
		query string
		args  []interface{}
		want  []string
	}{
		{"all", sqlListVMsAll, []interface{}{100, 0}, []string{"a-web_1", "a-webX1", "a-db", "b-web_1", "legacy-web_1", "legacy-db"}},
		{"org", sqlListVMsOrg, []interface{}{defaultOrganizationID, 100, 0}, []string{"a-web_1", "a-webX1", "a-db"}},
		{"null org", sqlListVMsNullOrg, []interface{}{100, 0}, []string{"legacy-web_1", "legacy-db"}},
		{"all state", sqlListVMsAllFiltered, []interface{}{"stopped", nil, 100, 0}, []string{"a-webX1", "legacy-db"}},
		{"all q", sqlListVMsAllFiltered, []interface{}{nil, web, 100, 0}, []string{"a-web_1", "b-web_1", "legacy-web_1"}},
		{"all state+q", sqlListVMsAllFiltered, []interface{}{"running", web, 100, 0}, []string{"a-web_1", "b-web_1", "legacy-web_1"}},
		{"org state", sqlListVMsOrgFiltered, []interface{}{defaultOrganizationID, "running", nil, 100, 0}, []string{"a-web_1", "a-db"}},
		{"org q", sqlListVMsOrgFiltered, []interface{}{defaultOrganizationID, nil, web, 100, 0}, []string{"a-web_1"}},
		{"org state+q", sqlListVMsOrgFiltered, []interface{}{defaultOrganizationID, "stopped", web, 100, 0}, nil},
		{"null org state", sqlListVMsNullOrgFiltered, []interface{}{"stopped", nil, 100, 0}, []string{"legacy-db"}},
		{"null org q", sqlListVMsNullOrgFiltered, []interface{}{nil, web, 100, 0}, []string{"legacy-web_1"}},
		{"monitoring all", sqlMonitoringVMsAll, []interface{}{100, 0}, []string{"a-web_1", "a-webX1", "a-db", "b-web_1", "legacy-web_1", "legacy-db"}},
		{"monitoring org", sqlMonitoringVMsOrg, []interface{}{orgB, 100, 0}, []string{"b-web_1"}},
		{"monitoring null org", sqlMonitoringVMsNullOrg, []interface{}{100, 0}, []string{"legacy-web_1", "legacy-db"}},
		{"page", sqlListVMsAllFiltered, []interface{}{"running", nil, 1, 1}, []string{"any"}},
	} {
		rows, err := db.Query(tc.query, tc.args...)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		cols, _ := rows.Columns()
		var got []string
		for rows.Next() {
			dest := make([]interface{}, len(cols))
			var name string
			for i := range dest {
				dest[i] = new(interface{})
			}
			dest[1] = &name
			if err := rows.Scan(dest...); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			got = append(got, name)
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if tc.name == "page" {
			if len(got) != 1 {
				t.Fatalf("page: got %v, want one row", got)
			}
			continue
		}
		sort.Strings(got)
		want := append([]string(nil), tc.want...)
		sort.Strings(want)
		if strings.Join(got, ",") != strings.Join(want, ",") {
			t.Fatalf("%s: got %v, want %v", tc.name, got, want)
		}
	}
}
