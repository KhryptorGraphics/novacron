package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
)

const (
	historyVMID  = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
	historyOrgID = "22222222-2222-2222-2222-222222222222"
)

// getVMMetricsHistory asks for historyVMID's history as a viewer of
// historyOrgID, whose VM the scope probe reports as visible.
func getVMMetricsHistory(t *testing.T, query string, expectQuery func(sqlmock.Sqlmock)) *httptest.ResponseRecorder {
	t.Helper()
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	router, authMgr := newOrgScopeRouter(t, db)
	mock.ExpectQuery(`SELECT EXISTS \(SELECT 1 FROM vms WHERE id = \$1 AND organization_id = \$2\)`).
		WithArgs(historyVMID, historyOrgID).WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	if expectQuery != nil {
		expectQuery(mock)
	}
	req := httptest.NewRequest(http.MethodGet, "/api/vms/"+historyVMID+"/metrics/history"+query, nil)
	req.Header.Set("Authorization", "Bearer "+orgScopeToken(t, authMgr, "u-user", historyOrgID, "viewer"))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("unmet db expectations: %v (answered %d %s)", err, rec.Code, rec.Body.String())
	}
	return rec
}

func TestVMMetricsHistoryRanges(t *testing.T) {
	bin := time.Date(2027, 1, 1, 12, 0, 0, 0, time.UTC)
	for _, c := range []struct {
		query, name   string
		window, width float64
	}{
		{"", "1h", 3600, 30},
		{"?range=1h", "1h", 3600, 30},
		{"?range=6h", "6h", 21600, 120},
		{"?range=24h", "24h", 86400, 300},
		{"?range=7d", "7d", 604800, 1800},
	} {
		rec := getVMMetricsHistory(t, c.query, func(mock sqlmock.Sqlmock) {
			mock.ExpectQuery(`date_bin\(.*FROM vm_metrics\s+WHERE vm_id = \$1 AND timestamp > NOW\(\) - make_interval`).
				WithArgs(historyVMID, c.window, c.width).
				WillReturnRows(sqlmock.NewRows([]string{"bucket", "cpu", "memory"}).
					AddRow(bin, nil, 40.0).AddRow(bin.Add(time.Minute), 12.5, 41.0))
		})
		var body struct {
			ID     string `json:"id"`
			Range  string `json:"range"`
			Step   int    `json:"step_seconds"`
			Points []struct {
				Timestamp string   `json:"timestamp"`
				CPU       *float64 `json:"cpu_usage"`
				Memory    *float64 `json:"memory_usage"`
			} `json:"points"`
		}
		if rec.Code != http.StatusOK || json.Unmarshal(rec.Body.Bytes(), &body) != nil {
			t.Fatalf("%q answered %d %s", c.query, rec.Code, rec.Body.String())
		}
		if body.ID != historyVMID || body.Range != c.name || body.Step != int(c.width) || len(body.Points) != 2 {
			t.Fatalf("%q answered %s", c.query, rec.Body.String())
		}
		first, second := body.Points[0], body.Points[1]
		if first.Timestamp != "2027-01-01T12:00:00Z" || first.CPU != nil || *first.Memory != 40 || *second.CPU != 12.5 {
			t.Fatalf("%q points: %s", c.query, rec.Body.String())
		}
	}
}

func TestVMMetricsHistoryWithoutSamplesIsEmpty(t *testing.T) {
	rec := getVMMetricsHistory(t, "", func(mock sqlmock.Sqlmock) {
		mock.ExpectQuery(`FROM vm_metrics`).WillReturnRows(sqlmock.NewRows([]string{"bucket", "cpu", "memory"}))
	})
	if rec.Code != http.StatusOK || rec.Body.String() != `{"id":"`+historyVMID+`","points":[],"range":"1h","step_seconds":30}`+"\n" {
		t.Fatalf("answered %d %s", rec.Code, rec.Body.String())
	}
}

func TestVMMetricsHistoryRejectsUnknownRange(t *testing.T) {
	for _, query := range []string{"?range=2h", "?range=1H", "?range=all"} {
		rec := getVMMetricsHistory(t, query, nil)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%q answered %d %s", query, rec.Code, rec.Body.String())
		}
	}
}

// TestVMMetricsHistoryAgainstPostgres: the averaging query bins, bounds and
// downsamples real rows.
func TestVMMetricsHistoryAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	ctx := t.Context()
	const vmID = "aaaaaaaa-0000-4000-8000-000000000001"
	if _, err := db.Exec(`INSERT INTO vms (id, name, state, cpu_cores, memory_mb, disk_gb, node_id) VALUES ($1, 'history', 'running', 1, 512, 1, 'itest-node')`, vmID); err != nil {
		t.Fatal(err)
	}
	// Eight days of the collector's 30 second samples: more than any range.
	if _, err := db.Exec(`INSERT INTO vm_metrics (vm_id, cpu_usage, memory_percent, timestamp)
		SELECT $1, 10, 20, at FROM generate_series(NOW() - interval '8 days', NOW(), interval '30 seconds') AS at`, vmID); err != nil {
		t.Fatal(err)
	}
	for name, r := range vmMetricsRanges {
		points, err := queryVMMetricsHistory(ctx, db, vmID, r)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		bins := int(r.window / r.step)
		if len(points) < bins || len(points) > bins+1 || len(points) > 360 {
			t.Fatalf("%s: %d points, want %d or %d", name, len(points), bins, bins+1)
		}
		if oldest := time.Since(points[0].Timestamp); oldest > r.window+r.step {
			t.Errorf("%s reaches back %s", name, oldest)
		}
		for i, p := range points {
			if p.Timestamp.Truncate(r.step) != p.Timestamp || i > 0 && !p.Timestamp.After(points[i-1].Timestamp) {
				t.Fatalf("%s: point %d at %s", name, i, p.Timestamp)
			}
			if *p.CPUUsage != 10 || *p.MemoryUsage != 20 {
				t.Fatalf("%s: point %d averages %v/%v", name, i, *p.CPUUsage, *p.MemoryUsage)
			}
		}
	}

	// One bin of two samples, one bin of a first sample (no cpu), and one
	// sample two hours old.
	if _, err := db.Exec(`DELETE FROM vm_metrics`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`INSERT INTO vm_metrics (vm_id, cpu_usage, memory_percent, timestamp)
		SELECT $1, v.cpu, v.memory, date_bin('30 seconds', NOW() - v.age, TIMESTAMPTZ '2000-01-01 00:00:00+00') + v.into_bin
		FROM (VALUES
			(10, 40, interval '10 minutes', interval '1 second'),
			(30, 60, interval '10 minutes', interval '2 seconds'),
			(NULL::numeric, 55, interval '5 minutes', interval '1 second'),
			(90, 90, interval '2 hours', interval '1 second')) AS v(cpu, memory, age, into_bin)`, vmID); err != nil {
		t.Fatal(err)
	}
	points, err := queryVMMetricsHistory(ctx, db, vmID, vmMetricsRanges["1h"])
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 2 || *points[0].CPUUsage != 20 || *points[0].MemoryUsage != 50 || points[1].CPUUsage != nil || *points[1].MemoryUsage != 55 {
		got, _ := json.Marshal(points)
		t.Fatalf("1h: %s", got)
	}
	if points, err = queryVMMetricsHistory(ctx, db, vmID, vmMetricsRanges["6h"]); err != nil || len(points) != 3 {
		t.Fatalf("6h: %d points, %v", len(points), err)
	}
}
