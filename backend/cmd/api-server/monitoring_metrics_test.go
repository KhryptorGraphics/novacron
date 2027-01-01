package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
)

// TestHostMetricsAreRealNotFabricated proves the /monitoring/metrics source no
// longer returns the old hardcoded placeholder values or invented narrative, and
// that the four current* keys are ALWAYS present (so unguarded client
// dereferences like analytics/page.tsx `currentNetworkUsage.toFixed(1)` don't
// crash). Discriminator: the prior handler returned a static map with
// "cpuAnalysis"/"timeLabels" and a constant currentMemoryUsage:72.1.
func TestHostMetricsAreRealNotFabricated(t *testing.T) {
	m := hostMetrics(".")

	// No fabricated narrative/trend fields.
	for _, k := range []string{"cpuAnalysis", "memoryAnalysis", "timeLabels", "cpuChangePercentage", "memoryChangePercentage"} {
		if _, ok := m[k]; ok {
			t.Fatalf("hostMetrics still returns fabricated field %q", k)
		}
	}

	// The four current* keys must ALWAYS be present (value may be nil when a
	// metric is unmeasurable, but the key must exist for client rendering).
	for _, k := range []string{"currentCpuUsage", "currentMemoryUsage", "currentDiskUsage", "currentNetworkUsage"} {
		if _, ok := m[k]; !ok {
			t.Fatalf("hostMetrics must always emit key %q (clients dereference it unguarded)", k)
		}
	}

	// When present as a real measurement, values must be physically plausible.
	if v, ok := m["currentMemoryUsage"].(float64); ok {
		if v <= 0 || v > 100 {
			t.Fatalf("currentMemoryUsage %v out of physical range (0,100]", v)
		}
	}
	if v, ok := m["currentDiskUsage"].(float64); ok {
		if v < 0 || v > 100 {
			t.Fatalf("currentDiskUsage %v out of physical range [0,100]", v)
		}
	}
	if v, ok := m["currentCpuUsage"].(float64); ok {
		if v < 0 || v > 100 {
			t.Fatalf("currentCpuUsage %v out of physical range [0,100]", v)
		}
	}
	if v, ok := m["currentNetworkUsage"].(float64); ok {
		if v < 0 {
			t.Fatalf("currentNetworkUsage %v must be non-negative MB/s", v)
		}
	}
}

func TestMetricsDataFromHostUsesMeasuredFractions(t *testing.T) {
	data, err := metricsDataFromHost(map[string]interface{}{
		"currentCpuUsage":     80.0,
		"currentMemoryUsage":  40.0,
		"currentNetworkUsage": 1.25,
		"currentDiskUsage":    70.0,
	})
	if err != nil {
		t.Fatal(err)
	}
	if data.CPUUsage != 0.8 || data.MemoryUsage != 0.4 {
		t.Fatalf("fractions = %v %v", data.CPUUsage, data.MemoryUsage)
	}
	if data.NetworkIO != 1.25 || data.DiskIO != 0 {
		t.Fatalf("io = net %v disk %v", data.NetworkIO, data.DiskIO)
	}
	if data.CustomMetrics["disk_usage"] != 0.7 {
		t.Fatalf("disk usage = %v", data.CustomMetrics["disk_usage"])
	}

	if _, err := metricsDataFromHost(map[string]interface{}{
		"currentCpuUsage":    nil,
		"currentMemoryUsage": 40.0,
	}); err == nil {
		t.Fatal("missing cpu was published")
	}
}

func TestHistoryBucketSeconds(t *testing.T) {
	for rangeSeconds, want := range map[int]int{60: 60, 900: 60, 3600: 60, 6 * 3600: 180, 24 * 3600: 720, 7 * 24 * 3600: 5040} {
		if got := historyBucketSeconds(rangeSeconds); got != want {
			t.Errorf("range %d: bucket %d, want %d", rangeSeconds, got, want)
		}
	}
}

// getMetrics calls GET /monitoring/metrics with the given query.
func getMetrics(db *sql.DB, query string) (*httptest.ResponseRecorder, struct {
	History *metricHistory `json:"history"`
}) {
	rec := httptest.NewRecorder()
	monitoringMetricsHandler(db, ".").ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/monitoring/metrics"+query, nil))
	var body struct {
		History *metricHistory `json:"history"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &body)
	return rec, body
}

// TestMonitoringMetricsTimeRange: the range selects the stored samples and the
// bucket width; without it the handler reads no database.
func TestMonitoringMetricsTimeRange(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// No timeRange and refused ranges never query (sqlmock fails a query it
	// does not expect, which would answer 500).
	if rec, body := getMetrics(db, ""); rec.Code != http.StatusOK || body.History != nil {
		t.Fatalf("no range: code=%d body=%s", rec.Code, rec.Body)
	}
	for _, bad := range []string{"?timeRange=abc", "?timeRange=59", "?timeRange=604801", "?timeRange=-3600"} {
		if rec, _ := getMetrics(db, bad); rec.Code != http.StatusBadRequest {
			t.Fatalf("%s: code=%d body=%s", bad, rec.Code, rec.Body)
		}
	}

	// Two minutes ago, in the one-minute buckets of a one-hour range.
	bucket := time.Now().Unix()/60*60 - 120
	mock.ExpectQuery("FROM node_metrics").
		WithArgs(selfNodeID(), sqlmock.AnyArg(), int64(60)).
		WillReturnRows(sqlmock.NewRows([]string{"bucket", "cpu", "mem", "disk", "net"}).
			AddRow(bucket, 12.5, 40.0, nil, float64(3<<20)))
	rec, body := getMetrics(db, "?timeRange=3600")
	if rec.Code != http.StatusOK || body.History == nil {
		t.Fatalf("one hour: code=%d body=%s", rec.Code, rec.Body)
	}
	h := *body.History
	if h.RangeSeconds != 3600 || h.BucketSeconds != 60 || len(h.Points) != 61 {
		t.Fatalf("history shape: range=%d bucket=%d points=%d", h.RangeSeconds, h.BucketSeconds, len(h.Points))
	}
	measured := 0
	for _, p := range h.Points {
		if p.CPUUsage == nil {
			continue
		}
		measured++
		if p.Timestamp.Unix() != bucket || *p.CPUUsage != 12.5 || *p.MemoryUsage != 40 || p.DiskUsage != nil || *p.NetworkUsage != 3 {
			t.Fatalf("point = %s cpu=%v mem=%v disk=%v net=%v", p.Timestamp, *p.CPUUsage, p.MemoryUsage, p.DiskUsage, p.NetworkUsage)
		}
	}
	if measured != 1 {
		t.Fatalf("measured points = %d, want 1 (the other buckets are null)", measured)
	}

	mock.ExpectQuery("FROM node_metrics").WillReturnError(errors.New("connection refused"))
	if rec, _ := getMetrics(db, "?timeRange=900"); rec.Code != http.StatusInternalServerError {
		t.Fatalf("query error: code=%d body=%s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestNodeMetricHistoryAgainstPostgres runs the history statement against the
// migrated schema: bucket averages, the counter-derived network rate, and the
// rows it must leave out.
func TestNodeMetricHistoryAgainstPostgres(t *testing.T) {
	db := openTestDB(t)
	now := time.Date(2001, 2, 1, 12, 0, 0, 0, time.UTC)
	at := func(minute, second int) time.Time { return time.Date(2001, 2, 1, 11, minute, second, 0, time.UTC) }
	const mib = 1 << 20
	insert := func(node string, ts time.Time, cpu, mem, disk interface{}, rx, tx int64) {
		t.Helper()
		if _, err := db.Exec(`INSERT INTO node_metrics (node_id, cpu_usage, memory_percent, disk_percent, network_rx_bytes, network_tx_bytes, timestamp)
			VALUES ($1, $2, $3, $4, $5, $6, $7)`, node, cpu, mem, disk, rx, tx, ts); err != nil {
			t.Fatal(err)
		}
	}
	insert("node-a", at(44, 30), 99, 99, 99, 0, 0) // before the range
	insert("node-a", at(50, 0), 10, 20, 30, 10*mib, 0)
	insert("node-a", at(50, 30), 30, 40, 50, 40*mib, 30*mib) // 60 MiB in 30 s
	insert("node-a", at(51, 0), nil, 50, 50, 0, 0)           // counters reset: no rate
	insert("node-a", at(57, 0), 5, 50, 50, 900*mib, 0)       // six-minute gap: no rate
	insert("node-b", at(50, 15), 100, 100, 100, 0, 0)        // another node

	h, err := nodeMetricHistory(context.Background(), db, "node-a", 900, now)
	if err != nil {
		t.Fatal(err)
	}
	if h.BucketSeconds != 60 || len(h.Points) != 16 || !h.Points[0].Timestamp.Equal(at(45, 0)) {
		t.Fatalf("shape: bucket=%d points=%d first=%s", h.BucketSeconds, len(h.Points), h.Points[0].Timestamp)
	}
	show := func(v *float64) string {
		if v == nil {
			return "-"
		}
		return strconv.FormatFloat(*v, 'f', -1, 64)
	}
	got := map[string]string{}
	for _, p := range h.Points {
		if s := show(p.CPUUsage) + " " + show(p.MemoryUsage) + " " + show(p.DiskUsage) + " " + show(p.NetworkUsage); s != "- - - -" {
			got[p.Timestamp.Format("15:04")] = s
		}
	}
	want := map[string]string{"11:50": "20 30 40 2", "11:51": "- 50 50 -", "11:57": "5 50 50 -"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("points = %v, want %v", got, want)
	}
}
