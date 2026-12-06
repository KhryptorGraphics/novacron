package main

import (
	"database/sql"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gorilla/mux"
)

func scrape(t *testing.T, h http.Handler, path string) (int, string) {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
	b, _ := io.ReadAll(rec.Body)
	return rec.Code, string(b)
}

// TestMetricsExposeHTTPSeriesByRouteTemplate: after traffic, /metrics on the
// metrics listener carries request counts and latency by method, route
// template and status class, the database pool and Go runtime series; the
// concrete path (with its ids) never becomes a label.
func TestMetricsExposeHTTPSeriesByRouteTemplate(t *testing.T) {
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		r.HandleFunc("/api/metrics-probe/{id}", func(w http.ResponseWriter, r *http.Request) {
			if mux.Vars(r)["id"] == "missing-7f3a" {
				writeJSONError(w, http.StatusNotFound, "not found")
				return
			}
			writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
		})
	})
	for _, id := range []string{"vm-11d2", "vm-11d3", "missing-7f3a"} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/metrics-probe/"+id, nil))
	}
	db, err := sql.Open("postgres", "postgres://127.0.0.1:1/none?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := registerDBPoolMetrics(db); err != nil {
		t.Fatal(err)
	}
	if err := registerDBPoolMetrics(db); err != nil {
		t.Fatalf("second registration must be a no-op: %v", err)
	}

	code, body := scrape(t, newMetricsServer("127.0.0.1:0", false).Handler, "/metrics")
	if code != http.StatusOK {
		t.Fatalf("/metrics %d", code)
	}
	for _, want := range []string{
		`novacron_http_requests_total{method="GET",route="/api/metrics-probe/{id}",status_class="2xx"} 2`,
		`novacron_http_requests_total{method="GET",route="/api/metrics-probe/{id}",status_class="4xx"} 1`,
		`novacron_http_request_duration_seconds_count{method="GET",route="/api/metrics-probe/{id}",status_class="2xx"} 2`,
		`novacron_http_requests_in_flight`,
		`go_sql_max_open_connections{db_name="novacron"}`,
		`go_goroutines`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("/metrics lacks %q", want)
		}
	}
	for _, leak := range []string{"vm-11d2", "missing-7f3a"} {
		if strings.Contains(body, leak) {
			t.Fatalf("/metrics carries the concrete id %q", leak)
		}
	}
}

// TestMetricsListenerProfilingOptIn: pprof (and the expvar /debug/vars) are
// absent unless NOVACRON_METRICS_PPROF enables them on the metrics listener.
func TestMetricsListenerProfilingOptIn(t *testing.T) {
	off := newMetricsServer("127.0.0.1:0", false).Handler
	for _, p := range []string{"/debug/pprof/", "/debug/pprof/heap", "/debug/vars"} {
		if code, _ := scrape(t, off, p); code != http.StatusNotFound {
			t.Fatalf("pprof off: %s answered %d", p, code)
		}
	}
	on := newMetricsServer("127.0.0.1:0", true).Handler
	if code, body := scrape(t, on, "/debug/pprof/"); code != http.StatusOK || !strings.Contains(body, "heap") {
		t.Fatalf("pprof on: index %d", code)
	}
	if code, _ := scrape(t, on, "/debug/vars"); code != http.StatusNotFound {
		t.Fatalf("expvar must stay off: %d", code)
	}
}

func TestStatusClassAndMethodLabel(t *testing.T) {
	for code, want := range map[int]string{101: "1xx", 200: "2xx", 304: "3xx", 429: "4xx", 503: "5xx", 0: "other", 700: "other"} {
		if got := statusClass(code); got != want {
			t.Fatalf("statusClass(%d)=%s want %s", code, got, want)
		}
	}
	if methodLabel("PROPFIND") != "OTHER" || methodLabel(http.MethodPatch) != "PATCH" {
		t.Fatal("methodLabel must bound the label set")
	}
}
