//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"database/sql"
	"errors"
	"net/http"
	"net/http/pprof"
	"strconv"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promauto"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Prometheus metrics.
//
// Who may scrape: /metrics is served only by a separate listener at
// NOVACRON_METRICS_ADDR (unset = not served at all), never by the API port,
// so it is not reachable through the public listener or a proxy in front of
// it. That listener is unauthenticated: bind it to loopback or a private
// monitoring network. The series carry no tenant data: labels are HTTP
// method, route template (never the concrete path or ids), status class, and
// the database pool name; plus Go runtime/process collectors and the
// WebSocket connection counters, all from the default registry.

var (
	httpRequestsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "novacron_http_requests_total",
		Help: "HTTP requests served by the API, by method, route template and status class.",
	}, []string{"method", "route", "status_class"})

	httpRequestDuration = promauto.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "novacron_http_request_duration_seconds",
		Help:    "HTTP request latency by method, route template and status class.",
		Buckets: prometheus.DefBuckets,
	}, []string{"method", "route", "status_class"})

	httpRequestsInFlight = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "novacron_http_requests_in_flight",
		Help: "HTTP requests currently being served by the API.",
	})
)

// methodLabel bounds the method label to the standard verbs.
func methodLabel(m string) string {
	switch m {
	case http.MethodGet, http.MethodHead, http.MethodPost, http.MethodPut,
		http.MethodPatch, http.MethodDelete, http.MethodOptions:
		return m
	}
	return "OTHER"
}

// statusClass maps a status code to "1xx".."5xx".
func statusClass(code int) string {
	if code < 100 || code > 599 {
		return "other"
	}
	return strconv.Itoa(code/100) + "xx"
}

// registerDBPoolMetrics exports the database/sql pool statistics
// (go_sql_open_connections, go_sql_in_use_connections, go_sql_wait_count_total,
// ...) with db_name="novacron".
func registerDBPoolMetrics(db *sql.DB) error {
	err := prometheus.Register(collectors.NewDBStatsCollector(db, "novacron"))
	var already prometheus.AlreadyRegisteredError
	if errors.As(err, &already) {
		return nil
	}
	return err
}

// newMetricsServer serves GET /metrics (default registry) and nothing else,
// unless pprofEnabled (NOVACRON_METRICS_PPROF=true) also mounts the net/http/pprof
// handlers under /debug/pprof/. Profiles expose memory contents and cost CPU,
// which is why they live only on this private listener and are off by
// default. Nothing in the server serves http.DefaultServeMux, so the
// handlers net/http/pprof and expvar register there at init stay unreachable.
func newMetricsServer(addr string, pprofEnabled bool) *http.Server {
	mux := http.NewServeMux()
	mux.Handle("GET /metrics", promhttp.Handler())
	writeTimeout := 30 * time.Second
	if pprofEnabled {
		mux.HandleFunc("/debug/pprof/", pprof.Index)
		mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
		mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
		mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
		mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
		// CPU profiles and traces run for ?seconds= (default 30).
		writeTimeout = 120 * time.Second
	}
	return &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      writeTimeout,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    16 << 10,
	}
}
