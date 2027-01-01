//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"net/http"
	"time"

	"github.com/gorilla/mux"
)

// vmMetricsRange is one ?range= of GET /vms/{id}/metrics/history: how far back
// it reaches and how wide the bins are that the samples are averaged in.
type vmMetricsRange struct{ window, step time.Duration }

// Every range answers at most 337 points (window/step bins and one partial).
var vmMetricsRanges = map[string]vmMetricsRange{
	"1h":  {time.Hour, 30 * time.Second},
	"6h":  {6 * time.Hour, 2 * time.Minute},
	"24h": {24 * time.Hour, 5 * time.Minute},
	"7d":  {7 * 24 * time.Hour, 30 * time.Minute},
}

// sqlVMMetricsHistory averages a VM's samples of the last $2 seconds into bins
// of $3 seconds, oldest first. Bins are aligned to a fixed origin, so a later
// poll bins the same samples the same way. A bin without samples is absent; an
// average is NULL when every sample of its bin is (cpu_usage is NULL on the
// first sample of a process). Percentages as in sqlLatestVMMetrics.
const sqlVMMetricsHistory = `
	SELECT date_bin(make_interval(secs => $3), timestamp, TIMESTAMPTZ '2000-01-01 00:00:00+00') AS bucket,
		AVG(cpu_usage)::float8, AVG(memory_percent)::float8
	FROM vm_metrics
	WHERE vm_id = $1 AND timestamp > NOW() - make_interval(secs => $2)
	GROUP BY bucket
	ORDER BY bucket`

type vmMetricsPoint struct {
	Timestamp   time.Time `json:"timestamp"`
	CPUUsage    *float64  `json:"cpu_usage"`
	MemoryUsage *float64  `json:"memory_usage"`
}

func queryVMMetricsHistory(ctx context.Context, db *sql.DB, vmID string, r vmMetricsRange) ([]vmMetricsPoint, error) {
	rows, err := db.QueryContext(ctx, sqlVMMetricsHistory, vmID, r.window.Seconds(), r.step.Seconds())
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	points := []vmMetricsPoint{}
	for rows.Next() {
		var p vmMetricsPoint
		if err := rows.Scan(&p.Timestamp, &p.CPUUsage, &p.MemoryUsage); err != nil {
			return nil, err
		}
		p.Timestamp = p.Timestamp.UTC()
		points = append(points, p)
	}
	return points, rows.Err()
}

// vmMetricsHistoryHandler serves GET /vms/{id}/metrics/history?range=1h|6h|24h|7d
// (default 1h). It is organization-scoped like /vms/{id}/metrics.
func vmMetricsHistoryHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		vmID := mux.Vars(r)["id"]
		if _, _, visible := requireOrgScope(r.Context(), db, vmID); !visible {
			writeJSONError(w, http.StatusNotFound, "vm not found")
			return
		}
		name := r.URL.Query().Get("range")
		if name == "" {
			name = "1h"
		}
		spec, known := vmMetricsRanges[name]
		if !known {
			writeJSONError(w, http.StatusBadRequest, "range must be one of 1h, 6h, 24h, 7d")
			return
		}
		points, err := queryVMMetricsHistory(r.Context(), db, vmID, spec)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query VM metrics")
			return
		}
		writeJSON(w, http.StatusOK, map[string]interface{}{
			"id":           vmID,
			"range":        name,
			"step_seconds": int(spec.step.Seconds()),
			"points":       points,
		})
	}
}
