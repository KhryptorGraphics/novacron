package main

import (
	"bufio"
	"context"
	"database/sql"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/orchestration/autoscaling"
)

const netSampleWindow = 120 * time.Millisecond

const (
	// The ranges GET /monitoring/metrics?timeRange= accepts, in seconds;
	// node_metrics keeps 7 days by default (NOVACRON_METRICS_RETENTION).
	minHistoryRange = 60
	maxHistoryRange = 7 * 24 * 60 * 60
	// A history answer has about this many points at most.
	historyPoints = 120
	// The collector samples every 30 s, so a one-minute bucket is not left
	// empty by timer jitter.
	minHistoryBucket = 60
)

// sqlNodeMetricHistory averages one node's samples since $2 into buckets of $3
// seconds. The network rate (bytes/s) is the growth of the cumulative counters
// between consecutive samples; it is NULL after a counter reset (reboot) and
// across a collection gap.
const sqlNodeMetricHistory = `SELECT floor(extract(epoch FROM timestamp) / $3::bigint)::bigint * $3::bigint AS bucket,
		AVG(cpu_usage), AVG(memory_percent), AVG(disk_percent), AVG(net_rate)
	FROM (
		SELECT timestamp, cpu_usage, memory_percent, disk_percent,
			CASE WHEN network_rx_bytes + network_tx_bytes >= LAG(network_rx_bytes + network_tx_bytes) OVER w
					AND timestamp - LAG(timestamp) OVER w BETWEEN INTERVAL '1 second' AND INTERVAL '5 minutes'
				THEN (network_rx_bytes + network_tx_bytes - LAG(network_rx_bytes + network_tx_bytes) OVER w)
					/ extract(epoch FROM timestamp - LAG(timestamp) OVER w)
			END AS net_rate
		FROM node_metrics
		WHERE node_id = $1 AND timestamp >= $2
		WINDOW w AS (ORDER BY timestamp)
	) samples
	GROUP BY bucket
	ORDER BY bucket`

// metricPoint is one bucket of history; a nil value was not measured.
type metricPoint struct {
	Timestamp    time.Time `json:"timestamp"`
	CPUUsage     *float64  `json:"cpuUsage"`     // percent
	MemoryUsage  *float64  `json:"memoryUsage"`  // percent
	DiskUsage    *float64  `json:"diskUsage"`    // percent
	NetworkUsage *float64  `json:"networkUsage"` // MiB/s, rx+tx
}

type metricHistory struct {
	RangeSeconds  int           `json:"rangeSeconds"`
	BucketSeconds int           `json:"bucketSeconds"`
	Points        []metricPoint `json:"points"`
}

// historyBucketSeconds is the bucket width, in whole minutes, that answers a
// range with about historyPoints points.
func historyBucketSeconds(rangeSeconds int) int {
	per := (rangeSeconds + historyPoints - 1) / historyPoints
	return max(minHistoryBucket, (per+minHistoryBucket-1)/minHistoryBucket*minHistoryBucket)
}

// nodeMetricHistory reads the node's stored samples of the rangeSeconds before
// now as one point per bucket, oldest first. A bucket without samples is a
// point with nil values, so gaps in the record stay visible.
func nodeMetricHistory(ctx context.Context, db *sql.DB, nodeID string, rangeSeconds int, now time.Time) (metricHistory, error) {
	width := int64(historyBucketSeconds(rangeSeconds))
	since := now.Add(-time.Duration(rangeSeconds) * time.Second)
	first := since.Unix() / width * width
	last := now.Unix() / width * width
	history := metricHistory{RangeSeconds: rangeSeconds, BucketSeconds: int(width), Points: make([]metricPoint, (last-first)/width+1)}
	for i := range history.Points {
		history.Points[i].Timestamp = time.Unix(first+int64(i)*width, 0).UTC()
	}

	rows, err := db.QueryContext(ctx, sqlNodeMetricHistory, nodeID, since.UTC(), width)
	if err != nil {
		return history, err
	}
	defer rows.Close()
	for rows.Next() {
		var bucket int64
		var cpu, mem, disk, netRate sql.NullFloat64
		if err := rows.Scan(&bucket, &cpu, &mem, &disk, &netRate); err != nil {
			return history, err
		}
		i := (bucket - first) / width
		if i < 0 || i >= int64(len(history.Points)) {
			continue
		}
		p := &history.Points[i]
		p.CPUUsage = historyValue(cpu, 1)
		p.MemoryUsage = historyValue(mem, 1)
		p.DiskUsage = historyValue(disk, 1)
		p.NetworkUsage = historyValue(netRate, 1.0/(1024*1024))
	}
	return history, rows.Err()
}

func historyValue(v sql.NullFloat64, scale float64) *float64 {
	if !v.Valid {
		return nil
	}
	f := round2(v.Float64 * scale)
	return &f
}

// monitoringMetricsHandler answers GET /monitoring/metrics: this host's
// current sample and, with ?timeRange=<seconds>, its stored history.
func monitoringMetricsHandler(db *sql.DB, storagePath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		raw := r.URL.Query().Get("timeRange")
		if raw == "" {
			writeJSON(w, http.StatusOK, hostMetrics(storagePath))
			return
		}
		seconds, err := strconv.Atoi(raw)
		if err != nil || seconds < minHistoryRange || seconds > maxHistoryRange {
			writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("timeRange must be a number of seconds from %d to %d", minHistoryRange, maxHistoryRange))
			return
		}
		history, err := nodeMetricHistory(r.Context(), db, selfNodeID(), seconds, time.Now())
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "failed to query metric history")
			return
		}
		body := hostMetrics(storagePath)
		body["history"] = history
		writeJSON(w, http.StatusOK, body)
	}
}

// hostMetrics returns REAL host resource metrics read from the Linux /proc
// filesystem and a statfs of the storage path. The four current* keys are
// ALWAYS present (value null when a metric cannot be measured on this platform)
// so API clients can render without guarding for missing fields — but values are
// only ever real measurements, never fabricated placeholders. This replaces a
// handler that returned hardcoded values (currentCpuUsage: 45.2, etc.) plus
// invented trend/analysis narrative.
func hostMetrics(storagePath string) map[string]interface{} {
	m := map[string]interface{}{
		"timestamp":           time.Now().UTC().Format(time.RFC3339),
		"source":              "host:/proc",
		"currentCpuUsage":     nil, // percent, busy
		"currentMemoryUsage":  nil, // percent, used
		"currentDiskUsage":    nil, // percent, used, of storage path
		"currentNetworkUsage": nil, // MiB/s, rx+tx across non-loopback ifaces
	}

	// Single sampling window shared by CPU and network deltas.
	idle0, cpuTot0, net0, ok0 := sampleCPUNet()
	if ok0 {
		time.Sleep(netSampleWindow)
		idle1, cpuTot1, net1, ok1 := sampleCPUNet()
		if ok1 {
			if dt := cpuTot1 - cpuTot0; dt > 0 {
				busy := (1 - (idle1-idle0)/dt) * 100
				if busy < 0 {
					busy = 0
				}
				m["currentCpuUsage"] = round2(busy)
			}
			if net1 >= net0 {
				bytesPerSec := float64(net1-net0) / netSampleWindow.Seconds()
				m["currentNetworkUsage"] = round2(bytesPerSec / (1024 * 1024))
			}
		}
	}

	if mem, ok := memUsagePercent(); ok {
		m["currentMemoryUsage"] = round2(mem)
	}
	if disk, ok := diskUsagePercent(storagePath); ok {
		m["currentDiskUsage"] = round2(disk)
	}
	if l1, l5, l15, ok := loadAverages(); ok {
		m["loadAverage1m"] = l1
		m["loadAverage5m"] = l5
		m["loadAverage15m"] = l15
	}
	return m
}

func round2(f float64) float64 { return float64(int64(f*100+0.5)) / 100 }

// memUsagePercent parses /proc/meminfo -> (1 - MemAvailable/MemTotal) * 100.
func memUsagePercent() (float64, bool) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, false
	}
	defer f.Close()
	var total, avail float64
	var haveTotal, haveAvail bool
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total, haveTotal = v, true
		case "MemAvailable:":
			avail, haveAvail = v, true
		}
	}
	if !haveTotal || !haveAvail || total == 0 {
		return 0, false
	}
	return (1 - avail/total) * 100, true
}

// sampleCPUNet reads one instantaneous sample of aggregate CPU jiffies (from
// /proc/stat) and total non-loopback network bytes (rx+tx, from /proc/net/dev).
func sampleCPUNet() (idle, total float64, netBytes uint64, ok bool) {
	idle, total, cok := cpuSample()
	netBytes, nok := netSample()
	// CPU is required for a meaningful sample; network may legitimately be 0.
	return idle, total, netBytes, cok && nok
}

func cpuSample() (idle, total float64, ok bool) {
	f, err := os.Open("/proc/stat")
	if err != nil {
		return 0, 0, false
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "cpu ") {
			continue
		}
		fields := strings.Fields(line)[1:]
		for i, fld := range fields {
			v, err := strconv.ParseFloat(fld, 64)
			if err != nil {
				continue
			}
			total += v
			if i == 3 || i == 4 { // idle + iowait
				idle += v
			}
		}
		return idle, total, true
	}
	return 0, 0, false
}

// netSample sums received+transmitted bytes across all non-loopback interfaces
// from /proc/net/dev.
func netSample() (uint64, bool) {
	f, err := os.Open("/proc/net/dev")
	if err != nil {
		return 0, false
	}
	defer f.Close()
	var sum uint64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		colon := strings.IndexByte(line, ':')
		if colon < 0 {
			continue // header lines have no colon
		}
		iface := strings.TrimSpace(line[:colon])
		if iface == "lo" {
			continue
		}
		fields := strings.Fields(line[colon+1:])
		if len(fields) < 9 {
			continue
		}
		// field 0 = rx bytes, field 8 = tx bytes
		if rx, err := strconv.ParseUint(fields[0], 10, 64); err == nil {
			sum += rx
		}
		if tx, err := strconv.ParseUint(fields[8], 10, 64); err == nil {
			sum += tx
		}
	}
	return sum, true
}

// loadAverages parses /proc/loadavg (1m, 5m, 15m).
func loadAverages() (l1, l5, l15 float64, ok bool) {
	b, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0, 0, 0, false
	}
	fields := strings.Fields(string(b))
	if len(fields) < 3 {
		return 0, 0, 0, false
	}
	l1, _ = strconv.ParseFloat(fields[0], 64)
	l5, _ = strconv.ParseFloat(fields[1], 64)
	l15, _ = strconv.ParseFloat(fields[2], 64)
	return l1, l5, l15, true
}

// diskUsagePercent statfs's the storage path -> used%.
func diskUsagePercent(path string) (float64, bool) {
	if path == "" {
		return 0, false
	}
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, false
	}
	total := float64(st.Blocks) * float64(st.Bsize)
	avail := float64(st.Bavail) * float64(st.Bsize)
	if total == 0 {
		return 0, false
	}
	return (1 - avail/total) * 100, true
}

// metricsDataFromHost converts a hostMetrics map into the autoscaler sample.
// CPU and memory are percents in the map and fractions in MetricsData.
// A missing measurement is an error so the collector does not publish a guess.
func metricsDataFromHost(sample map[string]interface{}) (*autoscaling.MetricsData, error) {
	cpu, okCPU := metricNumber(sample["currentCpuUsage"])
	mem, okMem := metricNumber(sample["currentMemoryUsage"])
	if !okCPU || !okMem {
		return nil, fmt.Errorf("host cpu or memory was not measured")
	}
	data := &autoscaling.MetricsData{
		Timestamp:   time.Now().UTC(),
		TargetID:    "host",
		TargetType:  "node",
		CPUUsage:    cpu / 100,
		MemoryUsage: mem / 100,
	}
	if net, ok := metricNumber(sample["currentNetworkUsage"]); ok {
		data.NetworkIO = net
	}
	if disk, ok := metricNumber(sample["currentDiskUsage"]); ok {
		data.CustomMetrics = map[string]float64{"disk_usage": disk / 100}
	}
	return data, nil
}

func metricNumber(v interface{}) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}
