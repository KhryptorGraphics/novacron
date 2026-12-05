package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	websocketapi "github.com/khryptorgraphics/novacron/backend/api/websocket"
)

// Host alerts: this node samples its own CPU, memory and disk use and raises
// an alert (the same store and /api/ws/alerts channel as VM and healing
// alerts) when a metric stays above its threshold.
//
// The samples come from /proc and statfs rather than
// MonitoringService.GetSystemMetrics: that method reads stored history for a
// fixed node id and fills gaps with generated sample data, so it does not
// report this host's current use.

const (
	hostAlertInterval       = 30 * time.Second
	defaultHostAlertPct     = 90.0
	defaultHostAlertSamples = 3
	hostAlertWebhookTimeout = 5 * time.Second
)

// Paths of the kernel files the sampler reads; tests point them elsewhere.
var (
	procStatPath    = "/proc/stat"
	procMeminfoPath = "/proc/meminfo"
)

// hostSample holds one reading of each metric in percent. NaN means the
// metric could not be read this time; rules on it keep their state.
type hostSample struct{ CPUPct, MemPct, DiskPct float64 }

// hostAlertRule fires when Metric stays above Threshold for For consecutive
// samples.
type hostAlertRule struct {
	Name, Metric string
	Threshold    float64
	For          int
}

// hostAlertRules returns the cpu, memory and disk rules with thresholds from
// NOVACRON_ALERT_CPU_PCT, NOVACRON_ALERT_MEM_PCT and NOVACRON_ALERT_DISK_PCT.
// A missing, unparsable or out-of-range (not in (0, 100]) value gives 90.
func hostAlertRules() []hostAlertRule {
	return []hostAlertRule{
		{Name: "Host CPU", Metric: "cpu", Threshold: alertPctFromEnv("NOVACRON_ALERT_CPU_PCT"), For: defaultHostAlertSamples},
		{Name: "Host memory", Metric: "memory", Threshold: alertPctFromEnv("NOVACRON_ALERT_MEM_PCT"), For: defaultHostAlertSamples},
		{Name: "Host disk", Metric: "disk", Threshold: alertPctFromEnv("NOVACRON_ALERT_DISK_PCT"), For: defaultHostAlertSamples},
	}
}

func alertPctFromEnv(key string) float64 {
	v, err := strconv.ParseFloat(strings.TrimSpace(os.Getenv(key)), 64)
	if err != nil || math.IsNaN(v) || v <= 0 || v > 100 {
		return defaultHostAlertPct
	}
	return v
}

func (s hostSample) value(metric string) float64 {
	switch metric {
	case "cpu":
		return s.CPUPct
	case "memory":
		return s.MemPct
	case "disk":
		return s.DiskPct
	}
	return math.NaN()
}

type hostAlertEvaluator struct {
	rules  []hostAlertRule
	over   map[string]int
	firing map[string]bool
}

func newHostAlertEvaluator(rules []hostAlertRule) *hostAlertEvaluator {
	return &hostAlertEvaluator{rules: rules, over: map[string]int{}, firing: map[string]bool{}}
}

// observe feeds one sample. A rule fires once, on the For-th consecutive
// sample above its threshold, and resolves once, on the first sample at or
// below it; a sample at or below the threshold also resets the count.
func (e *hostAlertEvaluator) observe(s hostSample) (fired, resolved []hostAlertRule) {
	for _, r := range e.rules {
		v := s.value(r.Metric)
		if math.IsNaN(v) {
			continue
		}
		if v > r.Threshold {
			e.over[r.Metric]++
			if !e.firing[r.Metric] && e.over[r.Metric] >= r.For {
				e.firing[r.Metric] = true
				fired = append(fired, r)
			}
			continue
		}
		e.over[r.Metric] = 0
		if e.firing[r.Metric] {
			e.firing[r.Metric] = false
			resolved = append(resolved, r)
		}
	}
	return fired, resolved
}

// cpuTimes is the aggregate line of /proc/stat: idle (idle + iowait) and
// total jiffies.
type cpuTimes struct{ idle, total uint64 }

func readCPUTimes(path string) (cpuTimes, error) {
	f, err := os.Open(path)
	if err != nil {
		return cpuTimes{}, err
	}
	defer f.Close()
	line, err := bufio.NewReader(f).ReadString('\n')
	if err != nil && line == "" {
		return cpuTimes{}, err
	}
	fields := strings.Fields(line)
	if len(fields) < 5 || fields[0] != "cpu" {
		return cpuTimes{}, fmt.Errorf("%s: unexpected first line %q", path, strings.TrimSpace(line))
	}
	var t cpuTimes
	for i, f := range fields[1:] {
		n, err := strconv.ParseUint(f, 10, 64)
		if err != nil {
			return cpuTimes{}, fmt.Errorf("%s: field %d: %w", path, i+1, err)
		}
		t.total += n
		if i == 3 || i == 4 { // idle, iowait
			t.idle += n
		}
	}
	return t, nil
}

// cpuPercent is the busy share between two readings; NaN when no time passed.
func cpuPercent(prev, cur cpuTimes) float64 {
	if cur.total <= prev.total || cur.idle < prev.idle {
		return math.NaN()
	}
	total := float64(cur.total - prev.total)
	idle := float64(cur.idle - prev.idle)
	return (total - idle) / total * 100
}

// memoryPercent reads MemTotal and MemAvailable and returns the used share.
func memoryPercent(path string) (float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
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
		n, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total, haveTotal = n, true
		case "MemAvailable:":
			avail, haveAvail = n, true
		}
	}
	if err := sc.Err(); err != nil {
		return 0, err
	}
	if !haveTotal || !haveAvail || total <= 0 {
		return 0, fmt.Errorf("%s: MemTotal or MemAvailable missing", path)
	}
	return (total - avail) / total * 100, nil
}

// diskPercent is the used share of the filesystem holding path.
func diskPercent(path string) float64 {
	total, free := storageGB(path)
	if total <= 0 {
		return math.NaN()
	}
	return float64(total-free) / float64(total) * 100
}

// postAlertWebhook POSTs the alert as JSON to url.
func postAlertWebhook(ctx context.Context, client *http.Client, url string, a storedAlert) error {
	body, err := json.Marshal(a)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return fmt.Errorf("webhook answered %s", resp.Status)
	}
	return nil
}

// startHostAlerts samples this host every 30 seconds until ctx ends and
// raises firing/resolved alerts per hostAlertRules. With
// NOVACRON_ALERT_WEBHOOK_URL set each alert is also POSTed there.
func startHostAlerts(ctx context.Context, ws *websocketapi.WebSocketHandler, storagePath string) {
	eval := newHostAlertEvaluator(hostAlertRules())
	webhook := strings.TrimSpace(os.Getenv("NOVACRON_ALERT_WEBHOOK_URL"))
	client := &http.Client{Timeout: hostAlertWebhookTimeout}
	source := "host:" + selfNodeID()

	prevCPU, cpuErr := readCPUTimes(procStatPath)
	loggedErr := map[string]bool{}
	logOnce := func(what string, err error) {
		if !loggedErr[what] {
			loggedErr[what] = true
			log.Printf("host alerts: cannot read %s: %v", what, err)
		}
	}

	emit := func(r hostAlertRule, status string, v float64) {
		title := fmt.Sprintf("%s above %.0f%%", r.Name, r.Threshold)
		desc := fmt.Sprintf("%s at %.1f%% for %d consecutive samples (threshold %.0f%%)", r.Metric, v, r.For, r.Threshold)
		if status == "resolved" {
			title = fmt.Sprintf("%s back under %.0f%%", r.Name, r.Threshold)
			desc = fmt.Sprintf("%s at %.1f%%", r.Metric, v)
		}
		a := publishAndStoreAlert(ws, "security_alert", "high", title, desc, source, status)
		if webhook != "" {
			wctx, cancel := context.WithTimeout(ctx, hostAlertWebhookTimeout)
			if err := postAlertWebhook(wctx, client, webhook, a); err != nil {
				log.Printf("host alerts: webhook delivery failed: %v", err)
			}
			cancel()
		}
	}

	ticker := time.NewTicker(hostAlertInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		s := hostSample{CPUPct: math.NaN(), MemPct: math.NaN(), DiskPct: diskPercent(storagePath)}
		if cur, err := readCPUTimes(procStatPath); err != nil {
			logOnce(procStatPath, err)
		} else {
			if cpuErr == nil {
				s.CPUPct = cpuPercent(prevCPU, cur)
			}
			prevCPU, cpuErr = cur, nil
		}
		if pct, err := memoryPercent(procMeminfoPath); err != nil {
			logOnce(procMeminfoPath, err)
		} else {
			s.MemPct = pct
		}
		fired, resolved := eval.observe(s)
		for _, r := range fired {
			emit(r, "firing", s.value(r.Metric))
		}
		for _, r := range resolved {
			emit(r, "resolved", s.value(r.Metric))
		}
	}
}
