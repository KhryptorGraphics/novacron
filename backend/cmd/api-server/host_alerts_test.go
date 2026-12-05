package main

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func ruleNames(rs []hostAlertRule) []string {
	out := make([]string, 0, len(rs))
	for _, r := range rs {
		out = append(out, r.Metric)
	}
	return out
}

func TestHostAlertEvaluator(t *testing.T) {
	e := newHostAlertEvaluator([]hostAlertRule{{Name: "Host CPU", Metric: "cpu", Threshold: 90, For: 3}})
	nan := math.NaN()
	step := func(cpu float64, wantFired, wantResolved int) {
		t.Helper()
		f, r := e.observe(hostSample{CPUPct: cpu, MemPct: nan, DiskPct: nan})
		if len(f) != wantFired || len(r) != wantResolved {
			t.Fatalf("observe(cpu=%v) fired=%v resolved=%v, want %d fired %d resolved", cpu, ruleNames(f), ruleNames(r), wantFired, wantResolved)
		}
	}
	step(95, 0, 0)
	step(95, 0, 0)
	step(50, 0, 0) // a dip resets the count
	step(95, 0, 0)
	step(95, 0, 0)
	step(nan, 0, 0) // an unreadable sample changes nothing
	step(95, 1, 0)  // third consecutive sample over the threshold
	step(99, 0, 0)  // still firing: no second alert
	step(90, 0, 1)  // at the threshold resolves
	step(10, 0, 0)  // resolves only once
	step(95, 0, 0)
	step(95, 0, 0)
	step(95, 1, 0) // fires again after a full new run
}

func TestHostAlertRulesEnv(t *testing.T) {
	t.Setenv("NOVACRON_ALERT_CPU_PCT", "75.5")
	t.Setenv("NOVACRON_ALERT_MEM_PCT", "garbage")
	t.Setenv("NOVACRON_ALERT_DISK_PCT", "150")
	got := map[string]float64{}
	for _, r := range hostAlertRules() {
		if r.For != 3 {
			t.Errorf("%s For = %d, want 3", r.Metric, r.For)
		}
		got[r.Metric] = r.Threshold
	}
	want := map[string]float64{"cpu": 75.5, "memory": 90, "disk": 90}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("%s threshold = %v, want %v", k, got[k], v)
		}
	}
}

func TestHostSampleReaders(t *testing.T) {
	dir := t.TempDir()
	stat := filepath.Join(dir, "stat")
	write := func(p, s string) {
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// user nice system idle iowait irq softirq
	write(stat, "cpu  100 0 100 700 100 0 0\ncpu0 1 2 3 4 5\n")
	prev, err := readCPUTimes(stat)
	if err != nil {
		t.Fatal(err)
	}
	write(stat, "cpu  250 0 250 850 150 0 0\n")
	cur, err := readCPUTimes(stat)
	if err != nil {
		t.Fatal(err)
	}
	// delta total 500, delta idle 200 -> 60% busy
	if got := cpuPercent(prev, cur); math.Abs(got-60) > 1e-9 {
		t.Errorf("cpuPercent = %v, want 60", got)
	}
	if got := cpuPercent(cur, cur); !math.IsNaN(got) {
		t.Errorf("cpuPercent with no elapsed time = %v, want NaN", got)
	}

	mem := filepath.Join(dir, "meminfo")
	write(mem, "MemTotal:       1000 kB\nMemFree:         100 kB\nMemAvailable:    250 kB\n")
	if got, err := memoryPercent(mem); err != nil || math.Abs(got-75) > 1e-9 {
		t.Errorf("memoryPercent = %v, %v; want 75", got, err)
	}
	write(mem, "MemTotal:       1000 kB\n")
	if _, err := memoryPercent(mem); err == nil {
		t.Error("memoryPercent without MemAvailable: want error")
	}
}

func TestPostAlertWebhook(t *testing.T) {
	got := make(chan storedAlert, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("webhook request %s %q", r.Method, r.Header.Get("Content-Type"))
		}
		body, _ := io.ReadAll(r.Body)
		var a storedAlert
		if err := json.Unmarshal(body, &a); err != nil {
			t.Errorf("webhook body %q: %v", body, err)
		}
		got <- a
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	a := storedAlert{ID: "a-1", Type: "security_alert", Timestamp: time.Now().UTC(),
		Data: map[string]interface{}{"title": "Host CPU above 90%", "status": "firing", "source": "host:n1"}}
	client := &http.Client{Timeout: hostAlertWebhookTimeout}
	if err := postAlertWebhook(context.Background(), client, srv.URL, a); err != nil {
		t.Fatalf("postAlertWebhook: %v", err)
	}
	b := <-got
	if b.ID != "a-1" || b.Data["title"] != "Host CPU above 90%" || b.Data["status"] != "firing" {
		t.Errorf("webhook received %+v", b)
	}

	failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer failing.Close()
	if err := postAlertWebhook(context.Background(), client, failing.URL, a); err == nil {
		t.Error("postAlertWebhook to a 500 endpoint: want error")
	}
}
