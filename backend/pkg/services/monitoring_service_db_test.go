package services

import (
	"bytes"
	"context"
	"database/sql"
	"log"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/lib/pq"
)

// These tests execute the metric statements against a real PostgreSQL with
// every migration applied: sqlmock only compares statement text and cannot
// catch a column or table the schema lacks, which is what made the collector
// log "Failed to store" every 30 s. They run when NOVACRON_TEST_DATABASE_URL
// names a server (any database on it; each test creates and drops its own).

func openMetricsTestDB(t *testing.T) *sql.DB {
	t.Helper()
	raw := os.Getenv("NOVACRON_TEST_DATABASE_URL")
	if raw == "" {
		t.Skip("skip: NOVACRON_TEST_DATABASE_URL is not set (real-Postgres metric schema test)")
	}
	if _, err := exec.LookPath("psql"); err != nil {
		t.Skip("skip: psql is needed to apply the migration files")
	}
	admin, err := sql.Open("postgres", raw)
	if err != nil {
		t.Fatalf("open %s: %v", "NOVACRON_TEST_DATABASE_URL", err)
	}
	if err := admin.Ping(); err != nil {
		admin.Close()
		t.Fatalf("NOVACRON_TEST_DATABASE_URL is set but unreachable: %v", err)
	}
	name := "novacron_metrics_" + strings.ToLower(strings.NewReplacer("/", "_", "-", "_").Replace(t.Name()))
	if len(name) > 63 {
		name = name[:63]
	}
	_, _ = admin.Exec(`DROP DATABASE IF EXISTS "` + name + `"`)
	if _, err := admin.Exec(`CREATE DATABASE "` + name + `"`); err != nil {
		admin.Close()
		t.Fatalf("create database: %v", err)
	}
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse NOVACRON_TEST_DATABASE_URL: %v", err)
	}
	u.Path = "/" + name
	dsn := u.String()

	_, thisFile, _, _ := runtime.Caller(0)
	dir := filepath.Join(filepath.Dir(thisFile), "..", "..", "..", "database", "migrations")
	ups, err := filepath.Glob(filepath.Join(dir, "*.up.sql"))
	if err != nil || len(ups) == 0 {
		t.Fatalf("no migrations under %s: %v", dir, err)
	}
	sort.Strings(ups)
	for _, f := range ups {
		if out, err := exec.Command("psql", dsn, "-q", "-v", "ON_ERROR_STOP=1", "-f", f).CombinedOutput(); err != nil {
			t.Fatalf("apply %s: %v: %s", filepath.Base(f), err, out)
		}
	}
	db, err := sql.Open("postgres", dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		db.Close()
		_, _ = admin.Exec(`DROP DATABASE IF EXISTS "` + name + `" WITH (FORCE)`)
		admin.Close()
	})
	return db
}

func insertTestVM(t *testing.T, db *sql.DB, id string) {
	t.Helper()
	if _, err := db.Exec(`INSERT INTO vms (id, name, node_id, state, cpu_cores, memory_mb, disk_gb)
		VALUES ($1, 'metrics-it', 'itest-node', 'running', 1, 64, 1)`, id); err != nil {
		t.Fatalf("insert vm: %v", err)
	}
}

// TestMetricsDBCollectAndStore runs the collector's own cycle (real /proc,
// a real process as the VM) twice against the migrated schema: no store
// error is logged and the rows hold the values in the units 000023 defines.
func TestMetricsDBCollectAndStore(t *testing.T) {
	db := openMetricsTestDB(t)
	insertTestVM(t, db, testVMID)
	if _, err := os.Stat("/proc/self/stat"); err != nil {
		t.Skipf("skip: no procfs: %v", err)
	}
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Skipf("skip: cannot start sleep: %v", err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })

	s := &MonitoringService{db: db, nodeID: "itest-node", storagePath: t.TempDir(), procRoot: "/proc",
		retention: time.Hour, pruneBatch: metricsPruneBatch, prevVMCPU: map[string]vmCPUSample{},
		listVMs: func(context.Context) []vmProcess {
			return []vmProcess{
				{ID: testVMID, PID: cmd.Process.Pid, VCPUs: 1, MemoryMB: 64},
				// Known to the manager, absent from vms: stores nothing, fails nothing.
				{ID: "0b7e6a7c-1111-4222-8333-944455556666", PID: cmd.Process.Pid, VCPUs: 1, MemoryMB: 64},
			}
		}}

	var logs bytes.Buffer
	log.SetOutput(&logs)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	start := time.Now()
	s.collectAndStore(start)
	time.Sleep(1100 * time.Millisecond) // /proc/stat counts in 10 ms ticks
	s.collectAndStore(time.Now())
	log.SetOutput(os.Stderr)
	if strings.Contains(logs.String(), "Failed to store") || strings.Contains(logs.String(), "failed") {
		t.Fatalf("collector logged an error against the migrated schema:\n%s", logs.String())
	}

	var nodeRows, cpuRows int
	var memUsed, diskUsed sql.NullInt64
	var load pq.Float64Array
	if err := db.QueryRow(`SELECT COUNT(*), COUNT(cpu_usage) FROM node_metrics WHERE node_id = 'itest-node'`).
		Scan(&nodeRows, &cpuRows); err != nil {
		t.Fatal(err)
	}
	if nodeRows != 2 || cpuRows != 1 {
		t.Fatalf("node_metrics rows = %d (with cpu %d), want 2 (1: the first has no previous counters)", nodeRows, cpuRows)
	}
	if err := db.QueryRow(`SELECT memory_usage, disk_usage, load_average FROM node_metrics
		WHERE node_id = 'itest-node' ORDER BY timestamp DESC LIMIT 1`).Scan(&memUsed, &diskUsed, &load); err != nil {
		t.Fatal(err)
	}
	if !memUsed.Valid || memUsed.Int64 < 1<<20 || !diskUsed.Valid || diskUsed.Int64 <= 0 || len(load) != 3 {
		t.Fatalf("node row memory=%v disk=%v load=%v, want bytes and 3 load averages", memUsed, diskUsed, load)
	}

	var vmRows, vmCPURows int
	var rss sql.NullInt64
	var memPct sql.NullFloat64
	if err := db.QueryRow(`SELECT COUNT(*), COUNT(cpu_usage), MAX(memory_usage), MAX(memory_percent)
		FROM vm_metrics WHERE vm_id = $1`, testVMID).Scan(&vmRows, &vmCPURows, &rss, &memPct); err != nil {
		t.Fatal(err)
	}
	if vmRows != 2 || vmCPURows != 1 || !rss.Valid || rss.Int64 <= 0 || !memPct.Valid {
		t.Fatalf("vm_metrics rows=%d cpu=%d rss=%v pct=%v, want 2 rows of resident bytes", vmRows, vmCPURows, rss, memPct)
	}
	var total int
	if err := db.QueryRow(`SELECT COUNT(*) FROM vm_metrics`).Scan(&total); err != nil || total != 2 {
		t.Fatalf("vm_metrics total = %d (%v), want 2: the VM without a vms row must store nothing", total, err)
	}
}

// TestMetricsDBPrune deletes only rows older than the cutoff, in batches, on
// both tables.
func TestMetricsDBPrune(t *testing.T) {
	db := openMetricsTestDB(t)
	insertTestVM(t, db, testVMID)
	now := time.Now().UTC()
	old, fresh := now.Add(-10*24*time.Hour), now.Add(-time.Minute)
	s := &MonitoringService{db: db, nodeID: "itest-node", pruneBatch: 2}
	ctx := context.Background()
	for i := range 5 {
		if err := s.storeHostSample(ctx, hostSample{}, old.Add(time.Duration(i)*time.Second)); err != nil {
			t.Fatal(err)
		}
		if err := s.storeVMSample(ctx, vmSample{VMID: testVMID}, old.Add(time.Duration(i)*time.Second)); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.storeHostSample(ctx, hostSample{}, fresh); err != nil {
		t.Fatal(err)
	}
	if err := s.storeVMSample(ctx, vmSample{VMID: testVMID}, fresh); err != nil {
		t.Fatal(err)
	}

	n, err := s.prune(ctx, now.Add(-7*24*time.Hour))
	if err != nil || n != 10 {
		t.Fatalf("prune = %d, %v; want 10 rows (5 per table, batches of 2)", n, err)
	}
	for _, table := range []string{"vm_metrics", "node_metrics"} {
		var left int
		var ts time.Time
		if err := db.QueryRow(`SELECT COUNT(*), MAX(timestamp) FROM `+table).Scan(&left, &ts); err != nil {
			t.Fatal(err)
		}
		if left != 1 || ts.Sub(fresh).Abs() > time.Millisecond {
			t.Fatalf("%s after prune: %d rows, newest %s; want only the fresh row", table, left, ts)
		}
	}
}
