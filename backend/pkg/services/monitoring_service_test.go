package services

import (
	"context"
	"database/sql/driver"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/lib/pq"
)

const testVMID = "5f0c3c1e-8f7a-4d7e-9a51-0b1d2e3f4a5b"

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fakeProcRoot writes the host counter files sampleHost reads.
func fakeProcRoot(t *testing.T, cpuLine string) string {
	t.Helper()
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "stat"), cpuLine+"\ncpu0 1 2 3 4 5 6 7 8 0 0\nintr 1\n")
	writeFile(t, filepath.Join(root, "meminfo"),
		"MemTotal:       16384 kB\nMemFree:         1024 kB\nMemAvailable:    4096 kB\nBuffers: 1 kB\n")
	writeFile(t, filepath.Join(root, "net", "dev"),
		"Inter-|   Receive                            |  Transmit\n"+
			" face |bytes    packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed\n"+
			"    lo: 999999 10 0 0 0 0 0 0 999999 10 0 0 0 0 0 0\n"+
			"  eth0: 1000 10 0 0 0 0 0 0 300 3 0 0 0 0 0 0\n"+
			" wlan0:  24 1 0 0 0 0 0 0 7 1 0 0 0 0 0 0\n")
	writeFile(t, filepath.Join(root, "loadavg"), "0.52 1.25 1234.5 2/345 6789\n")
	return root
}

func TestSampleHostFromProcCounters(t *testing.T) {
	// user nice system idle iowait irq softirq steal guest guest_nice
	root := fakeProcRoot(t, "cpu  100 0 100 700 100 0 0 0 50 0")
	s := &MonitoringService{procRoot: root, storagePath: filepath.Join(t.TempDir(), "not", "created", "yet")}

	first := s.sampleHost()
	if first.CPUPct != nil {
		t.Fatalf("first sample cpu = %v, want NULL (no previous counters)", *first.CPUPct)
	}
	if first.MemUsed == nil || *first.MemUsed != (16384-4096)<<10 {
		t.Fatalf("memory used = %v, want MemTotal-MemAvailable in bytes (%d)", first.MemUsed, (16384-4096)<<10)
	}
	if first.MemPct == nil || *first.MemPct != 75 {
		t.Fatalf("memory percent = %v, want 75", first.MemPct)
	}
	if first.NetRx == nil || *first.NetRx != 1024 || first.NetTx == nil || *first.NetTx != 307 {
		t.Fatalf("net rx/tx = %v/%v, want 1024/307 (loopback excluded)", first.NetRx, first.NetTx)
	}
	if want := []float64{0.52, 1.25, 999.99}; len(first.LoadAverage) != 3 ||
		first.LoadAverage[0] != want[0] || first.LoadAverage[1] != want[1] || first.LoadAverage[2] != want[2] {
		t.Fatalf("load = %v, want %v (clamped to DECIMAL(5,2))", first.LoadAverage, want)
	}
	if first.DiskUsed == nil || *first.DiskUsed <= 0 || first.DiskPct == nil {
		t.Fatalf("disk = %v/%v, want the filesystem of the nearest existing ancestor", first.DiskUsed, first.DiskPct)
	}

	// total +200 (user +50, system +50, idle +50, iowait +50; guest is part of
	// user and must not be added again), idle+iowait +100 -> 50% busy.
	writeFile(t, filepath.Join(root, "stat"), "cpu  150 0 150 750 150 0 0 0 999 0\n")
	second := s.sampleHost()
	if second.CPUPct == nil || *second.CPUPct != 50 {
		t.Fatalf("second sample cpu = %v, want 50 (busy/total since the previous sample, guest not double-counted)", second.CPUPct)
	}
}

func TestParseProcStatCommandWithSpacesAndParens(t *testing.T) {
	// Fields after the command: state ppid pgrp session tty tpgid flags minflt
	// cminflt majflt cmajflt utime stime cutime cstime priority nice threads
	// itrealvalue starttime vsize rss ...
	line := "4242 (qemu (vm) x) S 17 4242 4242 0 -1 4194560 10 0 0 0 250 50 0 0 20 0 3 0 98765 123456 789 18446744073709551615 0 0"
	st, err := parseProcStat(line)
	if err != nil {
		t.Fatal(err)
	}
	if st.ppid != 17 || st.ticks != 300 || st.start != 98765 || st.rssPages != 789 {
		t.Fatalf("parsed %+v, want ppid 17 ticks 300 start 98765 rss 789", st)
	}
	if _, err := parseProcStat("12 (short) S 1 2"); err == nil {
		t.Fatal("truncated stat line parsed without error")
	}
}

// TestSampleVMsReadsTheProcessTree runs a real process tree (sh with a child
// that allocates and burns CPU) and samples it through the real /proc.
func TestSampleVMsReadsTheProcessTree(t *testing.T) {
	if _, err := os.Stat("/proc/self/stat"); err != nil {
		t.Skipf("skip: no procfs: %v", err)
	}
	cmd := exec.Command("sh", "-c", `sh -c 'i=0; while [ $i -lt 2000000 ]; do i=$((i+1)); done; sleep 30' & wait`)
	if err := cmd.Start(); err != nil {
		t.Skipf("skip: cannot start sh: %v", err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })

	vms := []vmProcess{
		{ID: testVMID, PID: cmd.Process.Pid, VCPUs: 1, MemoryMB: 64},
		{ID: "not-a-uuid", PID: cmd.Process.Pid},             // no vms row can hold it
		{ID: "0b7e6a7c-1111-4222-8333-944455556666", PID: 0}, // driver reported no pid
	}
	s := &MonitoringService{procRoot: "/proc", prevVMCPU: map[string]vmCPUSample{},
		listVMs: func(context.Context) []vmProcess { return vms }}

	var tree []int
	deadline := time.Now().Add(5 * time.Second)
	for len(tree) < 2 && time.Now().Before(deadline) {
		table, err := readProcTable("/proc")
		if err != nil {
			t.Fatal(err)
		}
		tree = table.descendants(cmd.Process.Pid)
		time.Sleep(20 * time.Millisecond)
	}
	if len(tree) < 2 {
		t.Fatalf("process tree of %d = %v, want the child too", cmd.Process.Pid, tree)
	}

	t0 := time.Now()
	first := s.sampleVMs(context.Background(), t0)
	if len(first) != 1 || first[0].VMID != testVMID {
		t.Fatalf("samples = %+v, want exactly the UUID VM with a pid", first)
	}
	if first[0].CPUPct != nil {
		t.Fatalf("first cpu = %v, want NULL", *first[0].CPUPct)
	}
	if first[0].MemUsed == nil || *first[0].MemUsed <= 0 || first[0].MemPct == nil {
		t.Fatalf("memory = %v/%v, want the resident bytes of the tree", first[0].MemUsed, first[0].MemPct)
	}
	if first[0].DiskRead == nil || first[0].DiskWrite == nil {
		t.Fatalf("disk io = %v/%v, want /proc/<pid>/io of our own process tree", first[0].DiskRead, first[0].DiskWrite)
	}

	time.Sleep(300 * time.Millisecond)
	second := s.sampleVMs(context.Background(), time.Now())
	if len(second) != 1 || second[0].CPUPct == nil {
		t.Fatalf("second sample = %+v, want a CPU percent from the tick delta", second)
	}
	if *second[0].CPUPct <= 0 || *second[0].CPUPct > 100 {
		t.Fatalf("cpu = %v, want (0,100] while the child loops", *second[0].CPUPct)
	}

	// The VM went away: its baseline is dropped so a restart starts fresh.
	vms = nil
	if got := s.sampleVMs(context.Background(), time.Now()); len(got) != 0 || len(s.prevVMCPU) != 0 {
		t.Fatalf("after the VM stopped: samples %v, baselines %v; want none", got, s.prevVMCPU)
	}
}

func TestMetricsRetentionEnv(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		want time.Duration
	}{
		{"", 7 * 24 * time.Hour},
		{"72h", 72 * time.Hour},
		{"10m", time.Hour},
		{"forever", 7 * 24 * time.Hour},
	} {
		t.Setenv("NOVACRON_METRICS_RETENTION", tc.raw)
		if got := metricsRetention(); got != tc.want {
			t.Errorf("NOVACRON_METRICS_RETENTION=%q: %s, want %s", tc.raw, got, tc.want)
		}
	}
}

func TestStoreSamplesSQL(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(sqlmock.QueryMatcherEqual))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	s := &MonitoringService{db: db, nodeID: "fab-a"}
	now := time.Date(2026, 12, 5, 10, 0, 0, 0, time.FixedZone("x", 3600))
	cpu, used, memPct := 12.5, int64(1<<30), 50.0

	mock.ExpectExec(insertNodeMetricSQL).WithArgs(
		"fab-a", cpu, used, memPct, nil, nil, nil, nil, pqArray{1, 2, 3}, now.UTC(),
	).WillReturnResult(sqlmock.NewResult(0, 1))
	if err := s.storeHostSample(context.Background(), hostSample{CPUPct: &cpu, MemUsed: &used, MemPct: &memPct,
		LoadAverage: []float64{1, 2, 3}}, now); err != nil {
		t.Fatalf("store host: %v", err)
	}

	read, write := int64(10), int64(20)
	mock.ExpectExec(insertVMMetricSQL).WithArgs(testVMID, nil, used, nil, read, write, now.UTC()).
		WillReturnResult(sqlmock.NewResult(0, 1))
	if err := s.storeVMSample(context.Background(), vmSample{VMID: testVMID, MemUsed: &used, DiskRead: &read, DiskWrite: &write}, now); err != nil {
		t.Fatalf("store vm: %v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// pqArray matches the driver value pq.Array produces for a []float64.
type pqArray []float64

func (a pqArray) Match(v driver.Value) bool {
	want, err := pq.Array([]float64(a)).Value()
	return err == nil && v == want
}

func TestPruneDeletesInBatchesUntilShort(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.QueryMatcherOption(sqlmock.QueryMatcherEqual))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	s := &MonitoringService{db: db, pruneBatch: 3}
	cutoff := time.Date(2026, 11, 28, 0, 0, 0, 0, time.UTC)
	mock.ExpectExec(pruneVMMetricsSQL).WithArgs(cutoff, 3).WillReturnResult(sqlmock.NewResult(0, 3))
	mock.ExpectExec(pruneVMMetricsSQL).WithArgs(cutoff, 3).WillReturnResult(sqlmock.NewResult(0, 1))
	mock.ExpectExec(pruneNodeMetricsSQL).WithArgs(cutoff, 3).WillReturnResult(sqlmock.NewResult(0, 0))
	n, err := s.prune(context.Background(), cutoff)
	if err != nil || n != 4 {
		t.Fatalf("prune = %d, %v; want 4 rows", n, err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}
