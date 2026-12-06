package services

import (
	"bufio"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/lib/pq"

	"github.com/khryptorgraphics/novacron/backend/core/vm"
)

// MonitoringService samples this host and the VMs it runs and stores the
// samples in node_metrics and vm_metrics. The tables are defined by migrations
// 000001 and 000023; the column comments of 000023 are the definition of each
// value's unit, and the statements below are the only writers.
//
// Every sample comes from the kernel (/proc and statfs); a value that cannot
// be read is stored as NULL, never estimated. Rows older than the retention
// (NOVACRON_METRICS_RETENTION) are deleted once an hour in bounded batches
// through the timestamp indexes of 000023.
type MonitoringService struct {
	db          *sql.DB
	nodeID      string
	storagePath string
	procRoot    string
	interval    time.Duration
	retention   time.Duration
	pruneBatch  int
	listVMs     func(ctx context.Context) []vmProcess

	mu      sync.Mutex
	running bool
	stop    chan struct{}
	done    chan struct{}

	// Previous counters, owned by the collection goroutine.
	prevHostCPU *cpuTimes
	prevVMCPU   map[string]vmCPUSample
	lastPrune   time.Time
}

const (
	defaultMetricsInterval  = 30 * time.Second
	defaultMetricsRetention = 7 * 24 * time.Hour
	minMetricsRetention     = time.Hour
	metricsPruneEvery       = time.Hour
	metricsPruneBatch       = 10000
	// USER_HZ: the unit of the tick counters in /proc/<pid>/stat. The kernel
	// reports them in 1/100 s on every architecture.
	userHZ = 100
)

// Statements: the single source of the metric SQL. Their real-Postgres test
// (monitoring_service_db_test.go) runs each one against the migrated schema.
const (
	insertNodeMetricSQL = `INSERT INTO node_metrics
		(node_id, cpu_usage, memory_usage, memory_percent, disk_usage, disk_percent,
		 network_rx_bytes, network_tx_bytes, load_average, timestamp)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::numeric[], $10)`

	// The vms row is the guard: a VM the manager knows but this database
	// does not (an incoming migration not yet registered) records nothing
	// instead of failing the vm_id foreign key.
	insertVMMetricSQL = `INSERT INTO vm_metrics
		(vm_id, cpu_usage, memory_usage, memory_percent, disk_read_bytes, disk_write_bytes, timestamp)
		SELECT id, $2::numeric, $3::bigint, $4::numeric, $5::bigint, $6::bigint, $7::timestamptz
		FROM vms WHERE id = $1::uuid`

	pruneVMMetricsSQL = `DELETE FROM vm_metrics WHERE id IN
		(SELECT id FROM vm_metrics WHERE timestamp < $1 LIMIT $2)`
	pruneNodeMetricsSQL = `DELETE FROM node_metrics WHERE id IN
		(SELECT id FROM node_metrics WHERE timestamp < $1 LIMIT $2)`
)

// vmProcess is one running VM and the host process that executes it (qemu for
// a KVM guest, the native command for a process VM).
type vmProcess struct {
	ID       string
	PID      int
	VCPUs    int
	MemoryMB int
}

// hostSample is one row of node_metrics; nil fields are stored as NULL.
type hostSample struct {
	CPUPct      *float64
	MemUsed     *int64
	MemPct      *float64
	DiskUsed    *int64
	DiskPct     *float64
	NetRx       *int64
	NetTx       *int64
	LoadAverage []float64
}

// vmSample is one row of vm_metrics; nil fields are stored as NULL.
type vmSample struct {
	VMID      string
	CPUPct    *float64
	MemUsed   *int64
	MemPct    *float64
	DiskRead  *int64
	DiskWrite *int64
}

type cpuTimes struct{ total, idle uint64 }

type vmCPUSample struct {
	pid     int
	start   uint64 // process start time in ticks: a restarted VM gets a new baseline
	ticks   uint64
	sampled time.Time
}

// NewMonitoringService returns a collector for this node. nodeID is the
// cluster node id (NOVACRON_NODE_ID) stored in node_metrics.node_id;
// storagePath is the VM storage directory whose filesystem is reported as the
// host's disk. vmManager may be nil, in which case only the host is sampled.
func NewMonitoringService(db *sql.DB, vmManager *vm.VMManager, nodeID, storagePath string) *MonitoringService {
	s := &MonitoringService{
		db:          db,
		nodeID:      nodeID,
		storagePath: storagePath,
		procRoot:    "/proc",
		interval:    defaultMetricsInterval,
		retention:   metricsRetention(),
		pruneBatch:  metricsPruneBatch,
		prevVMCPU:   make(map[string]vmCPUSample),
	}
	s.listVMs = func(ctx context.Context) []vmProcess { return runningVMProcesses(ctx, vmManager) }
	return s
}

// metricsRetention reads NOVACRON_METRICS_RETENTION as a Go duration. Unset or
// unparsable gives 7 days; values under one hour give one hour.
func metricsRetention() time.Duration {
	raw := strings.TrimSpace(os.Getenv("NOVACRON_METRICS_RETENTION"))
	if raw == "" {
		return defaultMetricsRetention
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		log.Printf("monitoring: NOVACRON_METRICS_RETENTION=%q is not a duration; using %s", raw, defaultMetricsRetention)
		return defaultMetricsRetention
	}
	if d < minMetricsRetention {
		return minMetricsRetention
	}
	return d
}

// Start samples immediately and then every interval until Stop.
func (s *MonitoringService) Start() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.running {
		return errors.New("monitoring service already running")
	}
	if s.db == nil {
		return errors.New("monitoring service needs a database")
	}
	s.running = true
	s.stop = make(chan struct{})
	s.done = make(chan struct{})
	go s.loop(s.stop, s.done)
	log.Printf("Monitoring service started (node %s, every %s, retention %s)", s.nodeID, s.interval, s.retention)
	return nil
}

// Stop ends the collection loop and waits for an in-flight sample to finish.
func (s *MonitoringService) Stop() error {
	s.mu.Lock()
	if !s.running {
		s.mu.Unlock()
		return nil
	}
	s.running = false
	close(s.stop)
	done := s.done
	s.mu.Unlock()
	<-done
	return nil
}

func (s *MonitoringService) loop(stop, done chan struct{}) {
	defer close(done)
	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()
	for {
		s.collectAndStore(time.Now())
		select {
		case <-ticker.C:
		case <-stop:
			return
		}
	}
}

// collectAndStore takes one host sample and one sample per running VM, stores
// them, and prunes expired rows when the last prune is an hour old.
func (s *MonitoringService) collectAndStore(now time.Time) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	if err := s.storeHostSample(ctx, s.sampleHost(), now); err != nil {
		log.Printf("Failed to store host metrics: %v", err)
	}
	for _, sample := range s.sampleVMs(ctx, now) {
		if err := s.storeVMSample(ctx, sample, now); err != nil {
			log.Printf("Failed to store VM metrics for %s: %v", sample.VMID, err)
		}
	}
	if now.Sub(s.lastPrune) >= metricsPruneEvery {
		if n, err := s.prune(ctx, now.Add(-s.retention)); err != nil {
			log.Printf("monitoring: prune of metrics older than %s failed: %v", s.retention, err)
		} else {
			s.lastPrune = now
			if n > 0 {
				log.Printf("monitoring: pruned %d metric rows older than %s", n, s.retention)
			}
		}
	}
}

func (s *MonitoringService) storeHostSample(ctx context.Context, h hostSample, now time.Time) error {
	var load interface{}
	if h.LoadAverage != nil {
		load = pq.Array(h.LoadAverage)
	}
	_, err := s.db.ExecContext(ctx, insertNodeMetricSQL,
		s.nodeID, h.CPUPct, h.MemUsed, h.MemPct, h.DiskUsed, h.DiskPct, h.NetRx, h.NetTx, load, now.UTC())
	return err
}

func (s *MonitoringService) storeVMSample(ctx context.Context, v vmSample, now time.Time) error {
	_, err := s.db.ExecContext(ctx, insertVMMetricSQL,
		v.VMID, v.CPUPct, v.MemUsed, v.MemPct, v.DiskRead, v.DiskWrite, now.UTC())
	return err
}

// prune deletes metric rows older than cutoff in batches, so one sweep after a
// long outage never holds a lock on the whole table. It returns the rows
// removed.
func (s *MonitoringService) prune(ctx context.Context, cutoff time.Time) (int64, error) {
	var total int64
	for _, stmt := range []string{pruneVMMetricsSQL, pruneNodeMetricsSQL} {
		for {
			res, err := s.db.ExecContext(ctx, stmt, cutoff.UTC(), s.pruneBatch)
			if err != nil {
				return total, err
			}
			n, err := res.RowsAffected()
			if err != nil {
				return total, err
			}
			total += n
			if n < int64(s.pruneBatch) {
				break
			}
		}
	}
	return total, nil
}

// sampleHost reads this host's counters. CPU is busy time since the previous
// sample, so the first sample after start stores NULL.
func (s *MonitoringService) sampleHost() hostSample {
	var h hostSample
	if cur, err := readCPUTimes(filepath.Join(s.procRoot, "stat")); err == nil {
		if prev := s.prevHostCPU; prev != nil && cur.total > prev.total {
			dt := float64(cur.total - prev.total)
			di := float64(cur.idle - prev.idle)
			h.CPUPct = pct(100 * (dt - di) / dt)
		}
		s.prevHostCPU = &cur
	}
	if total, avail, err := readMemInfo(filepath.Join(s.procRoot, "meminfo")); err == nil && total > 0 {
		used := total - avail
		h.MemUsed = &used
		h.MemPct = pct(100 * float64(used) / float64(total))
	}
	if used, size, err := filesystemUsage(s.storagePath); err == nil && size > 0 {
		h.DiskUsed = &used
		h.DiskPct = pct(100 * float64(used) / float64(size))
	}
	if rx, tx, err := readNetDev(filepath.Join(s.procRoot, "net", "dev")); err == nil {
		h.NetRx, h.NetTx = &rx, &tx
	}
	if load, err := readLoadAvg(filepath.Join(s.procRoot, "loadavg")); err == nil {
		h.LoadAverage = load
	}
	return h
}

// sampleVMs reads the process tree of every running VM: resident memory, CPU
// time since the previous sample, and storage I/O. VMs whose id is not a UUID
// have no vms row to attach a sample to and are skipped.
func (s *MonitoringService) sampleVMs(ctx context.Context, now time.Time) []vmSample {
	procs := s.listVMs(ctx)
	seen := make(map[string]bool, len(procs))
	if len(procs) == 0 {
		s.prevVMCPU = make(map[string]vmCPUSample)
		return nil
	}
	table, err := readProcTable(s.procRoot)
	if err != nil {
		log.Printf("monitoring: read process table: %v", err)
		return nil
	}
	pageSize := int64(os.Getpagesize())
	out := make([]vmSample, 0, len(procs))
	for _, p := range procs {
		if _, err := uuid.Parse(p.ID); err != nil || p.PID <= 0 {
			continue
		}
		root, ok := table.stats[p.PID]
		if !ok {
			continue
		}
		seen[p.ID] = true
		tree := table.descendants(p.PID)
		var ticks uint64
		var rssPages int64
		for _, pid := range tree {
			st := table.stats[pid]
			ticks += st.ticks
			rssPages += st.rssPages
		}
		sample := vmSample{VMID: p.ID}
		rss := rssPages * pageSize
		sample.MemUsed = &rss
		if p.MemoryMB > 0 {
			sample.MemPct = pctCap(100*float64(rss)/float64(int64(p.MemoryMB)<<20), 999.99)
		}
		if prev, ok := s.prevVMCPU[p.ID]; ok && prev.pid == p.PID && prev.start == root.start && ticks >= prev.ticks {
			if elapsed := now.Sub(prev.sampled).Seconds(); elapsed > 0 {
				vcpus := p.VCPUs
				if vcpus <= 0 {
					vcpus = 1
				}
				busy := float64(ticks-prev.ticks) / userHZ
				sample.CPUPct = pct(100 * busy / (elapsed * float64(vcpus)))
			}
		}
		s.prevVMCPU[p.ID] = vmCPUSample{pid: p.PID, start: root.start, ticks: ticks, sampled: now}
		if read, write, ok := table.treeIO(s.procRoot, tree); ok {
			sample.DiskRead, sample.DiskWrite = &read, &write
		}
		out = append(out, sample)
	}
	for id := range s.prevVMCPU {
		if !seen[id] {
			delete(s.prevVMCPU, id)
		}
	}
	return out
}

// runningVMProcesses lists the manager's running VMs with the pid their
// driver reports.
func runningVMProcesses(ctx context.Context, m *vm.VMManager) []vmProcess {
	if m == nil {
		return nil
	}
	var out []vmProcess
	for id, v := range m.ListVMs() {
		if v.State() != vm.StateRunning {
			continue
		}
		cfg := v.Config()
		driver, err := m.GetDriverForConfig(cfg)
		if err != nil {
			continue
		}
		info, err := driver.GetInfo(ctx, id)
		if err != nil || info == nil || info.PID <= 0 {
			continue
		}
		out = append(out, vmProcess{ID: id, PID: info.PID, VCPUs: cfg.VCPUs, MemoryMB: cfg.MemoryMB})
	}
	return out
}

// pct rounds to the two decimals of the DECIMAL(5,2) columns and clamps to
// [0, 100].
func pct(v float64) *float64 { return pctCap(v, 100) }

func pctCap(v, max float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	v = math.Round(math.Min(math.Max(v, 0), max)*100) / 100
	return &v
}

// readCPUTimes parses the aggregate "cpu" line of /proc/stat. guest and
// guest_nice are already counted in user and nice, so only the first eight
// fields make up the total; idle includes iowait.
func readCPUTimes(path string) (cpuTimes, error) {
	f, err := os.Open(path)
	if err != nil {
		return cpuTimes{}, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 5 || fields[0] != "cpu" {
			continue
		}
		var t cpuTimes
		for i, raw := range fields[1:] {
			if i >= 8 {
				break
			}
			v, err := strconv.ParseUint(raw, 10, 64)
			if err != nil {
				return cpuTimes{}, fmt.Errorf("%s: bad cpu field %q", path, raw)
			}
			t.total += v
			if i == 3 || i == 4 {
				t.idle += v
			}
		}
		return t, nil
	}
	if err := sc.Err(); err != nil {
		return cpuTimes{}, err
	}
	return cpuTimes{}, fmt.Errorf("%s: no cpu line", path)
}

// readMemInfo returns MemTotal and MemAvailable in bytes.
func readMemInfo(path string) (total, avail int64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	var haveTotal, haveAvail bool
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		v, perr := strconv.ParseInt(fields[1], 10, 64)
		if perr != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total, haveTotal = v<<10, true
		case "MemAvailable:":
			avail, haveAvail = v<<10, true
		}
	}
	if err := sc.Err(); err != nil {
		return 0, 0, err
	}
	if !haveTotal || !haveAvail {
		return 0, 0, fmt.Errorf("%s: MemTotal or MemAvailable missing", path)
	}
	return total, avail, nil
}

// filesystemUsage reports bytes used and the usable size (used + available to
// unprivileged users, as df computes Use%) of the filesystem holding path. A
// storage directory that does not exist yet is measured at its nearest
// existing ancestor, the filesystem it will be created on.
func filesystemUsage(path string) (used, size int64, err error) {
	if path == "" {
		return 0, 0, errors.New("no storage path")
	}
	p := filepath.Clean(path)
	for {
		var st syscall.Statfs_t
		err = syscall.Statfs(p, &st)
		if err == nil {
			bs := int64(st.Bsize)
			used = int64(st.Blocks-st.Bfree) * bs
			return used, used + int64(st.Bavail)*bs, nil
		}
		parent := filepath.Dir(p)
		if !errors.Is(err, syscall.ENOENT) || parent == p {
			return 0, 0, err
		}
		p = parent
	}
}

// readNetDev sums received and sent bytes over every interface except
// loopback.
func readNetDev(path string) (rx, tx int64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		name, rest, ok := strings.Cut(sc.Text(), ":")
		if !ok || strings.TrimSpace(name) == "lo" {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) < 9 {
			continue
		}
		r, err1 := strconv.ParseInt(fields[0], 10, 64)
		t, err2 := strconv.ParseInt(fields[8], 10, 64)
		if err1 != nil || err2 != nil {
			continue
		}
		rx += r
		tx += t
	}
	return rx, tx, sc.Err()
}

// readLoadAvg returns the 1, 5 and 15 minute load averages, clamped to the
// DECIMAL(5,2) range of node_metrics.load_average.
func readLoadAvg(path string) ([]float64, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	fields := strings.Fields(string(raw))
	if len(fields) < 3 {
		return nil, fmt.Errorf("%s: want 3 load averages", path)
	}
	out := make([]float64, 3)
	for i := range out {
		v, err := strconv.ParseFloat(fields[i], 64)
		if err != nil {
			return nil, fmt.Errorf("%s: bad load average %q", path, fields[i])
		}
		out[i] = *pctCap(v, 999.99)
	}
	return out, nil
}

// procStat is what the collector needs from /proc/<pid>/stat.
type procStat struct {
	ppid     int
	ticks    uint64 // utime + stime
	start    uint64
	rssPages int64
}

type procTable struct {
	stats    map[int]procStat
	children map[int][]int
}

// readProcTable reads every process's stat line once per sample. Processes
// that exit while the directory is read are skipped.
func readProcTable(root string) (*procTable, error) {
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil, err
	}
	t := &procTable{stats: make(map[int]procStat, len(entries)), children: make(map[int][]int)}
	for _, e := range entries {
		pid, err := strconv.Atoi(e.Name())
		if err != nil || pid <= 0 {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(root, e.Name(), "stat"))
		if err != nil {
			continue
		}
		st, err := parseProcStat(string(raw))
		if err != nil {
			continue
		}
		t.stats[pid] = st
		t.children[st.ppid] = append(t.children[st.ppid], pid)
	}
	return t, nil
}

// parseProcStat parses a /proc/<pid>/stat line. The command name is in
// parentheses and may itself contain spaces and parentheses, so fields are
// counted from the last ')'.
func parseProcStat(line string) (procStat, error) {
	end := strings.LastIndexByte(line, ')')
	if end < 0 {
		return procStat{}, errors.New("stat: no command name")
	}
	f := strings.Fields(line[end+1:])
	// f[0] is field 3 (state); utime and stime are fields 14 and 15,
	// starttime 22, rss 24.
	if len(f) < 22 {
		return procStat{}, errors.New("stat: too few fields")
	}
	ppid, err1 := strconv.Atoi(f[1])
	utime, err2 := strconv.ParseUint(f[11], 10, 64)
	stime, err3 := strconv.ParseUint(f[12], 10, 64)
	start, err4 := strconv.ParseUint(f[19], 10, 64)
	rss, err5 := strconv.ParseInt(f[21], 10, 64)
	if err := errors.Join(err1, err2, err3, err4, err5); err != nil {
		return procStat{}, fmt.Errorf("stat: %w", err)
	}
	if rss < 0 {
		rss = 0
	}
	return procStat{ppid: ppid, ticks: utime + stime, start: start, rssPages: rss}, nil
}

// descendants returns pid and every process below it.
func (t *procTable) descendants(pid int) []int {
	out := []int{pid}
	for i := 0; i < len(out); i++ {
		out = append(out, t.children[out[i]]...)
	}
	return out
}

// treeIO sums read_bytes and write_bytes of /proc/<pid>/io over the tree. ok
// is false when the root's file is unreadable (another user's process); a
// child that exited meanwhile is skipped.
func (t *procTable) treeIO(root string, tree []int) (read, write int64, ok bool) {
	for i, pid := range tree {
		r, w, err := readProcIO(filepath.Join(root, strconv.Itoa(pid), "io"))
		if err != nil {
			if i == 0 {
				return 0, 0, false
			}
			continue
		}
		read += r
		write += w
	}
	return read, write, true
}

func readProcIO(path string) (read, write int64, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()
	var haveR, haveW bool
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		key, val, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		v, perr := strconv.ParseInt(strings.TrimSpace(val), 10, 64)
		if perr != nil {
			continue
		}
		switch key {
		case "read_bytes":
			read, haveR = v, true
		case "write_bytes":
			write, haveW = v, true
		}
	}
	if err := sc.Err(); err != nil {
		return 0, 0, err
	}
	if !haveR || !haveW {
		return 0, 0, fmt.Errorf("%s: read_bytes or write_bytes missing", path)
	}
	return read, write, nil
}
