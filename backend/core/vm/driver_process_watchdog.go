package vm

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// watchdogInterval is how often the fallback watchdog samples a process tree.
const watchdogInterval = 100 * time.Millisecond

// processWatchdog enforces memory and process-count limits on one process VM
// without cgroups: it samples the tree rooted at the spawned process and kills
// the whole tree once a limit is passed. See ProcessLimits for what this can
// and cannot guarantee.
type processWatchdog struct {
	root   int
	limits ProcessLimits

	mu     sync.Mutex
	reason string
}

// treeSample is one observation of a process tree.
type treeSample struct {
	pids     []int
	rssBytes int64
}

// procParent returns the parent pid of pid from /proc/<pid>/stat.
func procParent(pid int) (int, bool) {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return 0, false
	}
	s := string(data)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return 0, false
	}
	f := strings.Fields(s[i+1:])
	if len(f) < 2 {
		return 0, false
	}
	ppid, err := strconv.Atoi(f[1])
	return ppid, err == nil
}

// procRSSBytes is the resident set size of pid (/proc/<pid>/statm field 2).
func procRSSBytes(pid int) int64 {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/statm")
	if err != nil {
		return 0
	}
	f := strings.Fields(string(data))
	if len(f) < 2 {
		return 0
	}
	pages, _ := strconv.ParseInt(f[1], 10, 64)
	return pages * int64(os.Getpagesize())
}

// sampleTree collects root and every live descendant of it.
func sampleTree(root int) treeSample {
	children := map[int][]int{}
	if entries, err := os.ReadDir("/proc"); err == nil {
		for _, e := range entries {
			pid, err := strconv.Atoi(e.Name())
			if err != nil {
				continue
			}
			if ppid, ok := procParent(pid); ok {
				children[ppid] = append(children[ppid], pid)
			}
		}
	}
	var s treeSample
	if _, ok := procParent(root); !ok {
		return s
	}
	queue := []int{root}
	seen := map[int]bool{root: true}
	for len(queue) > 0 {
		pid := queue[0]
		queue = queue[1:]
		s.pids = append(s.pids, pid)
		s.rssBytes += procRSSBytes(pid)
		for _, c := range children[pid] {
			if !seen[c] {
				seen[c] = true
				queue = append(queue, c)
			}
		}
	}
	return s
}

// verdict returns the reason a sample breaks the limits, or "".
func (w *processWatchdog) verdict(s treeSample) string {
	if w.limits.MemoryMB > 0 && s.rssBytes > int64(w.limits.MemoryMB)<<20 {
		return fmt.Sprintf("memory limit exceeded: resident memory %d MiB passed the %d MiB limit; killed by the novacron watchdog",
			s.rssBytes>>20, w.limits.MemoryMB)
	}
	if w.limits.PIDs > 0 && len(s.pids) > w.limits.PIDs {
		return fmt.Sprintf("process limit exceeded: %d processes passed the %d-process limit; killed by the novacron watchdog",
			len(s.pids), w.limits.PIDs)
	}
	return ""
}

// run samples until done is closed or a limit is passed, in which case it
// records the reason and SIGKILLs the process group and every tree member.
func (w *processWatchdog) run(done <-chan struct{}) {
	t := time.NewTicker(watchdogInterval)
	defer t.Stop()
	for {
		select {
		case <-done:
			return
		case <-t.C:
		}
		s := sampleTree(w.root)
		reason := w.verdict(s)
		if reason == "" {
			continue
		}
		w.mu.Lock()
		w.reason = reason
		w.mu.Unlock()
		signalProcess(w.root, syscall.SIGKILL)
		for _, pid := range s.pids {
			_ = syscall.Kill(pid, syscall.SIGKILL)
		}
		return
	}
}

// exitReason is the recorded reason, or "" when the watchdog never fired.
func (w *processWatchdog) exitReason() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.reason
}
