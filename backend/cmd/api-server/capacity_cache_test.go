package main

import (
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type capacityTestClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *capacityTestClock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *capacityTestClock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func newTestCapacityCache(probe func(map[string]string, string) (NodeCapacity, error)) (*peerCapacityCache, *capacityTestClock) {
	clock := &capacityTestClock{t: time.Unix(1_700_000_000, 0)}
	c := newPeerCapacityCache()
	c.probe = probe
	c.now = clock.now
	return c, clock
}

// The heartbeat's observation is served to requests without a probe while it
// is fresh; past the bound, or once forgotten, the request probes again.
func TestPeerCapacityCacheServesHeartbeatEntryWithinBound(t *testing.T) {
	var probes atomic.Int32
	cache, clock := newTestCapacityCache(func(_ map[string]string, addr string) (NodeCapacity, error) {
		probes.Add(1)
		return NodeCapacity{MemTotalMB: 2048, Reachable: true}, nil
	})
	peers := map[string]string{"node-b": "10.0.0.2:8090"}

	cache.record("node-b", "10.0.0.2:8090", NodeCapacity{MemTotalMB: 4096, Reachable: true}, nil)
	clock.advance(peerCapacityMaxAge)
	if got := cache.capacity(peers, "node-b", false); got.MemTotalMB != 4096 || got.NodeID != "node-b" || got.Addr != "10.0.0.2:8090" || probes.Load() != 0 {
		t.Fatalf("fresh entry: got %+v after %d probes", got, probes.Load())
	}

	clock.advance(time.Second)
	if got := cache.capacity(peers, "node-b", false); got.MemTotalMB != 2048 || probes.Load() != 1 {
		t.Fatalf("stale entry must be re-probed: got %+v after %d probes", got, probes.Load())
	}

	cache.forget("node-b")
	cache.capacity(peers, "node-b", false)
	if probes.Load() != 2 {
		t.Fatalf("forgotten entry must be re-probed, probes=%d", probes.Load())
	}
}

// waitProbes waits until n probes have finished recording.
func waitProbes(t *testing.T, c *peerCapacityCache, nodeID string, probes *atomic.Int32, n int32) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		c.mu.Lock()
		_, inflight := c.inflight[nodeID]
		c.mu.Unlock()
		if probes.Load() >= n && !inflight {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("waited for %d probes of %s, saw %d", n, nodeID, probes.Load())
}

// A peer never observed answers unreachable at once instead of waiting for
// its first probe (a dead peer used to stall requests for the 5 s timeout
// right after start); the background probe's result is served next.
func TestPeerCapacityCacheColdPeerDoesNotBlock(t *testing.T) {
	var probes atomic.Int32
	release := make(chan struct{})
	cache, _ := newTestCapacityCache(func(map[string]string, string) (NodeCapacity, error) {
		<-release
		probes.Add(1)
		return NodeCapacity{MemTotalMB: 2048, Reachable: true}, nil
	})
	peers := map[string]string{"node-b": "10.0.0.2:8090"}
	for range 3 {
		got := cache.capacity(peers, "node-b", false)
		if got.Reachable || got.NodeID != "node-b" || got.Addr != "10.0.0.2:8090" {
			t.Fatalf("cold peer while its probe runs: got %+v", got)
		}
	}
	close(release)
	waitProbes(t, cache, "node-b", &probes, 1)
	if got := cache.capacity(peers, "node-b", false); !got.Reachable || got.MemTotalMB != 2048 || probes.Load() != 1 {
		t.Fatalf("after the first probe: got %+v, probes=%d", got, probes.Load())
	}
}

// An unreachable peer is cached as unreachable: a dead peer costs one probe
// per bound, not one per request.
func TestPeerCapacityCacheKeepsUnreachableOutcome(t *testing.T) {
	var probes atomic.Int32
	cache, _ := newTestCapacityCache(func(map[string]string, string) (NodeCapacity, error) {
		probes.Add(1)
		return NodeCapacity{MemTotalMB: 9999, Reachable: true}, errors.New("dial timeout")
	})
	peers := map[string]string{"dead": "192.0.2.1:18196"}
	cache.capacity(peers, "dead", false)
	waitProbes(t, cache, "dead", &probes, 1)
	for range 3 {
		got := cache.capacity(peers, "dead", false)
		if got.Reachable || got.MemTotalMB != 0 || got.NodeID != "dead" || got.Addr != "192.0.2.1:18196" {
			t.Fatalf("unreachable peer reported as %+v", got)
		}
	}
	if probes.Load() != 1 {
		t.Fatalf("dead peer probed %d times, want 1", probes.Load())
	}
}

// A peer re-registered at another address is never answered from the old
// address's entry, and peers no longer registered are dropped.
func TestPeerCapacityCacheKeysOnAddress(t *testing.T) {
	var probes atomic.Int32
	cache, _ := newTestCapacityCache(func(map[string]string, string) (NodeCapacity, error) {
		probes.Add(1)
		return NodeCapacity{Reachable: true}, nil
	})
	cache.record("node-b", "10.0.0.2:8090", NodeCapacity{Reachable: true}, nil)
	if got := cache.capacity(map[string]string{"node-b": "10.0.0.9:8090"}, "node-b", false); got.Addr != "10.0.0.9:8090" || !got.Reachable || probes.Load() != 1 {
		t.Fatalf("moved peer: got %+v after %d probes", got, probes.Load())
	}
	cache.retain(map[string]string{})
	cache.capacity(map[string]string{"node-b": "10.0.0.9:8090"}, "node-b", false)
	waitProbes(t, cache, "node-b", &probes, 2)
}

// Requests that find a stale entry at the same time share one probe and all
// get its answer.
func TestPeerCapacityCacheSharesConcurrentProbe(t *testing.T) {
	var probes atomic.Int32
	release := make(chan struct{})
	cache, clock := newTestCapacityCache(func(map[string]string, string) (NodeCapacity, error) {
		probes.Add(1)
		<-release
		return NodeCapacity{MemTotalMB: 1024, Reachable: true}, nil
	})
	peers := map[string]string{"node-b": "10.0.0.2:8090"}
	cache.record("node-b", "10.0.0.2:8090", NodeCapacity{MemTotalMB: 512, Reachable: true}, nil)
	clock.advance(peerCapacityMaxAge + time.Second)
	var wg sync.WaitGroup
	results := make([]NodeCapacity, 8)
	for i := range results {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i] = cache.capacity(peers, "node-b", false)
		}(i)
	}
	// Let every caller reach the cache before the probe answers.
	deadline := time.Now().Add(5 * time.Second)
	for probes.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	time.Sleep(20 * time.Millisecond)
	close(release)
	wg.Wait()
	if probes.Load() != 1 {
		t.Fatalf("concurrent misses probed %d times, want 1", probes.Load())
	}
	for i, r := range results {
		if r.MemTotalMB != 1024 || !r.Reachable {
			t.Fatalf("caller %d got %+v", i, r)
		}
	}
}

// Decisions (placement, migration targets, the transfer arch gate) read with
// wait=true: a peer never observed is probed and its real answer returned,
// never a provisional "unreachable".
func TestPeerCapacityCacheDecisionWaitsForColdPeer(t *testing.T) {
	var probes atomic.Int32
	cache, _ := newTestCapacityCache(func(map[string]string, string) (NodeCapacity, error) {
		probes.Add(1)
		time.Sleep(20 * time.Millisecond)
		return NodeCapacity{Arch: "arm64", MemTotalMB: 2048, Reachable: true}, nil
	})
	got := cache.capacity(map[string]string{"node-b": "10.0.0.2:8090"}, "node-b", true)
	if !got.Reachable || got.Arch != "arm64" || probes.Load() != 1 {
		t.Fatalf("decision read of a cold peer: got %+v after %d probes", got, probes.Load())
	}
}
