package main

import (
	"sync"
	"time"
)

// peerCapacityMaxAge bounds how old a cached peer capacity may be before a
// request probes the peer itself. The heartbeat refreshes every entry each
// heartbeatInterval, so a live fabric never reaches the bound; it only
// matters before the first beat and for peers the heartbeat cannot reach
// with a credential.
const peerCapacityMaxAge = 2 * heartbeatInterval

// peerCapacityCache holds the last observed capacity of every fabric peer.
// clusterHeartbeatLoop feeds it on each beat (an unreachable peer is recorded
// as Reachable=false), and request paths (allNodeCapacities) read it instead
// of probing every peer per request: one dead peer used to cost every
// placement, inventory and marketplace request the full 5 s probe timeout.
// A stale, forgotten or re-addressed entry is probed once, shared by every
// request that needs it meanwhile. For read-only inventory a peer never
// observed yet (the first seconds of uptime) answers Reachable=false at once
// while its first probe runs in the background, so a dead peer cannot stall
// those requests at startup; decisions wait for that probe.
type peerCapacityCache struct {
	mu       sync.Mutex
	entries  map[string]peerCapacityEntry
	inflight map[string]*peerCapacityProbe
	probe    func(peers map[string]string, addr string) (NodeCapacity, error)
	now      func() time.Time
	maxAge   time.Duration
}

type peerCapacityEntry struct {
	capacity NodeCapacity
	at       time.Time
}

type peerCapacityProbe struct {
	addr   string
	done   chan struct{}
	result NodeCapacity
}

func newPeerCapacityCache() *peerCapacityCache {
	return &peerCapacityCache{
		entries:  make(map[string]peerCapacityEntry),
		inflight: make(map[string]*peerCapacityProbe),
		probe:    fetchPeerCapacityFor,
		now:      time.Now,
		maxAge:   peerCapacityMaxAge,
	}
}

// peerCapacities is the process-wide cache shared by the heartbeat and the
// request handlers.
var peerCapacities = newPeerCapacityCache()

// record stores a probe outcome for nodeID at addr and returns the entry: a
// failed probe is kept as Reachable=false so the inventory stays honest
// without re-probing a dead peer on every request.
func (c *peerCapacityCache) record(nodeID, addr string, nc NodeCapacity, probeErr error) NodeCapacity {
	if probeErr != nil {
		nc = NodeCapacity{Reachable: false}
	}
	nc.NodeID, nc.Addr = nodeID, addr
	c.mu.Lock()
	c.entries[nodeID] = peerCapacityEntry{capacity: nc, at: c.now()}
	c.mu.Unlock()
	return nc
}

// forget expires nodeID's entry, so the next read probes it (and waits for
// the answer). Called after a create was dispatched to the peer: its
// allocation has changed.
func (c *peerCapacityCache) forget(nodeID string) {
	c.mu.Lock()
	if e, ok := c.entries[nodeID]; ok {
		e.at = time.Time{}
		c.entries[nodeID] = e
	}
	c.mu.Unlock()
}

// retain drops entries of peers no longer registered.
func (c *peerCapacityCache) retain(peers map[string]string) {
	c.mu.Lock()
	for id := range c.entries {
		if _, ok := peers[id]; !ok {
			delete(c.entries, id)
		}
	}
	c.mu.Unlock()
}

// cached returns nodeID's entry while it is fresh and for the address peers
// registers, without probing: a caller that must not wait on a peer (an
// order list) uses it to skip peers the heartbeat found unreachable.
func (c *peerCapacityCache) cached(peers map[string]string, nodeID string) (NodeCapacity, bool) {
	addr := peers[nodeID]
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.entries[nodeID]
	if !ok || e.capacity.Addr != addr {
		return NodeCapacity{}, false
	}
	if age := c.now().Sub(e.at); age < 0 || age > c.maxAge {
		return NodeCapacity{}, false
	}
	return e.capacity, true
}

// capacity returns nodeID's capacity: the cached entry while it is fresh and
// for the same address, else the result of one probe that concurrent callers
// share. With wait=false (read-only inventory) a peer with no entry at all
// answers Reachable=false at once; its probe runs in the background and the
// next read sees the result. Decisions (placement, migration targets, the
// transfer arch gate) pass wait=true and always get a probed answer.
func (c *peerCapacityCache) capacity(peers map[string]string, nodeID string, wait bool) NodeCapacity {
	addr := peers[nodeID]
	c.mu.Lock()
	e, known := c.entries[nodeID]
	if known && e.capacity.Addr == addr {
		if age := c.now().Sub(e.at); age >= 0 && age <= c.maxAge {
			c.mu.Unlock()
			return e.capacity
		}
	}
	p, inflight := c.inflight[nodeID]
	if !inflight || p.addr != addr {
		p = &peerCapacityProbe{addr: addr, done: make(chan struct{})}
		c.inflight[nodeID] = p
		go c.runProbe(peers, nodeID, p)
	}
	c.mu.Unlock()
	if !known && !wait {
		return NodeCapacity{NodeID: nodeID, Addr: addr, Reachable: false}
	}
	<-p.done
	return p.result
}

// runProbe probes nodeID once for every caller waiting on p.
func (c *peerCapacityCache) runProbe(peers map[string]string, nodeID string, p *peerCapacityProbe) {
	nc, err := c.probe(peers, p.addr)
	p.result = c.record(nodeID, p.addr, nc, err)
	c.mu.Lock()
	if c.inflight[nodeID] == p {
		delete(c.inflight, nodeID)
	}
	c.mu.Unlock()
	close(p.done)
}
