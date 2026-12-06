package main

import (
	"context"
	"sync"
	"time"
)

// peerRefreshPerNode caps the concurrent status calls to one node.
const peerRefreshPerNode = 4

// peerRefreshBudget bounds one list's whole round of status calls to the
// nodes that own its items, so unreachable nodes cost at most this much
// latency (a var for tests).
var peerRefreshBudget = 3 * time.Second

// refreshFromNodes calls call(ctx, i) once for every item i, where nodeOf[i]
// is the node that owns item i, within peerRefreshBudget. Items are grouped by
// node and every node is asked concurrently, at most peerRefreshPerNode calls
// at a time. A peer the heartbeat's capacity cache already holds as
// unreachable is not asked, and after one failed call to a node its remaining
// items are not asked either; stale(i) is called for those items, for every
// item whose call failed, and for any the budget cut off. call and stale run
// on several goroutines at once, each with its own i.
func refreshFromNodes(ctx context.Context, peers map[string]string, nodeOf []string, call func(ctx context.Context, i int) error, stale func(i int)) {
	byNode := map[string][]int{}
	for i, nodeID := range nodeOf {
		byNode[nodeID] = append(byNode[nodeID], i)
	}
	if len(byNode) == 0 {
		return
	}
	fetchCtx, cancel := context.WithTimeout(ctx, peerRefreshBudget)
	defer cancel()
	self := selfNodeID()
	var wg sync.WaitGroup
	for nodeID, group := range byNode {
		if nodeID != self {
			if nc, ok := peerCapacities.cached(peers, nodeID); ok && !nc.Reachable {
				for _, i := range group {
					stale(i)
				}
				continue
			}
		}
		wg.Add(1)
		go func(group []int) {
			defer wg.Done()
			sem := make(chan struct{}, peerRefreshPerNode)
			var down sync.Once
			nodeCtx, nodeCancel := context.WithCancel(fetchCtx)
			defer nodeCancel()
			var gwg sync.WaitGroup
			for _, i := range group {
				select {
				case sem <- struct{}{}:
				case <-nodeCtx.Done():
					stale(i)
					continue
				}
				gwg.Add(1)
				go func(i int) {
					defer gwg.Done()
					defer func() { <-sem }()
					if nodeCtx.Err() != nil {
						stale(i)
						return
					}
					if err := call(nodeCtx, i); err != nil {
						stale(i)
						down.Do(nodeCancel) // the node is not answering: stop asking it
					}
				}(i)
			}
			gwg.Wait()
		}(group)
	}
	wg.Wait()
}
