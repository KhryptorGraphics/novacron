//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"

	"github.com/khryptorgraphics/novacron/backend/core/orchestration/placement"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// fabricPlacementNodes is the node source of the orchestration placement engine:
// this node and its registered peers, with the capacities and maintenance states
// the create path places by (allNodeCapacities, withOwnDrainState) and the
// measured heartbeat RTT of each peer (nodeProfile.Link), so a network_latency
// constraint compares a real round-trip time. A peer without a fresh RTT stays
// unmeasured (LatencyMs nil); the local node is 0 ms from itself.
func fabricPlacementNodes(db *sql.DB, vmManager *core_vm.VMManager, storagePath string) placement.NodeSource {
	return func(context.Context) ([]*placement.Node, error) {
		profiles := nodeProfiles(vmManager, storagePath, db)
		nodes := make([]*placement.Node, len(profiles))
		for i, p := range profiles {
			nodes[i] = placementNodeForProfile(p)
		}
		return nodes, nil
	}
}

// placementNode describes one fabric node to the placement engine. A node that
// is unreachable or in maintenance, or whose cores, memory or storage are
// unknown, is not ready.
// Per-node CPU reservations and network capacity are not measured: every core
// counts as available and bandwidth is unknown (0).
func placementNode(c NodeCapacity) *placement.Node {
	return placementNodeWithLatency(c, nil)
}

// placementNodeForProfile is placementNode plus the measured link latency: the
// local node is 0 ms from the caller; a peer carries its fresh heartbeat RTT,
// or stays unmeasured when the RTT is missing or stale.
func placementNodeForProfile(p nodeProfile) *placement.Node {
	var latency *float64
	if p.NodeID == selfNodeID() {
		zero := 0.0
		latency = &zero
	} else if p.Link != nil && !p.Link.RTTStale {
		rtt := p.Link.RTTMS
		latency = &rtt
	}
	return placementNodeWithLatency(p.NodeCapacity, latency)
}

func placementNodeWithLatency(c NodeCapacity, latencyMs *float64) *placement.Node {
	state, health := placement.NodeStateReady, 1.0
	if !c.Reachable || outOfService(c.DrainState) || c.Cores <= 0 || c.MemTotalMB <= 0 || c.StorageTotalGB <= 0 {
		state, health = placement.NodeStateNotReady, 0.0
	}
	return &placement.Node{
		ID:        c.NodeID,
		Name:      c.NodeID,
		Capacity:  placement.NodeCapacity{CPU: c.Cores, Memory: c.MemTotalMB, Storage: c.StorageTotalGB},
		Available: placement.NodeCapacity{CPU: c.Cores, Memory: max(c.memAvailMB(), 0), Storage: c.StorageFreeGB},
		State:     state,
		Health:    health,
		LatencyMs: latencyMs,
		Labels:    map[string]string{"arch": c.Arch},
	}
}
