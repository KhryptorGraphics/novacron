//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"testing"

	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// A queued transfer's ETA is the bytes ahead of it plus its own at the link
// rate, which is measured in bits per second.
func TestQueuedTransferETAUsesBitsPerSecond(t *testing.T) {
	release := make(chan struct{})
	store := newTransferStore(8, func(context.Context, *fabricTransfer, *core_vm.VMManager) error {
		<-release
		return nil
	})
	defer close(release)
	store.admit(&fabricTransfer{ID: "active", TargetNode: "node-b", BytesEstimated: 100_000_000,
		Decision: transferDecisionInputs{LinkBps: 100e6}})
	queued := store.admit(&fabricTransfer{ID: "queued", TargetNode: "node-b", BytesEstimated: 25_000_000})
	// 125 MB = 1000 Mbit at 100 Mbit/s.
	if queued.EtaSeconds == nil || *queued.EtaSeconds != 10 {
		t.Fatalf("eta = %v, want 10 s", queued.EtaSeconds)
	}
}
