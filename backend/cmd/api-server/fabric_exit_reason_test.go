package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestJobExitReasonFromPeer: a job executing on a peer reports the peer
// driver's exit reason (why a limit killed it) through the vm-status RPC, and
// an unknown node or an unknown local VM yields no reason rather than a guess.
func TestJobExitReasonFromPeer(t *testing.T) {
	const vmID = "44444444-4444-4444-4444-444444444444"
	// Peer calls fail closed without a credential for the target node.
	t.Setenv("NOVACRON_MIGRATION_SECRET", "fabric-secret")
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/internal/fabric/vm-status/"+vmID {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"state":"stopped","exit_code":137,"exit_reason":"memory limit exceeded: killed at the 64 MiB limit"}`))
	}))
	defer peer.Close()

	m := newStubVMManager(t)
	m.RegisterMigrationPeer("peer-x", strings.TrimPrefix(peer.URL, "http://"))

	if got := jobExitReason(m, "peer-x", vmID); got != "memory limit exceeded: killed at the 64 MiB limit" {
		t.Fatalf("peer exit reason = %q", got)
	}
	if got := jobExitReason(m, "peer-unknown", vmID); got != "" {
		t.Fatalf("unknown peer must give no reason, got %q", got)
	}
	if got := jobExitReason(m, "", vmID); got != "" {
		t.Fatalf("absent local VM must give no reason, got %q", got)
	}
	status, err := fetchRemoteJobStatus(context.Background(), "peer-x", strings.TrimPrefix(peer.URL, "http://"), vmID)
	if err != nil || status.ExitCode == nil || *status.ExitCode != 137 || status.State != "stopped" {
		t.Fatalf("remote status = %+v, %v", status, err)
	}
}
