package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// TestNodeToNodeCallsUseTargetNodeCredential: on a fabric configured with
// per-node secrets only (NOVACRON_NODE_SECRETS, no NOVACRON_MIGRATION_SECRET),
// every node-to-node call presents the TARGET node's own credential, which is
// all that node's inbound gate (internalAuthOK) accepts. The fabric job and
// marketplace order calls used to send only NOVACRON_MIGRATION_SECRET, i.e.
// no credential at all on such a fabric.
func TestNodeToNodeCallsUseTargetNodeCredential(t *testing.T) {
	const peerSecret = "peer-x-own-secret"
	const vmID = "30000000-0000-4000-8000-000000000001"
	t.Setenv("NOVACRON_NODE_ID", "local")
	t.Setenv("NOVACRON_MIGRATION_SECRET", "")
	t.Setenv(nodeSecretsEnv, "local=local-own-secret,peer-x="+peerSecret)

	var mu sync.Mutex
	var seen []string
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.Header.Get("X-Migration-Secret"))
		mu.Unlock()
		// The answer does not matter here, only the credential presented.
		http.Error(w, "forbidden", http.StatusForbidden)
	}))
	defer peer.Close()
	addr := strings.TrimPrefix(peer.URL, "http://")

	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-x", addr)
	peers := mgr.MigrationPeers()
	node := NodeCapacity{NodeID: "peer-x", Addr: addr}
	ctx := context.Background()
	const hash = "0000000000000000000000000000000000000000000000000000000000000000"

	calls := []struct {
		name string
		call func(t *testing.T)
	}{
		{"fabric vm-status", func(*testing.T) { _, _ = fetchRemoteJobStatus(ctx, "peer-x", addr, vmID) }},
		{"job live status", func(*testing.T) {
			_ = liveJobStatus(mgr, &fabricJob{VMID: vmID, NodeID: "peer-x", Status: jobStatusRunning})
		}},
		{"job exit reason", func(*testing.T) { _ = jobExitReason(mgr, "peer-x", vmID) }},
		{"fabric vm-logs", func(*testing.T) { _, _ = fetchRemoteJobLogs("peer-x", addr, vmID) }},
		{"fabric vm-start", func(*testing.T) { _ = startRemoteJob("peer-x", addr, vmID) }},
		{"fabric vm-stop", func(*testing.T) { _ = cancelRemoteJob("peer-x", addr, vmID) }},
		{"fabric vm-delete", func(*testing.T) { _ = deleteRemoteJob("peer-x", addr, vmID) }},
		{"marketplace order status", func(*testing.T) { _, _ = orderVMStatus(ctx, mgr, "peer-x", vmID) }},
		{"marketplace order control", func(*testing.T) { _ = orderVMControl(ctx, nil, mgr, "peer-x", vmID, "stop") }},
		{"create dispatch", func(*testing.T) { _, _ = dispatchCreateToPeerAs("peer-x", addr, clusterCreateSpec{Name: "x"}) }},
		{"capacity probe", func(*testing.T) { _, _ = fetchPeerCapacityFor(peers, addr) }},
		{"usage collection", func(*testing.T) { _, _, _ = fetchPeerUsagePage(ctx, "peer-x", addr, 0) }},
		{"image inventory", func(*testing.T) { _, _ = fetchPeerImages(ctx, peers, "peer-x") }},
		{"backup file fetch", func(t *testing.T) {
			_ = fetchBackupFile(ctx, "peer-x", addr, vmID, 1, hash, filepath.Join(t.TempDir(), "copy"))
		}},
		{"backup restore", func(*testing.T) { _, _ = requestPeerRestore(ctx, "peer-x", addr, backupRestoreRequest{BackupID: vmID}) }},
		{"work-unit prepare", func(t *testing.T) { _, _ = prepareWorkUnitOnNode(node, t.TempDir(), vmID, nil, 1, nil) }},
		{"work-unit artifact stage", func(t *testing.T) { _ = stageWorkUnitArtifacts(node, t.TempDir(), []string{hash}) }},
		{"work-unit checkpoint", func(t *testing.T) {
			_ = workUnitCheckpointState(mgr, t.TempDir(), &workUnitRecord{ID: vmID, NodeID: "peer-x"})
		}},
		{"migration registration confirm", func(*testing.T) { _ = confirmMigratedDest(ctx, peers, "peer-x", addr, vmID) }},
		{"node maintenance", func(*testing.T) {
			(&drainCoordinator{vmManager: mgr}).forwardToPeer(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/", nil), "peer-x", "")
		}},
	}
	for _, tc := range calls {
		t.Run(tc.name, func(t *testing.T) {
			mu.Lock()
			seen = nil
			mu.Unlock()
			tc.call(t)
			mu.Lock()
			defer mu.Unlock()
			if len(seen) == 0 {
				t.Fatal("no request reached the peer: the call found no credential to send")
			}
			for _, got := range seen {
				if got != peerSecret {
					t.Fatalf("peer received X-Migration-Secret %q, want peer-x's own credential", got)
				}
			}
		})
	}
}
