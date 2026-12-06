package vm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const migrationCredentialTarget = "dest-node"

func migrationCredentialSenders() map[string]func(context.Context, string, IncomingMigrationRequest) error {
	return map[string]func(context.Context, string, IncomingMigrationRequest) error{
		"shared-storage": func(ctx context.Context, addr string, req IncomingMigrationRequest) error {
			_, err := requestIncomingMigration(ctx, addr, req)
			return err
		},
		"block": func(ctx context.Context, addr string, req IncomingMigrationRequest) error {
			_, _, err := requestIncomingBlockMigration(ctx, addr, req)
			return err
		},
	}
}

// peerCallSites is every node-to-node request backend/core sends, each
// expected to authenticate with migrationCredentialForTarget(target). The
// abort reports no error (it is best-effort and retries), so its check is the
// header assertion inside the peer.
func peerCallSites() map[string]func(context.Context, string, IncomingMigrationRequest) error {
	sites := migrationCredentialSenders()
	sites["abort"] = func(_ context.Context, addr string, req IncomingMigrationRequest) error {
		abortIncomingDest(addr, req.TargetNodeID, req.VMID)
		return nil
	}
	return sites
}

func TestIncomingMigrationRequestsUsePerNodeSecretWithoutClusterSecret(t *testing.T) {
	for name, sender := range peerCallSites() {
		t.Run(name, func(t *testing.T) {
			t.Setenv("NOVACRON_MIGRATION_SECRET", "")
			t.Setenv("NOVACRON_NODE_SECRETS", "other-node=other-secret, dest-node=dest-secret")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if got := r.Header.Get("X-Migration-Secret"); got != "dest-secret" {
					t.Errorf("X-Migration-Secret = %q, want destination credential", got)
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(IncomingMigrationResponse{Port: 4444, NBDURI: "nbd://127.0.0.1:10809"})
			}))
			defer server.Close()

			err := sender(context.Background(), strings.TrimPrefix(server.URL, "http://"), IncomingMigrationRequest{VMID: "vm-test", TargetNodeID: migrationCredentialTarget})
			if err != nil {
				t.Fatalf("migration request failed: %v", err)
			}
		})
	}
}

func TestIncomingMigrationRequestsAreRejectedWithoutCredential(t *testing.T) {
	for name, sender := range migrationCredentialSenders() {
		t.Run(name, func(t *testing.T) {
			t.Setenv("NOVACRON_MIGRATION_SECRET", "")
			t.Setenv("NOVACRON_NODE_SECRETS", "")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if got := r.Header.Get("X-Migration-Secret"); got != "" {
					t.Errorf("X-Migration-Secret = %q, want no credential", got)
				}
				http.Error(w, "migration authentication required", http.StatusForbidden)
			}))
			defer server.Close()

			err := sender(context.Background(), strings.TrimPrefix(server.URL, "http://"), IncomingMigrationRequest{VMID: "vm-test", TargetNodeID: migrationCredentialTarget})
			if err == nil || !strings.Contains(err.Error(), "403 Forbidden") {
				t.Fatalf("migration request error = %v, want destination 403", err)
			}
		})
	}
}

// The target's own NOVACRON_NODE_SECRETS entry wins over the fabric secret,
// the same order as the api-server's nodeCredential: a destination that
// verifies its own entry rejects the fabric secret.
func TestPeerRequestsPreferNodeEntryOverSharedSecret(t *testing.T) {
	for name, sender := range peerCallSites() {
		t.Run(name, func(t *testing.T) {
			t.Setenv("NOVACRON_MIGRATION_SECRET", "shared-secret")
			t.Setenv("NOVACRON_NODE_SECRETS", "dest-node=per-node-secret")
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if got := r.Header.Get("X-Migration-Secret"); got != "per-node-secret" {
					t.Errorf("X-Migration-Secret = %q, want the destination's own entry", got)
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(IncomingMigrationResponse{Port: 4444, NBDURI: "nbd://127.0.0.1:10809"})
			}))
			defer server.Close()

			err := sender(context.Background(), strings.TrimPrefix(server.URL, "http://"), IncomingMigrationRequest{VMID: "vm-test", TargetNodeID: migrationCredentialTarget})
			if err != nil {
				t.Fatalf("migration request failed: %v", err)
			}
		})
	}
}
