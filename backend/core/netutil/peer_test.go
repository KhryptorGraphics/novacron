package netutil

import (
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestPeerScheme(t *testing.T) {
	for _, tc := range []struct{ env, want string }{
		{"", "http"},
		{"https", "https"},
		{"HTTPS", "https"},
		{"ftp", "http"},
	} {
		t.Setenv("NOVACRON_PEER_SCHEME", tc.env)
		if got := PeerScheme(); got != tc.want {
			t.Errorf("NOVACRON_PEER_SCHEME=%q: PeerScheme() = %q, want %q", tc.env, got, tc.want)
		}
	}
}

func TestPeerURL(t *testing.T) {
	t.Setenv("NOVACRON_PEER_SCHEME", "")
	if got := PeerURL("10.0.0.2:8090", "/internal/cluster/join"); got != "http://10.0.0.2:8090/internal/cluster/join" {
		t.Errorf("PeerURL = %q", got)
	}
	t.Setenv("NOVACRON_PEER_SCHEME", "https")
	if got := PeerURL("node-b:8090", "/internal/migrate/abort"); got != "https://node-b:8090/internal/migrate/abort" {
		t.Errorf("PeerURL = %q", got)
	}
}

func TestPeerHTTPClientTrustsOnlyTheConfiguredCA(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	caFile := filepath.Join(t.TempDir(), "peer-ca.pem")
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: srv.Certificate().Raw})
	if err := os.WriteFile(caFile, certPEM, 0o600); err != nil {
		t.Fatal(err)
	}

	resp, err := newPeerHTTPClient(caFile).Get(srv.URL)
	if err != nil {
		t.Fatalf("client with the server's CA: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("status %d, want 204", resp.StatusCode)
	}

	for name, client := range map[string]*http.Client{
		"no CA file":      newPeerHTTPClient(""),
		"missing CA file": newPeerHTTPClient(filepath.Join(t.TempDir(), "absent.pem")),
	} {
		if resp, err := client.Get(srv.URL); err == nil {
			resp.Body.Close()
			t.Errorf("%s: request to a server with an untrusted certificate succeeded", name)
		}
	}
}
