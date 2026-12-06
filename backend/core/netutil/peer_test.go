package netutil

import (
	"encoding/pem"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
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

// M8: the peer client used to be a bare &http.Client{} without a CA file, so a
// peer that accepted the connection and never answered hung the caller
// forever. Every variant must bound dial, TLS handshake and response headers,
// and none may set an overall Client.Timeout (backup transfers stream for as
// long as the copy takes).
func TestPeerHTTPClientTimeoutsInEveryMode(t *testing.T) {
	caFile := filepath.Join(t.TempDir(), "absent.pem")
	for name, client := range map[string]*http.Client{
		"no CA file":   newPeerHTTPClient(""),
		"with CA file": newPeerHTTPClient(caFile),
	} {
		if client.Timeout != 0 {
			t.Errorf("%s: Client.Timeout = %v, want 0 (streaming peer routes)", name, client.Timeout)
		}
		tr, ok := client.Transport.(*http.Transport)
		if !ok {
			t.Fatalf("%s: transport %T, want *http.Transport", name, client.Transport)
		}
		if tr.DialContext == nil {
			t.Errorf("%s: no bounded DialContext", name)
		}
		if tr.TLSHandshakeTimeout != peerTLSHandshakeTimeout || tr.TLSHandshakeTimeout <= 0 {
			t.Errorf("%s: TLSHandshakeTimeout = %v", name, tr.TLSHandshakeTimeout)
		}
		if tr.ResponseHeaderTimeout != peerResponseHeaderTimeout || tr.ResponseHeaderTimeout <= 0 {
			t.Errorf("%s: ResponseHeaderTimeout = %v", name, tr.ResponseHeaderTimeout)
		}
		if tr.IdleConnTimeout <= 0 {
			t.Errorf("%s: IdleConnTimeout = %v", name, tr.IdleConnTimeout)
		}
	}
	if cfg := newPeerHTTPClient("").Transport.(*http.Transport).TLSClientConfig; cfg != nil && cfg.RootCAs != nil {
		t.Error("no CA file: peer TLS must keep the system roots")
	}
}

// A streamed body that takes longer than any single phase bound still arrives.
func TestPeerHTTPClientStreamsLongBodies(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		f := w.(http.Flusher)
		for i := 0; i < 6; i++ {
			_, _ = w.Write([]byte("chunk\n"))
			f.Flush()
			time.Sleep(200 * time.Millisecond)
		}
	}))
	defer srv.Close()
	client := newPeerHTTPClient("")
	tr := client.Transport.(*http.Transport)
	tr.ResponseHeaderTimeout = 100 * time.Millisecond // headers arrive at once; the body takes 1.2s
	resp, err := client.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil || strings.Count(string(body), "chunk") != 6 {
		t.Fatalf("streamed body = %q, err = %v", body, err)
	}
}
