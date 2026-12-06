package netutil

import (
	"crypto/tls"
	"crypto/x509"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// PeerScheme is the scheme node-to-node API calls use: "https" when
// NOVACRON_PEER_SCHEME is "https", otherwise "http". QEMU migration and NBD
// streams do not go through these calls and are not covered by it.
func PeerScheme() string {
	if strings.EqualFold(strings.TrimSpace(os.Getenv("NOVACRON_PEER_SCHEME")), "https") {
		return "https"
	}
	return "http"
}

// PeerURL builds the URL of path (which starts with "/") on the peer API at
// addr (host:port).
func PeerURL(addr, path string) string {
	return PeerScheme() + "://" + addr + path
}

var (
	peerClientOnce sync.Once
	peerClient     *http.Client
)

// Peer transport timeouts. There is deliberately no overall Client.Timeout:
// backup transfers stream disk images for as long as the copy takes, so every
// bound here covers a phase that has no legitimate reason to stall. Callers
// bound whole requests with their context.
const (
	peerDialTimeout           = 10 * time.Second
	peerKeepAlive             = 30 * time.Second
	peerTLSHandshakeTimeout   = 10 * time.Second
	peerExpectContinueTimeout = 1 * time.Second
	peerIdleConnTimeout       = 90 * time.Second
	// peerResponseHeaderTimeout bounds the wait for a peer's response headers
	// after the request was written. Some internal routes answer only when
	// their work is done (VM create, incoming migration setup), so it is long;
	// it still ends a request to a peer that accepted the connection and
	// then hung, which before this had no limit at all.
	peerResponseHeaderTimeout = 10 * time.Minute
)

// PeerHTTPClient is the client for node-to-node API calls, built once. With
// NOVACRON_PEER_CA_FILE set, peers' certificates are verified against that PEM
// bundle only; a file that cannot be read or holds no certificate is logged
// and leaves an empty pool, so every TLS peer call fails rather than falling
// back to the system roots. Dial, TLS handshake and response headers are
// bounded in every case (see the peer* constants).
func PeerHTTPClient() *http.Client {
	peerClientOnce.Do(func() {
		peerClient = newPeerHTTPClient(strings.TrimSpace(os.Getenv("NOVACRON_PEER_CA_FILE")))
	})
	return peerClient
}

func newPeerTransport() *http.Transport {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DialContext = (&net.Dialer{Timeout: peerDialTimeout, KeepAlive: peerKeepAlive}).DialContext
	transport.TLSHandshakeTimeout = peerTLSHandshakeTimeout
	transport.ResponseHeaderTimeout = peerResponseHeaderTimeout
	transport.ExpectContinueTimeout = peerExpectContinueTimeout
	transport.IdleConnTimeout = peerIdleConnTimeout
	return transport
}

func newPeerHTTPClient(caFile string) *http.Client {
	transport := newPeerTransport()
	if caFile != "" {
		pool := x509.NewCertPool()
		if pem, err := os.ReadFile(caFile); err != nil {
			log.Printf("NOVACRON_PEER_CA_FILE: %v; peer TLS calls will fail", err)
		} else if !pool.AppendCertsFromPEM(pem) {
			log.Printf("NOVACRON_PEER_CA_FILE %s holds no PEM certificate; peer TLS calls will fail", caFile)
		}
		transport.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	}
	return &http.Client{Transport: transport}
}
