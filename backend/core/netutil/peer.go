package netutil

import (
	"crypto/tls"
	"crypto/x509"
	"log"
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

// PeerHTTPClient is the client for node-to-node API calls, built once. With
// NOVACRON_PEER_CA_FILE set, peers' certificates are verified against that PEM
// bundle only; a file that cannot be read or holds no certificate is logged
// and leaves an empty pool, so every TLS peer call fails rather than falling
// back to the system roots.
func PeerHTTPClient() *http.Client {
	peerClientOnce.Do(func() {
		peerClient = newPeerHTTPClient(strings.TrimSpace(os.Getenv("NOVACRON_PEER_CA_FILE")))
	})
	return peerClient
}

func newPeerHTTPClient(caFile string) *http.Client {
	if caFile == "" {
		return &http.Client{}
	}
	pool := x509.NewCertPool()
	if pem, err := os.ReadFile(caFile); err != nil {
		log.Printf("NOVACRON_PEER_CA_FILE: %v; peer TLS calls will fail", err)
	} else if !pool.AppendCertsFromPEM(pem) {
		log.Printf("NOVACRON_PEER_CA_FILE %s holds no PEM certificate; peer TLS calls will fail", caFile)
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	transport.TLSHandshakeTimeout = 10 * time.Second
	return &http.Client{Transport: transport}
}
