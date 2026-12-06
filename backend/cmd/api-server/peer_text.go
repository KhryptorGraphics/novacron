//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"regexp"
	"strings"
)

// Error text from a peer call (a dial error, a peer's reply, a migration
// driver error) names internal addresses: "Post \"http://10.0.0.2:8090/...\":
// dial tcp 10.0.0.2:8090: connect: connection refused". Operators see such text
// in job and restore answers, so it is redacted before it reaches a client; the
// full text goes to the log.
var (
	peerTextURL      = regexp.MustCompile(`[A-Za-z][A-Za-z0-9+.-]*://[^\s"'<>]+`)
	peerTextIPv6     = regexp.MustCompile(`\[[0-9A-Fa-f:.%a-z]+\](:\d+)?`)
	peerTextIPv4     = regexp.MustCompile(`\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b`)
	peerTextHostPort = regexp.MustCompile(`\b[A-Za-z0-9][A-Za-z0-9.-]*:\d{1,5}\b`)
)

// maxPeerTextRunes bounds a redacted message.
const maxPeerTextRunes = 300

// sanitizePeerText removes URLs and host:port / IP addresses from s, flattens
// it to one line and bounds its length.
func sanitizePeerText(s string) string {
	s = peerTextURL.ReplaceAllString(s, "<peer>")
	s = peerTextIPv6.ReplaceAllString(s, "<address>")
	s = peerTextIPv4.ReplaceAllString(s, "<address>")
	s = peerTextHostPort.ReplaceAllString(s, "<address>")
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > maxPeerTextRunes {
		s = string(r[:maxPeerTextRunes]) + "…"
	}
	return s
}
