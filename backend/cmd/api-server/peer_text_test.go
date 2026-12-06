package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestSanitizePeerText(t *testing.T) {
	cases := map[string]string{
		`restore on node b: Post "http://10.0.0.2:8090/internal/backups/restore": dial tcp 10.0.0.2:8090: connect: connection refused`: `restore on node b: Post "<peer>": dial tcp <address>: connect: connection refused`,
		"dial tcp [fd00::2]:8090: i/o timeout":                        "dial tcp <address>: i/o timeout",
		"lookup node-b.internal:8090 failed\nsecond line":             "lookup <address> failed second line",
		"backup transfer failed verification: sha256 abc, expected d": "backup transfer failed verification: sha256 abc, expected d",
	}
	for in, want := range cases {
		if got := sanitizePeerText(in); got != want {
			t.Errorf("sanitizePeerText(%q) = %q, want %q", in, got, want)
		}
	}
	if got := sanitizePeerText(strings.Repeat("x", 400)); len([]rune(got)) != maxPeerTextRunes+1 {
		t.Errorf("long text not bounded: %d runes", len([]rune(got)))
	}
}

// TestRequestPeerRestoreHidesPeerAddresses: an unreachable target and a
// target's refusal reach the client without the target's or holder's address.
func TestRequestPeerRestoreHidesPeerAddresses(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", transferSecret)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	dead := ln.Addr().String()
	ln.Close()

	_, err = requestPeerRestore(context.Background(), "node-b", dead, backupRestoreRequest{BackupID: backupID})
	var re *backupRestoreError
	if !errors.As(err, &re) || re.status != http.StatusBadGateway || re.msg != "peer node node-b unreachable" {
		t.Fatalf("dead target: %v", err)
	}

	holder := "10.9.8.7:8090"
	for _, tc := range []struct {
		status, want int
	}{{http.StatusConflict, http.StatusConflict}, {http.StatusBadGateway, http.StatusBadGateway}, {http.StatusServiceUnavailable, http.StatusBadGateway}} {
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeJSONError(w, tc.status, `fetch backup from node-a: Get "http://`+holder+`/internal/backups/x/file": dial tcp `+holder+`: connect: connection refused`)
		}))
		addr := strings.TrimPrefix(target.URL, "http://")
		_, err := requestPeerRestore(context.Background(), "node-b", addr, backupRestoreRequest{BackupID: backupID})
		target.Close()
		if !errors.As(err, &re) || re.status != tc.want {
			t.Fatalf("target %d: err=%v, want status %d", tc.status, err, tc.want)
		}
		if strings.Contains(re.msg, holder) || strings.Contains(re.msg, "10.9.8.7") || strings.Contains(re.msg, addr) {
			t.Fatalf("target %d: message names an address: %q", tc.status, re.msg)
		}
		if !strings.Contains(re.msg, "node-b") || !strings.Contains(re.msg, "connection refused") {
			t.Fatalf("target %d: message lost its meaning: %q", tc.status, re.msg)
		}
	}
}
