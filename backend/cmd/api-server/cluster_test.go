package main

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

// twoNodes is the heterogeneous baseline used by the pooling demo: arm64 thor +
// x86 dl560, both idle. Returns a fresh slice each call so cases can't bleed state.
func twoNodes() []NodeCapacity {
	return []NodeCapacity{
		{NodeID: "thor", MemTotalMB: 125748, StorageFreeGB: 2000, Reachable: true},
		{NodeID: "dl560", MemTotalMB: 322377, StorageFreeGB: 900, Reachable: true},
	}
}

func TestPlaceVM(t *testing.T) {
	// Idle cluster: an 8 GiB VM lands on the lower post-placement memory fraction
	// -- dl560 (8192/322377 < 8192/125748). Discriminates against first-fit, which
	// would pick thor.
	if got, ok := placeVM(twoNodes(), 8192, 2); !ok || got.NodeID != "dl560" {
		t.Fatalf("idle: got %q ok=%v, want dl560", got.NodeID, ok)
	}

	// Load dl560 to ~93%: thor is now the lower fraction, so placement flips. If the
	// fraction math were ignored, this would still pick dl560.
	loaded := twoNodes()
	loaded[1].MemAllocatedMB = 300000
	if got, ok := placeVM(loaded, 8192, 2); !ok || got.NodeID != "thor" {
		t.Fatalf("dl560 loaded: got %q ok=%v, want thor", got.NodeID, ok)
	}

	// Disk filter: a request larger than either node's free storage does not fit,
	// even though both have ample memory.
	if got, ok := placeVM(twoNodes(), 1024, 5000); ok {
		t.Fatalf("oversized disk: got %q, want no placement", got.NodeID)
	}

	// Memory filter -- the "nothing fits" branch: both nodes nearly full, request
	// exceeds each node's remaining headroom. Must return found=false.
	full := twoNodes()
	full[0].MemAllocatedMB = 121000 // thor avail 4748 < 8192
	full[1].MemAllocatedMB = 318000 // dl560 avail 4377 < 8192
	if got, ok := placeVM(full, 8192, 2); ok {
		t.Fatalf("both full: got %q, want no placement", got.NodeID)
	}

	// Unreachable nodes are never chosen, however much capacity they advertise.
	down := []NodeCapacity{{NodeID: "ghost", MemTotalMB: 999999, StorageFreeGB: 9999, Reachable: false}}
	if got, ok := placeVM(down, 1024, 1); ok {
		t.Fatalf("unreachable: got %q, want no placement", got.NodeID)
	}
}

func TestNormalizePeerAddr(t *testing.T) {
	accept := map[string]string{
		"10.96.0.1:8090":          "10.96.0.1:8090",
		" 127.0.0.1:18090 ":       "127.0.0.1:18090",
		"[::1]:8090":              "[::1]:8090",
		"[::ffff:10.96.0.2]:8090": "10.96.0.2:8090",
		"Node-B.example:08090":    "node-b.example:8090",
		"localhost:8090":          "localhost:8090",
	}
	for in, want := range accept {
		got, err := normalizePeerAddr(in)
		if err != nil || got != want {
			t.Errorf("normalizePeerAddr(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, in := range []string{
		"",
		"10.96.0.1",
		"http://10.96.0.1:8090",
		"10.96.0.1:8090/internal",
		"user@10.96.0.1:8090",
		"10.96.0.1:0",
		"10.96.0.1:65536",
		"10.96.0.1:http",
		"169.254.169.254:80",
		"[fe80::1%eth0]:8090",
		"[fe80::1]:8090",
		"[::ffff:169.254.169.254]:80",
		"0.0.0.0:8090",
		"224.0.0.1:8090",
		"010.096.000.001:8090",
		"bad_host:8090",
		"-leading.example:8090",
		"a..b:8090",
	} {
		if got, err := normalizePeerAddr(in); !errors.Is(err, errInvalidPeerAddr) {
			t.Errorf("normalizePeerAddr(%q) = %q, %v; want errInvalidPeerAddr", in, got, err)
		}
	}
}

// A join-supplied address that is not a plain host:port never reaches the
// network, so the credential is not sent anywhere.
func TestFetchPeerCapacityWithSecretRefusesInvalidAddr(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	addr := srv.Listener.Addr().String()
	for _, bad := range []string{"user@" + addr, addr + "/x", "169.254.169.254:80"} {
		if _, err := fetchPeerCapacityWithSecret(bad, "secret"); !errors.Is(err, errInvalidPeerAddr) {
			t.Fatalf("fetchPeerCapacityWithSecret(%q) err = %v, want errInvalidPeerAddr", bad, err)
		}
	}
	if hits.Load() != 0 {
		t.Fatalf("refused addresses reached the network %d times", hits.Load())
	}
}
