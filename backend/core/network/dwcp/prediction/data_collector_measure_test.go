package prediction

import (
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// localListener returns the address of a TCP listener that accepts and
// closes connections until the test ends.
func localListener(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			conn.Close()
		}
	}()
	return ln.Addr().String()
}

// closedAddr returns a loopback address with nothing listening on it.
func closedAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr := ln.Addr().String()
	ln.Close()
	return addr
}

func TestCollectSampleMeasuresProbeTargets(t *testing.T) {
	c := NewDataCollector(time.Second, 10)
	c.SetProbeTargets([]string{localListener(t), closedAddr(t)})

	s := c.collectSample()
	if s.PacketLoss != 0.5 {
		t.Fatalf("loss = %v, want 0.5 (one of two targets refuses connections)", s.PacketLoss)
	}
	if s.LatencyMs < 0 || s.LatencyMs > 1000 {
		t.Fatalf("latency = %v ms, want the loopback connect time", s.LatencyMs)
	}
	if s.BandwidthMbps != 0 {
		t.Fatalf("bandwidth = %v with no bandwidth URL, want 0 (unmeasured)", s.BandwidthMbps)
	}
}

func TestCollectSampleAllTargetsDown(t *testing.T) {
	c := NewDataCollector(time.Second, 10)
	c.SetProbeTargets([]string{closedAddr(t), closedAddr(t)})

	s := c.collectSample()
	if s.PacketLoss != 1 || s.LatencyMs != 0 {
		t.Fatalf("got latency %v loss %v, want 0 and 1 when no target answers", s.LatencyMs, s.PacketLoss)
	}
}

func TestMeasureBandwidthDownloadsFromURL(t *testing.T) {
	body := strings.Repeat("x", 1<<20)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	c := NewDataCollector(time.Second, 10)
	c.SetBandwidthURL(srv.URL)
	if mbps := c.measureBandwidth(); mbps <= 0 {
		t.Fatalf("bandwidth = %v, want > 0 after downloading 1 MiB", mbps)
	}

	failing := httptest.NewServer(http.NotFoundHandler())
	defer failing.Close()
	c.SetBandwidthURL(failing.URL)
	if mbps := c.measureBandwidth(); mbps != 0 {
		t.Fatalf("bandwidth = %v from a 404, want 0", mbps)
	}
}

func TestMedian(t *testing.T) {
	cases := []struct {
		in   []float64
		want float64
	}{
		{nil, 0},
		{[]float64{5}, 5},
		{[]float64{9, 1, 4}, 4},
		{[]float64{10, 1, 2, 100}, 6},
	}
	for _, tc := range cases {
		if got := median(tc.in); got != tc.want {
			t.Errorf("median(%v) = %v, want %v", tc.in, got, tc.want)
		}
	}
}
