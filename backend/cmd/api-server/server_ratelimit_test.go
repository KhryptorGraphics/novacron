package main

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"testing"
	"time"

	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
)

// limitedRouter serves 200 on /api/x, /internal/x, /health, /livez and
// /readyz behind the canonical layers with the given limiter settings.
func limitedRouter(t *testing.T, rps float64, burst int) (http.Handler, *apiRateLimiter) {
	t.Helper()
	ok := func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
	}
	r := mux.NewRouter()
	r.Use(captureRouteMiddleware)
	for _, p := range []string{"/api/x", "/internal/x", "/health", "/livez", "/readyz"} {
		r.HandleFunc(p, ok)
	}
	l := newAPIRateLimiter(rps, burst, testJWTSecret, nil)
	h := requestContextMiddleware(nil)(securityHeadersMiddleware(false)(corsMiddleware(newCORSPolicy(hardenedConfig().CORS))(apiRateLimitMiddleware(l)(r))))
	return h, l
}

func doGet(h http.Handler, path, remote, bearer string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, path, nil)
	req.RemoteAddr = remote
	if bearer != "" {
		req.Header.Set("Authorization", bearer)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

// TestAPIRateLimitReturns429WithRetryAfter: the burst passes, the next request
// gets 429 with a JSON body and Retry-After, and the bucket refills over time.
func TestAPIRateLimitReturns429WithRetryAfter(t *testing.T) {
	h, l := limitedRouter(t, 2, 3)
	now := time.Unix(1000, 0)
	l.now = func() time.Time { return now }
	for i := range 3 {
		if rec := doGet(h, "/api/x", "192.0.2.10:5000", ""); rec.Code != http.StatusOK {
			t.Fatalf("request %d within the burst: %d", i+1, rec.Code)
		}
	}
	rec := doGet(h, "/api/x", "192.0.2.10:5000", "")
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("request over the burst: %d, want 429", rec.Code)
	}
	if ra := rec.Header().Get("Retry-After"); ra != "1" {
		t.Fatalf("Retry-After %q, want 1 (2 req/s)", ra)
	}
	if decodeLifecycleBody(t, rec)["error"] == nil || rec.Header().Get("X-Content-Type-Options") != "nosniff" || rec.Header().Get("X-Request-ID") == "" {
		t.Fatalf("429 lacks JSON body or the standard headers: %v %s", rec.Header(), rec.Body)
	}
	now = now.Add(600 * time.Millisecond)
	if rec := doGet(h, "/api/x", "192.0.2.10:5000", ""); rec.Code != http.StatusOK {
		t.Fatalf("after refill: %d", rec.Code)
	}
}

// TestAPIRateLimitExemptions: node-to-node RPCs and probes are never throttled.
func TestAPIRateLimitExemptions(t *testing.T) {
	h, _ := limitedRouter(t, 1, 1)
	for _, p := range []string{"/internal/x", "/health", "/livez", "/readyz"} {
		for i := range 5 {
			if rec := doGet(h, p, "192.0.2.11:5000", ""); rec.Code != http.StatusOK {
				t.Fatalf("%s request %d: %d, want exempt", p, i+1, rec.Code)
			}
		}
	}
}

// TestAPIRateLimitKeys: authenticated users get their own buckets even behind
// one address; a forged token does not buy a fresh bucket (it falls back to
// the IP); without trusted proxies X-Forwarded-For cannot pick the bucket.
func TestAPIRateLimitKeys(t *testing.T) {
	h, _ := limitedRouter(t, 0.001, 2)
	am := auth.NewSimpleAuthManager(testJWTSecret, nil)
	alice := signedBearerToken(t, am, "alice", "org", "viewer")
	bob := signedBearerToken(t, am, "bob", "org", "viewer")
	const nat = "198.51.100.7:4000"

	for range 2 {
		if rec := doGet(h, "/api/x", nat, alice); rec.Code != http.StatusOK {
			t.Fatalf("alice within burst: %d", rec.Code)
		}
	}
	if rec := doGet(h, "/api/x", nat, alice); rec.Code != http.StatusTooManyRequests {
		t.Fatalf("alice over burst: %d", rec.Code)
	}
	if rec := doGet(h, "/api/x", nat, bob); rec.Code != http.StatusOK {
		t.Fatalf("bob shares a bucket with alice: %d", rec.Code)
	}

	forged := am2Token(t, "alice")
	for i := range 2 {
		if rec := doGet(h, "/api/x", nat, forged); rec.Code != http.StatusOK {
			t.Fatalf("forged-token request %d (IP bucket): %d", i+1, rec.Code)
		}
	}
	if rec := doGet(h, "/api/x", nat, forged); rec.Code != http.StatusTooManyRequests {
		t.Fatalf("forged token escaped the IP bucket: %d", rec.Code)
	}

	for i, xff := range []string{"203.0.113.1", "203.0.113.2", "203.0.113.3"} {
		req := httptest.NewRequest(http.MethodGet, "/api/x", nil)
		req.RemoteAddr = "192.0.2.50:1234"
		req.Header.Set("X-Forwarded-For", xff)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if want := map[bool]int{true: http.StatusOK, false: http.StatusTooManyRequests}[i < 2]; rec.Code != want {
			t.Fatalf("spoofed XFF %s: %d, want %d", xff, rec.Code, want)
		}
	}
}

// am2Token signs a token for user with a different secret than the server's.
func am2Token(t *testing.T, user string) string {
	t.Helper()
	return signedBearerToken(t, auth.NewSimpleAuthManager("some-other-secret", nil), user, "org", "admin")
}

// TestAPIRateLimitTrustedProxy: behind a configured proxy the client address
// comes from X-Forwarded-For, so two clients behind it get two buckets.
func TestAPIRateLimitTrustedProxy(t *testing.T) {
	l := newAPIRateLimiter(0.001, 1, testJWTSecret, []netip.Prefix{netip.MustParsePrefix("10.0.0.0/8")})
	key := func(xff string) string {
		req := httptest.NewRequest(http.MethodGet, "/api/x", nil)
		req.RemoteAddr = "10.1.2.3:443"
		req.Header.Set("X-Forwarded-For", xff)
		return l.clientKey(req)
	}
	if a, b := key("203.0.113.1"), key("203.0.113.2"); a == b || a != "ip:203.0.113.1" {
		t.Fatalf("keys behind trusted proxy: %q %q", a, b)
	}
}

// TestAPIRateLimiterMemoryBounded: a flood of distinct addresses cannot grow
// the bucket map past apiRateLimitMaxClients.
func TestAPIRateLimiterMemoryBounded(t *testing.T) {
	l := newAPIRateLimiter(1, 5, testJWTSecret, nil)
	now := time.Unix(0, 0)
	l.now = func() time.Time { return now }
	for i := range apiRateLimitMaxClients + 500 {
		now = now.Add(time.Microsecond)
		l.take(fmt.Sprintf("ip:%d", i))
	}
	if n := len(l.buckets); n > apiRateLimitMaxClients {
		t.Fatalf("%d buckets, bound is %d", n, apiRateLimitMaxClients)
	}
}

func TestAPIRateLimiterDisabled(t *testing.T) {
	if newAPIRateLimiter(0, 10, testJWTSecret, nil) != nil {
		t.Fatal("rps 0 must disable the limiter")
	}
	h := apiRateLimitMiddleware(nil)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	for range 100 {
		if rec := doGet(h, "/api/x", "192.0.2.1:1", ""); rec.Code != http.StatusOK {
			t.Fatalf("disabled limiter answered %d", rec.Code)
		}
	}
}

func TestRetryAfterSeconds(t *testing.T) {
	for d, want := range map[time.Duration]string{0: "1", 10 * time.Millisecond: "1", time.Second: "1", 1500 * time.Millisecond: "2", 30 * time.Second: "30"} {
		if got := retryAfterSeconds(d); got != want {
			t.Fatalf("retryAfterSeconds(%s) = %s, want %s", d, got, want)
		}
	}
}

// TestPasswordCheckSlotsBounded: once every slot is taken a further login
// gets ok=false (503) instead of queueing, and a released slot is reusable.
func TestPasswordCheckSlotsBounded(t *testing.T) {
	var releases []func()
	for range cap(passwordCheckSlots) {
		rel, ok := acquirePasswordCheck(context.Background())
		if !ok {
			t.Fatal("slot refused below capacity")
		}
		releases = append(releases, rel)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, ok := acquirePasswordCheck(ctx); ok {
		t.Fatal("acquired a slot past capacity")
	}
	releases[0]()
	rel, ok := acquirePasswordCheck(context.Background())
	if !ok {
		t.Fatal("released slot not reusable")
	}
	rel()
	for _, r := range releases[1:] {
		r()
	}
}
