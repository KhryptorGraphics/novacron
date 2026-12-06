//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"net/http"
	"net/netip"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
)

// apiRateLimitMaxClients bounds the limiter's memory: unauthenticated callers
// get one bucket per client IP, so the map must not grow with the number of
// addresses an attacker can present.
const apiRateLimitMaxClients = 16384

// apiRateLimiter is a token bucket per client: per user id when the request
// carries a validly signed access token, else per client IP (resolved with
// the trusted-proxy rules in netutil). It is deliberately generous (default
// 50 req/s sustained, burst 200): it exists to stop a runaway client or a
// flood, not to meter normal use. The login route keeps its own, much stricter
// limiter in front of the password check.
type apiRateLimiter struct {
	rate    float64 // tokens per second
	burst   float64
	secret  string
	trusted []netip.Prefix
	now     func() time.Time

	mu      sync.Mutex
	buckets map[string]*tokenBucket
}

type tokenBucket struct {
	tokens float64
	last   time.Time
}

// newAPIRateLimiter returns nil (limiter off) when rps <= 0.
func newAPIRateLimiter(rps float64, burst int, jwtSecret string, trusted []netip.Prefix) *apiRateLimiter {
	if rps <= 0 {
		return nil
	}
	if burst < 1 {
		burst = 1
	}
	return &apiRateLimiter{
		rate:    rps,
		burst:   float64(burst),
		secret:  jwtSecret,
		trusted: trusted,
		now:     time.Now,
		buckets: make(map[string]*tokenBucket),
	}
}

// rateLimitExempt lists what the limiter never counts: node-to-node RPCs
// (authenticated by the shared secret, and a fabric must not throttle itself),
// orchestrator probes, and CORS preflights (which carry no credentials).
func rateLimitExempt(r *http.Request) bool {
	p := r.URL.Path
	if strings.HasPrefix(p, "/internal/") || p == "/health" || p == "/livez" || p == "/readyz" || p == "/metrics" {
		return true
	}
	return isPreflight(r)
}

// clientKey identifies the bucket. Only a token whose signature verifies
// selects a user bucket, so a caller cannot pick someone else's bucket (or a
// fresh one per request) by sending made-up tokens: those fall back to IP.
func (l *apiRateLimiter) clientKey(r *http.Request) string {
	token, err := extractBearerToken(r.Header.Get("Authorization"))
	if err != nil {
		token, _ = bearerSubprotocolToken(r)
	}
	if token != "" {
		if claims, err := validateJWT(token, l.secret); err == nil {
			if uid := stringClaim(claims, "user_id", "sub"); uid != "" {
				return "user:" + uid
			}
		}
	}
	if ip := netutil.ClientIPString(r, l.trusted); ip != "" {
		return "ip:" + ip
	}
	return "ip:unknown"
}

// take spends one token from key's bucket. When the bucket is empty it
// reports how long until a token is available.
func (l *apiRateLimiter) take(key string) (bool, time.Duration) {
	now := l.now()
	l.mu.Lock()
	defer l.mu.Unlock()

	b, ok := l.buckets[key]
	if !ok {
		if len(l.buckets) >= apiRateLimitMaxClients {
			l.makeRoomLocked(now)
		}
		b = &tokenBucket{tokens: l.burst, last: now}
		l.buckets[key] = b
	} else if elapsed := now.Sub(b.last).Seconds(); elapsed > 0 {
		b.tokens = min(l.burst, b.tokens+elapsed*l.rate)
		b.last = now
	}
	if b.tokens >= 1 {
		b.tokens--
		return true, 0
	}
	wait := time.Duration((1 - b.tokens) / l.rate * float64(time.Second))
	return false, wait
}

// makeRoomLocked drops every bucket that has refilled completely (its client
// is idle, so forgetting it changes nothing); if none has, it drops the least
// recently used one.
func (l *apiRateLimiter) makeRoomLocked(now time.Time) {
	var oldestKey string
	var oldest time.Time
	for k, b := range l.buckets {
		if b.tokens+now.Sub(b.last).Seconds()*l.rate >= l.burst {
			delete(l.buckets, k)
			continue
		}
		if oldestKey == "" || b.last.Before(oldest) {
			oldestKey, oldest = k, b.last
		}
	}
	if len(l.buckets) >= apiRateLimitMaxClients && oldestKey != "" {
		delete(l.buckets, oldestKey)
	}
}

// apiRateLimitMiddleware answers 429 with Retry-After once a client's bucket
// is empty. A nil limiter is a no-op.
func apiRateLimitMiddleware(l *apiRateLimiter) func(http.Handler) http.Handler {
	if l == nil {
		return func(next http.Handler) http.Handler { return next }
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if rateLimitExempt(r) {
				next.ServeHTTP(w, r)
				return
			}
			if ok, wait := l.take(l.clientKey(r)); !ok {
				w.Header().Set("Retry-After", retryAfterSeconds(wait))
				writeJSONError(w, http.StatusTooManyRequests, "rate limit exceeded; retry later")
				return
			}
			next.ServeHTTP(w, r)
		})
	}
}

// internalAuthFailureLimiter throttles credential guessing against the
// node-to-node RPCs. /internal/* is exempt from the API limiter (a fabric
// must not throttle its own heartbeats and transfers), so instead this counts
// only the requests a handler refused with 401/403, per client IP, in a
// sliding window. Once a client has caused `limit` refusals within the window
// every further /internal/* request from it gets 429 before any handler or
// secret comparison runs. Successful peer traffic is never counted.
type internalAuthFailureLimiter struct {
	limit   int
	window  time.Duration
	trusted []netip.Prefix
	now     func() time.Time

	mu       sync.Mutex
	failures map[string][]time.Time
}

// newInternalAuthFailureLimiter returns nil (off) when limit <= 0.
func newInternalAuthFailureLimiter(limit int, window time.Duration, trusted []netip.Prefix) *internalAuthFailureLimiter {
	if limit <= 0 || window <= 0 {
		return nil
	}
	return &internalAuthFailureLimiter{limit: limit, window: window, trusted: trusted, now: time.Now, failures: make(map[string][]time.Time)}
}

// blocked reports whether key has used up its failures, and for how long.
func (l *internalAuthFailureLimiter) blocked(key string) (bool, time.Duration) {
	now := l.now()
	l.mu.Lock()
	defer l.mu.Unlock()
	kept := pruneOlderThan(l.failures[key], now.Add(-l.window))
	if len(kept) == 0 {
		delete(l.failures, key)
		return false, 0
	}
	l.failures[key] = kept
	if len(kept) < l.limit {
		return false, 0
	}
	return true, max(kept[0].Add(l.window).Sub(now), time.Second)
}

// recordFailure notes one refused request for key, keeping the map bounded
// like the other limiters reachable by unauthenticated callers.
func (l *internalAuthFailureLimiter) recordFailure(key string) {
	now := l.now()
	l.mu.Lock()
	defer l.mu.Unlock()
	if _, ok := l.failures[key]; !ok && len(l.failures) >= apiRateLimitMaxClients {
		cutoff := now.Add(-l.window)
		oldestKey, oldest := "", time.Time{}
		for k, hits := range l.failures {
			kept := pruneOlderThan(hits, cutoff)
			if len(kept) == 0 {
				delete(l.failures, k)
				continue
			}
			l.failures[k] = kept
			if last := kept[len(kept)-1]; oldestKey == "" || last.Before(oldest) {
				oldestKey, oldest = k, last
			}
		}
		if len(l.failures) >= apiRateLimitMaxClients && oldestKey != "" {
			delete(l.failures, oldestKey)
		}
	}
	l.failures[key] = append(pruneOlderThan(l.failures[key], now.Add(-l.window)), now)
}

// internalAuthFailureMiddleware applies l to /internal/* only. The refusal
// status is read from the outer statusWriter after the handler ran. A nil
// limiter is a no-op.
func internalAuthFailureMiddleware(l *internalAuthFailureLimiter) func(http.Handler) http.Handler {
	if l == nil {
		return func(next http.Handler) http.Handler { return next }
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasPrefix(r.URL.Path, "/internal/") {
				next.ServeHTTP(w, r)
				return
			}
			key := netutil.ClientIPString(r, l.trusted)
			if key == "" {
				key = "unknown"
			}
			if blocked, wait := l.blocked(key); blocked {
				w.Header().Set("Retry-After", retryAfterSeconds(wait))
				writeJSONError(w, http.StatusTooManyRequests, "too many failed node authentication attempts; retry later")
				return
			}
			next.ServeHTTP(w, r)
			if sw := statusWriterOf(w); sw != nil && (sw.status == http.StatusUnauthorized || sw.status == http.StatusForbidden) {
				l.recordFailure(key)
			}
		})
	}
}

// passwordCheckSlots bounds concurrent bcrypt verifications at login to the
// CPU count. Each costs ~65 ms of CPU; under a flood, unbounded checks queue
// for CPU behind each other until clients time out (measured: p50 11 s at
// 500 rps) and every other route slows with them.
var passwordCheckSlots = make(chan struct{}, max(runtime.GOMAXPROCS(0), 2))

// passwordCheckWait is how long a login waits for a slot before 503.
const passwordCheckWait = 2 * time.Second

// acquirePasswordCheck takes a slot, waiting up to passwordCheckWait (or
// until ctx ends); ok=false means the server is saturated.
func acquirePasswordCheck(ctx context.Context) (release func(), ok bool) {
	t := time.NewTimer(passwordCheckWait)
	defer t.Stop()
	select {
	case passwordCheckSlots <- struct{}{}:
		return func() { <-passwordCheckSlots }, true
	case <-t.C:
		return nil, false
	case <-ctx.Done():
		return nil, false
	}
}
