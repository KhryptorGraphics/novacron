//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"fmt"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// defaultMaxBodyBytes caps request bodies at 1 MiB unless NOVACRON_MAX_BODY_BYTES
// overrides it. No canonical handler wrapped r.Body in a MaxBytesReader, so a
// single oversized POST could buffer unbounded memory; this bounds it centrally.
// Streamed binary routes are exempt (see binaryUploadPath): they are bounded by
// their own handlers, and this cap would otherwise truncate them mid-body.
const defaultMaxBodyBytes int64 = 1 << 20

// recoverMiddleware turns a handler panic into a clean HTTP 500 plus one
// centralized, stack-bearing log line. net/http already recovers per-connection,
// so the server does NOT crash without this; the narrow value is converting a
// silently-dropped connection into an observable 500 (for the client) and a
// single actionable log entry (for the operator).
func recoverMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			rec := recover()
			if rec == nil {
				return
			}
			// http.ErrAbortHandler is net/http's intentional abort sentinel;
			// re-panic so the server handles it as designed (silent abort),
			// not as a logged 500.
			if rec == http.ErrAbortHandler {
				panic(rec)
			}
			logger.Error("panic recovered in HTTP handler",
				"request_id", requestIDFrom(r.Context()),
				"method", r.Method,
				"path", logSafe(r.URL.Path),
				"panic", rec,
				"stack", string(debug.Stack()),
			)
			writeJSONError(w, http.StatusInternalServerError, "internal server error")
		}()
		next.ServeHTTP(w, r)
	})
}

// maxBodyBytesMiddleware wraps each request body in an http.MaxBytesReader so a
// read past the limit fails cleanly (handlers surface it as 400/413) instead of
// buffering unbounded memory. Returned as the unnamed func type so it satisfies
// mux.MiddlewareFunc without importing mux here.
func maxBodyBytesMiddleware(limit int64) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Body != nil && !binaryUploadPath(r.URL.Path) {
				r.Body = http.MaxBytesReader(w, r.Body, limit)
			}
			next.ServeHTTP(w, r)
		})
	}
}

// binaryUploadPath reports whether p is a streamed binary route that enforces
// its own byte limit: the node-to-node throughput probe (maxProbeBytes) and the
// work-unit artifact cache (maxWorkUnitArtifactBytes). These carry real payloads
// by design — a 2 MiB probe, a multi-gigabyte input — so the JSON body cap must
// not wrap them; it truncated bodies mid-transfer, which surfaced as a 400 on
// the probe and would reject every artifact over 1 MiB.
func binaryUploadPath(p string) bool {
	// Suffix matching keeps this correct under every mount prefix (/api,
	// /api/v1, or a bare test router) without listing each one.
	if strings.HasSuffix(p, "/internal/cluster/probe") ||
		strings.HasSuffix(p, "/compute/work-units/artifacts") {
		return true
	}
	return strings.Contains(p, "/internal/fabric/work-units/artifacts/")
}

// maxBodyBytes resolves the configured request-body cap, honoring
// NOVACRON_MAX_BODY_BYTES (bytes) when set to a positive integer.
func maxBodyBytes() int64 {
	if v := os.Getenv("NOVACRON_MAX_BODY_BYTES"); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
			return n
		}
	}
	return defaultMaxBodyBytes
}

// Login attempt limiting -----------------------------------------------------
//
// POST /api/auth/login has no other guard: each request costs a bcrypt
// comparison and a database round trip, and an unauthenticated caller can keep
// guessing passwords for as long as they like. The limiter below caps attempts
// per client IP before the handler runs.

const (
	// 10 attempts per 5 minutes caps one IP at ~2880 guesses/day — far below
	// what an offline cracking run needs, and far above what a user who
	// mistypes a password twice needs.
	defaultLoginRateLimit  = 10
	defaultLoginRateWindow = 5 * time.Minute
	// loginRateMaxClients bounds the limiter's memory: it is reachable by
	// unauthenticated callers, so it must not grow with the number of source
	// IPs an attacker can present.
	loginRateMaxClients = 4096
)

// loginRateLimiter is a per-client-IP sliding-window attempt limiter: it keeps
// the timestamp of every attempt still inside the window and rejects the next
// one once the window is full. Every attempt counts, successful logins
// included — the limiter sits in front of the handler and never sees the
// outcome. A rejected attempt is deliberately NOT recorded, so a client that
// keeps hammering cannot extend its own block beyond one window (which a
// counter-with-lockout would let it do indefinitely).
type loginRateLimiter struct {
	limit  int
	window time.Duration
	// trustedProxies are the peers whose X-Forwarded-For/X-Real-IP is believed.
	trustedProxies []netip.Prefix
	// now is a field so tests can drive the window without sleeping.
	now func() time.Time

	mu   sync.Mutex
	hits map[string][]time.Time
}

// newLoginRateLimiter returns nil — the limiter disabled — when limit or window
// is non-positive (NOVACRON_LOGIN_RATE_LIMIT=0).
func newLoginRateLimiter(limit int, window time.Duration) *loginRateLimiter {
	if limit <= 0 || window <= 0 {
		return nil
	}
	return &loginRateLimiter{
		limit:  limit,
		window: window,
		now:    time.Now,
		hits:   make(map[string][]time.Time),
	}
}

// newLoginRateLimiterFromEnv resolves NOVACRON_LOGIN_RATE_LIMIT (attempts per
// window, 0 disables) and NOVACRON_LOGIN_RATE_WINDOW_S (seconds), falling back
// to the defaults above for unset or unparsable values, plus
// NOVACRON_TRUSTED_PROXIES (see netutil.ParseTrustedProxies).
func newLoginRateLimiterFromEnv() *loginRateLimiter {
	limit := defaultLoginRateLimit
	if v := os.Getenv("NOVACRON_LOGIN_RATE_LIMIT"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			limit = n
		}
	}

	window := defaultLoginRateWindow
	if v := os.Getenv("NOVACRON_LOGIN_RATE_WINDOW_S"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
			window = time.Duration(n) * time.Second
		}
	}

	limiter := newLoginRateLimiter(limit, window)
	if limiter != nil {
		limiter.trustedProxies = netutil.ParseTrustedProxies(os.Getenv("NOVACRON_TRUSTED_PROXIES"))
	}
	return limiter
}

// loginRateLimitMiddleware enforces the limiter in front of the login handler,
// so an over-limit attempt never reaches the bcrypt comparison or the database.
// A nil limiter is a no-op.
func loginRateLimitMiddleware(limiter *loginRateLimiter) func(http.Handler) http.Handler {
	if limiter == nil {
		return func(next http.Handler) http.Handler { return next }
	}
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			allowed, retryAfter := limiter.allow(limiter.clientIP(r))
			if !allowed {
				// Retry-After is the documented 429 signal; rounding up keeps a
				// client from retrying inside the window it was rejected in.
				w.Header().Set("Retry-After", strconv.Itoa(int((retryAfter+time.Second-1)/time.Second)))
				writeJSONError(w, http.StatusTooManyRequests, "too many login attempts; try again later")
				return
			}
			next.ServeHTTP(w, r)
		})
	}
}

// allow records one attempt for key and reports whether it is within the limit;
// when it is not, retryAfter is how long until the oldest recorded attempt
// leaves the window (at least one second, the granularity of Retry-After).
func (l *loginRateLimiter) allow(key string) (bool, time.Duration) {
	now := l.now()

	l.mu.Lock()
	defer l.mu.Unlock()

	kept := pruneOlderThan(l.hits[key], now.Add(-l.window))
	if len(kept) >= l.limit {
		l.hits[key] = kept
		if retryAfter := kept[0].Add(l.window).Sub(now); retryAfter > time.Second {
			return false, retryAfter
		}
		return false, time.Second
	}

	if len(kept) == 0 {
		l.makeRoomLocked(now)
	}
	l.hits[key] = append(kept, now)

	return true, 0
}

// makeRoomLocked keeps the tracked-IP map bounded at loginRateMaxClients: once
// the cap is reached it drops every entry whose attempts have all expired, and
// if that freed nothing it drops the least recently active entry, so a caller
// with many source addresses cannot grow this map without bound.
func (l *loginRateLimiter) makeRoomLocked(now time.Time) {
	if len(l.hits) < loginRateMaxClients {
		return
	}

	cutoff := now.Add(-l.window)
	oldestKey := ""
	var oldest time.Time
	for key, hits := range l.hits {
		kept := pruneOlderThan(hits, cutoff)
		if len(kept) == 0 {
			delete(l.hits, key)
			continue
		}
		l.hits[key] = kept
		if last := kept[len(kept)-1]; oldestKey == "" || last.Before(oldest) {
			oldestKey, oldest = key, last
		}
	}

	if len(l.hits) >= loginRateMaxClients && oldestKey != "" {
		delete(l.hits, oldestKey)
	}
}

// clientIP is the limiter's bucket key, resolved via the shared netutil
// client-IP algorithm. "unknown" is a rate-limiter-only bucket fallback for
// when no address resolves at all; it is never treated as a real IP.
func (l *loginRateLimiter) clientIP(r *http.Request) string {
	if ip := netutil.ClientIPString(r, l.trustedProxies); ip != "" {
		return ip
	}
	return "unknown"
}

// pruneOlderThan drops attempts at or before cutoff. hits is append-ordered, so
// the survivors are a suffix and the backing array can be reused.
func pruneOlderThan(hits []time.Time, cutoff time.Time) []time.Time {
	i := 0
	for i < len(hits) && !hits[i].After(cutoff) {
		i++
	}
	return hits[i:]
}

// writeDeadlineSlack is how long a handler has to write its response after
// its own context deadline.
const writeDeadlineSlack = 15 * time.Second

// extendWriteDeadline lets one handler outlive the server-wide WRITE_TIMEOUT.
// The server's write deadline otherwise kills the connection the moment it
// expires, so a slow create whose own context still had minutes left returned
// an empty reply. Handlers that work longer than WRITE_TIMEOUT call this with
// their own budget; the error is ignored because httptest.ResponseRecorder
// (and any wrapper without a deadline setter) returns http.ErrNotSupported.
func extendWriteDeadline(w http.ResponseWriter, work time.Duration) {
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(work + writeDeadlineSlack))
	extendRequestDeadline(w, work+writeDeadlineSlack)
}

// logLineBreaks flattens CR and LF for logSafe.
var logLineBreaks = strings.NewReplacer("\r", " ", "\n", " ")

// logSafe flattens CR and LF so a request-derived value cannot forge extra
// lines in the server log.
func logSafe(s string) string {
	return logLineBreaks.Replace(s)
}

// safeJoin returns base/elem when elem is exactly one path element that stays
// inside base: no separator, not "." or "..". Request-supplied ids pass through
// it before they name a file or directory.
func safeJoin(base, elem string) (string, error) {
	if elem == "" || elem == "." || elem == ".." || elem != filepath.Base(elem) {
		return "", fmt.Errorf("invalid path element %q", elem)
	}
	prefix := filepath.Clean(base)
	p := filepath.Join(prefix, elem)
	if !strings.HasSuffix(prefix, string(filepath.Separator)) {
		prefix += string(filepath.Separator)
	}
	if !strings.HasPrefix(p, prefix) {
		return "", fmt.Errorf("invalid path element %q", elem)
	}
	return p, nil
}
