//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/netutil"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Cross-cutting HTTP layer of the canonical server, outermost first:
//
//	requestContextMiddleware   request id, access log line, HTTP metrics
//	securityHeadersMiddleware  nosniff, frame denial, referrer, no-store, HSTS
//	corsMiddleware             configured origins only, preflight answered here
//	websocketOriginMiddleware  Origin check on every WebSocket upgrade
//	apiRateLimitMiddleware     per-user (else per-IP) token bucket, 429
//	internalAuthFailure...     /internal/*: 429 after repeated 401/403 per IP
//	router                     captureRoute, recover, body cap, auth, handlers
//
// CORS sits outside the limiter so a browser can read the 429 it receives.

// requestIDHeader carries the request id in both directions.
const requestIDHeader = "X-Request-ID"

// inboundRequestID accepts a caller's id only when it is short and made of
// characters that cannot forge log fields or headers; anything else is
// replaced by a fresh UUID.
var inboundRequestID = regexp.MustCompile(`^[A-Za-z0-9._:-]{1,128}$`)

// requestInfo is shared by every layer of one request: the outer middleware
// creates it, the router fills in the route template, and the auth middleware
// records the user, so the single access-log line can report all three.
type requestInfo struct {
	id string

	mu     sync.Mutex
	route  string
	userID string
	// deadline cancels the request context (requestDeadlineMiddleware);
	// extendWriteDeadline resets it.
	deadline *time.Timer
}

type requestInfoKey struct{}

func requestInfoFrom(ctx context.Context) *requestInfo {
	info, _ := ctx.Value(requestInfoKey{}).(*requestInfo)
	return info
}

// requestIDFrom returns the id of the request ctx belongs to, or "".
func requestIDFrom(ctx context.Context) string {
	if info := requestInfoFrom(ctx); info != nil {
		return info.id
	}
	return ""
}

// noteRequestUser records the authenticated user (the "user_id" value that
// authenticateToken puts in ctx) for the access log.
func noteRequestUser(ctx context.Context) {
	info := requestInfoFrom(ctx)
	if info == nil {
		return
	}
	userID, _ := ctx.Value("user_id").(string)
	info.mu.Lock()
	info.userID = userID
	info.mu.Unlock()
}

// captureRouteMiddleware runs inside the router after a route matched and
// records its path template ("/api/vms/{id}"), never the concrete path, so
// metrics labels stay bounded and the access log carries no ids or tokens.
func captureRouteMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if info := requestInfoFrom(r.Context()); info != nil {
			if route := mux.CurrentRoute(r); route != nil {
				if tpl, err := route.GetPathTemplate(); err == nil {
					info.mu.Lock()
					info.route = tpl
					info.mu.Unlock()
				}
			}
		}
		next.ServeHTTP(w, r)
	})
}

// statusWriter records the status code and body size. Unwrap keeps
// http.NewResponseController (extendWriteDeadline, WebSocket hijack, SSE
// flush) working through it.
//
// It also enforces the error-body contract for every handler on the router,
// including the ones in backend/api that answer with http.Error(w,
// err.Error(), 500): a 500 that did not come from writeInternalError (or
// writeJSONError) is answered with the generic JSON body and the request id,
// and the handler's own body is withheld from the client and logged.
type statusWriter struct {
	http.ResponseWriter
	info     *requestInfo
	status   int
	bytes    int64
	hijacked bool

	// curated is set by writeInternalError: the 500 body that follows was
	// written for the client and passes through unchanged.
	curated bool
	// masked means the handler's 500 body is being withheld; the first
	// withheldLimit bytes are kept for the server log.
	masked   bool
	withheld []byte
}

// withheldLimit bounds how much of a withheld 500 body is logged.
const withheldLimit = 2048

func (w *statusWriter) WriteHeader(code int) {
	if w.status != 0 {
		// Superfluous call: net/http ignores and reports it.
		w.ResponseWriter.WriteHeader(code)
		return
	}
	w.status = code
	if code != http.StatusInternalServerError || w.curated {
		w.ResponseWriter.WriteHeader(code)
		return
	}
	w.masked = true
	h := w.Header()
	h.Del("Content-Length")
	h.Set("Content-Type", "application/json")
	w.ResponseWriter.WriteHeader(code)
	body, _ := json.Marshal(internalErrorBody("internal server error", w.info.id))
	n, _ := w.ResponseWriter.Write(append(body, '\n'))
	w.bytes += int64(n)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	if w.masked {
		if room := withheldLimit - len(w.withheld); room > 0 {
			w.withheld = append(w.withheld, b[:min(room, len(b))]...)
		}
		return len(b), nil
	}
	n, err := w.ResponseWriter.Write(b)
	w.bytes += int64(n)
	return n, err
}

func (w *statusWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *statusWriter) Flush() {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	_ = http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *statusWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	conn, rw, err := http.NewResponseController(w.ResponseWriter).Hijack()
	if err == nil {
		w.hijacked = true
		if w.status == 0 {
			w.status = http.StatusSwitchingProtocols
		}
	}
	return conn, rw, err
}

// statusWriterOf finds the writer requestContextMiddleware installed through
// any chain of wrappers around it, or nil outside that middleware.
func statusWriterOf(w http.ResponseWriter) *statusWriter {
	for w != nil {
		if sw, ok := w.(*statusWriter); ok {
			return sw
		}
		u, ok := w.(interface{ Unwrap() http.ResponseWriter })
		if !ok {
			return nil
		}
		w = u.Unwrap()
	}
	return nil
}

// requestIDFromWriter returns the request id of the response w writes, or "".
func requestIDFromWriter(w http.ResponseWriter) string {
	if sw := statusWriterOf(w); sw != nil {
		return sw.info.id
	}
	return ""
}

// internalErrorBody is the JSON body of every 500.
func internalErrorBody(public, requestID string) map[string]string {
	body := map[string]string{"error": public}
	if requestID != "" {
		body["request_id"] = requestID
	}
	return body
}

// writeInternalError answers 500 with public, a sentence the handler wrote
// for the client (never error text), plus the request id; err, which may hold
// SQL, driver output or file paths, goes only to the server log under that id.
func writeInternalError(w http.ResponseWriter, public string, err error) {
	id := ""
	if sw := statusWriterOf(w); sw != nil {
		id = sw.info.id
		sw.curated = true
	}
	detail := ""
	if err != nil {
		detail = logSafe(err.Error())
	}
	logger.Error("internal server error", "request_id", id, "public", public, "error", detail)
	writeJSON(w, http.StatusInternalServerError, internalErrorBody(public, id))
}

// probeRoutes are polled every few seconds by orchestrators; their access-log
// line is written at debug level so they do not drown the request log.
var probeRoutes = map[string]bool{"/health": true, "/livez": true, "/readyz": true}

// requestContextMiddleware accepts or mints X-Request-ID, returns it, and
// after the request writes one structured log line and the HTTP metrics:
// method, route template, status, duration, request id, user id and client
// IP. Paths, query strings, headers and bodies are never logged.
func requestContextMiddleware(trusted []netip.Prefix) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			start := time.Now()
			id := r.Header.Get(requestIDHeader)
			if !inboundRequestID.MatchString(id) {
				id = uuid.NewString()
			}
			info := &requestInfo{id: id}
			w.Header().Set(requestIDHeader, id)
			sw := &statusWriter{ResponseWriter: w, info: info}

			httpRequestsInFlight.Inc()
			defer func() {
				httpRequestsInFlight.Dec()
				status := sw.status
				if status == 0 {
					status = http.StatusOK
				}
				info.mu.Lock()
				route, userID := info.route, info.userID
				info.mu.Unlock()
				if route == "" {
					route = "unmatched"
				}
				elapsed := time.Since(start)
				method := methodLabel(r.Method)
				class := statusClass(status)
				httpRequestsTotal.WithLabelValues(method, route, class).Inc()
				httpRequestDuration.WithLabelValues(method, route, class).Observe(elapsed.Seconds())

				fields := []interface{}{
					"method", method,
					"route", route,
					"status", status,
					"duration_ms", float64(elapsed.Microseconds()) / 1000,
					"bytes", sw.bytes,
					"request_id", id,
					"client_ip", netutil.ClientIPString(r, trusted),
				}
				if userID != "" {
					fields = append(fields, "user_id", userID)
				}
				if sw.masked {
					logger.Error("internal server error: handler body withheld from client",
						"request_id", id, "route", route, "body", logSafe(string(sw.withheld)))
				}
				if probeRoutes[route] {
					logger.Debug("http request", fields...)
				} else {
					logger.Info("http request", fields...)
				}
			}()
			next.ServeHTTP(sw, r.WithContext(context.WithValue(r.Context(), requestInfoKey{}, info)))
		})
	}
}

// securityHeadersMiddleware sets the response headers every API reply
// carries. Every response is dynamic and may hold tenant data, so all of them
// are no-store (a handler may still override). HSTS is sent only when this
// process terminates TLS; behind a TLS proxy the proxy owns that header.
func securityHeadersMiddleware(tlsEnabled bool) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			h := w.Header()
			h.Set("X-Content-Type-Options", "nosniff")
			h.Set("X-Frame-Options", "DENY")
			h.Set("Referrer-Policy", "no-referrer")
			h.Set("Cache-Control", "no-store")
			if tlsEnabled {
				h.Set("Strict-Transport-Security", "max-age=31536000")
			}
			next.ServeHTTP(w, r)
		})
	}
}

// corsPolicy is the browser-origin policy built from CORS_ALLOWED_ORIGINS,
// _METHODS and _HEADERS. Credentials are always allowed, so the allowed
// origin is echoed exactly and never "*" (config.Validate rejects "*").
type corsPolicy struct {
	origins map[string]bool
	methods string
	headers string
}

func newCORSPolicy(c config.CORSConfig) *corsPolicy {
	p := &corsPolicy{origins: make(map[string]bool, len(c.AllowedOrigins))}
	for _, o := range c.AllowedOrigins {
		if o = normalizeOrigin(o); o != "" && o != "*" {
			p.origins[o] = true
		}
	}
	methods := c.AllowedMethods
	if len(methods) == 0 {
		methods = []string{http.MethodGet, http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete, http.MethodOptions}
	}
	headers := c.AllowedHeaders
	if len(headers) == 0 {
		headers = []string{"Content-Type", "Authorization", requestIDHeader}
	}
	p.methods = strings.Join(methods, ", ")
	p.headers = strings.Join(headers, ", ")
	return p
}

// normalizeOrigin lower-cases scheme and host and drops a trailing slash so
// "HTTP://Example.com/" and "http://example.com" compare equal.
func normalizeOrigin(o string) string {
	u, err := url.Parse(strings.TrimSpace(o))
	if err != nil || u.Scheme == "" || u.Host == "" {
		return strings.TrimSpace(o)
	}
	return strings.ToLower(u.Scheme) + "://" + strings.ToLower(u.Host)
}

func (p *corsPolicy) allowed(origin string) bool {
	return origin != "" && p.origins[normalizeOrigin(origin)]
}

func isPreflight(r *http.Request) bool {
	return r.Method == http.MethodOptions && r.Header.Get("Origin") != "" && r.Header.Get("Access-Control-Request-Method") != ""
}

// corsMiddleware answers preflights itself (204 for an allowed origin, 403
// otherwise) and adds the CORS response headers to requests from an allowed
// origin. Requests from other origins get no CORS headers, so the browser
// withholds the response from the calling page.
func corsMiddleware(p *corsPolicy) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			origin := r.Header.Get("Origin")
			h := w.Header()
			h.Add("Vary", "Origin")
			if !p.allowed(origin) {
				if isPreflight(r) {
					writeJSONError(w, http.StatusForbidden, "origin not allowed")
					return
				}
				next.ServeHTTP(w, r)
				return
			}
			h.Set("Access-Control-Allow-Origin", origin)
			h.Set("Access-Control-Allow-Credentials", "true")
			if isPreflight(r) {
				h.Add("Vary", "Access-Control-Request-Method")
				h.Add("Vary", "Access-Control-Request-Headers")
				h.Set("Access-Control-Allow-Methods", p.methods)
				h.Set("Access-Control-Allow-Headers", p.headers)
				h.Set("Access-Control-Max-Age", "600")
				w.WriteHeader(http.StatusNoContent)
				return
			}
			h.Set("Access-Control-Expose-Headers", requestIDHeader+", Retry-After")
			next.ServeHTTP(w, r)
		})
	}
}

func isWebSocketUpgrade(r *http.Request) bool {
	return strings.EqualFold(r.Header.Get("Upgrade"), "websocket")
}

// websocketOriginMiddleware rejects cross-site WebSocket hijacking for every
// upgrade route, whatever upgrader the handler uses: a browser handshake
// (it always sends Origin) must come from the API's own host or an origin in
// CORS_ALLOWED_ORIGINS. Non-browser clients send no Origin and pass.
func websocketOriginMiddleware(p *corsPolicy) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			origin := r.Header.Get("Origin")
			if !isWebSocketUpgrade(r) || origin == "" || p.allowed(origin) {
				next.ServeHTTP(w, r)
				return
			}
			if u, err := url.Parse(origin); err == nil && u.Host != "" && strings.EqualFold(u.Host, r.Host) {
				next.ServeHTTP(w, r)
				return
			}
			writeJSONError(w, http.StatusForbidden, "websocket origin not allowed")
		})
	}
}

// retryAfterSeconds renders a wait as a Retry-After value, rounded up and at
// least one second.
func retryAfterSeconds(d time.Duration) string {
	s := int((d + time.Second - 1) / time.Second)
	if s < 1 {
		s = 1
	}
	return strconv.Itoa(s)
}

// wrapCanonicalHandler applies the cross-cutting layers (see the top of this
// file) around the canonical router.
func wrapCanonicalHandler(cfg *config.Config, jwtSecret string, router http.Handler) http.Handler {
	trusted := trustedProxiesFromEnv()
	cors := newCORSPolicy(cfg.CORS)
	h := router
	h = internalAuthFailureMiddleware(newInternalAuthFailureLimiter(cfg.RateLimit.InternalAuthFailures, cfg.RateLimit.InternalAuthFailureWindow, trusted))(h)
	h = apiRateLimitMiddleware(newAPIRateLimiter(cfg.RateLimit.APIRequestsPerSecond, cfg.RateLimit.APIBurst, jwtSecret, trusted))(h)
	h = websocketOriginMiddleware(cors)(h)
	h = corsMiddleware(cors)(h)
	h = requestDeadlineMiddleware(cfg.Server.WriteTimeout)(h)
	h = securityHeadersMiddleware(cfg.Server.TLSEnabled)(h)
	h = requestContextMiddleware(trusted)(h)
	return h
}

// requestDeadlineMiddleware cancels a request's context once it has run for
// d (WRITE_TIMEOUT): by then the server can no longer write the response, so
// a handler stuck on a stalled database call must not keep its goroutine and
// pool connection. Handlers that legitimately run longer already call
// extendWriteDeadline, which pushes this deadline out by the same amount.
// WebSocket upgrades, event streams, node-to-node RPCs (migrations, multi-GB
// artifact transfers) and streamed uploads are left alone.
func requestDeadlineMiddleware(d time.Duration) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		if d <= 0 {
			return next
		}
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			info := requestInfoFrom(r.Context())
			if info == nil || isWebSocketUpgrade(r) || strings.Contains(r.Header.Get("Accept"), "text/event-stream") ||
				strings.HasPrefix(r.URL.Path, "/internal/") || binaryUploadPath(r.URL.Path) {
				next.ServeHTTP(w, r)
				return
			}
			ctx, cancel := context.WithCancel(r.Context())
			defer cancel()
			timer := time.AfterFunc(d, cancel)
			defer timer.Stop()
			info.mu.Lock()
			info.deadline = timer
			info.mu.Unlock()
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}
}

// extendRequestDeadline moves the request's context deadline (if
// requestDeadlineMiddleware set one) to now+d.
func extendRequestDeadline(w http.ResponseWriter, d time.Duration) {
	sw := statusWriterOf(w)
	if sw == nil {
		return
	}
	sw.info.mu.Lock()
	defer sw.info.mu.Unlock()
	if sw.info.deadline != nil {
		sw.info.deadline.Reset(d)
	}
}
