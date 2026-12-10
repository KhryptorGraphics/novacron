package main

import (
	"database/sql"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/mux"

	"github.com/khryptorgraphics/novacron/backend/core/auth"
	"github.com/khryptorgraphics/novacron/backend/pkg/config"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// captureLogs collects the entries the global logger emits during a test.
type logCapture struct {
	mu      sync.Mutex
	entries []logger.Entry
}

func (c *logCapture) WriteEntry(e logger.Entry) {
	c.mu.Lock()
	c.entries = append(c.entries, e)
	c.mu.Unlock()
}

func (c *logCapture) find(message, requestID string) []logger.Entry {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []logger.Entry
	for _, e := range c.entries {
		if e.Message == message && (requestID == "" || e.RequestID == requestID) {
			out = append(out, e)
		}
	}
	return out
}

func captureLogs(t *testing.T) *logCapture {
	t.Helper()
	c := &logCapture{}
	remove := logger.GlobalLogger.AddSink(c)
	t.Cleanup(remove)
	return c
}

// hardenedConfig is a Config as Load would build it for the layer tests.
func hardenedConfig() *config.Config {
	cfg := &config.Config{}
	cfg.CORS.AllowedOrigins = []string{"https://console.example.com"}
	cfg.RateLimit.APIRequestsPerSecond = 1000
	cfg.RateLimit.APIBurst = 1000
	return cfg
}

const testJWTSecret = "test-secret"

// layeredRouter builds a router with the canonical inner middleware and a few
// routes, wrapped in the canonical outer layers.
func layeredRouter(cfg *config.Config, register func(r *mux.Router)) http.Handler {
	r := mux.NewRouter()
	r.Use(captureRouteMiddleware, recoverMiddleware)
	register(r)
	return wrapCanonicalHandler(cfg, testJWTSecret, r)
}

func TestRequestIDAcceptedOrMinted(t *testing.T) {
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		r.HandleFunc("/ok", func(w http.ResponseWriter, r *http.Request) {
			writeJSON(w, http.StatusOK, map[string]string{"request_id": requestIDFrom(r.Context())})
		})
	})
	uuidRe := regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
	cases := []struct {
		name, in string
		keep     bool
	}{
		{"valid id kept", "trace-123.abc:7", true},
		{"none minted", "", false},
		{"log-forging characters replaced", "abc def\"x", false},
		{"overlong replaced", strings.Repeat("a", 129), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/ok", nil)
			if tc.in != "" {
				req.Header.Set("X-Request-ID", tc.in)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			got := rec.Header().Get("X-Request-ID")
			if tc.keep && got != tc.in {
				t.Fatalf("X-Request-ID %q, want caller's %q", got, tc.in)
			}
			if !tc.keep && !uuidRe.MatchString(got) {
				t.Fatalf("X-Request-ID %q is not a fresh UUID", got)
			}
			if !strings.Contains(rec.Body.String(), got) {
				t.Fatalf("handler saw a different request id: %s", rec.Body)
			}
		})
	}
}

// TestAccessLogLine: one entry per request with method, route template,
// status, duration, request id and user id; never the concrete path, query
// string or bearer token.
func TestAccessLogLine(t *testing.T) {
	logs := captureLogs(t)
	authManager := auth.NewSimpleAuthManager(testJWTSecret, nil)
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		api := r.PathPrefix("/api").Subrouter()
		api.Use(requireAuth(authManager, nil))
		api.HandleFunc("/vms/{id}", func(w http.ResponseWriter, r *http.Request) {
			writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
		})
	})
	req := httptest.NewRequest(http.MethodGet, "/api/vms/vm-secret-id?token=sekrit-query", nil)
	bearer := signedBearerToken(t, authManager, "user-42", "org-1", "viewer")
	req.Header.Set("Authorization", bearer)
	req.Header.Set("X-Request-ID", "req-access-log-1")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d %s", rec.Code, rec.Body)
	}

	lines := logs.find("http request", "req-access-log-1")
	if len(lines) != 1 {
		t.Fatalf("%d access-log entries, want exactly 1", len(lines))
	}
	e := lines[0]
	if e.UserID != "user-42" {
		t.Fatalf("user_id %q, want user-42", e.UserID)
	}
	f := e.Fields
	if f["method"] != "GET" || f["route"] != "/api/vms/{id}" || f["status"] != 200 {
		t.Fatalf("access-log fields %v", f)
	}
	if _, ok := f["duration_ms"].(float64); !ok {
		t.Fatalf("duration_ms missing: %v", f)
	}
	all := strings.ToLower(strings.Join([]string{e.Message, e.RequestID, e.UserID, mapString(f)}, " "))
	for _, secret := range []string{"vm-secret-id", "sekrit-query", strings.ToLower(strings.TrimPrefix(bearer, "Bearer "))} {
		if strings.Contains(all, secret) {
			t.Fatalf("access log carries %q: %v", secret, f)
		}
	}
}

func mapString(m map[string]interface{}) string {
	var b strings.Builder
	for k, v := range m {
		b.WriteString(k)
		b.WriteString("=")
		b.WriteString(strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(toString(v), "\n", " "), "\r", " ")))
		b.WriteString(" ")
	}
	return b.String()
}

func toString(v interface{}) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func TestSecurityHeaders(t *testing.T) {
	for _, tlsOn := range []bool{false, true} {
		cfg := hardenedConfig()
		cfg.Server.TLSEnabled = tlsOn
		h := layeredRouter(cfg, func(r *mux.Router) {
			r.HandleFunc("/api/thing", func(w http.ResponseWriter, r *http.Request) {
				writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
			})
		})
		for _, path := range []string{"/api/thing", "/no-such-route"} {
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
			hd := rec.Header()
			if hd.Get("X-Content-Type-Options") != "nosniff" || hd.Get("X-Frame-Options") != "DENY" ||
				hd.Get("Referrer-Policy") != "no-referrer" || hd.Get("Cache-Control") != "no-store" {
				t.Fatalf("tls=%v %s: headers %v", tlsOn, path, hd)
			}
			hsts := hd.Get("Strict-Transport-Security")
			if tlsOn && !strings.HasPrefix(hsts, "max-age=") {
				t.Fatalf("tls on: HSTS missing on %s", path)
			}
			if !tlsOn && hsts != "" {
				t.Fatalf("tls off: HSTS %q sent over plain HTTP", hsts)
			}
		}
	}
}

func TestCORSPolicy(t *testing.T) {
	cfg := hardenedConfig()
	cfg.CORS.AllowedOrigins = []string{"https://Console.Example.com/"}
	h := layeredRouter(cfg, func(r *mux.Router) {
		r.HandleFunc("/api/thing", func(w http.ResponseWriter, r *http.Request) {
			writeJSON(w, http.StatusOK, map[string]string{"ok": "1"})
		}).Methods(http.MethodGet, http.MethodPost)
	})
	const good, evil = "https://console.example.com", "https://evil.example.net"

	preflight := func(origin string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodOptions, "/api/thing", nil)
		req.Header.Set("Origin", origin)
		req.Header.Set("Access-Control-Request-Method", "POST")
		req.Header.Set("Access-Control-Request-Headers", "Authorization, Content-Type")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	rec := preflight(good)
	if rec.Code != http.StatusNoContent || rec.Header().Get("Access-Control-Allow-Origin") != good ||
		rec.Header().Get("Access-Control-Allow-Credentials") != "true" ||
		!strings.Contains(rec.Header().Get("Access-Control-Allow-Methods"), "POST") ||
		!strings.Contains(rec.Header().Get("Access-Control-Allow-Headers"), "Authorization") {
		t.Fatalf("allowed preflight: %d %v", rec.Code, rec.Header())
	}
	rec = preflight(evil)
	if rec.Code != http.StatusForbidden || rec.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("foreign preflight: %d %v", rec.Code, rec.Header())
	}

	for origin, want := range map[string]string{good: good, evil: "", "": ""} {
		req := httptest.NewRequest(http.MethodGet, "/api/thing", nil)
		if origin != "" {
			req.Header.Set("Origin", origin)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		got := rec.Header().Get("Access-Control-Allow-Origin")
		if got != want || got == "*" {
			t.Fatalf("origin %q: Access-Control-Allow-Origin %q, want %q", origin, got, want)
		}
		if want != "" && !strings.Contains(rec.Header().Get("Access-Control-Expose-Headers"), "X-Request-ID") {
			t.Fatalf("X-Request-ID not exposed to %q", origin)
		}
	}
}

// TestWebSocketOriginCheck: a browser upgrade from a foreign origin is refused
// before it reaches any upgrader; listed origins, the API's own host and
// non-browser clients (no Origin) pass.
func TestWebSocketOriginCheck(t *testing.T) {
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		r.HandleFunc("/api/ws/events", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusTeapot) // stands in for a successful upgrade
		})
	})
	cases := map[string]int{
		"https://evil.example.net":    http.StatusForbidden,
		"https://console.example.com": http.StatusTeapot,
		"http://api.internal:8090":    http.StatusTeapot, // same host as the request
		"":                            http.StatusTeapot,
	}
	for origin, want := range cases {
		req := httptest.NewRequest(http.MethodGet, "http://api.internal:8090/api/ws/events", nil)
		req.Header.Set("Connection", "Upgrade")
		req.Header.Set("Upgrade", "websocket")
		if origin != "" {
			req.Header.Set("Origin", origin)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("origin %q: status %d, want %d", origin, rec.Code, want)
		}
	}
}

// TestInternalErrorsNeverLeakDetail covers every way a handler can produce a
// 500: writeJSONError with error text, a raw http.Error with error text (as
// backend/api handlers do), and a panic. The client sees a generic JSON body
// with the request id; the detail is in the log under that id. A curated
// writeInternalError sentence and non-500 bodies pass unchanged.
func TestInternalErrorsNeverLeakDetail(t *testing.T) {
	logs := captureLogs(t)
	const leak = `pq: relation "vms" does not exist at /var/lib/novacron/vms/x.qcow2`
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		r.HandleFunc("/json", func(w http.ResponseWriter, r *http.Request) {
			writeJSONError(w, http.StatusInternalServerError, leak)
		})
		r.HandleFunc("/raw", func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, leak, http.StatusInternalServerError)
		})
		r.HandleFunc("/panic", func(w http.ResponseWriter, r *http.Request) {
			panic(leak)
		})
		r.HandleFunc("/curated", func(w http.ResponseWriter, r *http.Request) {
			writeInternalError(w, "migration succeeded to node b but cleanup failed", io.ErrUnexpectedEOF)
		})
		r.HandleFunc("/bad", func(w http.ResponseWriter, r *http.Request) {
			writeJSONError(w, http.StatusBadRequest, "name is required")
		})
	})
	for _, path := range []string{"/json", "/raw", "/panic", "/curated"} {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		req.Header.Set("X-Request-ID", "req"+strings.ReplaceAll(path, "/", "-"))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		body := decodeLifecycleBody(t, rec)
		if rec.Code != http.StatusInternalServerError || strings.Contains(rec.Body.String(), "pq:") || strings.Contains(rec.Body.String(), "/var/lib") {
			t.Fatalf("%s: %d %s", path, rec.Code, rec.Body)
		}
		if !strings.HasPrefix(rec.Header().Get("Content-Type"), "application/json") {
			t.Fatalf("%s: Content-Type %q", path, rec.Header().Get("Content-Type"))
		}
		id := req.Header.Get("X-Request-ID")
		if body["request_id"] != id {
			t.Fatalf("%s: request_id %v, want %s", path, body["request_id"], id)
		}
		wantMsg := "internal server error"
		if path == "/curated" {
			wantMsg = "migration succeeded to node b but cleanup failed"
		}
		if body["error"] != wantMsg {
			t.Fatalf("%s: error %v, want %q", path, body["error"], wantMsg)
		}
		if path == "/curated" {
			continue
		}
		var logged bool
		for _, e := range append(logs.find("internal server error", id), logs.find("internal server error: handler body withheld from client", id)...) {
			if strings.Contains(e.Error+toString(e.Fields["body"]), "relation") {
				logged = true
			}
		}
		if path == "/panic" {
			logged = len(logs.find("panic recovered in HTTP handler", id)) == 1
		}
		if !logged {
			t.Fatalf("%s: detail not in the server log under request id %s", path, id)
		}
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/bad", nil))
	if rec.Code != http.StatusBadRequest || decodeLifecycleBody(t, rec)["error"] != "name is required" {
		t.Fatalf("4xx body altered: %d %s", rec.Code, rec.Body)
	}
}

// TestExtendWriteDeadlineThroughMiddleware: the outer layers wrap the
// ResponseWriter, and a slow handler must still be able to extend the
// server's write deadline through them (otherwise the client gets an empty
// reply once WRITE_TIMEOUT passes).
func TestExtendWriteDeadlineThroughMiddleware(t *testing.T) {
	h := layeredRouter(hardenedConfig(), func(r *mux.Router) {
		r.HandleFunc("/slow", func(w http.ResponseWriter, r *http.Request) {
			extendWriteDeadline(w, time.Second)
			time.Sleep(600 * time.Millisecond)
			writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		})
	})
	ts := httptest.NewUnstartedServer(h)
	ts.Config.WriteTimeout = 200 * time.Millisecond
	ts.Start()
	defer ts.Close()
	resp, err := http.Get(ts.URL + "/slow")
	if err != nil {
		t.Fatalf("slow handler lost its response through the middleware chain: %v", err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(b), `"ok":true`) {
		t.Fatalf("got %d %q", resp.StatusCode, b)
	}
}

// TestCanonicalServerHardening checks the real buildCanonicalServer: server
// timeouts from the config, and no /metrics, pprof or expvar on the API port.
func TestCanonicalServerHardening(t *testing.T) {
	cfg := hardenedConfig()
	cfg.VM.StoragePath = t.TempDir()
	cfg.Server.APIPort = "0"
	cfg.Server.ReadHeaderTimeout = 7 * time.Second
	cfg.Server.ReadTimeout = 11 * time.Second
	cfg.Server.WriteTimeout = 13 * time.Second
	cfg.Server.IdleTimeout = 17 * time.Second
	cfg.Server.MaxHeaderBytes = 32 << 10
	db, err := sql.Open("postgres", "postgres://127.0.0.1:1/none?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	authManager := auth.NewSimpleAuthManager(testJWTSecret, db)
	services, err := initializeCanonicalServices(cfg, db, authManager, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer services.shutdown()
	srv := buildCanonicalServer(cfg, db, authManager, services, nil)
	if srv.ReadHeaderTimeout != 7*time.Second || srv.ReadTimeout != 11*time.Second || srv.WriteTimeout != 13*time.Second ||
		srv.IdleTimeout != 17*time.Second || srv.MaxHeaderBytes != 32<<10 {
		t.Fatalf("timeouts not taken from config: %+v", srv)
	}
	for _, path := range []string{"/metrics", "/debug/pprof/", "/debug/pprof/heap", "/debug/vars"} {
		rec := httptest.NewRecorder()
		srv.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s on the API port: %d, want 404", path, rec.Code)
		}
	}
	rec := httptest.NewRecorder()
	srv.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/livez", nil))
	if rec.Code != http.StatusOK || rec.Header().Get("X-Request-ID") == "" || rec.Header().Get("X-Frame-Options") != "DENY" {
		t.Fatalf("/livez through the canonical stack: %d %v", rec.Code, rec.Header())
	}
}

// TestRequestDeadlineCancelsStalledHandler: a handler blocked on its context
// (a stalled DB call) is released at WRITE_TIMEOUT; one that called
// extendWriteDeadline keeps its context; WebSocket upgrades are not cut.
func TestRequestDeadlineCancelsStalledHandler(t *testing.T) {
	cfg := hardenedConfig()
	cfg.Server.WriteTimeout = 100 * time.Millisecond
	result := make(chan string, 3)
	h := layeredRouter(cfg, func(r *mux.Router) {
		r.HandleFunc("/stalled", func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-r.Context().Done():
				result <- "cancelled"
			case <-time.After(2 * time.Second):
				result <- "not cancelled"
			}
		})
		r.HandleFunc("/extended", func(w http.ResponseWriter, r *http.Request) {
			extendWriteDeadline(w, time.Second)
			select {
			case <-r.Context().Done():
				result <- "cancelled"
			case <-time.After(300 * time.Millisecond):
				result <- "alive"
			}
		})
	})
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/stalled", nil))
	if got := <-result; got != "cancelled" {
		t.Fatalf("stalled handler: %s", got)
	}
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/extended", nil))
	if got := <-result; got != "alive" {
		t.Fatalf("extended handler: %s", got)
	}
}
