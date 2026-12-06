package main

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"

	"github.com/khryptorgraphics/novacron/backend/pkg/config"
)

// setPhase sets the global readiness phase for one test and restores it.
func setPhase(t *testing.T, p int32) {
	t.Helper()
	old := serverPhase.Load()
	serverPhase.Store(p)
	t.Cleanup(func() { serverPhase.Store(old) })
}

// startTestServer serves h on a loopback listener the way run() does and
// returns the server, its base URL and the channel run() hands awaitShutdown.
func startTestServer(t *testing.T, h http.Handler) (*http.Server, string, chan error) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: h, ReadHeaderTimeout: 5 * time.Second}
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })
	return srv, "http://" + ln.Addr().String(), serveErr
}

// TestAwaitShutdownDrainsInFlightRequest: a SIGTERM that arrives while a
// request is being served lets it finish with its full response, marks the
// server not ready, refuses new connections and returns exit code 0.
func TestAwaitShutdownDrainsInFlightRequest(t *testing.T) {
	setPhase(t, phaseServing)
	entered := make(chan struct{})
	srv, url, serveErr := startTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		time.Sleep(400 * time.Millisecond)
		writeJSON(w, http.StatusOK, map[string]string{"done": "yes"})
	}))

	type result struct {
		code int
		body string
		err  error
	}
	got := make(chan result, 1)
	go func() {
		resp, err := http.Get(url + "/slow")
		if err != nil {
			got <- result{err: err}
			return
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		got <- result{code: resp.StatusCode, body: string(b)}
	}()
	<-entered

	sigs := make(chan os.Signal, 2)
	sigs <- syscall.SIGTERM
	forced := make(chan int, 1)
	code := awaitShutdown(srv, serveErr, sigs, 0, 5*time.Second, func(c int) { forced <- c })

	if code != 0 {
		t.Fatalf("exit code %d, want 0 for a clean drain", code)
	}
	r := <-got
	if r.err != nil || r.code != http.StatusOK || !strings.Contains(r.body, `"done":"yes"`) {
		t.Fatalf("in-flight request was not completed: code=%d body=%q err=%v", r.code, r.body, r.err)
	}
	if serverPhase.Load() != phaseDraining {
		t.Fatalf("phase %d after signal, want draining (%d)", serverPhase.Load(), phaseDraining)
	}
	if _, err := http.Get(url + "/slow"); err == nil {
		t.Fatal("server still accepted a connection after shutdown")
	}
	select {
	case c := <-forced:
		t.Fatalf("forceExit(%d) called on a single signal", c)
	default:
	}
}

// TestAwaitShutdownSecondSignalExitsImmediately: a second signal during the
// drain calls the exit function with 1 instead of waiting out the grace period.
func TestAwaitShutdownSecondSignalExitsImmediately(t *testing.T) {
	setPhase(t, phaseServing)
	entered := make(chan struct{})
	release := make(chan struct{})
	srv, url, serveErr := startTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		<-release
	}))
	go func() {
		if resp, err := http.Get(url + "/stuck"); err == nil {
			resp.Body.Close()
		}
	}()
	<-entered

	sigs := make(chan os.Signal, 2)
	forced := make(chan int, 1)
	done := make(chan int, 1)
	go func() { done <- awaitShutdown(srv, serveErr, sigs, 0, time.Minute, func(c int) { forced <- c }) }()
	sigs <- syscall.SIGTERM
	sigs <- syscall.SIGINT

	select {
	case c := <-forced:
		if c != 1 {
			t.Fatalf("forced exit code %d, want 1", c)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("second signal did not force an exit")
	}
	close(release)
	<-done
}

// TestAwaitShutdownGraceExpired: a request that outlives the grace period is
// cut off and the exit code is 1.
func TestAwaitShutdownGraceExpired(t *testing.T) {
	setPhase(t, phaseServing)
	entered := make(chan struct{})
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	srv, url, serveErr := startTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		<-release
	}))
	go func() {
		if resp, err := http.Get(url + "/stuck"); err == nil {
			resp.Body.Close()
		}
	}()
	<-entered
	sigs := make(chan os.Signal, 2)
	sigs <- syscall.SIGTERM
	start := time.Now()
	if code := awaitShutdown(srv, serveErr, sigs, 0, 150*time.Millisecond, func(int) {}); code != 1 {
		t.Fatalf("exit code %d, want 1 when the grace period expires", code)
	}
	if waited := time.Since(start); waited > 3*time.Second {
		t.Fatalf("shutdown waited %s, grace was 150ms", waited)
	}
}

func TestAwaitShutdownListenerFailure(t *testing.T) {
	srv := &http.Server{}
	errs := make(chan error, 1)
	errs <- errors.New("listen tcp :8090: bind: address already in use")
	if code := awaitShutdown(srv, errs, make(chan os.Signal), 0, time.Second, func(int) {}); code != 1 {
		t.Fatalf("listener failure: exit code %d, want 1", code)
	}
	errs <- http.ErrServerClosed
	if code := awaitShutdown(srv, errs, make(chan os.Signal), 0, time.Second, func(int) {}); code != 0 {
		t.Fatalf("server closed: exit code %d, want 0", code)
	}
}

// TestWatchBootSignals: a signal before the listener is up exits 0 at once;
// after stop the watcher no longer consumes signals, so awaitShutdown gets it.
func TestWatchBootSignals(t *testing.T) {
	sigs := make(chan os.Signal, 2)
	exited := make(chan int, 1)
	stop := watchBootSignals(sigs, func(c int) { exited <- c })
	sigs <- syscall.SIGTERM
	select {
	case c := <-exited:
		if c != 0 {
			t.Fatalf("boot-time signal exit code %d, want 0", c)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("boot-time signal did not exit")
	}
	stop()

	sigs2 := make(chan os.Signal, 2)
	stop2 := watchBootSignals(sigs2, func(c int) { exited <- c })
	stop2()
	sigs2 <- syscall.SIGTERM
	select {
	case s := <-sigs2:
		if s != syscall.SIGTERM {
			t.Fatalf("queued signal %v", s)
		}
	case <-time.After(time.Second):
		t.Fatal("signal after stop was consumed by the boot watcher")
	}
	select {
	case c := <-exited:
		t.Fatalf("exit(%d) after stop", c)
	default:
	}
}

// TestLoopGroupWait: loops that honour their context are awaited; a loop that
// does not is abandoned after the timeout instead of hanging shutdown.
func TestLoopGroupWait(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	var g loopGroup
	var stopped atomic.Int32
	for range 3 {
		g.Go(func() {
			<-ctx.Done()
			stopped.Add(1)
		})
	}
	cancel()
	if !g.Wait(5 * time.Second) {
		t.Fatal("Wait reported loops still running after cancel")
	}
	if stopped.Load() != 3 {
		t.Fatalf("%d of 3 loops returned", stopped.Load())
	}

	var stuck loopGroup
	block := make(chan struct{})
	t.Cleanup(func() { close(block) })
	stuck.Go(func() { <-block })
	start := time.Now()
	if stuck.Wait(100 * time.Millisecond) {
		t.Fatal("Wait reported a blocked loop as returned")
	}
	if time.Since(start) > 3*time.Second {
		t.Fatal("Wait ignored its timeout")
	}
}

func decodeLifecycleBody(t *testing.T, rec *httptest.ResponseRecorder) map[string]interface{} {
	t.Helper()
	var out map[string]interface{}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatalf("body is not JSON: %q", rec.Body.String())
	}
	return out
}

func TestLivezAlways200(t *testing.T) {
	for _, p := range []int32{phaseStarting, phaseServing, phaseDraining} {
		setPhase(t, p)
		rec := httptest.NewRecorder()
		livezHandler()(rec, httptest.NewRequest(http.MethodGet, "/livez", nil))
		if rec.Code != http.StatusOK || decodeLifecycleBody(t, rec)["status"] != "alive" {
			t.Fatalf("phase %d: /livez %d %s", p, rec.Code, rec.Body)
		}
	}
}

// TestReadyzReportsPhaseAndDatabase: 503 with a JSON reason while starting,
// draining or with the database down (never the driver's error text); 200
// once serving with a reachable database.
func TestReadyzReportsPhaseAndDatabase(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.MonitorPingsOption(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	get := func() *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		// A fresh handler per call: the shared probe caches for 1 s.
		readyzHandler(db)(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
		return rec
	}

	setPhase(t, phaseStarting)
	if rec := get(); rec.Code != http.StatusServiceUnavailable || decodeLifecycleBody(t, rec)["reason"] != "startup incomplete" {
		t.Fatalf("starting: %d %s", rec.Code, rec.Body)
	}

	serverPhase.Store(phaseServing)
	mock.ExpectPing().WillReturnError(errors.New("dial tcp 10.0.0.5:5432: connect: connection refused"))
	rec := get()
	if rec.Code != http.StatusServiceUnavailable || decodeLifecycleBody(t, rec)["reason"] != "database unreachable" {
		t.Fatalf("db down: %d %s", rec.Code, rec.Body)
	}
	if strings.Contains(rec.Body.String(), "10.0.0.5") {
		t.Fatalf("readiness leaked the driver error: %s", rec.Body)
	}

	mock.ExpectPing()
	if rec := get(); rec.Code != http.StatusOK || decodeLifecycleBody(t, rec)["status"] != "ready" {
		t.Fatalf("db back: %d %s", rec.Code, rec.Body)
	}

	serverPhase.Store(phaseDraining)
	if rec := get(); rec.Code != http.StatusServiceUnavailable || decodeLifecycleBody(t, rec)["reason"] != "shutting down" {
		t.Fatalf("draining: %d %s", rec.Code, rec.Body)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

// TestDBProbeCachesWithinTTLAndRecovers: one ping per TTL however many probes
// arrive, and the answer changes once the TTL passes and the database is back.
func TestDBProbeCachesWithinTTLAndRecovers(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.MonitorPingsOption(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	now := time.Unix(1000, 0)
	p := &dbProbe{db: db, ttl: time.Second, now: func() time.Time { return now }}

	mock.ExpectPing().WillReturnError(errors.New("down"))
	for range 5 {
		if p.check(context.Background()) == nil {
			t.Fatal("probe reported a down database as up")
		}
	}
	now = now.Add(1500 * time.Millisecond)
	mock.ExpectPing()
	if err := p.check(context.Background()); err != nil {
		t.Fatalf("probe did not recover after the TTL: %v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("probe pinged more than once per TTL: %v", err)
	}
}

// TestHealthEndpointBackwardCompatible pins the /health contract compose, the
// systemd docs and the fabric harness rely on: 200 {"status":"healthy",
// "service":"novacron-api","checks":{"database":"ok",...}}, 503 "unhealthy"
// when the database is down, without echoing the driver error.
func TestHealthEndpointBackwardCompatible(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.MonitorPingsOption(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cfg := &config.Config{}
	cfg.VM.StoragePath = t.TempDir()
	h := healthCheckHandler(cfg, db)

	mock.ExpectPing()
	rec := httptest.NewRecorder()
	h(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
	out := decodeLifecycleBody(t, rec)
	checks, _ := out["checks"].(map[string]interface{})
	if rec.Code != http.StatusOK || out["status"] != "healthy" || out["service"] != "novacron-api" || checks["database"] != "ok" || checks["storage"] != "ok" {
		t.Fatalf("healthy: %d %s", rec.Code, rec.Body)
	}

	mock.ExpectPing().WillReturnError(errors.New("pq: password authentication failed for user \"novacron\""))
	rec = httptest.NewRecorder()
	h(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rec.Code != http.StatusServiceUnavailable || decodeLifecycleBody(t, rec)["status"] != "unhealthy" || strings.Contains(rec.Body.String(), "password") {
		t.Fatalf("unhealthy: %d %s", rec.Code, rec.Body)
	}
}

// fakeClock drives waitForDatabase without real sleeping.
type fakeClock struct {
	t      time.Time
	sleeps []time.Duration
}

func (c *fakeClock) now() time.Time { return c.t }
func (c *fakeClock) sleep(_ context.Context, d time.Duration) error {
	c.sleeps = append(c.sleeps, d)
	c.t = c.t.Add(d)
	return nil
}

// TestWaitForDatabaseBacksOffThenGivesUp: exponential backoff 1,2,4,8,10 s
// capped by the remaining budget, then one error naming the attempt count and
// DB_CONNECT_MAX_WAIT.
func TestWaitForDatabaseBacksOffThenGivesUp(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.MonitorPingsOption(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for range 7 {
		mock.ExpectPing().WillReturnError(errors.New("connection refused"))
	}
	clk := &fakeClock{t: time.Unix(0, 0)}
	err = waitForDatabase(context.Background(), db, 30*time.Second, clk.now, clk.sleep)
	if err == nil {
		t.Fatal("waitForDatabase succeeded against a database that never answers")
	}
	if !strings.Contains(err.Error(), "after 7 attempts") || !strings.Contains(err.Error(), "DB_CONNECT_MAX_WAIT=30s") {
		t.Fatalf("error does not explain itself: %v", err)
	}
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 10 * time.Second, 5 * time.Second}
	if len(clk.sleeps) != len(want) {
		t.Fatalf("sleeps %v, want %v", clk.sleeps, want)
	}
	for i := range want {
		if clk.sleeps[i] != want[i] {
			t.Fatalf("sleeps %v, want %v", clk.sleeps, want)
		}
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}

func TestWaitForDatabaseSucceedsOnceReachable(t *testing.T) {
	db, mock, err := sqlmock.New(sqlmock.MonitorPingsOption(true))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mock.ExpectPing().WillReturnError(errors.New("the database system is starting up"))
	mock.ExpectPing().WillReturnError(errors.New("the database system is starting up"))
	mock.ExpectPing()
	clk := &fakeClock{t: time.Unix(0, 0)}
	if err := waitForDatabase(context.Background(), db, time.Minute, clk.now, clk.sleep); err != nil {
		t.Fatalf("waitForDatabase: %v", err)
	}
	if len(clk.sleeps) != 2 {
		t.Fatalf("sleeps %v, want two retries", clk.sleeps)
	}
}

// TestApplyPoolSettings: DB_MAX_CONNECTIONS reaches the pool.
func TestApplyPoolSettings(t *testing.T) {
	db, err := sql.Open("postgres", "postgres://127.0.0.1:1/none?sslmode=disable")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	applyPoolSettings(db, config.DatabaseConfig{MaxConnections: 7, MaxIdleConnections: 3, ConnMaxLifetime: time.Minute, ConnMaxIdleTime: time.Second})
	if got := db.Stats().MaxOpenConnections; got != 7 {
		t.Fatalf("MaxOpenConnections %d, want 7", got)
	}
}

// TestAwaitShutdownDrainDelayKeepsServing: during SHUTDOWN_DRAIN_DELAY the
// server still accepts requests while /readyz-style phase is draining.
func TestAwaitShutdownDrainDelayKeepsServing(t *testing.T) {
	setPhase(t, phaseServing)
	srv, url, serveErr := startTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]int32{"phase": serverPhase.Load()})
	}))
	sigs := make(chan os.Signal, 2)
	sigs <- syscall.SIGTERM
	done := make(chan int, 1)
	go func() { done <- awaitShutdown(srv, serveErr, sigs, 400*time.Millisecond, 5*time.Second, func(int) {}) }()
	time.Sleep(150 * time.Millisecond)
	resp, err := http.Get(url + "/x")
	if err != nil {
		t.Fatalf("request during the drain delay refused: %v", err)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), `"phase":2`) {
		t.Fatalf("phase during drain delay: %s", b)
	}
	if code := <-done; code != 0 {
		t.Fatalf("exit %d", code)
	}
}

func TestWithDefaultConnectTimeout(t *testing.T) {
	cases := map[string]string{
		"postgres://u:p@db:5432/x?sslmode=disable": "postgres://u:p@db:5432/x?connect_timeout=5&sslmode=disable",
		"postgres://u:p@db/x?connect_timeout=2":    "postgres://u:p@db/x?connect_timeout=2",
		"host=db user=u dbname=x":                  "host=db user=u dbname=x connect_timeout=5",
		"postgresql://db/x":                        "postgresql://db/x?connect_timeout=5",
	}
	for in, want := range cases {
		if got := withDefaultConnectTimeout(in); got != want {
			t.Fatalf("%q -> %q, want %q", in, got, want)
		}
	}
}
