//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/khryptorgraphics/novacron/backend/pkg/config"
	"github.com/khryptorgraphics/novacron/backend/pkg/logger"
)

// Process lifecycle: readiness phase, startup database wait, background loop
// tracking and the signal-driven graceful shutdown.

const (
	phaseStarting int32 = iota
	phaseServing
	phaseDraining
)

// serverPhase drives /readyz: not ready until run() has finished booting
// (listener up, fabric join attempted), not ready again once a shutdown
// signal arrives so load balancers stop routing before connections close.
var serverPhase atomic.Int32

// livezHandler answers 200 whenever the process can serve HTTP at all. It
// checks nothing else on purpose: a liveness failure gets the process
// restarted, and restarting does not fix an unreachable database.
func livezHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "alive"})
	}
}

// dbProbe pings the database at most once per ttl and shares the answer, so
// an unauthenticated /readyz flood cannot turn into a ping flood.
type dbProbe struct {
	db  *sql.DB
	ttl time.Duration
	now func() time.Time

	mu      sync.Mutex
	checked time.Time
	err     error
}

func (p *dbProbe) check(ctx context.Context) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.checked.IsZero() && p.now().Sub(p.checked) < p.ttl {
		return p.err
	}
	pingCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	p.err = p.db.PingContext(pingCtx)
	p.checked = p.now()
	return p.err
}

// readyzHandler answers 200 only when the server has finished starting, is
// not shutting down, and the database answers a ping; otherwise 503 with a
// JSON reason. It recovers by itself when the database comes back.
func readyzHandler(db *sql.DB) http.HandlerFunc {
	probe := &dbProbe{db: db, ttl: time.Second, now: time.Now}
	return func(w http.ResponseWriter, r *http.Request) {
		switch serverPhase.Load() {
		case phaseStarting:
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "not_ready", "reason": "startup incomplete"})
			return
		case phaseDraining:
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "not_ready", "reason": "shutting down"})
			return
		}
		if err := probe.check(r.Context()); err != nil {
			logger.Warn("readiness: database ping failed", "request_id", requestIDFrom(r.Context()), "error", err)
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "not_ready", "reason": "database unreachable"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
	}
}

// applyPoolSettings sizes the database/sql pool from DB_MAX_CONNECTIONS,
// DB_MAX_IDLE_CONNECTIONS (Load defaults it to half the maximum; 0 keeps no
// idle connections), DB_CONN_MAX_LIFETIME and DB_CONN_MAX_IDLE_TIME.
func applyPoolSettings(db *sql.DB, c config.DatabaseConfig) {
	db.SetMaxOpenConns(c.MaxConnections)
	db.SetMaxIdleConns(c.MaxIdleConnections)
	db.SetConnMaxLifetime(c.ConnMaxLifetime)
	db.SetConnMaxIdleTime(c.ConnMaxIdleTime)
}

// Startup database wait: exponential backoff from dbRetryInitial doubling to
// dbRetryMax, for at most DB_CONNECT_MAX_WAIT in total.
const (
	dbRetryInitial = time.Second
	dbRetryMax     = 10 * time.Second
	dbPingTimeout  = 5 * time.Second
)

// sleepCtx waits d or until ctx ends.
func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// waitForDatabase pings db until it answers or maxWait has passed, logging
// each failed attempt. The returned error names the attempt count, the
// budget and its variable, so the one fatal log line is self-explanatory.
// now and sleep are time.Now and sleepCtx outside tests.
func waitForDatabase(ctx context.Context, db *sql.DB, maxWait time.Duration, now func() time.Time, sleep func(context.Context, time.Duration) error) error {
	start := now()
	deadline := start.Add(maxWait)
	delay := dbRetryInitial
	for attempt := 1; ; attempt++ {
		pingCtx, cancel := context.WithTimeout(ctx, min(dbPingTimeout, max(deadline.Sub(now()), time.Second)))
		err := db.PingContext(pingCtx)
		cancel()
		if err == nil {
			if attempt > 1 {
				logger.Info("database reachable", "attempts", attempt, "waited", now().Sub(start).Round(time.Millisecond).String())
			}
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		remaining := deadline.Sub(now())
		if remaining <= 0 {
			return fmt.Errorf("database unreachable after %d attempts over %s (DB_CONNECT_MAX_WAIT=%s): %w",
				attempt, now().Sub(start).Round(time.Second), maxWait, err)
		}
		wait := min(delay, remaining)
		logger.Warn("database not reachable yet; retrying", "attempt", attempt, "retry_in", wait.String(), "error", err)
		if serr := sleep(ctx, wait); serr != nil {
			return serr
		}
		delay = min(delay*2, dbRetryMax)
	}
}

// loopGroup tracks the background loops started at boot so shutdown can wait
// for them to return (after cancelling their context) before closing the
// database they use.
type loopGroup struct{ wg sync.WaitGroup }

func (g *loopGroup) Go(f func()) {
	g.wg.Add(1)
	go func() {
		defer g.wg.Done()
		f()
	}()
}

// Wait blocks until every loop returned or timeout passed; it reports whether
// all returned.
func (g *loopGroup) Wait(timeout time.Duration) bool {
	done := make(chan struct{})
	go func() {
		g.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return true
	case <-time.After(timeout):
		logger.Warn("background loops still running after shutdown timeout; continuing", "timeout", timeout.String())
		return false
	}
}

// watchBootSignals ends the process with status 0 when a shutdown signal
// arrives before the listener is up (nothing is in flight yet, so there is
// nothing to drain). The returned stop hands signal handling over to
// awaitShutdown; a signal arriving after stop stays queued in sigs.
func watchBootSignals(sigs <-chan os.Signal, exit func(int)) (stop func()) {
	done := make(chan struct{})
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		select {
		case s := <-sigs:
			logger.Info("Shutdown signal received during startup; exiting", "signal", s.String())
			exit(0)
		case <-done:
		}
	}()
	return func() {
		close(done)
		<-stopped
	}
}

// awaitShutdown blocks until the listener fails or a shutdown signal
// arrives. On a signal it marks the server not ready, keeps serving for
// drainDelay (SHUTDOWN_DRAIN_DELAY) so a load balancer polling /readyz stops
// routing, then stops accepting and lets in-flight requests finish for up to
// grace; a second signal calls forceExit(1) at once, also during the delay.
// It returns the process exit code: 0 for a clean drain, 1 when the listener
// failed or the grace period ran out.
func awaitShutdown(srv *http.Server, serveErr <-chan error, sigs <-chan os.Signal, drainDelay, grace time.Duration, forceExit func(int)) int {
	select {
	case err := <-serveErr:
		if err == nil || errors.Is(err, http.ErrServerClosed) {
			return 0
		}
		logger.Error("API listener failed", "error", err)
		return 1
	case s := <-sigs:
		serverPhase.Store(phaseDraining)
		logger.Info("Shutdown signal received; draining in-flight requests", "signal", s.String(), "drain_delay", drainDelay.String(), "grace", grace.String())
	}
	go func() {
		s := <-sigs
		logger.Warn("Second shutdown signal received; exiting immediately", "signal", s.String())
		forceExit(1)
	}()
	if drainDelay > 0 {
		time.Sleep(drainDelay)
	}

	ctx, cancel := context.WithTimeout(context.Background(), grace)
	defer cancel()
	if err := srv.Shutdown(ctx); err != nil {
		logger.Error("Shutdown grace period expired; closing remaining connections", "grace", grace.String(), "error", err)
		_ = srv.Close()
		return 1
	}
	return 0
}

// dbConnectTimeoutSeconds is added to DB_URL when it sets no connect_timeout:
// without one a dial to an unreachable database host waits for the kernel's
// TCP timeout, holding the request (and a pool slot) far past WRITE_TIMEOUT.
const dbConnectTimeoutSeconds = "5"

// withDefaultConnectTimeout returns dsn with connect_timeout=5 unless it sets
// one, for both lib/pq forms (URL and key=value).
func withDefaultConnectTimeout(dsn string) string {
	if strings.Contains(dsn, "connect_timeout") {
		return dsn
	}
	if u, err := url.Parse(dsn); err == nil && (u.Scheme == "postgres" || u.Scheme == "postgresql") {
		q := u.Query()
		q.Set("connect_timeout", dbConnectTimeoutSeconds)
		u.RawQuery = q.Encode()
		return u.String()
	}
	if strings.Contains(dsn, "=") {
		return strings.TrimSpace(dsn) + " connect_timeout=" + dbConnectTimeoutSeconds
	}
	return dsn
}
