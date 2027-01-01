package main

import (
	"context"
	"database/sql"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// countingPeer is an HTTP server that records every request it receives and
// answers the capacity RPC; the tests use it to prove no request (and so no
// peer credential) reached an address.
func countingPeer(t *testing.T) (addr string, hits *atomic.Int32, lastSecret *atomic.Value) {
	t.Helper()
	hits = &atomic.Int32{}
	lastSecret = &atomic.Value{}
	lastSecret.Store("")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		lastSecret.Store(r.Header.Get("X-Migration-Secret"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"node_id":"x","reachable":true,"cores":2,"mem_total_mb":2048}`))
	}))
	t.Cleanup(srv.Close)
	return strings.TrimPrefix(srv.URL, "http://"), hits, lastSecret
}

// migrateRouters builds the synchronous and the async migrate routes on one
// router, both wired with the production preflight against mgr's peers. The
// sync executor records whether it ran and the options it was handed.
func migrateRouters(t *testing.T, db *sqlmockDB) (*mux.Router, *bool, *map[string]string) {
	t.Helper()
	router := mux.NewRouter()
	called := false
	var gotOptions map[string]string
	registerVMMigrateRouteWithPreflight(router, db.db, func(_ context.Context, _, _ string, options map[string]string) error {
		called = true
		gotOptions = options
		return nil
	}, newMigrationPreflight(nil, db.mgr))
	registerVMMigrateAsyncRoutes(router, nil, db.mgr)
	return router, &called, &gotOptions
}

type sqlmockDB struct {
	db   *sql.DB
	mock sqlmock.Sqlmock
	mgr  *core_vm.VMManager
}

func newMigrateFixture(t *testing.T) *sqlmockDB {
	t.Helper()
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	mgr := newStubVMManager(t)
	t.Cleanup(func() { _ = mgr.Stop() })
	return &sqlmockDB{db: db, mock: mock, mgr: mgr}
}

func asyncJobCount() int {
	migrateJobs.mu.Lock()
	defer migrateJobs.mu.Unlock()
	return len(migrateJobs.jobs)
}

// TestMigrateRoutesRefuseClientURI: a client-chosen QEMU migration URI is
// refused with 400 on both routes before the executor runs or a job exists;
// "exec:" would otherwise run a shell as the api-server user.
func TestMigrateRoutesRefuseClientURI(t *testing.T) {
	fx := newMigrateFixture(t)
	router, called, _ := migrateRouters(t, fx)
	before := asyncJobCount()
	for _, uri := range []string{"exec:touch /tmp/novacron-pwned", "unix:/run/qemu.sock", "fd:3", "tcp:192.0.2.1:4444"} {
		for _, path := range []string{"/vms/vm-x/migrate", "/vms/vm-x/migrate/async"} {
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, path, map[string]string{"target_node": "peer-b", "uri": uri})))
			if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "uri is not accepted") {
				t.Fatalf("%s uri=%q: status %d body=%s, want 400 uri refusal", path, uri, rec.Code, rec.Body.String())
			}
		}
	}
	if *called {
		t.Fatal("the executor ran for a refused uri")
	}
	if after := asyncJobCount(); after != before {
		t.Fatalf("a refused async migrate created a job (%d -> %d)", before, after)
	}
}

// TestMigrateRoutesRefuseUnregisteredTargetAddr: a target_addr no registered
// peer owns answers 400 and the address never receives a request (so never
// this node's peer credential).
func TestMigrateRoutesRefuseUnregisteredTargetAddr(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", "test-fabric-secret-0123456789abcdef")
	fx := newMigrateFixture(t)
	fx.mgr.RegisterMigrationPeer("peer-b", archPeer(t, "peer-b", hostArchAlias(), 4096))
	attacker, hits, _ := countingPeer(t)
	router, called, _ := migrateRouters(t, fx)
	before := asyncJobCount()
	for _, path := range []string{"/vms/vm-x/migrate", "/vms/vm-x/migrate/async"} {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, path, map[string]string{"target_node": "peer-b", "target_addr": attacker})))
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "registered address of a fabric peer") {
			t.Fatalf("%s: status %d body=%s, want 400 target_addr refusal", path, rec.Code, rec.Body.String())
		}
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("the unregistered target_addr received %d request(s)", n)
	}
	if *called || asyncJobCount() != before {
		t.Fatal("a refused target_addr reached the executor or created a job")
	}
}

// TestMigrateRouteAcceptsRegisteredTargetAddr: an explicit target_addr that is
// a registered peer's address (even a peer other than target_node) is
// accepted and handed to the executor; no uri option is ever produced.
func TestMigrateRouteAcceptsRegisteredTargetAddr(t *testing.T) {
	fx := newMigrateFixture(t)
	other := archPeer(t, "peer-c", hostArchAlias(), 4096)
	fx.mgr.RegisterMigrationPeer("peer-b", archPeer(t, "peer-b", hostArchAlias(), 4096))
	fx.mgr.RegisterMigrationPeer("peer-c", other)
	fx.mock.ExpectExec(`DELETE FROM vms WHERE id = \$1`).WithArgs("vm-x").WillReturnResult(sqlmock.NewResult(0, 1))
	router, called, options := migrateRouters(t, fx)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, "/vms/vm-x/migrate", map[string]string{"target_node": "peer-b", "target_addr": other})))
	if rec.Code != http.StatusOK || !*called {
		t.Fatalf("registered target_addr: status %d called=%v body=%s", rec.Code, *called, rec.Body.String())
	}
	if (*options)["target_addr"] != other {
		t.Fatalf("executor options %v, want target_addr %s", *options, other)
	}
	if _, has := (*options)["uri"]; has {
		t.Fatalf("executor options carry a uri: %v", *options)
	}
}

// TestMigrateRoutesRequireOperator: viewers (and role-less callers) cannot
// move guests; the refusal comes before the VM lookup or any peer contact.
func TestMigrateRoutesRequireOperator(t *testing.T) {
	fx := newMigrateFixture(t)
	router, called, _ := migrateRouters(t, fx)
	for _, role := range []string{"viewer", "readonly", "user", ""} {
		for _, path := range []string{"/vms/vm-x/migrate", "/vms/vm-x/migrate/async"} {
			req := mustJSONRequest(t, http.MethodPost, path, map[string]string{"target_node": "peer-b"})
			if role != "" {
				req = req.WithContext(context.WithValue(req.Context(), "role", role))
			}
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, req)
			if rec.Code != http.StatusForbidden {
				t.Fatalf("%s as %q: status %d body=%s, want 403", path, role, rec.Code, rec.Body.String())
			}
		}
	}
	if *called {
		t.Fatal("the executor ran for a non-operator")
	}
	if err := fx.mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("database touched for a non-operator: %v", err)
	}
}

// TestFetchPeerCapacityForRefusesUnregisteredAddr: the credentialed capacity
// probe refuses an address no registered peer owns without dialing it, and a
// registered address receives that peer's own credential.
func TestFetchPeerCapacityForRefusesUnregisteredAddr(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", "")
	t.Setenv(nodeSecretsEnv, "peer-b=peer-b-own-secret-0123456789abcdef")
	addr, hits, secret := countingPeer(t)

	_, err := fetchPeerCapacityFor(map[string]string{"peer-b": "198.51.100.7:8090"}, addr)
	if !errors.Is(err, errUnregisteredPeerAddr) {
		t.Fatalf("unregistered addr: err = %v, want errUnregisteredPeerAddr", err)
	}
	if _, err := fetchPeerCapacityFor(nil, addr); !errors.Is(err, errUnregisteredPeerAddr) {
		t.Fatalf("no registry: err = %v, want errUnregisteredPeerAddr", err)
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("an unregistered address was dialed %d time(s)", n)
	}

	c, err := fetchPeerCapacityFor(map[string]string{"peer-b": addr}, addr)
	if err != nil || c.MemTotalMB != 2048 {
		t.Fatalf("registered addr: capacity %+v, err %v", c, err)
	}
	if hits.Load() != 1 || secret.Load().(string) != "peer-b-own-secret-0123456789abcdef" {
		t.Fatalf("registered peer got %d request(s) with credential %q, want its own", hits.Load(), secret.Load())
	}
}

// TestMigrateRoutesRefuseUnknownTargetNode: a target that is not a registered
// fabric node, or this node itself, answers 400 with a clear message on both
// routes before the executor runs (it used to surface as a 500).
func TestMigrateRoutesRefuseUnknownTargetNode(t *testing.T) {
	t.Setenv("NOVACRON_NODE_ID", "node-self")
	fx := newMigrateFixture(t)
	fx.mgr.RegisterMigrationPeer("peer-b", archPeer(t, "peer-b", hostArchAlias(), 4096))
	router, called, _ := migrateRouters(t, fx)
	before := asyncJobCount()
	for _, c := range []struct{ target, want string }{
		{"no-such-node", `target_node \"no-such-node\" is not a registered fabric node`},
		{"node-self", `target_node \"node-self\" is this node`},
	} {
		for _, path := range []string{"/vms/vm-x/migrate", "/vms/vm-x/migrate/async"} {
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, path, map[string]string{"target_node": c.target})))
			if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), c.want) {
				t.Fatalf("%s target %q: %d %s, want 400 %s", path, c.target, rec.Code, rec.Body.String(), c.want)
			}
		}
	}
	if *called || asyncJobCount() != before {
		t.Fatal("an unknown target reached the executor or created a job")
	}
}
