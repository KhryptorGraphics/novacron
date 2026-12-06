package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/gorilla/mux"
)

// blackholePeer accepts connections and never answers, like a peer whose
// host is up but whose api-server hangs; it counts the connections.
func blackholePeer(t *testing.T) (addr string, conns *atomic.Int64) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	conns = &atomic.Int64{}
	held := make(chan net.Conn, 1024)
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			conns.Add(1)
			held <- c
		}
	}()
	t.Cleanup(func() {
		ln.Close()
		close(held)
		for c := range held {
			c.Close()
		}
	})
	return ln.Addr().String(), conns
}

// TestMarketplaceOrderListBoundedByRefreshBudget: an admin lists 50 active
// orders whose guests run on a peer that never answers. The list returns
// within the refresh budget with the stored state marked stale (it used to
// take ceil(50/8) x 5 s = 35 s, past WRITE_TIMEOUT), and a peer the
// heartbeat already holds as unreachable is not dialled at all.
func TestMarketplaceOrderListBoundedByRefreshBudget(t *testing.T) {
	prev := peerRefreshBudget
	peerRefreshBudget = time.Second
	t.Cleanup(func() { peerRefreshBudget = prev })

	addr, conns := blackholePeer(t)
	mgr := newStubVMManager(t)
	defer mgr.Stop()
	mgr.RegisterMigrationPeer("peer-x", addr)
	t.Cleanup(func() { peerCapacities.forget("peer-x") })

	list := func(t *testing.T) (time.Duration, int, map[string]interface{}) {
		db, mock, _ := sqlmock.New()
		defer db.Close()
		rows := sqlmock.NewRows(orderRowColumns())
		started := time.Now().Add(-time.Hour)
		for i := range 50 {
			rows.AddRow(fmt.Sprintf("00000000-0000-4000-8000-%012d", i), mpOffer, "Fast box", "peer-x", mpOrgB, mpOrgA,
				"web", 1, 512, 5, "cirros", fmt.Sprintf("10000000-0000-4000-8000-%012d", i), 0.027, 0.01, 0.0, 0.12,
				"active", "", false, time.Now(), started, nil)
		}
		mock.ExpectQuery("FROM marketplace_orders o").WillReturnRows(rows)
		router := mux.NewRouter()
		api := router.PathPrefix("/api").Subrouter()
		api.Use(func(next http.Handler) http.Handler {
			return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), "role", "admin")))
			})
		})
		registerMarketplaceRoutes(api, db, mgr, t.TempDir())
		begin := time.Now()
		code, body := mpCall(t, router, http.MethodGet, "/api/marketplace/orders?limit=50", "")
		return time.Since(begin), code, body
	}

	assertStale := func(t *testing.T, code int, body map[string]interface{}) {
		t.Helper()
		orders, _ := body["orders"].([]interface{})
		if code != http.StatusOK || len(orders) != 50 {
			t.Fatalf("list = %d with %d orders, want 200 with 50", code, len(orders))
		}
		for _, raw := range orders {
			o := raw.(map[string]interface{})
			if o["status"] != "active" || o["vm_state"] != "unreachable" || o["vm_state_stale"] != true {
				t.Fatalf("order %v: want stored status active, vm_state unreachable, vm_state_stale true", o)
			}
		}
	}

	t.Run("hanging peer costs at most the budget", func(t *testing.T) {
		elapsed, code, body := list(t)
		if elapsed > peerRefreshBudget+1500*time.Millisecond {
			t.Fatalf("list took %v, want at most the %v budget", elapsed, peerRefreshBudget)
		}
		assertStale(t, code, body)
		if n := conns.Load(); n > peerRefreshPerNode {
			t.Fatalf("the hanging peer was dialled %d times, want at most %d", n, peerRefreshPerNode)
		}
	})

	t.Run("peer known down is not asked", func(t *testing.T) {
		peerCapacities.record("peer-x", addr, NodeCapacity{}, errors.New("heartbeat: unreachable"))
		before := conns.Load()
		elapsed, code, body := list(t)
		if elapsed > 500*time.Millisecond {
			t.Fatalf("list took %v with the peer known down", elapsed)
		}
		assertStale(t, code, body)
		if conns.Load() != before {
			t.Fatal("a peer the heartbeat holds as unreachable was dialled")
		}
	})
}
