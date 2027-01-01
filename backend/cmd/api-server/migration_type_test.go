//go:build !novacron_enhanced && !novacron_improved && !novacron_multicloud && !novacron_production && !novacron_real_backend && !novacron_secure && !novacron_working && !novacron_simple_api

package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

// There is no cold migration: "offline" used to run a live one. Every admission
// route refuses an unknown migration_type with 400 before anything is queued or
// moved, and still accepts "block".
func TestMigrationRoutesRejectUnknownMigrationType(t *testing.T) {
	t.Cleanup(setupTransferStore(t))
	transferRouter, authMgr := newTransferRouter(t, nil)

	syncRouter := mux.NewRouter()
	registerVMMigrateRouteWithExecutor(syncRouter, nil, func(context.Context, string, string, map[string]string) error {
		t.Error("the synchronous route migrated")
		return nil
	})
	ran := make(chan string, 2)
	asyncRouter := jobStatusRouter(newMigrateJobStore(8, nil), nil,
		func(_ context.Context, _, _ string, options map[string]string, _ string, _ bool) error {
			ran <- options["migration_type"]
			return nil
		})

	offline := map[string]string{"target_node": "node-b", "migration_type": "offline"}
	transfer := mustJSONRequest(t, http.MethodPost, "/api/transfers", map[string]string{
		"kind": "migration", "vm_id": "aaaaaaaa-1111-4000-8000-000000000001",
		"target_node": "node-b", "migration_type": "offline",
	})
	transfer.Header.Set("Authorization", "Bearer "+orgScopeToken(t, authMgr, "u-admin", "", "admin"))
	for name, call := range map[string]struct {
		router http.Handler
		req    *http.Request
	}{
		"synchronous": {syncRouter, adminCtx(mustJSONRequest(t, http.MethodPost, "/vms/vm-1/migrate", offline))},
		"async":       {asyncRouter, adminCtx(mustJSONRequest(t, http.MethodPost, "/vms/vm-1/migrate/async", offline))},
		"transfer":    {transferRouter, transfer},
	} {
		rec := httptest.NewRecorder()
		call.router.ServeHTTP(rec, call.req)
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "unsupported migration_type") {
			t.Errorf("%s: code=%d body=%s, want 400 unsupported migration_type", name, rec.Code, rec.Body.String())
		}
	}
	if queued := transfers.list(); len(queued) != 0 {
		t.Errorf("refused migration was queued: %+v", queued)
	}

	rec := httptest.NewRecorder()
	asyncRouter.ServeHTTP(rec, adminCtx(mustJSONRequest(t, http.MethodPost, "/vms/vm-1/migrate/async",
		map[string]string{"target_node": "node-b", "migration_type": "block"})))
	if rec.Code != http.StatusAccepted {
		t.Fatalf("block: code=%d body=%s, want 202", rec.Code, rec.Body.String())
	}
	select {
	case got := <-ran:
		if got != "block" {
			t.Fatalf("ran migration_type %q, want only the accepted block migration", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("block migration never ran")
	}
}
