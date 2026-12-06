package main

import (
	"context"
	"database/sql"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/DATA-DOG/go-sqlmock"
	"github.com/google/uuid"
	"github.com/gorilla/mux"
	core_vm "github.com/khryptorgraphics/novacron/backend/core/vm"
)

// registrationPeer serves this node's /internal/migrate/registration.
func registrationPeer(t *testing.T, db *sql.DB) (*httptest.Server, string) {
	t.Helper()
	router := mux.NewRouter()
	registerMigrationRegistrationRoute(router, db)
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv, strings.TrimPrefix(srv.URL, "http://")
}

func shortConfirmBudget(t *testing.T) {
	t.Helper()
	prevT, prevP := migratedDestConfirmTimeout, migratedDestPollInterval
	migratedDestConfirmTimeout, migratedDestPollInterval = 600*time.Millisecond, 20*time.Millisecond
	t.Cleanup(func() { migratedDestConfirmTimeout, migratedDestPollInterval = prevT, prevP })
}

// TestConfirmMigratedDest: the source learns the destination's registration
// outcome; only "registered" lets it retire its row, and its error never
// carries the destination's address.
func TestConfirmMigratedDest(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", orgLearnSecret)
	shortConfirmBudget(t)
	_, addr := registrationPeer(t, nil)
	peers := map[string]string{"node-b": addr}

	registered := uuid.NewString()
	migratedDestRegistrations.set(registered, migratedDestRegistered, nil)
	if err := confirmMigratedDest(context.Background(), peers, "node-b", "", registered); err != nil {
		t.Fatalf("registered VM: %v", err)
	}

	failed := uuid.NewString()
	migratedDestRegistrations.set(failed, migratedDestFailed, errors.New("register migrated VM row: fk violation"))
	err := confirmMigratedDest(context.Background(), peers, "node-b", addr, failed)
	if !errors.Is(err, errMigratedDestUnconfirmed) || !strings.Contains(err.Error(), "could not register") {
		t.Fatalf("failed registration: err=%v", err)
	}
	if strings.Contains(err.Error(), addr) {
		t.Fatalf("error names the peer address: %v", err)
	}

	// Pending until the budget runs out, then a pending VM that turns
	// registered mid-wait is confirmed.
	pending := uuid.NewString()
	migratedDestRegistrations.set(pending, migratedDestPending, nil)
	if err := confirmMigratedDest(context.Background(), peers, "node-b", "", pending); !errors.Is(err, errMigratedDestUnconfirmed) {
		t.Fatalf("pending VM: err=%v, want unconfirmed after the budget", err)
	}
	go func() {
		time.Sleep(100 * time.Millisecond)
		migratedDestRegistrations.set(pending, migratedDestRegistered, nil)
	}()
	if err := confirmMigratedDest(context.Background(), peers, "node-b", "", pending); err != nil {
		t.Fatalf("VM registered while waiting: %v", err)
	}
}

// TestMigrationRegistrationRouteFallsBackToRow: after a destination restart
// the outcome is gone; a row this node owns still answers "registered".
func TestMigrationRegistrationRouteFallsBackToRow(t *testing.T) {
	t.Setenv("NOVACRON_MIGRATION_SECRET", orgLearnSecret)
	t.Setenv("NOVACRON_NODE_ID", "node-b")
	db, mock, _ := sqlmock.New()
	defer db.Close()
	vmID := uuid.NewString()
	mock.ExpectQuery(`SELECT EXISTS \(SELECT 1 FROM vms WHERE id::text = \$1 AND node_id = \$2\)`).
		WithArgs(vmID, "node-b").WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(true))
	unknown := uuid.NewString()
	mock.ExpectQuery(`SELECT EXISTS`).WithArgs(unknown, "node-b").
		WillReturnRows(sqlmock.NewRows([]string{"exists"}).AddRow(false))
	srv, _ := registrationPeer(t, db)

	get := func(id, secret string) int {
		req, _ := http.NewRequest(http.MethodGet, srv.URL+"/internal/migrate/registration?vm_id="+id, nil)
		req.Header.Set("X-Migration-Secret", secret)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if code := get(vmID, orgLearnSecret); code != http.StatusOK {
		t.Fatalf("owned row: %d, want 200", code)
	}
	if code := get(unknown, orgLearnSecret); code != http.StatusNotFound {
		t.Fatalf("unknown VM: %d, want 404", code)
	}
	if code := get(vmID, "wrong-secret-wrong-secret-wrong-secret"); code != http.StatusForbidden {
		t.Fatalf("wrong credential: %d, want 403", code)
	}
}

// TestRecordMigratedDestReportsFailure: a registration that cannot write its
// row is recorded as failed (it used to be one log line), so the source keeps
// its row.
func TestRecordMigratedDestReportsFailure(t *testing.T) {
	db, err := sql.Open("postgres", "postgres://127.0.0.1:1/none?sslmode=disable&connect_timeout=1")
	if err != nil {
		t.Fatal(err)
	}
	db.Close()
	manager := newStubVMManager(t)
	defer manager.Stop()
	vmID := uuid.NewString()
	recordMigratedDest(db, manager, vmID, core_vm.VMConfig{ID: vmID, Name: "x", Type: core_vm.VMTypeKVM, MemoryMB: 64}, "", "", "migration")
	o, ok := migratedDestRegistrations.get(vmID)
	if !ok || o.Status != migratedDestFailed || o.Error == "" {
		t.Fatalf("outcome = %+v %v, want failed with an error", o, ok)
	}
}

// TestMigrateRouteKeepsSourceRowWhenDestinationUnconfirmed: the guest moved
// but the destination did not register it; the source answers 502 and does
// not delete its row (sqlmock expects no statement).
func TestMigrateRouteKeepsSourceRowWhenDestinationUnconfirmed(t *testing.T) {
	db, mock, _ := sqlmock.New()
	defer db.Close()
	router := mux.NewRouter()
	registerVMMigrateRouteConfirmed(router, db,
		func(context.Context, string, string, map[string]string) error { return nil }, nil,
		func(context.Context, string, string, string) error {
			return errMigratedDestUnconfirmed
		})
	vmID := uuid.NewString()
	req := httptest.NewRequest(http.MethodPost, "/vms/"+vmID+"/migrate", strings.NewReader(`{"target_node":"node-b"}`))
	req = req.WithContext(context.WithValue(req.Context(), "role", "admin"))
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "source VM row was kept") {
		t.Fatalf("migrate = %d %s, want 502 naming the kept row", rec.Code, rec.Body.String())
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatal(err)
	}
}
