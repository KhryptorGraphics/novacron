package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/DATA-DOG/go-sqlmock"
)

var errBoom = errors.New("boom")

// TestRetireMigratedSourceRowDeletesOwnRow pins the exact statement and both
// arguments: the node_id predicate is what protects the destination's row when
// two nodes share one database.
func TestRetireMigratedSourceRowDeletesOwnRow(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	const vmID = "11111111-1111-1111-1111-111111111111"
	mock.ExpectExec("DELETE FROM vms WHERE id = \\$1 AND node_id = \\$2").
		WithArgs(vmID, selfNodeID()).
		WillReturnResult(sqlmock.NewResult(0, 1))

	if err := retireMigratedSourceRow(context.Background(), db, vmID); err != nil {
		t.Fatalf("retireMigratedSourceRow: %v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestRetireMigratedSourceRowZeroRowsIsNotAnError: a row already gone (or
// never owned here) must not turn a successful migration into a failure.
func TestRetireMigratedSourceRowZeroRowsIsNotAnError(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	mock.ExpectExec("DELETE FROM vms WHERE id = \\$1 AND node_id = \\$2").
		WithArgs("vm-1", selfNodeID()).
		WillReturnResult(sqlmock.NewResult(0, 0))

	if err := retireMigratedSourceRow(context.Background(), db, "vm-1"); err != nil {
		t.Fatalf("zero rows must not be an error, got: %v", err)
	}
	if err := mock.ExpectationsWereMet(); err != nil {
		t.Fatalf("expectations: %v", err)
	}
}

// TestRetireMigratedSourceRowReportsExecError: a database failure is surfaced
// with the plan-mandated message so operators can tell cleanup from migration.
func TestRetireMigratedSourceRowReportsExecError(t *testing.T) {
	db, mock, err := sqlmock.New()
	if err != nil {
		t.Fatalf("sqlmock: %v", err)
	}
	defer db.Close()

	mock.ExpectExec("DELETE FROM vms WHERE id = \\$1 AND node_id = \\$2").
		WithArgs("vm-1", selfNodeID()).
		WillReturnError(errBoom)

	err = retireMigratedSourceRow(context.Background(), db, "vm-1")
	if err == nil {
		t.Fatal("expected an error")
	}
	if !strings.Contains(err.Error(), "source VM row cleanup failed") {
		t.Fatalf("message = %q, want it to contain %q", err.Error(), "source VM row cleanup failed")
	}
	if !strings.Contains(err.Error(), "boom") {
		t.Fatalf("message = %q, want the wrapped cause", err.Error())
	}
}

// TestRetireMigratedSourceRowNilDB: without a database there is nothing to
// retire and the migration still counts as successful.
func TestRetireMigratedSourceRowNilDB(t *testing.T) {
	if err := retireMigratedSourceRow(context.Background(), nil, "vm-1"); err != nil {
		t.Fatalf("nil db: %v", err)
	}
}
