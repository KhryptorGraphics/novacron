package auth

import (
	"database/sql"
	"os"
	"testing"

	_ "github.com/lib/pq"
)

// getTestDB opens the Postgres named by NOVACRON_TEST_DB_URL (schema migrated
// with database/scripts/migrate.sh) and skips the test when it is unset or
// unreachable.
func getTestDB(t *testing.T) *sql.DB {
	t.Helper()
	dbURL := os.Getenv("NOVACRON_TEST_DB_URL")
	if dbURL == "" {
		t.Skip("NOVACRON_TEST_DB_URL not set: no Postgres for the auth store tests")
	}
	db, err := sql.Open("postgres", dbURL)
	if err != nil {
		t.Skipf("cannot open NOVACRON_TEST_DB_URL: %v", err)
	}
	if err := db.Ping(); err != nil {
		db.Close()
		t.Skipf("cannot reach NOVACRON_TEST_DB_URL: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}
