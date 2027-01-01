package handlers

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"testing"

	_ "github.com/lib/pq"
)

// pgEnv follows the FABRIC_PG* convention of the api-server's real-database
// tests so one scratch postgres serves both.
func pgEnv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func rbacPGDSN(dbName string) string {
	return "postgres://" + pgEnv("FABRIC_PGUSER", "postgres") + ":" + pgEnv("FABRIC_PGPASSWORD", "postgres") +
		"@" + pgEnv("FABRIC_PGHOST", "127.0.0.1") + ":" + pgEnv("FABRIC_PGPORT", "5432") + "/" + dbName + "?sslmode=disable"
}

// openRBACTestDB creates a scratch database holding the roles catalog from
// migration 000004 and drops it when the test ends. It skips when no postgres
// is reachable.
func openRBACTestDB(t *testing.T) *sql.DB {
	t.Helper()
	admin, err := sql.Open("postgres", rbacPGDSN("postgres"))
	if err != nil {
		t.Skipf("skip: cannot open postgres admin connection: %v", err)
	}
	if err := admin.Ping(); err != nil {
		admin.Close()
		t.Skipf("skip: postgres not reachable: %v", err)
	}
	const dbName = "novacron_it_rbac_store"
	_, _ = admin.Exec(`DROP DATABASE IF EXISTS ` + dbName)
	if _, err := admin.Exec(`CREATE DATABASE ` + dbName); err != nil {
		admin.Close()
		t.Fatalf("create database: %v", err)
	}
	db, err := sql.Open("postgres", rbacPGDSN(dbName))
	if err != nil {
		t.Fatalf("open %s: %v", dbName, err)
	}
	t.Cleanup(func() {
		db.Close()
		_, _ = admin.Exec(`DROP DATABASE IF EXISTS ` + dbName)
		admin.Close()
	})
	migration, err := os.ReadFile(filepath.Join("..", "..", "..", "database", "migrations", "000004_add_rbac_roles.up.sql"))
	if err != nil {
		t.Fatalf("read migration: %v", err)
	}
	if _, err := db.Exec(string(migration)); err != nil {
		t.Fatalf("apply migration: %v", err)
	}
	return db
}

// TestRBACStoreDBUpdateRole runs UpdateRole's fixed COALESCE statement against
// real postgres: only the supplied fields change, the others keep their
// stored values, and an unknown id is sql.ErrNoRows.
func TestRBACStoreDBUpdateRole(t *testing.T) {
	store := NewPostgresRBACStore(openRBACTestDB(t))
	ctx := context.Background()

	before, err := store.getRole(ctx, "viewer")
	if err != nil {
		t.Fatalf("getRole: %v", err)
	}

	got, err := store.UpdateRole(ctx, "viewer", RoleUpdate{Name: "Watcher"})
	if err != nil {
		t.Fatalf("UpdateRole(name): %v", err)
	}
	if got.Name != "Watcher" || got.Description != before.Description || len(got.Permissions) != len(before.Permissions) {
		t.Fatalf("name-only update changed other fields: before %#v, after %#v", before, got)
	}

	description := "Reads things"
	got, err = store.UpdateRole(ctx, "viewer", RoleUpdate{Description: &description, Permissions: []string{"read"}})
	if err != nil {
		t.Fatalf("UpdateRole(description, permissions): %v", err)
	}
	if got.Name != "Watcher" || got.Description != "Reads things" || len(got.Permissions) != 1 || got.Permissions[0] != "read" {
		t.Fatalf("unexpected role after second update: %#v", got)
	}

	// An empty description clears it; leaving it out keeps it.
	empty := ""
	if got, err = store.UpdateRole(ctx, "viewer", RoleUpdate{Description: &empty}); err != nil || got.Description != "" || got.Name != "Watcher" {
		t.Fatalf("clearing description: %#v, %v", got, err)
	}
	if got, err = store.UpdateRole(ctx, "viewer", RoleUpdate{Name: "Reader"}); err != nil || got.Description != "" {
		t.Fatalf("name update restored a cleared description: %#v, %v", got, err)
	}

	if _, err := store.UpdateRole(ctx, "ghost", RoleUpdate{Name: "X"}); err != sql.ErrNoRows {
		t.Fatalf("unknown role: expected sql.ErrNoRows, got %v", err)
	}
}
