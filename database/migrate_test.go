package main

import (
	"os"
	"path/filepath"
	"sort"
	"testing"
)

// A created pair must sort after every existing migration: golang-migrate
// orders by the numeric prefix, and a timestamp or reused number would apply
// out of order or collide.
func TestCreateMigrationNumbersAfterHighest(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{
		"000001_init.up.sql", "000001_init.down.sql",
		"000023_metrics.up.sql", "000023_metrics.down.sql",
		"000009_gap.up.sql", "README.md", "notes_000099.txt",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := createMigration(dir, "add_thing"); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"000024_add_thing.up.sql", "000024_add_thing.down.sql"} {
		if _, err := os.Stat(filepath.Join(dir, want)); err != nil {
			t.Fatalf("%s not created: %v", want, err)
		}
	}
	if err := createMigration(dir, "Bad-Name"); err == nil {
		t.Fatal("a name with upper case and '-' was accepted")
	}
	names, _ := filepath.Glob(filepath.Join(dir, "*.up.sql"))
	sort.Strings(names)
	if last := filepath.Base(names[len(names)-1]); last != "000024_add_thing.up.sql" {
		t.Fatalf("last up file = %s, want the new pair", last)
	}
}
