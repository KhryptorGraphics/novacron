package main

import (
	"database/sql"
	"embed"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/golang-migrate/migrate/v4"
	"github.com/golang-migrate/migrate/v4/database/postgres"
	"github.com/golang-migrate/migrate/v4/source/iofs"
	_ "github.com/lib/pq"
)

//go:embed migrations/*.sql
var migrationsFS embed.FS

func main() {
	var (
		dbURL     = flag.String("db", "", "Database URL (can also use DB_URL env var)")
		direction = flag.String("direction", "up", "Migration direction: up, down, force, version")
		steps     = flag.Int("steps", 0, "Number of migrations to run (0 = all)")
		version   = flag.Int("version", 0, "Force migrate to version")
		create    = flag.String("create", "", "Create a new migration with the given name")
	)
	flag.Parse()

	// Get database URL from flag or environment
	databaseURL := *dbURL
	if databaseURL == "" {
		databaseURL = os.Getenv("DB_URL")
	}
	if databaseURL == "" {
		databaseURL = os.Getenv("DATABASE_URL")
	}

	// Handle create migration command
	if *create != "" {
		if err := createMigration("migrations", *create); err != nil {
			log.Fatal("Failed to create migration:", err)
		}
		return
	}

	if databaseURL == "" {
		log.Fatal("Database URL is required. Use -db flag or set DB_URL/DATABASE_URL environment variable")
	}

	// Open database connection
	db, err := sql.Open("postgres", databaseURL)
	if err != nil {
		log.Fatal("Failed to open database:", err)
	}
	defer db.Close()

	// Create driver instance
	driver, err := postgres.WithInstance(db, &postgres.Config{})
	if err != nil {
		log.Fatal("Failed to create driver:", err)
	}

	// Create source instance from embedded filesystem
	source, err := iofs.New(migrationsFS, "migrations")
	if err != nil {
		log.Fatal("Failed to create source:", err)
	}

	// Create migrate instance
	m, err := migrate.NewWithInstance("iofs", source, "postgres", driver)
	if err != nil {
		log.Fatal("Failed to create migrate instance:", err)
	}

	// Execute migration based on direction
	switch *direction {
	case "up":
		if *steps > 0 {
			err = m.Steps(*steps)
		} else {
			err = m.Up()
		}
	case "down":
		if *steps > 0 {
			err = m.Steps(-*steps)
		} else {
			err = m.Down()
		}
	case "force":
		if *version == 0 {
			log.Fatal("Version is required for force migration")
		}
		err = m.Force(*version)
	case "version":
		v, dirty, verr := m.Version()
		if verr != nil {
			log.Fatal("Failed to get version:", verr)
		}
		fmt.Printf("Current version: %d, Dirty: %v\n", v, dirty)
		return
	default:
		log.Fatal("Invalid direction. Use: up, down, force or version (drop: scripts/migrate.sh drop)")
	}

	if err != nil && err != migrate.ErrNoChange {
		log.Fatal("Migration failed:", err)
	}

	if err == migrate.ErrNoChange {
		fmt.Println("No migrations to run")
	} else {
		fmt.Printf("Migration %s completed successfully\n", *direction)
	}
}

// createMigration writes the next numbered pair NNNNNN_name.{up,down}.sql in
// dir, numbering after the highest existing version so the new pair sorts
// last for golang-migrate.
func createMigration(dir, name string) error {
	if !migrationNameRE.MatchString(name) {
		return fmt.Errorf("name %q: use lower-case letters, digits and underscores", name)
	}
	next, err := nextMigrationVersion(dir)
	if err != nil {
		return err
	}
	created := time.Now().Format("2006-01-02")
	var paths []string
	for _, direction := range []string{"up", "down"} {
		path := filepath.Join(dir, fmt.Sprintf("%06d_%s.%s.sql", next, name, direction))
		content := fmt.Sprintf("-- Migration: %s\n-- Created: %s\n-- Direction: %s\n-- Description: \n\n",
			name, created, strings.ToUpper(direction))
		f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if err != nil {
			return fmt.Errorf("create %s: %w", path, err)
		}
		_, werr := f.WriteString(content)
		if cerr := f.Close(); werr == nil {
			werr = cerr
		}
		if werr != nil {
			return fmt.Errorf("write %s: %w", path, werr)
		}
		paths = append(paths, path)
	}
	fmt.Printf("Created migration files:\n  %s\n  %s\n", paths[0], paths[1])
	return nil
}

var (
	migrationNameRE = regexp.MustCompile(`^[a-z0-9_]+$`)
	migrationFileRE = regexp.MustCompile(`^(\d+)_.+\.(?:up|down)\.sql$`)
)

// nextMigrationVersion returns one more than the highest version in dir.
func nextMigrationVersion(dir string) (int, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, fmt.Errorf("read %s: %w", dir, err)
	}
	highest := 0
	for _, e := range entries {
		m := migrationFileRE.FindStringSubmatch(e.Name())
		if m == nil {
			continue
		}
		v, err := strconv.Atoi(m[1])
		if err != nil {
			continue
		}
		if v > highest {
			highest = v
		}
	}
	return highest + 1, nil
}
