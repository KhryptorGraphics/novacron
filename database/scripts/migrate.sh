#!/bin/bash
# NovaCron database migrations (golang-migrate over database/migrations).
# Usage: migrate.sh <command> [options]; see `migrate.sh help`.

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

DB_URL="${DB_URL:-${DATABASE_URL:-}}"
MIGRATIONS_DIR="${MIGRATIONS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../migrations" && pwd)}"
MIGRATE_CMD="${MIGRATE_CMD:-migrate}"
# golang-migrate is pinned to the version the migrate image uses.
MIGRATE_VERSION="v4.20.1"

print_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1" >&2; }

check_migrate_tool() {
    if ! command -v "$MIGRATE_CMD" >/dev/null 2>&1; then
        print_warning "$MIGRATE_CMD not found; installing golang-migrate $MIGRATE_VERSION with go install"
        go install -tags 'postgres' "github.com/golang-migrate/migrate/v4/cmd/migrate@$MIGRATE_VERSION"
        MIGRATE_CMD="$(go env GOPATH)/bin/migrate"
    fi
}

validate_db_url() {
    if [ -z "$DB_URL" ]; then
        print_error "Database URL not set. Set DB_URL or DATABASE_URL, e.g."
        print_error "  export DB_URL='postgres://user:password@localhost:5432/novacron?sslmode=disable'"
        exit 1
    fi
}

run_migrate() {
    "$MIGRATE_CMD" -database "$DB_URL" -path "$MIGRATIONS_DIR" "$@"
}

# confirm PROMPT: true when ASSUME_YES=1 or the user types "yes". Without a
# terminal and without ASSUME_YES the answer is no.
confirm() {
    if [ "${ASSUME_YES:-}" = "1" ]; then
        return 0
    fi
    if [ ! -t 0 ]; then
        print_error "$1 needs confirmation: run it from a terminal or set ASSUME_YES=1"
        return 1
    fi
    local answer
    read -r -p "$1 (yes/no): " answer
    [ "$answer" = "yes" ]
}

show_usage() {
    cat <<EOF
NovaCron Database Migration Tool

Usage: $0 <command> [options]

Commands:
    up              Apply all pending migrations (or -n N of them)
    down            Revert the last migration (or -n N)
    down-all        Revert every migration (asks for confirmation)
    create NAME     Create the next numbered pair NNNNNN_NAME.{up,down}.sql
    version         Show the current version
    force VERSION   Mark the database as VERSION without running anything (after a failed migration)
    drop            Delete everything in the public schema, including schema_migrations (asks for confirmation)
    status          Show the current version and the migration files
    validate        Check that every migration has an up and a down file with a numbered name

Options:
    -n, --steps N   Number of migrations for up/down
    -d, --db URL    Database URL (overrides DB_URL)
    -y, --yes       Do not ask for confirmation (same as ASSUME_YES=1)
    -h, --help      Show this help

Environment:
    DB_URL / DATABASE_URL   PostgreSQL connection string
    MIGRATIONS_DIR          Migration directory (default: database/migrations)
    ASSUME_YES=1            Answer yes to confirmations (down-all, drop)
EOF
}

show_version() {
    print_info "Current migration version:"
    run_migrate version 2>&1 || true
}

migrate_up() {
    print_info "Applying migrations..."
    if [ -n "$1" ]; then run_migrate up "$1"; else run_migrate up; fi
    show_version
}

migrate_down() {
    local steps="${1:-1}"
    print_info "Reverting $steps migration(s)..."
    run_migrate down "$steps"
    show_version
}

# up_files prints the names of the up files in version order (no GNU find:
# the migrate image's busybox lacks -printf).
up_files() {
    local f
    for f in "$MIGRATIONS_DIR"/*.up.sql; do
        if [ -f "$f" ]; then basename "$f"; fi
    done | sort
}

create_migration() {
    local name="$1"
    if [ -z "$name" ]; then
        print_error "Migration name is required"
        exit 1
    fi
    if ! [[ "$name" =~ ^[a-z0-9_]+$ ]]; then
        print_error "Migration name must be lower-case letters, digits and underscores: $name"
        exit 1
    fi
    local last next
    last=$(up_files | sed 's/_.*//' | sort -n | tail -1)
    next=$(printf '%06d' $((10#${last:-0} + 1)))
    local up="$MIGRATIONS_DIR/${next}_${name}.up.sql" down="$MIGRATIONS_DIR/${next}_${name}.down.sql"
    local created
    created=$(date +%F)
    printf -- '-- Migration: %s\n-- Created: %s\n-- Direction: UP\n-- Description: \n\n' "$name" "$created" >"$up"
    printf -- '-- Migration: %s\n-- Created: %s\n-- Direction: DOWN\n-- Description: reverts exactly what the up file adds.\n\n' "$name" "$created" >"$down"
    print_info "Created:"
    echo "  $up"
    echo "  $down"
}

force_version() {
    if [ -z "$1" ]; then
        print_error "Version number is required"
        exit 1
    fi
    print_warning "Forcing database to version $1..."
    run_migrate force "$1"
}

# drop_database removes every object in the public schema: golang-migrate's
# own drop deletes tables only and leaves the enum types and functions the
# migrations create, so a later `up` would fail on them.
drop_database() {
    confirm "This deletes every table, type, function and extension in the public schema. Continue?" || {
        print_info "Drop cancelled"
        exit 1
    }
    psql "$DB_URL" -X -q -v ON_ERROR_STOP=1 <<'EOF'
DROP SCHEMA public CASCADE;
CREATE SCHEMA public AUTHORIZATION pg_database_owner;
GRANT USAGE ON SCHEMA public TO PUBLIC;
COMMENT ON SCHEMA public IS 'standard public schema';
EOF
    print_info "Public schema dropped and recreated"
}

show_status() {
    show_version
    local total
    total=$(find "$MIGRATIONS_DIR" -maxdepth 1 -name '*.up.sql' | wc -l)
    echo "Migration files: $total"
    up_files | sed 's/\.up\.sql$//'
}

validate_migrations() {
    print_info "Validating migration files in $MIGRATIONS_DIR..."
    local errors=0 f other
    for f in "$MIGRATIONS_DIR"/*.sql; do
        [ -f "$f" ] || continue
        if ! [[ "$(basename "$f")" =~ ^[0-9]{6}_[a-z0-9_]+\.(up|down)\.sql$ ]]; then
            print_error "Name is not NNNNNN_name.(up|down).sql: $(basename "$f")"
            errors=$((errors + 1))
        fi
        case "$f" in
        *.up.sql) other="${f%.up.sql}.down.sql" ;;
        *.down.sql) other="${f%.down.sql}.up.sql" ;;
        *) continue ;;
        esac
        if [ ! -f "$other" ]; then
            print_error "Missing pair for $(basename "$f"): $(basename "$other")"
            errors=$((errors + 1))
        fi
    done
    local dups
    dups=$(up_files | sed 's/_.*//' | uniq -d)
    if [ -n "$dups" ]; then
        print_error "Duplicate version numbers: $dups"
        errors=$((errors + 1))
    fi
    if [ "$errors" -ne 0 ]; then
        print_error "Found $errors problem(s)"
        exit 1
    fi
    print_info "All migration files are valid"
}

main() {
    local command="${1:-help}"
    shift || true
    local steps="" arg=""
    while [ $# -gt 0 ]; do
        case "$1" in
        -n | --steps) steps="$2"; shift 2 ;;
        -d | --db) DB_URL="$2"; shift 2 ;;
        -y | --yes) ASSUME_YES=1; shift ;;
        -h | --help) show_usage; exit 0 ;;
        *)
            if [ -z "$arg" ] && { [ "$command" = "create" ] || [ "$command" = "force" ]; }; then
                arg="$1"
                shift
            else
                print_error "Unknown option: $1"
                show_usage
                exit 1
            fi
            ;;
        esac
    done

    case "$command" in
    up) check_migrate_tool; validate_db_url; migrate_up "$steps" ;;
    down) check_migrate_tool; validate_db_url; migrate_down "$steps" ;;
    down-all)
        check_migrate_tool
        validate_db_url
        confirm "This reverts ALL migrations. Continue?" || { print_info "Cancelled"; exit 1; }
        run_migrate down -all
        print_info "All migrations reverted"
        ;;
    create) create_migration "$arg" ;;
    version) check_migrate_tool; validate_db_url; show_version ;;
    force) check_migrate_tool; validate_db_url; force_version "$arg" ;;
    drop) validate_db_url; drop_database ;;
    status) check_migrate_tool; validate_db_url; show_status ;;
    validate) validate_migrations ;;
    help) show_usage ;;
    *)
        print_error "Unknown command: $command"
        show_usage
        exit 1
        ;;
    esac
}

main "$@"
