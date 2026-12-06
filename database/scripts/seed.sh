#!/bin/bash
# NovaCron development seed data.
#
# The seeds create users with a published password (Password123!), so the
# seed command refuses to run unless NOVACRON_ALLOW_DEV_SEEDS=1 is set, and
# also refuses when the database already holds users that the seeds did not
# create: a database with real accounts is not a development database.
# `clean` removes exactly the seeded rows and needs no flag.
#
# Usage: seed.sh [seed|clean|summary|help]

set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

DB_URL="${DB_URL:-${DATABASE_URL:-}}"
SEED_DIR="${SEED_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../seeds" && pwd)}"
SEED_FILES=(01_organizations 02_users 03_nodes 04_vms 05_metrics)

# Ids of the users 02_users.sql creates; anything else is a real account.
SEED_USER_IDS="'a1eebc99-9c0b-4ef8-bb6d-6bb9bd380a11','a2eebc99-9c0b-4ef8-bb6d-6bb9bd380a12',
'b1eebc99-9c0b-4ef8-bb6d-6bb9bd380a13','b2eebc99-9c0b-4ef8-bb6d-6bb9bd380a14',
'c1eebc99-9c0b-4ef8-bb6d-6bb9bd380a15','c2eebc99-9c0b-4ef8-bb6d-6bb9bd380a16',
'd1eebc99-9c0b-4ef8-bb6d-6bb9bd380a17','d2eebc99-9c0b-4ef8-bb6d-6bb9bd380a18',
'd3eebc99-9c0b-4ef8-bb6d-6bb9bd380a19'"

print_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1" >&2; }

require_db_url() {
    if [ -z "$DB_URL" ]; then
        print_error "Database URL not set. Set DB_URL or DATABASE_URL."
        exit 1
    fi
}

# run_sql_file FILE DESCRIPTION: stops at the first SQL error and shows it.
run_sql_file() {
    local file="$1" description="$2" out
    if ! out=$(psql "$DB_URL" -X -q -v ON_ERROR_STOP=1 -f "$file" 2>&1); then
        print_error "$description failed:"
        echo "$out" >&2
        exit 1
    fi
    print_info "$description: done"
}

# refuse_unless_dev_database exits non-zero, saying why, unless seeding is
# explicitly allowed and the database holds no real accounts.
refuse_unless_dev_database() {
    if [ "${NOVACRON_ALLOW_DEV_SEEDS:-}" != "1" ]; then
        print_error "Refusing to seed: the seed users have the published password 'Password123!'."
        print_error "Seed only development or test databases, by setting NOVACRON_ALLOW_DEV_SEEDS=1."
        exit 2
    fi
    local real_users
    if ! real_users=$(psql "$DB_URL" -X -At -v ON_ERROR_STOP=1 \
        -c "SELECT count(*) FROM users WHERE id NOT IN ($SEED_USER_IDS)" 2>&1); then
        print_error "Cannot inspect the users table (run migrations first): $real_users"
        exit 1
    fi
    if [ "$real_users" != "0" ]; then
        print_error "Refusing to seed: the database holds $real_users user(s) the seeds did not create."
        print_error "Seeding would add accounts with a published password next to real ones; use a fresh development database."
        exit 3
    fi
}

seed_database() {
    require_db_url
    refuse_unless_dev_database
    print_info "Seeding development data from $SEED_DIR (safe to repeat)"
    local f
    for f in "${SEED_FILES[@]}"; do
        run_sql_file "$SEED_DIR/$f.sql" "$f"
    done
    show_summary
}

show_summary() {
    require_db_url
    print_info "Data summary:"
    psql "$DB_URL" -X -At -v ON_ERROR_STOP=1 <<'EOF'
SELECT 'Organizations: ' || COUNT(*) FROM organizations;
SELECT 'Users: ' || COUNT(*) FROM users;
SELECT 'Nodes: ' || COUNT(*) FROM nodes;
SELECT 'VMs: ' || COUNT(*) FROM vms;
SELECT 'VM metric rows: ' || COUNT(*) FROM vm_metrics;
SELECT 'Node metric rows: ' || COUNT(*) FROM node_metrics;
EOF
}

show_usage() {
    cat <<EOF
NovaCron development seed data

Usage: $0 [command]

Commands:
    seed        Insert the development seed rows (01..05); repeating it changes nothing.
                Requires NOVACRON_ALLOW_DEV_SEEDS=1 and a database without real users.
    clean       Remove exactly the seeded rows (one transaction).
    summary     Show row counts.
    help        Show this help.

Environment:
    DB_URL                     PostgreSQL connection string (or DATABASE_URL)
    NOVACRON_ALLOW_DEV_SEEDS   Must be 1 for 'seed': the seed users share the password Password123!
    SEED_DIR                   Seed directory (default: database/seeds next to this script)
EOF
}

case "${1:-seed}" in
    seed) seed_database ;;
    clean)
        require_db_url
        run_sql_file "$SEED_DIR/clean.sql" "Remove seed data"
        ;;
    summary) show_summary ;;
    help | --help | -h) show_usage ;;
    *)
        print_error "Unknown command: $1"
        show_usage
        exit 1
        ;;
esac
