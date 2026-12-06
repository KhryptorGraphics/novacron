#!/usr/bin/env bash
# Seed a migrated NovaCron database at realistic volume for the perf drills.
#
#   DB_URL='postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable' \
#     scripts/perf/seed.sh [VMS=4000] [EVENTS=50000] [OFFERS=300] [ORDERS=400]
#
# Applies database/seeds/01_organizations.sql and 02_users.sql (the dev
# accounts, e.g. admin@novacron.io / Password123!), then scripts/perf/seed.sql,
# and creates the pg_stat_statements extension when the server preloads it.
set -euo pipefail

: "${DB_URL:?set DB_URL to the migrated database}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

vars=()
for kv in "$@"; do
  case "$kv" in
    VMS=*) vars+=(-v "vms=${kv#VMS=}") ;;
    EVENTS=*) vars+=(-v "events=${kv#EVENTS=}") ;;
    OFFERS=*) vars+=(-v "offers=${kv#OFFERS=}") ;;
    ORDERS=*) vars+=(-v "orders=${kv#ORDERS=}") ;;
    *) echo "unknown argument: $kv" >&2; exit 2 ;;
  esac
done

psql_q() { psql "$DB_URL" -X -q -v ON_ERROR_STOP=1 "$@"; }

psql_q -f "$repo/database/seeds/01_organizations.sql"
psql_q -f "$repo/database/seeds/02_users.sql"
if [ "$(psql_q -tAc "SELECT count(*) FROM pg_settings WHERE name='shared_preload_libraries' AND setting LIKE '%pg_stat_statements%'")" = 1 ]; then
  psql_q -c 'CREATE EXTENSION IF NOT EXISTS pg_stat_statements'
fi
psql "$DB_URL" -X -v ON_ERROR_STOP=1 "${vars[@]}" -f "$here/seed.sql"
