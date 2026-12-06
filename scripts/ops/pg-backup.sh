#!/usr/bin/env bash
# Back up the PostgreSQL database of the docker-compose.yml stack.
#
#   scripts/ops/pg-backup.sh [OUTPUT_DIR]        (default ./backups)
#
# Writes OUTPUT_DIR/novacron-<db>-<UTC timestamp>.dump (pg_dump custom
# format, mode 0600) plus a .sha256 next to it, after checking that
# pg_restore can read the archive back. The stack keeps running: pg_dump
# takes a consistent snapshot without blocking writers.
#
# Environment:
#   COMPOSE_ENV_FILE      env file of the stack (default .env.production when
#                         present); passed to docker compose --env-file
#   COMPOSE_PROJECT_NAME  compose project (default: the file's `name:`)
#   COMPOSE_FILE_PATH     compose file (default <repo>/docker-compose.yml)
#   PG_SERVICE            postgres service name (default postgres)
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
compose_file=${COMPOSE_FILE_PATH:-$repo_root/docker-compose.yml}
service=${PG_SERVICE:-postgres}
out_dir=${1:-backups}

compose=(docker compose -f "$compose_file")
env_file=${COMPOSE_ENV_FILE:-}
if [ -z "$env_file" ] && [ -f "$repo_root/.env.production" ]; then
  env_file=$repo_root/.env.production
fi
if [ -n "$env_file" ]; then
  compose+=(--env-file "$env_file")
fi
if [ -n "${COMPOSE_PROJECT_NAME:-}" ]; then
  compose+=(-p "$COMPOSE_PROJECT_NAME")
fi

die() { echo "pg-backup: $*" >&2; exit 1; }

cid=$("${compose[@]}" ps -q "$service" 2>/dev/null || true)
[ -n "$cid" ] || die "service '$service' is not running (start the stack first)"

# Inside the container: the image's POSTGRES_* variables name the database
# and carry the password; TCP to 127.0.0.1 uses the scram-sha-256 rule.
pg_env='PGPASSWORD="$POSTGRES_PASSWORD" PGHOST=127.0.0.1 PGUSER="$POSTGRES_USER" PGDATABASE="$POSTGRES_DB"'
db=$("${compose[@]}" exec -T "$service" sh -c 'printf %s "$POSTGRES_DB"')
[ -n "$db" ] || die "could not read POSTGRES_DB from the $service container"

umask 077
mkdir -p "$out_dir"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
file="$out_dir/novacron-$db-$stamp.dump"
partial="$file.partial"
trap 'rm -f "$partial"' EXIT

echo "pg-backup: dumping database '$db' to $file"
"${compose[@]}" exec -T "$service" sh -c "$pg_env exec pg_dump --format=custom --no-owner" > "$partial"

[ -s "$partial" ] || die "pg_dump produced an empty file"
entries=$("${compose[@]}" exec -T "$service" pg_restore --list < "$partial" | grep -c ';' || true)
[ "$entries" -gt 0 ] || die "pg_restore cannot read the archive back"

mv "$partial" "$file"
trap - EXIT
(cd "$out_dir" && sha256sum "$(basename "$file")" > "$(basename "$file").sha256")

size=$(wc -c < "$file")
echo "pg-backup: ok $file ($size bytes, $entries TOC entries, sha256 in $file.sha256)"
