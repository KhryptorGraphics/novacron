#!/usr/bin/env bash
# Restore a pg-backup.sh archive into the PostgreSQL database of the
# docker-compose.yml stack.
#
#   scripts/ops/pg-restore.sh BACKUP.dump
#
# Steps: verify the .sha256 (when present) and that pg_restore can read the
# archive; stop the api; pg_restore --clean --if-exists in one transaction
# (any error rolls the database back unchanged); start the api again (compose
# reruns `migrate` first, so an older dump is brought up to the current
# schema) and wait until it reports healthy.
#
# Replaces the current contents of the database: asks for confirmation
# unless ASSUME_YES=1.
#
# Environment: COMPOSE_ENV_FILE, COMPOSE_PROJECT_NAME, COMPOSE_FILE_PATH,
# PG_SERVICE, as in pg-backup.sh; API_SERVICE (default api);
# HEALTH_TIMEOUT seconds to wait for the api (default 180).
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
compose_file=${COMPOSE_FILE_PATH:-$repo_root/docker-compose.yml}
service=${PG_SERVICE:-postgres}
api=${API_SERVICE:-api}
timeout=${HEALTH_TIMEOUT:-180}

die() { echo "pg-restore: $*" >&2; exit 1; }

[ $# -eq 1 ] || die "usage: $0 BACKUP.dump"
file=$1
[ -r "$file" ] || die "cannot read $file"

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

if [ -f "$file.sha256" ]; then
  (cd "$(dirname "$file")" && sha256sum --check --quiet "$(basename "$file").sha256") \
    || die "checksum mismatch for $file"
  echo "pg-restore: checksum ok"
fi

cid=$("${compose[@]}" ps -q "$service" 2>/dev/null || true)
[ -n "$cid" ] || die "service '$service' is not running (start the stack first)"

entries=$("${compose[@]}" exec -T "$service" pg_restore --list < "$file" | grep -c ';' || true)
[ "$entries" -gt 0 ] || die "$file is not a pg_dump custom-format archive"

db=$("${compose[@]}" exec -T "$service" sh -c 'printf %s "$POSTGRES_DB"')
if [ "${ASSUME_YES:-0}" != 1 ]; then
  read -r -p "Replace every object in database '$db' with $file? [y/N] " answer
  [ "$answer" = y ] || [ "$answer" = Y ] || die "aborted"
fi

echo "pg-restore: stopping $api"
"${compose[@]}" stop "$api"

pg_env='PGPASSWORD="$POSTGRES_PASSWORD" PGHOST=127.0.0.1 PGUSER="$POSTGRES_USER" PGDATABASE="$POSTGRES_DB"'
echo "pg-restore: restoring $file ($entries TOC entries) into '$db'"
if ! "${compose[@]}" exec -T "$service" sh -c \
  "$pg_env exec pg_restore --dbname=\"\$POSTGRES_DB\" --clean --if-exists --no-owner --exit-on-error --single-transaction" < "$file"; then
  echo "pg-restore: restore failed; the database is unchanged. Starting $api again." >&2
  "${compose[@]}" up -d "$api" >/dev/null
  exit 1
fi

echo "pg-restore: starting $api"
"${compose[@]}" up -d "$api"

deadline=$((SECONDS + timeout))
while :; do
  api_cid=$("${compose[@]}" ps -q "$api")
  health=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$api_cid" 2>/dev/null || echo unknown)
  case $health in
    healthy) break ;;
  esac
  [ $SECONDS -lt $deadline ] || die "$api is '$health' after ${timeout}s; check: docker compose logs $api"
  sleep 3
done
echo "pg-restore: ok, $api is healthy"
