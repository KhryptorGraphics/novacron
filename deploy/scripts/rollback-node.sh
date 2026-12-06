#!/usr/bin/env bash
# Roll a NovaCron node back to the binaries an upgrade replaced.
#
# install-node.sh keeps the binaries it replaces as api-server.previous and
# novacron-migrate.previous and records the schema version they ran on in
# /opt/novacron/bin/schema-version.previous. This script stops the node's unit,
# migrates the schema back down to that version with the CURRENT migrator (the
# previous one does not know the newer migrations), puts the previous binaries
# back, starts the unit and checks /health.
#
# The down migrations drop what the newer release added (tables, columns and
# their rows). If that data matters, restore the backup-db.sh dump taken before
# the upgrade instead (deploy/README.md, "Upgrade and rollback").
#
# Usage:  sudo deploy/scripts/rollback-node.sh [--yes] [--no-start]
# Exit:   0 = rolled back (and healthy), 1 = failed, 2 = usage error.

set -euo pipefail

BIN_DIR="/opt/novacron/bin"
ENV_FILE="/etc/novacron/novacron.env"
YES=0
NO_START=0

log()  { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die()  { printf '%s ERROR: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; exit 1; }
usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --yes)      YES=1; shift ;;
    --no-start) NO_START=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *)          usage >&2; printf 'unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[ "$(id -u)" = "0" ] || die "must run as root: sudo $0"
for f in api-server.previous novacron-migrate.previous schema-version.previous; do
  [ -e "$BIN_DIR/$f" ] || die "$BIN_DIR/$f is missing: there is no upgrade to roll back (install-node.sh writes it when it replaces the binaries)"
done
[ -r "$ENV_FILE" ] || die "cannot read $ENV_FILE"

env_get() { sed -n "s/^$1=//p" "$ENV_FILE" | tail -n 1 | sed 's/^"\(.*\)"$/\1/'; }
DB_URL_ARG="$(env_get DB_URL)"
[ -n "$DB_URL_ARG" ] || die "no DB_URL in $ENV_FILE"

schema_version() {
  DB_URL="$DB_URL_ARG" "$BIN_DIR/novacron-migrate" -direction version 2>&1 \
    | sed -n 's/^Current version: \([0-9]*\), Dirty: \(true\|false\)$/\1 \2/p' || true
}

TARGET="$(tr -d ' \r\n' < "$BIN_DIR/schema-version.previous")"
case "$TARGET" in ''|*[!0-9]*) die "$BIN_DIR/schema-version.previous holds '$TARGET', not a version number" ;; esac
read -r CURRENT DIRTY <<< "$(schema_version)"
[ -n "${CURRENT:-}" ] || die "cannot read the current schema version (is postgres up?)"
[ "$DIRTY" = "false" ] || die "the schema is dirty at version $CURRENT: a migration failed half-way. Fix it (novacron-migrate -direction force -version N) before rolling back"
[ "$CURRENT" -ge "$TARGET" ] || die "schema is at $CURRENT, below the recorded previous version $TARGET: nothing to migrate down, refusing to guess"

UNIT=""
for candidate in novacron-api-server.service novacron-fabric-peer.service; do
  if systemctl is-enabled --quiet "$candidate" 2>/dev/null; then UNIT="$candidate"; break; fi
done
[ -n "$UNIT" ] || die "neither NovaCron unit is enabled on this host"

STEPS=$((CURRENT - TARGET))
log "rollback plan: stop $UNIT; migrate schema $CURRENT -> $TARGET ($STEPS down migrations, their tables and rows are dropped); restore the previous api-server and novacron-migrate"
if [ "$YES" != "1" ]; then
  read -r -p "continue? [y/N] " answer
  case "$answer" in y|Y|yes) : ;; *) die "aborted" ;; esac
fi

log "stopping $UNIT"
systemctl stop "$UNIT"

if [ "$STEPS" -gt 0 ]; then
  log "migrating down $STEPS step(s) with the current migrator"
  DB_URL="$DB_URL_ARG" "$BIN_DIR/novacron-migrate" -direction down -steps "$STEPS" 2>&1 | sed 's/^/  /' \
    || die "down migration failed; the unit stays stopped. Inspect with novacron-migrate -direction version"
fi
read -r NOW _ <<< "$(schema_version)"
[ "$NOW" = "$TARGET" ] || die "schema is at ${NOW:-unknown} after the down migration, expected $TARGET"

# Swap current and previous, so running install-node.sh with the newer binary
# (or this script again) moves forward again.
for name in api-server novacron-migrate; do
  tmp="$(mktemp "$BIN_DIR/.$name.XXXXXX")"
  cp -p "$BIN_DIR/$name.previous" "$tmp"
  cp -p "$BIN_DIR/$name" "$BIN_DIR/$name.previous"
  mv -f "$tmp" "$BIN_DIR/$name"
  chmod 0755 "$BIN_DIR/$name"
done
rm -f "$BIN_DIR/schema-version.previous"
log "restored the previous binaries (the rolled-back ones are now *.previous)"

if [ "$NO_START" = "1" ]; then
  log "--no-start: start it with 'systemctl start $UNIT'"
  exit 0
fi
systemctl start "$UNIT"

port="$(env_get API_PORT)"
if [ -z "$port" ]; then
  case "$UNIT" in novacron-fabric-peer.service) port=9000 ;; *) port=8090 ;; esac
fi
CURL_TLS=()
scheme=http
if [ "$(env_get TLS_ENABLED)" = "true" ]; then
  scheme=https
  CURL_TLS=(--cacert "$(env_get NOVACRON_PEER_CA_FILE)")
fi
for _ in $(seq 1 30); do
  code="$(curl -sS "${CURL_TLS[@]}" -o /dev/null -w '%{http_code}' --max-time 3 "$scheme://127.0.0.1:$port/health" 2>/dev/null || true)"
  [ "$code" = "200" ] && break
  sleep 1
done
if [ "${code:-}" != "200" ]; then
  journalctl -u "$UNIT" -n 20 --no-pager >&2 || true
  die "rolled back, but $scheme://127.0.0.1:$port/health did not return 200 (last code ${code:-none}). A release older than the TLS support ignores TLS_ENABLED: remove the TLS lines from $ENV_FILE for it."
fi
log "rollback complete: $UNIT healthy at schema version $TARGET"
