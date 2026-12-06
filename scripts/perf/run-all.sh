#!/usr/bin/env bash
# Full drill sequence on a fresh build: build, migrate, seed, load steps,
# WebSocket, Postgres restart and outage, dead peer, SIGTERM drain.
#
#   ~/.cache/novacron-pr/heavy scripts/perf/run-all.sh run2
#
# Needs the Postgres container and vegeta from README.md "Setup". The tag
# names the load records in $PERF_DIR/results.jsonl; the log of every step
# goes to $PERF_DIR/<tag>.log. Add SOAK_MINUTES=15 to include a soak.
set -euo pipefail

tag="${1:?usage: run-all.sh <tag>}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
export PERF_DIR="${PERF_DIR:-/tmp/nc-pr-perf}"
export DB_URL="${DB_URL:-postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable}"
log="$PERF_DIR/$tag.log"
drill() { python3 "$here/perfdrill.py" "$@" 2>&1 | tee -a "$log"; }
step() { echo "== $(date +%H:%M:%S) $*" | tee -a "$log"; }

cd "$repo"
step "build at $(git rev-parse --short HEAD) + working tree"
"$here/server.sh" stop
"$here/server.sh" build
step "migrate"
(cd database && bash ./scripts/migrate.sh up) 2>&1 | tail -2 | tee -a "$log"
step "seed"
"$here/seed.sh" 2>&1 | tail -12 | tee -a "$log"
"$here/server.sh" start | tee -a "$log"
drill tokens
psql "$DB_URL" -XAtc 'SELECT pg_stat_statements_reset()' >/dev/null

step "load steps"
drill load --tag "$tag"
python3 "$here/perfdrill.py" report --tag "$tag" | tee -a "$log"

step "re-seed (drops the offers created by the write step), fresh tokens"
"$here/seed.sh" >/dev/null 2>&1
drill tokens
if [ -n "${SOAK_MINUTES:-}" ]; then
  step "soak"
  drill soak --minutes "$SOAK_MINUTES" --rate 100
fi

step "websocket"
drill ws --count 500 --path /api/ws/alerts
drill ws --count 500 --path /api/ws/metrics

step "postgres restart and 10 s outage under load"
drill pg-restart --rate 100
drill pg-restart --rate 100 --down 10

step "dead peer"
"$here/server.sh" stop
NOVACRON_PEERS=deadpeer=192.0.2.1:18196 "$here/server.sh" start | tee -a "$log"
drill load --tag "$tag-deadpeer" --endpoints cluster_nodes marketplace_offers vms --rates 20 --duration 20 --pause 2
step "SIGTERM with slow requests in flight"
drill sigterm --rate 100
"$here/server.sh" start | tee -a "$log"
step "done"
