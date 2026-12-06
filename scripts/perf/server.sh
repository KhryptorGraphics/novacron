#!/usr/bin/env bash
# Build and run the api-server for the perf drills, or stop it.
#
#   scripts/perf/server.sh build    # go build -> $PERF_DIR/api-server
#   scripts/perf/server.sh start    # run it in the background (pid in $PERF_DIR/server.pid)
#   scripts/perf/server.sh stop     # SIGTERM, wait for exit
#   scripts/perf/server.sh pid
#
# Environment (defaults match the PerfDrills slot): PERF_DIR=/tmp/nc-pr-perf,
# PERF_API_PORT=18196, PERF_METRICS_ADDR=127.0.0.1:18197,
# DB_URL=postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable.
# AUTH_SECRET and NOVACRON_MIGRATION_SECRET are generated once per PERF_DIR
# (mode 0600 file) so tokens survive a server restart. Extra server env can be
# passed through, e.g. DB_MAX_CONNECTIONS=50 scripts/perf/server.sh start.
set -euo pipefail

PERF_DIR="${PERF_DIR:-/tmp/nc-pr-perf}"
PERF_API_PORT="${PERF_API_PORT:-18196}"
PERF_METRICS_ADDR="${PERF_METRICS_ADDR:-127.0.0.1:18197}"
DB_URL="${DB_URL:-postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$PERF_DIR/storage/vms"

secrets="$PERF_DIR/secrets.env"
if [ ! -f "$secrets" ]; then
  umask 077
  printf 'AUTH_SECRET=%s\nNOVACRON_MIGRATION_SECRET=%s\n' "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" >"$secrets"
fi

pidfile="$PERF_DIR/server.pid"
running_pid() {
  [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null && cat "$pidfile"
}

case "${1:-}" in
build)
  cd "$repo"
  heavy="$HOME/.cache/novacron-pr/heavy"
  [ -x "$heavy" ] || heavy=""
  $heavy go build -p 4 -o "$PERF_DIR/api-server" ./backend/cmd/api-server
  ;;
start)
  if pid=$(running_pid); then echo "already running: $pid"; exit 0; fi
  set -a; . "$secrets"; set +a
  # The login limiter keys on the client IP; behind 127.0.0.1 the drills send
  # a distinct X-Forwarded-For per simulated client, exactly as a reverse proxy
  # in front of the API would.
  env API_PORT="$PERF_API_PORT" DB_URL="$DB_URL" \
    STORAGE_PATH="$PERF_DIR/storage/vms" \
    NOVACRON_METRICS_ADDR="$PERF_METRICS_ADDR" \
    NOVACRON_TRUSTED_PROXIES="${NOVACRON_TRUSTED_PROXIES:-127.0.0.1/32}" \
    NOVACRON_NODE_ID="${NOVACRON_NODE_ID:-perf-self}" \
    LOG_LEVEL="${LOG_LEVEL:-warn}" \
    nohup "$PERF_DIR/api-server" >>"$PERF_DIR/server.log" 2>&1 &
  echo $! >"$pidfile"
  for _ in $(seq 1 120); do
    if curl -fsS -o /dev/null "http://127.0.0.1:$PERF_API_PORT/livez" 2>/dev/null; then
      echo "started: $(cat "$pidfile")"; exit 0
    fi
    kill -0 "$(cat "$pidfile")" 2>/dev/null || { echo "server exited; see $PERF_DIR/server.log" >&2; exit 1; }
    sleep 0.5
  done
  echo "server did not answer /livez in 60s" >&2; exit 1
  ;;
stop)
  if pid=$(running_pid); then
    kill -TERM "$pid"
    for _ in $(seq 1 80); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$pid" 2>/dev/null && { echo "still running after 40s, SIGKILL" >&2; kill -KILL "$pid"; }
  fi
  rm -f "$pidfile"
  ;;
pid)
  running_pid || exit 1
  ;;
*)
  echo "usage: $0 build|start|stop|pid" >&2; exit 2 ;;
esac
