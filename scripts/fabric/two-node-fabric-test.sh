#!/usr/bin/env bash
# Two-node NovaCron fabric acceptance test.
#
# Provisions two real api-servers (separate databases, separate storage, separate
# ports, distinct node ids) on ONE host, puts node B inside a network namespace
# so inter-node traffic genuinely traverses a veth pair (a same-host pair of IPs
# would route over `lo` and nothing would be shaped — `ip route get <peer>` must
# name the veth, and this script asserts that), joins them through the signed
# join protocol, and then asserts the fabric behaviours end to end:
#
#   1. both nodes visible in GET /api/cluster/nodes with a live link profile
#   2. a job dispatched to the peer completes and its stdout is fetched back
#   3. a second transfer to a busy link is QUEUED with an ETA, not started
#   4. a VM migrated cross-node ends up owned by the target node
#   5. billing usage reflects the measured migration egress
#   5b. the work-unit API stages a >1 MiB artifact to the peer, runs a workload
#      that verifies it, and completes a retry from the failed attempt's
#      checkpoint (a >1 MiB body is what the old JSON cap truncated)
#   5e. a stopped VM starts and deletes after node A's api-server restarts
#   6. the SAME VM migrates back B->A over A's stale dest state (bounce-back)
#   7. killing node A mid-migration and restarting it reconciles honestly:
#      the durable job row reads "interrupted" (never "running"), exactly one
#      node owns the live guest, and A's VM state matches its qemu's liveness
#
# Everything is real: real api-server processes, real postgres, real qemu, real
# tc shaping. There are no mocks; a missing prerequisite produces an explicit
# SKIP with the reason, never a silent pass.
#
# Usage:   scripts/fabric/two-node-fabric-test.sh
# Env:     FABRIC_SHAPE_MBIT=50   link rate to shape to (0 disables shaping)
#          FABRIC_DELAY_MS=40     delay to add when netem is available
#          FABRIC_REQUIRE_ALL=1   treat SKIPs as failures (used in CI)
#          FABRIC_KEEP=1          leave netns/databases/logs behind for inspection
#                               (the node processes are always stopped)
#          FABRIC_ROUNDTRIP=0     skip assertions 6-7 (round trip + crash reconcile)
#
# Exit codes: 0 = every assertion passed (skips allowed unless FABRIC_REQUIRE_ALL),
#             1 = at least one assertion failed, 2 = harness misconfiguration.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2

# --- configuration ----------------------------------------------------------

RUN_ID="$$"
WORK="${TMPDIR:-/tmp}/fabric-test-$RUN_ID"
BIN="$WORK/api-server"
PGHOST_ADDR="${FABRIC_PGHOST:-127.0.0.1}"
PGPORT="${FABRIC_PGPORT:-5432}"
PGUSER="${FABRIC_PGUSER:-postgres}"
PGPASS="${FABRIC_PGPASSWORD:-postgres}"
DB_A="novacron_fab_a_$RUN_ID"
DB_B="novacron_fab_b_$RUN_ID"
PORT_A="${FABRIC_PORT_A:-18190}"
PORT_B="${FABRIC_PORT_B:-18191}"
NS_B="fabtest-b-$RUN_ID"
# veth ifname is capped at 15 chars (IFNAMSIZ); RUN_ID is the script PID and can
# run longer, so bound the suffix: "veth-fh-"/"veth-fn-" (8) + 7 = 15 max. Netns
# names are NOT ifnames and accept longer strings, so NS_B keeps the full RUN_ID.
VETH_H="veth-fh-${RUN_ID:0:7}"
VETH_N="veth-fn-${RUN_ID:0:7}"
ADDR_A="10.96.0.1"
ADDR_B="10.96.0.2"
SHAPE_MBIT="${FABRIC_SHAPE_MBIT:-50}"
DELAY_MS="${FABRIC_DELAY_MS:-40}"
REQUIRE_ALL="${FABRIC_REQUIRE_ALL:-0}"
KEEP="${FABRIC_KEEP:-0}"
# Assertions 6-7 (bounce-back migration + crash reconcile) are on by default;
# FABRIC_ROUNDTRIP=0 is the escape hatch for a quick run or a host where the
# extra qemu work they add is not wanted.
ROUNDTRIP="${FABRIC_ROUNDTRIP:-1}"
HEARTBEAT_WAIT="${FABRIC_HEARTBEAT_WAIT:-45}"

AUTH_SECRET="$(openssl rand -hex 32)"
MIG_SECRET="$(openssl rand -hex 32)"
ADMIN_EMAIL="fabric-test@novacron.invalid"
ADMIN_PASS="Fabr1c!Test1"

PASS=0; FAIL=0; SKIP=0
declare -a RESULTS

say()  { printf '%s\n' "$*"; }
head2() { printf '\n=== %s\n' "$*"; }

ok()   { PASS=$((PASS+1)); RESULTS+=("PASS  $1"); printf '  PASS  %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); RESULTS+=("FAIL  $1"); printf '  FAIL  %s\n' "$1"; }
skip() { SKIP=$((SKIP+1)); RESULTS+=("SKIP  $1 ($2)"); printf '  SKIP  %s (%s)\n' "$1" "$2"; }

# json_get <json> <python-expression-on-d>
json_get() {
  python3 -c 'import json,sys
try:
    d=json.loads(sys.stdin.read())
except Exception:
    print(""); sys.exit(0)
try:
    v=eval(sys.argv[1], {"d": d})
except Exception:
    v=""
print("" if v is None else v)' "$1" <<<"$2"
}

psql_do() { PGPASSWORD="$PGPASS" psql -h "$PGHOST_ADDR" -p "$PGPORT" -U "$PGUSER" -v ON_ERROR_STOP=1 "$@"; }
psql_q()  { PGPASSWORD="$PGPASS" psql -h "$PGHOST_ADDR" -p "$PGPORT" -U "$PGUSER" -tAq "$@"; }

api() { # api <node: a|b> <method> <path> [json-body] [timeout-seconds]
  local node="$1" method="$2" path="$3" body="${4:-}" timeout="${5:-30}" port addr token trusted=()
  case "$node" in a) port="$PORT_A"; addr="$ADDR_A";; b) port="$PORT_B"; addr="$ADDR_B";; *) return 2;; esac
  token="$(cat "$WORK/token-$node" 2>/dev/null)"
  # The fabric job / work-unit submit routes run the workload as a native
  # process in the api-server's account (no sandbox), so a client must send the
  # trusted-operator opt-in marker. Only those routes need it.
  case "$path" in
    /api/compute/jobs|/api/compute/work-units|/api/compute/work-units/*)
      trusted=(-H "X-NovaCron-Trusted-Operator: 1") ;;
  esac
  if [ -n "$body" ]; then
    curl -sS --max-time "$timeout" -X "$method" "http://$addr:$port$path" \
      -H "Authorization: Bearer $token" -H 'Content-Type: application/json' "${trusted[@]}" -d "$body"
  else
    curl -sS --max-time "$timeout" -X "$method" "http://$addr:$port$path" \
      -H "Authorization: Bearer $token" "${trusted[@]}"
  fi
}

# Parent pid straight out of /proc: it is field 2 after the "(comm)" field,
# which can itself contain spaces and parens, so strip through the last ')' and
# split what is left instead of splitting the raw line. Linux-only, like the
# netns/tc machinery this exists to serve.
ppid_of() {
  local s
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*)}"
  local _state ppid
  read -r _state ppid _ <<< "$s"
  printf '%s' "$ppid"
}

cleanup() {
  local rc=$?
  head2 "cleanup"
  # node-$n.pid only names the immediate child bash forked ($! for node b is
  # `sudo`'s own PID, not the api-server: `sudo -E ip netns exec ... setsid
  # nohup $BIN` detaches into a brand new session, so killing that PID does
  # NOT reach the actual binary or any qemu child it spawned -- observed
  # live as an orphaned node-b api-server + qemu surviving a "clean" run).
  # $WORK is unique per run (contains this script's own PID), so matching
  # host-wide on that exact path safely targets only this run's processes
  # regardless of which netns they're in -- /proc is not namespaced by
  # `ip netns`, so this must NOT be wrapped in `ip netns exec` (that scans the
  # same global /proc and adds no isolation, it only invites running the
  # pattern match somewhere the operator didn't intend).
  #
  # Enumerated with pgrep instead of `pkill -f "$WORK"`: sudo's own argv
  # carries the -f pattern, so pkill matched and SIGKILLed *its own parent*,
  # which is the "line N: <pid> Killed" line a CI log ends on -- the sweep only
  # completed because pkill got its signals out before it was shot, and it
  # would have been cut short entirely under `set -e`. The hit list is filtered
  # against this shell's own ancestry: this script and its parents (the CI step,
  # the runner) are never this run's nodes, while every node is a *child* of
  # this shell, so none of them can be filtered out by accident.
  for n in a b; do
    [ -f "$WORK/node-$n.pid" ] && sudo kill "$(cat "$WORK/node-$n.pid")" 2>/dev/null
  done
  # socat's argv holds only the port pair, never $WORK, so it is invisible to
  # the argv sweep below; reap it by the pids recorded at startup instead.
  for f in "$WORK"/socat-*.pid; do
    [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null
  done

  local exclude=" $$ " p pid
  p=$$
  while :; do
    p="$(ppid_of "$p")" || break
    case "$p" in ''|0|1|*[!0-9]*) break;; esac
    exclude="$exclude$p "
  done

  local victims=()
  while read -r pid; do
    [ -n "$pid" ] || continue
    case "$exclude" in *" $pid "*) continue;; esac
    victims+=("$pid")
  done < <(sudo pgrep -f "$WORK" 2>/dev/null)

  if [ "${#victims[@]}" -gt 0 ]; then
    sudo kill -TERM "${victims[@]}" 2>/dev/null
    sleep 1
    sudo kill -KILL "${victims[@]}" 2>/dev/null
  fi
  if [ "$KEEP" = "1" ]; then
    say "  FABRIC_KEEP=1 — leaving netns ($NS_B), veth pair and databases ($DB_A, $DB_B) in place"
    say "  note: the node processes were stopped above (cleanup kills them before returning)"
    say "  logs: $WORK"
    return $rc
  fi
  sudo ip netns del "$NS_B" 2>/dev/null
  sudo ip link del "$VETH_H" 2>/dev/null
  psql_do -c "DROP DATABASE IF EXISTS \"$DB_A\"" >/dev/null 2>&1
  psql_do -c "DROP DATABASE IF EXISTS \"$DB_B\"" >/dev/null 2>&1
  sudo rm -rf "$WORK"
  say "  nodes stopped, netns/veth removed, test databases dropped"
  return $rc
}
trap cleanup EXIT INT TERM

# --- prerequisites ----------------------------------------------------------

head2 "prerequisites"
PREREQ_FAIL=""
command -v go >/dev/null      || PREREQ_FAIL="go toolchain"
command -v curl >/dev/null    || PREREQ_FAIL="curl"
command -v python3 >/dev/null || PREREQ_FAIL="python3"
command -v psql >/dev/null    || PREREQ_FAIL="psql client"
command -v ip >/dev/null      || PREREQ_FAIL="iproute2"
command -v tc >/dev/null      || PREREQ_FAIL="tc"
[ -z "$PREREQ_FAIL" ] || { say "missing prerequisite: $PREREQ_FAIL"; exit 2; }
sudo -n true 2>/dev/null || { say "passwordless sudo required (netns + tc)"; exit 2; }
psql_q -c 'SELECT 1' >/dev/null 2>&1 || { say "postgres not reachable at $PGHOST_ADDR:$PGPORT as $PGUSER"; exit 2; }
say "  toolchain, sudo, postgres: ok"

QEMU_BIN="qemu-system-$(uname -m | sed 's/x86_64/x86_64/;s/aarch64/aarch64/')"
HAVE_QEMU=1
if command -v "$QEMU_BIN" >/dev/null || command -v qemu-system-x86_64 >/dev/null || command -v qemu-system-aarch64 >/dev/null; then
  say "  qemu: ok ($QEMU_BIN)"
else
  HAVE_QEMU=0
  say "  qemu: MISSING — migration assertions will be skipped"
fi
command -v socat >/dev/null || PREREQ_FAIL="socat (required: node B in the netns can only reach host postgres through it)"
[ -z "$PREREQ_FAIL" ] || { say "missing prerequisite: $PREREQ_FAIL"; exit 2; }
say "  socat: ok"
# Work units and jobs run under bubblewrap when this host lets an unprivileged
# user create namespaces (the same probe the driver's own tests use). Without
# it the nodes run unsandboxed and the sandbox assertion in 5b is skipped.
SANDBOX_MODE="none"
if command -v bwrap >/dev/null && bwrap --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin \
    --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev true 2>/dev/null; then
  SANDBOX_MODE="bwrap"
  say "  bubblewrap: ok (process VMs run sandboxed)"
else
  say "  bubblewrap: cannot create namespaces on this host — work-unit sandbox assertion will be skipped"
fi

mkdir -p "$WORK"

# --- build + databases ------------------------------------------------------

head2 "build"
if ! CGO_ENABLED=1 go build -o "$BIN" ./backend/cmd/api-server; then
  say "api-server build FAILED"; exit 2
fi
say "  built $BIN"

head2 "databases"
for db in "$DB_A" "$DB_B"; do
  psql_do -c "DROP DATABASE IF EXISTS \"$db\"" >/dev/null
  psql_do -c "CREATE DATABASE \"$db\"" >/dev/null || exit 2
done
for db in "$DB_A" "$DB_B"; do
  ( cd database && DB_URL="postgres://$PGUSER:$PGPASS@$PGHOST_ADDR:$PGPORT/$db?sslmode=disable" \
      bash ./scripts/migrate.sh up >"$WORK/migrate-$db.log" 2>&1 ) || {
    say "migrations failed for $db (see $WORK/migrate-$db.log)"; exit 2; }
done
say "  $DB_A and $DB_B created and migrated"

# --- network: node B inside a netns behind a veth ---------------------------

head2 "network"
sudo ip netns del "$NS_B" 2>/dev/null
sudo ip link del "$VETH_H" 2>/dev/null
sudo ip link add "$VETH_H" type veth peer name "$VETH_N" || exit 2
sudo ip addr add "$ADDR_A/24" dev "$VETH_H"
sudo ip link set "$VETH_H" up
sudo ip netns add "$NS_B"
sudo ip link set "$VETH_N" netns "$NS_B"
sudo ip netns exec "$NS_B" ip addr add "$ADDR_B/24" dev "$VETH_N"
sudo ip netns exec "$NS_B" ip link set "$VETH_N" up
sudo ip netns exec "$NS_B" ip link set lo up
say "  $VETH_H=$ADDR_A <-> $NS_B:$VETH_N=$ADDR_B"

ROUTE_DEV="$(ip route get "$ADDR_B" | head -1 | sed -n 's/.*dev \([^ ]*\).*/\1/p')"
if [ "$ROUTE_DEV" = "$VETH_H" ]; then
  ok "inter-node path traverses the veth (ip route get $ADDR_B -> dev $ROUTE_DEV)"
else
  bad "inter-node path does NOT traverse the veth (ip route get $ADDR_B -> dev ${ROUTE_DEV:-?}); traffic would bypass shaping"
fi

SHAPING_MODE="none"
if [ "$SHAPE_MBIT" != "0" ]; then
  if sudo ip netns exec "$NS_B" tc qdisc add dev "$VETH_N" root netem rate "${SHAPE_MBIT}mbit" delay "${DELAY_MS}ms" 2>/dev/null \
     && sudo tc qdisc add dev "$VETH_H" root netem rate "${SHAPE_MBIT}mbit" delay "${DELAY_MS}ms" 2>/dev/null; then
    SHAPING_MODE="netem ${SHAPE_MBIT}mbit/${DELAY_MS}ms"
  else
    sudo tc qdisc del dev "$VETH_H" root 2>/dev/null
    sudo ip netns exec "$NS_B" tc qdisc del dev "$VETH_N" root 2>/dev/null
    if sudo tc qdisc add dev "$VETH_H" root tbf rate "${SHAPE_MBIT}mbit" burst 32kbit latency 400ms 2>/dev/null \
       && sudo ip netns exec "$NS_B" tc qdisc add dev "$VETH_N" root tbf rate "${SHAPE_MBIT}mbit" burst 32kbit latency 400ms 2>/dev/null; then
      SHAPING_MODE="tbf ${SHAPE_MBIT}mbit (netem unavailable on this kernel)"
    else
      SHAPING_MODE="none (tc shaping unavailable)"
    fi
  fi
fi
say "  shaping: $SHAPING_MODE"
[ "$SHAPING_MODE" = "none" ] && skip "link shaping" "tc could not shape the veth; timings will be LAN-speed"

# Re-shape the veth pair to a new rate. Assertion 7 needs the migration to
# still be copying bytes when the kill lands; at the default 50 Mbit a
# cirros-sized guest finishes its block migration in well under a second, so
# the in-flight window can never be hit. Slowing the link makes the crash
# land mid-migration deterministically instead of racing it.
reshape_link() { # reshape_link <mbit>
  local mbit="$1"
  sudo tc qdisc del dev "$VETH_H" root 2>/dev/null
  sudo ip netns exec "$NS_B" tc qdisc del dev "$VETH_N" root 2>/dev/null
  if sudo ip netns exec "$NS_B" tc qdisc add dev "$VETH_N" root netem rate "${mbit}mbit" delay "${DELAY_MS}ms" 2>/dev/null \
     && sudo tc qdisc add dev "$VETH_H" root netem rate "${mbit}mbit" delay "${DELAY_MS}ms" 2>/dev/null; then
    SHAPING_MODE="netem ${mbit}mbit/${DELAY_MS}ms"
  elif sudo tc qdisc add dev "$VETH_H" root tbf rate "${mbit}mbit" burst 32kbit latency 400ms 2>/dev/null \
     && sudo ip netns exec "$NS_B" tc qdisc add dev "$VETH_N" root tbf rate "${mbit}mbit" burst 32kbit latency 400ms 2>/dev/null; then
    SHAPING_MODE="tbf ${mbit}mbit (netem unavailable on this kernel)"
  else
    SHAPING_MODE="none (tc reshaping unavailable)"
  fi
  say "  reshaping link: $SHAPING_MODE"
}

# --- start the two nodes ----------------------------------------------------

start_node() { # start_node <a|b>
  local n="$1" port storage db_url host_env
  if [ "$n" = "a" ]; then
    port="$PORT_A"; storage="$WORK/storage-a"; db_url="postgres://$PGUSER:$PGPASS@$PGHOST_ADDR:$PGPORT/$DB_A?sslmode=disable"
    host_env=""
  else
    port="$PORT_B"; storage="$WORK/storage-b"; db_url="postgres://$PGUSER:$PGPASS@$ADDR_A:$PORT_SOCAT_B/$DB_B?sslmode=disable"
    host_env="API_HOST=$ADDR_B"
  fi
  mkdir -p "$storage"
  local env_common=(
    LOG_LEVEL=info
    AUTH_SECRET="$AUTH_SECRET"
    NOVACRON_MIGRATION_SECRET="$MIG_SECRET"
    DB_URL="$db_url"
    STORAGE_PATH="$storage"
    API_PORT="$port"
    NOVACRON_NODE_ID="fab-$n"
    NOVACRON_PROBE_BYTES=2097152
    NOVACRON_RATE_PER_GB_EGRESS=0.04
    NOVACRON_RATE_PER_VCPU_HOUR=0.027
    NOVACRON_RATE_PER_JOB_SECOND=0.001
    NOVACRON_RATE_PER_MIGRATION=0.50
    # Assertion 5c bills a marketplace guest that runs for ~25s, so the vCPU
    # meter must sample well inside that window (10s is the meter's floor).
    NOVACRON_VCPU_METER_INTERVAL=10s
    # The harness registers its own account on each node (see "auth" below);
    # self-registration is off unless a node opts in.
    NOVACRON_ALLOW_REGISTRATION=1
  )
  [ "$SANDBOX_MODE" = "bwrap" ] && env_common+=("NOVACRON_PROCESS_SANDBOX=bwrap")

  local join_addr
  if [ "$n" = "a" ]; then
    join_addr="$ADDR_A"
  else
    join_addr="$ADDR_B"
  fi
  [ -n "$host_env" ] && env_common+=("$host_env")
  [ "$n" = "b" ] && env_common+=("NOVACRON_JOIN_PEERS=$ADDR_A:$PORT_A")
  [ -n "${REDIS_URL_AVAILABLE:-}" ] && env_common+=("REDIS_URL=$REDIS_URL_AVAILABLE")
  env_common+=("NOVACRON_JOIN_ADDR=$join_addr:$port")

  if [ "$n" = "a" ]; then
    env "${env_common[@]}" setsid nohup "$BIN" >"$WORK/node-a.log" 2>&1 < /dev/null &
  else
    sudo -E ip netns exec "$NS_B" env "${env_common[@]}" setsid nohup "$BIN" >"$WORK/node-b.log" 2>&1 < /dev/null &
  fi
  echo $! > "$WORK/node-$n.pid"
}

# node B's postgres/redis are only reachable through the host-side veth IP, so
# forward those two ports there (postgres listens on 127.0.0.1 of the host).
PORT_SOCAT_B="$((PGPORT+10000))"
socat TCP-LISTEN:"$PORT_SOCAT_B",bind="$ADDR_A",fork,reuseaddr TCP:127.0.0.1:"$PGPORT" >"$WORK/socat-pg.log" 2>&1 &
echo $! > "$WORK/socat-pg.pid"
if command -v redis-cli >/dev/null 2>&1; then
  REDIS_FWD="$((PGPORT+10001))"
  REDIS_URL_AVAILABLE="redis://$ADDR_A:$REDIS_FWD"
  socat TCP-LISTEN:"$REDIS_FWD",bind="$ADDR_A",fork,reuseaddr TCP:127.0.0.1:6379 >"$WORK/socat-redis.log" 2>&1 &
  echo $! > "$WORK/socat-redis.pid"
fi
sleep 1

head2 "start nodes"
start_node a
start_node b

wait_health() { # wait_health <addr:port> <seconds>
  local target="$1" deadline=$(( $(date +%s) + $2 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://$target/health" 2>/dev/null)" = "200" ]; then return 0; fi
    sleep 1
  done
  return 1
}

HEALTHY=1
if wait_health "$ADDR_A:$PORT_A" 30; then ok "node A healthy on $ADDR_A:$PORT_A"; else bad "node A did not become healthy"; HEALTHY=0; fi
if wait_health "$ADDR_B:$PORT_B" 30; then ok "node B healthy on $ADDR_B:$PORT_B (inside $NS_B)"; else bad "node B did not become healthy"; HEALTHY=0; fi
if [ "$HEALTHY" = "0" ]; then
  say "--- node A log tail"; tail -5 "$WORK/node-a.log" 2>/dev/null | cut -c1-200
  say "--- node B log tail"; tail -5 "$WORK/node-b.log" 2>/dev/null | cut -c1-200
  say "RESULT: harness could not start both nodes"; exit 1
fi

# --- auth -------------------------------------------------------------------

for n in a b; do
  port="$PORT_A"; addr="$ADDR_A"; [ "$n" = "b" ] && { port="$PORT_B"; addr="$ADDR_B"; }
  curl -sS --max-time 20 -X POST "http://$addr:$port/api/auth/register" -H 'Content-Type: application/json' \
    -d "{\"email\":\"$ADMIN_EMAIL\",\"password\":\"$ADMIN_PASS\",\"username\":\"fabtest\",\"name\":\"Fabric Test\"}" >/dev/null
  login_resp="$(curl -sS --max-time 20 -X POST "http://$addr:$port/api/auth/login" -H 'Content-Type: application/json' \
        -d "{\"email\":\"$ADMIN_EMAIL\",\"password\":\"$ADMIN_PASS\"}")"
  tok="$(json_get 'd.get("token","")' "$login_resp")"
  if [ -z "$tok" ]; then bad "login on node $n"; else echo "$tok" > "$WORK/token-$n"; fi
done
[ -s "$WORK/token-a" ] && [ -s "$WORK/token-b" ] && ok "operator account usable on both nodes"

# --- assertion 1: membership + link profile ---------------------------------

head2 "assertion 1: membership and link profile"
JOINED=0
deadline=$(( $(date +%s) + HEARTBEAT_WAIT ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  nodes_json="$(api a GET /api/cluster/nodes)"
  reach="$(json_get '[n.get("reachable") for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"][0] if [n for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"] else False' "$nodes_json")"
  [ "$reach" = "True" ] && { JOINED=1; break; }
  sleep 3
done
if [ "$JOINED" = "1" ]; then
  ok "node B joined and is reachable from A (GET /api/cluster/nodes)"
  # throughput is populated by the heartbeat loop's ticker (fires every
  # heartbeatInterval=30s server-side, not immediately on join), so this
  # needs its own poll window separate from the reachability wait above.
  tp=0; rtt=0
  tp_deadline=$(( $(date +%s) + HEARTBEAT_WAIT ))
  while [ "$(date +%s)" -lt "$tp_deadline" ]; do
    links_json="$(api a GET /api/cluster/links)"
    tp="$(json_get '[(l.get("outbound") or {}).get("throughput_bps", 0) if not (l.get("outbound") or {}).get("stale", True) else 0 for l in d.get("links",[]) if l.get("node_id")=="fab-b"][0] if [l for l in d.get("links",[]) if l.get("node_id")=="fab-b"] else 0' "$links_json")"
    rtt="$(json_get '[(l.get("rtt_ms") or 0) for l in d.get("links",[]) if l.get("node_id")=="fab-b"][0] if [l for l in d.get("links",[]) if l.get("node_id")=="fab-b"] else 0' "$links_json")"
    python3 -c "import sys; sys.exit(0 if float('${tp:-0}')>0 else 1)" && break
    sleep 3
  done
  tp_mbps="$(python3 -c "print(f'{float('$tp')/1e6:.1f}')" 2>/dev/null || echo 0)"
  say "    measured outbound link: ${tp_mbps} Mbps local->fab-b, rtt ${rtt} ms (shaping: $SHAPING_MODE)"
  if python3 -c "import sys; sys.exit(0 if float('${tp:-0}')>0 else 1)"; then
    ok "link profile carries a fresh outbound throughput (${tp_mbps} Mbps)"
  else
    bad "link profile has no fresh outbound throughput after ${HEARTBEAT_WAIT}s"
  fi
else
  bad "node B never became reachable from A"
fi
# Promote the harness operator to admin BEFORE assertion 2: POST /compute/jobs
# is now admin-only (workUnitAdmin gate), and the pre-promotion token carries
# role "viewer" (register hard-codes it). The users BEFORE UPDATE trigger also
# bumps updated_at, which revokes the old token via authenticateToken's
# issued-before-updated_at check, so we must re-login regardless.
psql_q -d "$DB_A" -c "UPDATE users SET role = 'admin' WHERE email = '$ADMIN_EMAIL'" >/dev/null 2>&1
login_resp="$(curl -sS --max-time 20 -X POST "http://$ADDR_A:$PORT_A/api/auth/login" -H 'Content-Type: application/json' \
  -d "{\"email\":\"$ADMIN_EMAIL\",\"password\":\"$ADMIN_PASS\"}")"
tok="$(json_get 'd.get("token","")' "$login_resp")"
[ -n "$tok" ] && echo "$tok" > "$WORK/token-a"
# Node B has its own users table, so it needs the same promotion and a fresh
# login: the drill creates its guest ON node B, and the pre-promotion token
# there still carries role "viewer".
psql_q -d "$DB_B" -c "UPDATE users SET role = 'admin' WHERE email = '$ADMIN_EMAIL'" >/dev/null 2>&1
login_resp_b="$(curl -sS --max-time 20 -X POST "http://$ADDR_B:$PORT_B/api/auth/login" -H 'Content-Type: application/json' \
  -d "{\"email\":\"$ADMIN_EMAIL\",\"password\":\"$ADMIN_PASS\"}")"
tok_b="$(json_get 'd.get("token","")' "$login_resp_b")"
[ -n "$tok_b" ] && echo "$tok_b" > "$WORK/token-b"
# --- assertion 2: job dispatched to the peer --------------------------------
head2 "assertion 2: job dispatched to the peer"
JOB_MARKER="fabric-job-$RUN_ID"
job_json="$(api a POST /api/compute/jobs "{\"name\":\"acceptance-$RUN_ID\",\"command\":\"sh\",\"args\":[\"-c\",\"echo $JOB_MARKER; hostname\"],\"node_id\":\"fab-b\"}")"
JOB_ID="$(json_get 'd.get("job_id","")' "$job_json")"
JOB_NODE="$(json_get 'd.get("node_id","")' "$job_json")"
if [ -n "$JOB_ID" ] && [ "$JOB_NODE" = "fab-b" ]; then
  ok "job $JOB_ID placed on the peer (node_id=fab-b)"
  JOB_OK=0
  deadline=$(( $(date +%s) + 60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    detail="$(api a GET "/api/compute/jobs/$JOB_ID")"
    status="$(json_get 'd.get("status","")' "$detail")"
    stdout="$(json_get '(d.get("logs") or {}).get("stdout","")' "$detail")"
    case "$status" in
      completed) if printf '%s' "$stdout" | grep -q "$JOB_MARKER"; then JOB_OK=1; fi; break;;
      failed) say "    job failed: $(json_get 'd.get("error","")' "$detail")"; break;;
    esac
    sleep 3
  done
  if [ "$JOB_OK" = "1" ]; then
    ok "job completed on the peer and its stdout was fetched back through node A"
  else
    bad "job did not complete with the expected stdout (status=${status:-?})"
  fi
else
  bad "job submission did not place the job on the peer (response: $job_json)"
fi

# stage_image <a|b> <file>: put a boot image into a node's images directory.
# The API takes an image by bare file name and resolves it inside
# <STORAGE_PATH>/images (filepath.Dir of the VM base path <STORAGE_PATH>/vms);
# host paths are refused. Node B's api-server runs as root, so its copy is
# placed with sudo.
stage_image() {
  local dir="$WORK/storage-$1/images"
  if [ "$1" = "b" ]; then
    sudo mkdir -p "$dir" && sudo cp "$2" "$dir/" && sudo chmod 0644 "$dir/$(basename "$2")"
  else
    mkdir -p "$dir" && cp "$2" "$dir/"
  fi
}

# --- assertion 3: transfer admission queue ----------------------------------

head2 "assertion 3: second transfer to a busy link is queued with an ETA"
QUEUE_OK=0; QUEUE_MSG=""
if [ "$HAVE_QEMU" = "0" ]; then
  skip "transfer queue" "qemu not installed, cannot create a migratable VM"
else
  IMG="$WORK/cirros.img"
  CIRROS_URL="${FABRIC_CIRROS_URL:-}"
  if [ -z "$CIRROS_URL" ]; then
    case "$(uname -m)" in
      aarch64|arm64) CIRROS_URL="https://github.com/cirros-dev/cirros/releases/download/0.6.2/cirros-0.6.2-aarch64-disk.img";;
      *)             CIRROS_URL="https://github.com/cirros-dev/cirros/releases/download/0.6.2/cirros-0.6.2-x86_64-disk.img";;
    esac
  fi
  # Use the upstream release asset by default; keep bounded retries for
  # transient connection failures. FABRIC_CIRROS_URL remains an override;
  # --retry-max-time limits the retry window.
  if curl -sSL --proto-redir '=https' --max-time 300 \
     --retry 3 --retry-delay 5 --retry-all-errors --retry-max-time 600 \
     -o "$IMG" "$CIRROS_URL" && [ -s "$IMG" ] \
     && stage_image a "$IMG" && stage_image b "$IMG"; then
    IMG_NAME="$(basename "$IMG")"
    vm_json="$(api a POST /api/vms "{\"name\":\"queue-vm-$RUN_ID\",\"image\":\"$IMG_NAME\",\"memory_mb\":256,\"vcpus\":1,\"disk_size_gb\":1,\"node_id\":\"fab-a\"}")"
    VM_ID="$(json_get 'd.get("id","")' "$vm_json")"
    if [ -n "$VM_ID" ]; then
      api a POST "/api/vms/$VM_ID/start" >/dev/null
      sleep 5
      t1="$(api a POST /api/transfers "{\"kind\":\"migration\",\"vm_id\":\"$VM_ID\",\"target_node\":\"fab-b\",\"migration_type\":\"block\"}")"
      t2="$(api a POST /api/transfers "{\"kind\":\"migration\",\"vm_id\":\"$VM_ID\",\"target_node\":\"fab-b\",\"migration_type\":\"block\"}")"
      T1_ID="$(json_get 'd.get("transfer_id","")' "$t1")"
      s1="$(json_get 'd.get("status","")' "$t1")"
      s2="$(json_get 'd.get("status","")' "$t2")"
      eta2="$(json_get 'd.get("eta_seconds")' "$t2")"
      if [ "$s1" = "running" ] && [ "$s2" = "queued" ] && [ -n "$eta2" ] && [ "$eta2" != "None" ]; then
        QUEUE_OK=1
        QUEUE_MSG="T1 running, T2 queued with eta_seconds=$eta2"
      else
        QUEUE_MSG="T1=$s1 T2=$s2 eta=$eta2 (first transfer may have finished before the second was submitted)"
      fi
    else
      QUEUE_MSG="VM creation failed: $vm_json"
    fi
  else
    QUEUE_MSG="cirros image download (or staging into the nodes' images directories) failed"
  fi
  if [ "$QUEUE_OK" = "1" ]; then ok "transfer admission: $QUEUE_MSG"; else bad "transfer admission: $QUEUE_MSG"; fi
fi

# --- assertion 4: migration lands the VM on the target ----------------------

head2 "assertion 4: cross-node migration moves the VM to the target"
MIG_OK=0; MIG_MSG=""
if [ "$HAVE_QEMU" = "0" ]; then
  skip "cross-node migration" "qemu not installed"
elif [ -z "${VM_ID:-}" ] || [ -z "${T1_ID:-}" ]; then
  skip "cross-node migration" "no VM/transfer available (see the transfer assertion above)"
else
  # Track T1 specifically by its own transfer_id: assertion 3 admits a second,
  # redundant migration (T2) for the SAME vm_id to prove the admission queue,
  # so polling /api/transfers by vm_id is ambiguous between the two records.
  # T2 legitimately fails once T1 has already moved the VM off this node.
  deadline=$(( $(date +%s) + 600 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    t1_detail="$(api a GET "/api/transfers/$T1_ID")"
    st="$(json_get 'd.get("status","")' "$t1_detail")"
    case "$st" in
      completed) MIG_OK=1; MIG_MSG="transfer completed"; break;;
      failed) MIG_MSG="transfer failed: $(json_get 'd.get("error","")' "$t1_detail")"; break;;
    esac
    sleep 5
  done
  if [ "$MIG_OK" = "1" ]; then
    # The source marks the transfer 'completed' as soon as the data is on the
    # wire, but the DESTINATION registers the migrated VM asynchronously: its
    # incoming handler waits for the guest to resume (WaitResumed) and only
    # then calls registerMigratedDest (main.go). So 'completed' on the source
    # does NOT yet mean 'visible in the destination's VM list'. Querying node B
    # once raced that goroutine and produced a spurious 'vm not found'
    # (this assertion has flaked in CI before). Poll until the destination
    # publishes the row, bounded by the same style of deadline as above.
    #
    # The API row on the destination is the authority here, not a QMP probe:
    # node B has no prior row for this VM (the guest started on node A), so
    # the row cannot be stale, and node B's QMP socket is NOT reachable from
    # the harness for a guest it received by migration (its runtime dir is
    # written by the destination, and the socket is not at the path the probe
    # looks for - the probe reads '<unprobeable>', which would make this
    # assertion fail on a correct system).
    b_state=""; b_view=""
    deadline=$(( $(date +%s) + 180 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      b_view="$(api b GET "/api/vms/$VM_ID")"
      b_state="$(json_get 'd.get("state") or d.get("error") or ""' "$b_view")"
      [ "$b_state" = "running" ] && break
      sleep 3
    done
    if [ "$b_state" = "running" ]; then
      ok "VM $VM_ID is running on the target node (GET /api/vms/$VM_ID on node B)"
      # Ownership is one-way: a transfer-initiated migration retires the
      # source row, so node A must stop listing the guest it just gave away.
      a_after="$(api a GET "/api/vms/$VM_ID")"
      a_after_state="$(json_get 'd.get("state") or d.get("error") or ""' "$a_after")"
      if [ "$a_after_state" = "running" ]; then
        bad "migration: source node A still lists the migrated VM"
      else
        ok "source node A no longer lists the migrated VM (reports '${a_after_state:-?}')"
      fi
    else
      bad "transfer completed but node B reports the VM as '${b_state:-?}'"
    fi
  else
    bad "cross-node migration did not complete: ${MIG_MSG:-timeout}"
  fi
fi

# --- assertion 5: usage metering recorded the fabric's real activity ---------

head2 "assertion 5: billing usage reflects measured migration egress"
BILL_OK=0; BILL_EGRESS=0; BILL_MIGRATIONS=0; BILL_RATE=0; BILL_COST=0
summary_json="$(api a GET /api/billing/usage/summary)"
if [ -n "$summary_json" ] && [ "$summary_json" != "null" ]; then
  BILL_EGRESS="$(json_get 'd.get("totals",{}).get("egress_bytes",0)' "$summary_json")"
  BILL_MIGRATIONS="$(json_get 'd.get("totals",{}).get("migrations",0)' "$summary_json")"
  BILL_RATE="$(json_get 'd.get("rate_card",{}).get("usd_per_gb_egress",0)' "$summary_json")"
  BILL_COST="$(json_get 'd.get("totals",{}).get("estimated_cost_usd",0)' "$summary_json")"
fi
# float-aware comparison: any positive measured egress proves the metering
# chain (transfer completion -> usage_events row -> summary aggregation).
if awk -v e="$BILL_EGRESS" 'BEGIN{exit !(e>0)}' 2>/dev/null; then
  ok "usage metering recorded egress_bytes=$(awk "BEGIN{printf \"%.1f\", $BILL_EGRESS/1048576}") MiB from real transfers"
  if awk -v m="$BILL_MIGRATIONS" 'BEGIN{exit !(m>=1)}' 2>/dev/null; then
    ok "usage metering recorded $BILL_MIGRATIONS completed migration(s)"
  else
    bad "usage summary shows egress but zero completed migrations (attribution gap)"
  fi
else
  bad "usage metering recorded no egress for a session that moved a VM cross-node"
fi
# Criterion 4: non-zero rate card produces non-zero estimated cost. This runs
# BEFORE admin promotion so the token is still viewer-scoped (caller-org path).
if awk -v r="$BILL_RATE" 'BEGIN{exit !(r>0)}' 2>/dev/null; then
  if awk -v c="$BILL_COST" 'BEGIN{exit !(c>0)}' 2>/dev/null; then
    ok "billing summary reports estimated_cost_usd=$BILL_COST with rate usd_per_gb_egress=$BILL_RATE"
  else
    bad "billing summary estimated_cost_usd=${BILL_COST:-0} — expected >0 with rate=$BILL_RATE and real transfers"
  fi
else
  bad "billing summary rate_card.usd_per_gb_egress=${BILL_RATE:-0} — expected >0 with NOVACRON_RATE_PER_GB_EGRESS set"
fi

# --- assertion 5b: work-unit API across the veth -----------------------------
# The work-unit surface is the fabric's data plane for real inputs: the caller
# uploads an artifact by content, the platform stages it to the node that will
# run the work, that node verifies the bytes before executing, and a failed
# attempt leaves a checkpoint the retry resumes from. Two things only a live
# two-node run can prove: (a) a body larger than 1 MiB survives the request-body
# middleware end to end -- the old 1 MiB JSON cap truncated it mid-upload, so
# the server hashed a prefix and the digest came back different; (b) the input
# genuinely crossed the veth, because the unit is pinned to fab-b and node B's
# api-server runs inside the netns (it still shares this mount namespace, so
# $WORK is visible to the workload).

# wait_work_unit <id> <target-status> <seconds>: poll GET until the live status
# equals <target-status> and print the last JSON read. Returns 0 on a match, 1 on
# timeout (the printed JSON is then the diagnosis). Callers capture stdout into
# a variable, so nothing else may print inside the loop.
wait_work_unit() {
  local id="$1" want="$2" deadline=$(( $(date +%s) + $3 ))
  local body="" status=""
  while [ "$(date +%s)" -lt "$deadline" ]; do
    body="$(api a GET "/api/compute/work-units/$id")"
    status="$(json_get 'd.get("status","")' "$body")"
    [ "$status" = "$want" ] && break
    sleep 2
  done
  printf '%s' "$body"
  [ "$status" = "$want" ]
}

# wu_diag <json>: a work-unit response in a form that fits a FAIL line. The GET
# payload carries up to 64 KiB of stdout/stderr per stream, so each log tail is
# elided past 200 bytes; every other field is printed verbatim (a future failure
# needs status/error/attempts/checkpoint/work_unit_id, not a wall of logs). A
# non-JSON body -- an error the handler did not format as expected -- is passed
# through truncated instead of vanishing.
wu_diag() {
  python3 -c 'import json,sys
raw=sys.stdin.read()
try:
    d=json.loads(raw)
except Exception:
    print(raw[:400]); sys.exit(0)
if isinstance(d,dict) and isinstance(d.get("logs"),dict):
    for k,v in list(d["logs"].items()):
        if isinstance(v,str) and len(v)>200:
            d["logs"][k]=v[:200]+"...<%d bytes elided>"%(len(v)-200)
print(json.dumps(d,sort_keys=True))
' <<<"$1"
}

head2 "assertion 5b: work-unit API stages a >1 MiB input and resumes from its checkpoint"
# Admin promotion already happened before assertion 2 (POST /compute/jobs is
# admin-only); the token in $WORK/token-a is current and valid here.

WU_INPUT="$WORK/work-unit-input.bin"
head -c 1572864 /dev/urandom > "$WU_INPUT"
WU_SHA="$(sha256sum "$WU_INPUT" | cut -d' ' -f1)"
WU_BYTES="$(wc -c < "$WU_INPUT" | tr -d ' ')"
wu_upload="$(curl -sS --max-time 60 -X POST "http://$ADDR_A:$PORT_A/api/compute/work-units/artifacts" \
  -H "Authorization: Bearer $(cat "$WORK/token-a" 2>/dev/null)" \
  -H "X-NovaCron-Trusted-Operator: 1" \
  --data-binary "@$WU_INPUT")"
WU_SHA_GOT="$(json_get 'd.get("sha256","")' "$wu_upload")"
WU_BYTES_GOT="$(json_get 'd.get("size_bytes","")' "$wu_upload")"
if [ "$WU_SHA_GOT" = "$WU_SHA" ] && [ "$WU_BYTES_GOT" = "$WU_BYTES" ]; then
  ok "work-unit artifact: $WU_BYTES-byte body survived upload with sha256=$WU_SHA"
else
  # A 403 lands here too: the response body names the reason.
  bad "work-unit artifact upload mismatched (local sha256=$WU_SHA size=$WU_BYTES): $wu_upload"
  skip "work-unit checkpoint resume" "artifact upload failed (see above)"
fi

if [ "$WU_SHA_GOT" = "$WU_SHA" ] && [ "$WU_BYTES_GOT" = "$WU_BYTES" ]; then
  # The workload itself: verify the staged artifact by digest, then fail attempt
  # 1 with a checkpoint and complete attempt 2 from that checkpoint. The
  # platform owns the five NOVACRON_* variables and rewrites the attempt file on
  # every retry; resumability is otherwise the workload's own responsibility.
  # The script is passed inline to /bin/sh rather than as a file under $WORK:
  # a sandboxed unit sees only /usr, its declared artifact and checkpoint
  # paths and its own work directory (/tmp is a private tmpfs), so a host
  # script path would not exist inside it.
  WU_SCRIPT='set -u
expected="$1"
input="$NOVACRON_ARTIFACT_DIR/$NOVACRON_ARTIFACTS"
actual="$(sha256sum "$input" | cut -d" " -f1)"
[ "$actual" = "$expected" ] || exit 9
attempt="$(cat "$NOVACRON_ATTEMPT_FILE")"
case "$attempt" in
  1)
    printf "attempt-1 marker\n" > "$NOVACRON_CHECKPOINT_PATH" || exit 5
    exit 3
    ;;
  2)
    grep -q "attempt-1 marker" "$NOVACRON_CHECKPOINT_PATH" || exit 4
    printf "resumed after checkpoint\n" > "$NOVACRON_CHECKPOINT_PATH.result" || exit 5
    exit 0
    ;;
  *)
    exit 6
    ;;
esac'

  # attempt_limit must be >= 2: submit defaults it to 1, and a retry would then
  # be refused with 409 "attempt limit is exhausted".
  wu_body_json="$(python3 -c 'import json,sys
print(json.dumps({"name": "fabric-work-unit-"+sys.argv[1], "command": "/bin/sh",
  "args": ["-c", sys.argv[2], "sh", sys.argv[3]], "artifact_hashes": [sys.argv[3]],
  "node_id": "fab-b", "attempt_limit": 2}))' "$RUN_ID" "$WU_SCRIPT" "$WU_SHA")"
  wu_submit="$(api a POST /api/compute/work-units "$wu_body_json")"
  WU_ID="$(json_get 'd.get("work_unit_id","")' "$wu_submit")"
  WU_NODE="$(json_get 'd.get("node_id","")' "$wu_submit")"
  if [ -z "$WU_ID" ]; then
    bad "work-unit submit pinned to fab-b failed: $wu_submit"
    skip "work-unit checkpoint resume" "work unit was never submitted (see above)"
  elif [ "$WU_NODE" != "fab-b" ]; then
    bad "work unit pinned to fab-b was placed on '$WU_NODE': $wu_submit"
    skip "work-unit checkpoint resume" "the unit did not land on node B (see above)"
  else
    wu_body="$(wait_work_unit "$WU_ID" failed 90)"; WU_RC=$?
    WU_ATTEMPTS="$(json_get 'd.get("attempts",0)' "$wu_body")"
    WU_CKPT="$(json_get 'd.get("checkpoint",{}).get("available",False)' "$wu_body")"
    if [ "$WU_RC" = "0" ] && [ "$WU_ATTEMPTS" = "1" ] && [ "$WU_CKPT" = "True" ]; then
      ok "work unit failed on attempt 1 and left its checkpoint available"
      wu_retry="$(api a POST "/api/compute/work-units/$WU_ID/retry")"
      wu_body="$(wait_work_unit "$WU_ID" completed 90)"; WU_RC=$?
      WU_ATTEMPTS="$(json_get 'd.get("attempts",0)' "$wu_body")"
      # The workload writes next to the checkpoint, inside node B's 0700 state
      # dir (owned by the root api-server in the netns) -- hence sudo to read it.
      # Work-unit state (artifacts, checkpoint, attempt) lives under the VM
      # BASE path (STORAGE/vms/fabric/...), because the routes are wired with
      # vmBasePath -- not at STORAGE/fabric/....
      WU_RESULT_FILE="$WORK/storage-b/vms/fabric/work-units/$WU_ID/checkpoint.result"
      WU_RESULT="$(sudo cat "$WU_RESULT_FILE" 2>/dev/null)"
      if [ "$WU_RC" = "0" ] && [ "$WU_ATTEMPTS" = "2" ] && [ "$WU_RESULT" = "resumed after checkpoint" ]; then
        ok "work unit resumed on attempt 2 and completed ($WU_RESULT)"
      else
        bad "work unit did not complete attempt 2 (retry=$wu_retry result='$WU_RESULT' file=$WU_RESULT_FILE): $(wu_diag "$wu_body")"
      fi
    else
      bad "work unit did not reach failed with attempts=1 and checkpoint.available=true on node $WU_NODE: $(wu_diag "$wu_body")"
      skip "work-unit checkpoint resume" "attempt 1 did not leave the expected failed+checkpoint state"
    fi
  fi
fi

# The sandbox: a unit pinned to node B tries to open a TCP connection to node
# A's api-server across the veth. Unsandboxed, that connect succeeds (the two
# netns are routed); under bubblewrap the unit has a private network namespace
# with no interfaces, so the connect must fail and the unit must end failed.
if [ "$SANDBOX_MODE" != "bwrap" ]; then
  skip "work-unit sandbox" "bubblewrap cannot create namespaces on this host"
elif [ "$WU_SHA_GOT" != "$WU_SHA" ]; then
  skip "work-unit sandbox" "artifact upload failed (see above)"
else
  sb_body_json="$(python3 -c 'import json,sys
print(json.dumps({"name": "fabric-sandbox-probe-"+sys.argv[1], "command": "/bin/bash",
  "args": ["-c", "exec 3<>/dev/tcp/"+sys.argv[2]+"/"+sys.argv[3]],
  "artifact_hashes": [sys.argv[4]], "node_id": "fab-b"}))' "$RUN_ID" "$ADDR_A" "$PORT_A" "$WU_SHA")"
  sb_submit="$(api a POST /api/compute/work-units "$sb_body_json")"
  SB_ID="$(json_get 'd.get("work_unit_id","")' "$sb_submit")"
  if [ -z "$SB_ID" ]; then
    bad "work-unit sandbox: submit failed: $sb_submit"
  else
    sb_body="$(wait_work_unit "$SB_ID" failed 60)"; SB_RC=$?
    if [ "$SB_RC" = "0" ]; then
      ok "work-unit sandbox: a unit on node B could not reach $ADDR_A:$PORT_A (no network inside bubblewrap)"
    else
      bad "work-unit sandbox: the network probe did not fail as it must under bubblewrap: $(wu_diag "$sb_body")"
    fi
  fi
fi

# Resource limits: a unit pinned to node B with a 64 MiB memory limit holds
# ~300 MB in a shell variable. The process driver must kill it (cgroup v2
# memory.max when the server's cgroup is delegated, else its watchdog) and the
# unit must end failed with a reason that names the memory limit, reported as
# exit_reason and appended to the unit's stderr log.
if [ "$WU_SHA_GOT" != "$WU_SHA" ]; then
  skip "work-unit memory limit" "artifact upload failed (see above)"
else
  ml_body_json="$(python3 -c 'import json,sys
print(json.dumps({"name": "fabric-memory-limit-"+sys.argv[1], "command": "/bin/bash",
  "args": ["-c", "big=$(head -c 300000000 /dev/zero | tr \"\\0\" x); sleep 30; echo ${#big}"],
  "artifact_hashes": [sys.argv[2]], "node_id": "fab-b", "limits": {"memory_mb": 64}}))' "$RUN_ID" "$WU_SHA")"
  ml_submit="$(api a POST /api/compute/work-units "$ml_body_json")"
  ML_ID="$(json_get 'd.get("work_unit_id","")' "$ml_submit")"
  if [ -z "$ML_ID" ]; then
    bad "work-unit memory limit: submit failed: $ml_submit"
  else
    ml_body="$(wait_work_unit "$ML_ID" failed 90)"; ML_RC=$?
    ML_REASON="$(json_get 'd.get("exit_reason") or ""' "$ml_body")"
    ML_STDERR="$(json_get '(d.get("logs") or {}).get("stderr","")' "$ml_body")"
    if [ "$ML_RC" = "0" ] && { printf '%s' "$ML_REASON" | grep -q "memory limit exceeded" \
         || printf '%s' "$ML_STDERR" | grep -q "novacron: memory limit exceeded"; }; then
      ok "work-unit memory limit: the unit on node B was killed at 64 MiB and ended failed (${ML_REASON:-reason in its stderr log})"
    else
      bad "work-unit memory limit: expected status failed with a memory-limit reason: $(wu_diag "$ml_body")"
    fi
  fi
fi

# --- live-guest probes ------------------------------------------------------
# Assertions 6-7 need ground truth about which node actually RUNS the guest.
# The API's state is a DB row overlaid by the manager's in-memory view, so a node
# that migrated a VM away can still answer "running" from its stale row -- that
# is exactly the ambiguity a bounce-back and a crash test must not inherit. So
# these helpers ask the guest's own qemu over QMP (read-only commands only: a
# probe must never perturb a live migration) and, where process liveness is the
# question, reuse the api-server's own PID-reuse-safe rule (pid alive AND
# /proc/<pid>/cmdline still names this VM) instead of inventing a second one.

# qmp_call <unix-socket> <json-command> prints the command's "return" payload, or
# "" when the socket is absent/busy or the command errors. Callers MUST read ""
# as "probe inconclusive", never as a pass. The probe runs under sudo because
# node B's api-server -- and therefore its qemu -- runs inside the netns as root,
# and Linux requires WRITE permission on a unix socket's inode to connect: QEMU
# leaves the socket at 0755 root:root, so a non-root probe of node B gets EACCES
# and reads as "unprobeable" (observed live: node A returned "running" while node
# B returned "" for the very same probe).
qmp_call() {
  # The socket test must run privileged: node B's api-server runs as root
  # inside its netns, so its VM dirs are 0700 root:root and an unprivileged
  # [ -S ] cannot even stat the socket - it read as "unprobeable" and made
  # node B look like it had no guest. The connect itself already runs under
  # sudo (Linux requires WRITE permission on the socket's inode).
  sudo test -S "$1" || { printf ''; return; }
  sudo python3 - "$1" "$2" <<'PY'
import json, socket, sys
sock, cmd = sys.argv[1], json.loads(sys.argv[2])
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(sock)
    f = s.makefile("rwb")
    f.readline()  # QMP greeting
    f.write(b'{"execute":"qmp_capabilities"}\n'); f.flush()
    while True:
        line = f.readline()
        if not line:
            raise OSError("qmp closed before capabilities reply")
        if "return" in json.loads(line):
            break
    f.write((json.dumps(cmd) + "\n").encode()); f.flush()
    while True:
        line = f.readline()
        if not line:
            raise OSError("qmp closed before command reply")
        m = json.loads(line)
        if "error" in m:
            raise OSError(str(m["error"]))
        if "return" in m:
            print(json.dumps(m["return"]))
            break
except Exception:
    print("")
PY
}

# vm_qmp_note <a|b> <vm-id>: one line of evidence for WHY a probe came back
# inconclusive (path, ownership, connect error) -- a skip must explain itself
# rather than hide a broken probe behind "unprobeable".
vm_qmp_note() {
  sudo python3 - "$WORK/storage-$1/vms/$2/qmp.sock" <<'PY'
import os, socket, sys
p = sys.argv[1]
if not os.path.exists(p):
    print("no socket file at %s" % p); raise SystemExit
st = os.stat(p)
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(5); s.connect(p)
    print("connected to %s (mode %o owner %d:%d) but got no usable reply" % (p, st.st_mode & 0o777, st.st_uid, st.st_gid))
except Exception as e:
    print("connect to %s failed: %r (mode %o owner %d:%d)" % (p, e, st.st_mode & 0o777, st.st_uid, st.st_gid))
PY
}

# vm_qemu_status <a|b> <vm-id>: that node's guest-qemu state ("running",
# "inmigrate", "paused", ...) or "" when it cannot be probed. A node whose qemu
# says "running" is the node actually running the guest.
vm_qemu_status() {
  qmp_call "$WORK/storage-$1/vms/$2/qmp.sock" '{"execute":"query-status"}' | python3 -c 'import json,sys
try:
    print(json.loads(sys.stdin.read()).get("status",""))
except Exception:
    print("")'
}

# vm_qemu_block_jobs <a|b> <vm-id>: that node's live block jobs as JSON. A
# drive-mirror in flight appears here -- the only positive proof that a block
# migration is copying bytes, as opposed to merely having been admitted.
vm_qemu_block_jobs() {
  local out
  out="$(qmp_call "$WORK/storage-$1/vms/$2/qmp.sock" '{"execute":"query-block-jobs"}')"
  [ -n "$out" ] || out='[]'
  printf '%s' "$out"
}

# pidfile_alive <pidfile> <vm-id>: the api-server's boot-reconcile rule (pid
# alive AND /proc/<pid>/cmdline still names this VM), so the harness judges
# liveness exactly as the product does -- including a recycled PID.
pidfile_alive() {
  local pid
  [ -r "$1" ] || return 1
  pid="$(tr -dc '0-9' < "$1")"
  [ -n "$pid" ] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q -- "$2"
}

# pidfile_alive_root <pidfile> <vm-id>: the same rule for a guest whose
# storage is owned by the ROOT api-server inside node B's namespace. That
# api-server creates its VM directory 0700 root:root, so the harness (as the
# invoking user) cannot read the pidfile at all -- an EACCES, not a dead
# guest. Node A's own storage is user-readable, so it uses pidfile_alive.
pidfile_alive_root() {
  local pid
  sudo test -r "$1" 2>/dev/null || return 1
  # `sudo tr ... < "$file"` would redirect in the CALLING shell (unprivileged),
  # so the read would still fail with EACCES. The privileged process has to do
  # the reading: `sudo cat file | tr ...`.
  pid="$(sudo cat "$1" 2>/dev/null | tr -dc '0-9')"
  [ -n "$pid" ] || return 1
  sudo kill -0 "$pid" 2>/dev/null || return 1
  sudo cat "/proc/$pid/cmdline" 2>/dev/null | tr '\0' ' ' | grep -q -- "$2"
}

# --- assertion 5c: marketplace order is metered, invoiced and paid out ------
# One organization plays both sides here (operator and buyer), which the
# marketplace allows so a single-org fabric stays usable. The chain under test:
# offer on fab-a -> order creates a KVM guest there -> the vCPU meter books it
# -> the invoice prices it at the offer's rate as a marketplace line -> marking
# it paid lets payout generation accrue the operator's net of the 12% fee.
head2 "assertion 5c: marketplace order is metered, invoiced and paid out"
if [ "$HAVE_QEMU" = "0" ]; then
  skip "marketplace order to payout" "qemu not installed"
elif [ -z "${IMG_NAME:-}" ]; then
  skip "marketplace order to payout" "no cirros image (see the queue assertion above)"
else
  MP_MSG=""
  api a POST /api/marketplace/operators '{"display_name":"Fabric harness operator"}' >/dev/null
  mp_me="$(api a GET /api/marketplace/operators/me)"
  MP_ORG="$(json_get 'd.get("organization_id","")' "$mp_me")"
  [ -n "$MP_ORG" ] || MP_MSG="operator registration failed: $mp_me"
  if [ -z "$MP_MSG" ]; then
    mp_node="$(api a PUT /api/marketplace/nodes/fab-a "{\"operator_organization_id\":\"$MP_ORG\"}")"
    mp_offer="$(api a POST /api/marketplace/offers \
      '{"node_id":"fab-a","title":"Fabric harness offer","usd_per_vcpu_hour":3600,"max_vcpus":2,"max_memory_mb":1024,"max_disk_gb":4}')"
    MP_OFFER="$(json_get 'd.get("id","")' "$mp_offer")"
    [ -n "$MP_OFFER" ] || MP_MSG="offer create failed (node assignment: $mp_node): $mp_offer"
  fi
  if [ -z "$MP_MSG" ]; then
    mp_act="$(api a POST "/api/marketplace/offers/$MP_OFFER/status" '{"status":"active"}')"
    [ "$(json_get 'd.get("status","")' "$mp_act")" = "active" ] || MP_MSG="offer activation failed: $mp_act"
  fi
  if [ -z "$MP_MSG" ]; then
    mp_order_json="$(python3 -c 'import json,sys
print(json.dumps({"offer_id": sys.argv[1], "name": "mp-"+sys.argv[2], "vcpus": 1,
  "memory_mb": 256, "disk_size_gb": 1, "image": sys.argv[3]}))' "$MP_OFFER" "$RUN_ID" "$IMG_NAME")"
    mp_order="$(api a POST /api/marketplace/orders "$mp_order_json" 180)"
    MP_ORDER="$(json_get 'd.get("id","")' "$mp_order")"
    [ -n "$MP_ORDER" ] || MP_MSG="order create failed: $mp_order"
  fi
  MP_VM=""; mp_qmp=""; mp_status=""; mp_detail=""
  if [ -z "$MP_MSG" ]; then
    deadline=$(( $(date +%s) + 120 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      mp_detail="$(api a GET "/api/marketplace/orders/$MP_ORDER")"
      MP_VM="$(json_get 'd.get("vm_id") or ""' "$mp_detail")"
      mp_status="$(json_get 'd.get("status","")' "$mp_detail")"
      [ -n "$MP_VM" ] && mp_qmp="$(vm_qemu_status a "$MP_VM")"
      [ "$mp_status" = "active" ] && [ "$mp_qmp" = "running" ] && break
      sleep 3
    done
    if [ "$mp_status" != "active" ] || [ "$mp_qmp" != "running" ]; then
      MP_MSG="order never ran: status='${mp_status:-?}' qemu='${mp_qmp:-<unprobeable>}': $mp_detail"
    fi
  fi
  if [ -z "$MP_MSG" ]; then
    ok "marketplace order $MP_ORDER runs guest $MP_VM on fab-a (qemu running)"
    # Two or more 10s meter ticks land while the guest runs.
    sleep 25
    mp_cancel="$(api a POST "/api/marketplace/orders/$MP_ORDER/cancel")"
    [ "$(json_get 'd.get("status","")' "$mp_cancel")" = "cancelled" ] || MP_MSG="order cancel failed: $mp_cancel"
  fi
  if [ -z "$MP_MSG" ]; then
    mp_day="$(date -u +%Y-%m-%dT00:00:00Z)"
    mp_next="$(date -u -d tomorrow +%Y-%m-%dT00:00:00Z)"
    mp_gen="$(api a POST /api/billing/invoices/generate \
      "{\"org_id\":\"$MP_ORG\",\"period_start\":\"$mp_day\",\"period_end\":\"$mp_next\"}" 120)"
    MP_INV="$(json_get '(d.get("invoices") or [{}])[0].get("invoice_id","")' "$mp_gen")"
    [ -n "$MP_INV" ] || MP_MSG="invoice generation produced no invoice: $mp_gen"
  fi
  if [ -z "$MP_MSG" ]; then
    mp_inv="$(api a GET "/api/billing/invoices/$MP_INV")"
    MP_LINE_CENTS="$(json_get 'sum(l.get("amount_cents",0) for l in (d.get("lines") or []) if l.get("kind")=="marketplace")' "$mp_inv")"
    if awk -v c="${MP_LINE_CENTS:-0}" 'BEGIN{exit !(c>0)}'; then
      ok "invoice $MP_INV carries a marketplace line of ${MP_LINE_CENTS} cents at the offer's rate"
    else
      MP_MSG="invoice has no positive marketplace line: $mp_inv"
    fi
  fi
  if [ -z "$MP_MSG" ]; then
    mp_paid="$(api a POST "/api/billing/invoices/$MP_INV/mark-paid" "{\"reference\":\"harness-$RUN_ID\"}")"
    [ "$(json_get 'd.get("status","")' "$mp_paid")" = "paid" ] || MP_MSG="mark-paid failed: $mp_paid"
  fi
  if [ -z "$MP_MSG" ]; then
    mp_payouts="$(api a POST /api/marketplace/payouts/generate)"
    mp_check="$(python3 -c 'import json,sys
d=json.loads(sys.stdin.read())
ps=d if isinstance(d,list) else (d.get("payouts") or [])
ps=[p for p in ps if p.get("operator_organization_id")==sys.argv[1]]
if len(ps)!=1:
    print("expected one payout for the operator, got %d" % len(ps)); sys.exit(0)
p=ps[0]; g,f,n=p.get("gross_cents",0),p.get("fee_cents",0),p.get("net_cents",0)
if g<=0 or n!=g-f or f!=int(g*0.12+0.5):
    print("payout arithmetic wrong: gross=%s fee=%s net=%s" % (g,f,n)); sys.exit(0)
print("ok gross=%d fee=%d net=%d" % (g,f,n))' "$MP_ORG" <<<"$mp_payouts" 2>&1)"
    case "$mp_check" in
      ok*) ok "payout accrued for the operator: ${mp_check#ok }" ;;
      *) MP_MSG="$mp_check: $mp_payouts" ;;
    esac
  fi
  [ -z "$MP_MSG" ] || bad "marketplace: $MP_MSG"
fi

# --- assertion 5d: a backup taken on node A restores and boots on node B -----
# Node A pauses its guest, copies the disk to a qcow2 backup and writes its
# sidecar. A restore aimed at fab-b has node B stream the file from node A
# across the veth (into a .partial file), check its size and SHA-256, build a
# new VM from it and drop the fetched copy. The proof is node B's own qemu
# reporting "running" for the restored guest.
head2 "assertion 5d: backup on node A restores and boots on node B"
if [ "$HAVE_QEMU" = "0" ]; then
  skip "cross-node backup restore" "qemu not installed"
elif [ -z "${IMG_NAME:-}" ]; then
  skip "cross-node backup restore" "no cirros image (see the queue assertion above)"
else
  BK_MSG=""; BK_VM=""; BK_RESTORED=""
  bk_vm_json="$(api a POST /api/vms "{\"name\":\"bk-src-$RUN_ID\",\"image\":\"$IMG_NAME\",\"memory_mb\":256,\"vcpus\":1,\"disk_size_gb\":1,\"node_id\":\"fab-a\"}" 120)"
  BK_VM="$(json_get 'd.get("id","")' "$bk_vm_json")"
  [ -n "$BK_VM" ] || BK_MSG="source VM create failed: $bk_vm_json"
  if [ -z "$BK_MSG" ]; then
    api a POST "/api/vms/$BK_VM/start" >/dev/null
    bk_qmp=""
    deadline=$(( $(date +%s) + 60 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      bk_qmp="$(vm_qemu_status a "$BK_VM")"
      [ "$bk_qmp" = "running" ] && break
      sleep 2
    done
    [ "$bk_qmp" = "running" ] || BK_MSG="source guest never ran on node A (qemu='${bk_qmp:-<unprobeable>}')"
  fi
  if [ -z "$BK_MSG" ]; then
    bk_start="$(api a POST "/api/vms/$BK_VM/backups")"
    BK_ID="$(json_get 'd.get("backup_id","")' "$bk_start")"
    [ -n "$BK_ID" ] || BK_MSG="backup request refused: $bk_start"
  fi
  if [ -z "$BK_MSG" ]; then
    bk_status=""; bk_detail=""
    deadline=$(( $(date +%s) + 300 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      bk_detail="$(api a GET "/api/backups/$BK_ID")"
      bk_status="$(json_get 'd.get("status","")' "$bk_detail")"
      [ "$bk_status" = "completed" ] || [ "$bk_status" = "failed" ] && break
      sleep 2
    done
    if [ "$bk_status" != "completed" ]; then
      BK_MSG="backup did not complete: $bk_detail"
    elif [ "$(vm_qemu_status a "$BK_VM")" != "running" ]; then
      BK_MSG="source guest was not resumed after the backup"
    elif [ ! -s "$WORK/storage-a/backups/$BK_ID.json" ]; then
      BK_MSG="no sidecar $WORK/storage-a/backups/$BK_ID.json next to the backup file"
    else
      ok "backup $BK_ID of $BK_VM completed on node A ($(json_get 'd.get("size_bytes",0)' "$bk_detail") bytes, sidecar written, guest resumed)"
    fi
  fi
  if [ -z "$BK_MSG" ]; then
    bk_restore="$(api a POST "/api/backups/$BK_ID/restore" "{\"name\":\"bk-restored-$RUN_ID\",\"node_id\":\"fab-b\"}" 300)"
    BK_RESTORED="$(json_get 'd.get("id","")' "$bk_restore")"
    if [ -z "$BK_RESTORED" ] || [ "$(json_get 'd.get("node_id","")' "$bk_restore")" != "fab-b" ]; then
      BK_MSG="restore on fab-b failed: $bk_restore"
    fi
  fi
  if [ -z "$BK_MSG" ]; then
    api b POST "/api/vms/$BK_RESTORED/start" >/dev/null
    bk_qmp_b=""
    deadline=$(( $(date +%s) + 90 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      bk_qmp_b="$(vm_qemu_status b "$BK_RESTORED")"
      [ "$bk_qmp_b" = "running" ] && break
      sleep 2
    done
    bk_leftover="$(sudo find "$WORK/storage-b/backups/incoming" -type f 2>/dev/null | head -3)"
    if [ "$bk_qmp_b" != "running" ]; then
      BK_MSG="restored guest $BK_RESTORED does not run on node B (qemu='${bk_qmp_b:-<unprobeable>}' $(vm_qmp_note b "$BK_RESTORED"))"
    elif [ -n "$bk_leftover" ]; then
      BK_MSG="node B kept the fetched backup copy after the restore: $bk_leftover"
    else
      ok "backup from node A restored as $BK_RESTORED on node B and boots there (qemu running; fetched copy removed)"
    fi
  fi
  [ -z "$BK_MSG" ] || bad "cross-node backup restore: $BK_MSG"
  # Free both guests' memory for the assertions that follow.
  [ -n "$BK_RESTORED" ] && api b DELETE "/api/vms/$BK_RESTORED" >/dev/null
  [ -n "$BK_VM" ] && api a DELETE "/api/vms/$BK_VM" >/dev/null
fi

# --- assertion 5e: a stopped VM survives an api-server restart ---------------
# A restarted api-server rebuilds its VM manager from its own rows and disks.
# Before that reload covered stopped VMs, every one of them answered 404 to
# start after a restart (or a host reboot), and a delete left its disk behind.
head2 "assertion 5e: a stopped VM starts and deletes after node A restarts"
if [ "$HAVE_QEMU" = "0" ]; then
  skip "stopped VM across restart" "qemu not installed"
elif [ -z "${IMG_NAME:-}" ]; then
  skip "stopped VM across restart" "no cirros image (see the queue assertion above)"
else
  RS_MSG=""
  rs_json="$(api a POST /api/vms "{\"name\":\"rs-$RUN_ID\",\"image\":\"$IMG_NAME\",\"memory_mb\":256,\"vcpus\":1,\"disk_size_gb\":1,\"node_id\":\"fab-a\"}" 120)"
  RS_VM="$(json_get 'd.get("id","")' "$rs_json")"
  [ -n "$RS_VM" ] || RS_MSG="VM create failed: $rs_json"
  if [ -z "$RS_MSG" ]; then
    api a POST "/api/vms/$RS_VM/start" >/dev/null
    api a POST "/api/vms/$RS_VM/stop" >/dev/null
    rs_stop="$(json_get 'd.get("state","")' "$(api a GET "/api/vms/$RS_VM")")"
    [ "$rs_stop" = "stopped" ] || RS_MSG="VM not stopped before the restart (state=${rs_stop:-<none>})"
  fi
  if [ -z "$RS_MSG" ]; then
    kill -TERM "$(tr -dc '0-9' < "$WORK/node-a.pid")" 2>/dev/null
    deadline=$(( $(date +%s) + 30 ))
    while [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://$ADDR_A:$PORT_A/health" 2>/dev/null)" = "200" ]; do
      [ "$(date +%s)" -lt "$deadline" ] || { RS_MSG="node A did not shut down within 30s"; break; }
      sleep 1
    done
  fi
  if [ -z "$RS_MSG" ]; then
    cp "$WORK/node-a.log" "$WORK/node-a-prerestart.log" 2>/dev/null
    start_node a
    wait_health "$ADDR_A:$PORT_A" 30 || RS_MSG="node A did not become healthy again within 30s"
  fi
  if [ -z "$RS_MSG" ]; then
    rs_start="$(api a POST "/api/vms/$RS_VM/start")"
    rs_qmp=""
    deadline=$(( $(date +%s) + 60 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      rs_qmp="$(vm_qemu_status a "$RS_VM")"
      [ "$rs_qmp" = "running" ] && break
      sleep 2
    done
    [ "$rs_qmp" = "running" ] || RS_MSG="start after restart failed: $rs_start (qemu='${rs_qmp:-<unprobeable>}')"
  fi
  if [ -z "$RS_MSG" ]; then
    api a DELETE "/api/vms/$RS_VM" >/dev/null
    [ ! -e "$WORK/storage-a/vms/$RS_VM" ] || RS_MSG="delete left $WORK/storage-a/vms/$RS_VM behind"
  fi
  # Both nodes must see each other again before the round-trip migration.
  if [ -z "$RS_MSG" ]; then
    seen=""
    deadline=$(( $(date +%s) + 30 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      seen="$(json_get 'next((n.get("reachable") for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"), False)' "$(api a GET /api/cluster/nodes)")"
      [ "$seen" = "True" ] && break
      sleep 3
    done
    [ "$seen" = "True" ] || RS_MSG="node A does not see fab-b after the restart"
  fi
  if [ -z "$RS_MSG" ]; then
    ok "stopped VM $RS_VM started and deleted after node A restarted"
  else
    bad "stopped VM across restart: $RS_MSG"
  fi
fi

# --- assertion 6: bounce-back migration B -> A ------------------------------

head2 "assertion 6: round-trip migration (B -> A) over node A's stale dest state"
# Assertion 4 landed the VM on B. Migrating the SAME VM straight back is the
# shape that used to fail with QEMU's "Permission conflict on node 'migdisk'"
# (novacron-sv9): node A still holds the disk image, the runtime dir and the DB
# row from the VM's first residency, so the returning dest must evict that stale
# state instead of colliding with it. A bounce-back is only meaningful here
# because that state really does exist on A -- the disk is not new.
ROUNDTRIP_OK=0; ROUNDTRIP_MSG=""
if [ "$ROUNDTRIP" != "1" ]; then
  skip "round-trip migration" "FABRIC_ROUNDTRIP=0"
elif [ "$HAVE_QEMU" = "0" ]; then
  skip "round-trip migration" "qemu not installed"
elif [ -z "${VM_ID:-}" ] || [ "${MIG_OK:-0}" != "1" ]; then
  skip "round-trip migration" "no VM landed on the target (see the migration assertion above)"
else
  say "    node A still holds $WORK/storage-a/vms/$VM_ID/disk.qcow2: $([ -f "$WORK/storage-a/vms/$VM_ID/disk.qcow2" ] && echo yes || echo NO)"
  t4="$(api b POST /api/transfers "{\"kind\":\"migration\",\"vm_id\":\"$VM_ID\",\"target_node\":\"fab-a\",\"migration_type\":\"block\"}")"
  T4_ID="$(json_get 'd.get("transfer_id","")' "$t4")"
  s4="$(json_get 'd.get("status","")' "$t4")"
  if [ -z "$T4_ID" ]; then
    ROUNDTRIP_MSG="node B refused the round-trip transfer: $t4"
  else
    say "    round-trip transfer $T4_ID submitted on node B (status $s4)"
    deadline=$(( $(date +%s) + 600 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      t4_detail="$(api b GET "/api/transfers/$T4_ID")"
      st="$(json_get 'd.get("status","")' "$t4_detail")"
      case "$st" in
        completed) ROUNDTRIP_MSG="transfer completed"; break;;
        failed) ROUNDTRIP_MSG="transfer failed: $(json_get 'd.get("error","")' "$t4_detail")"; break;;
      esac
      sleep 5
    done
    [ -n "$ROUNDTRIP_MSG" ] || ROUNDTRIP_MSG="round-trip transfer neither completed nor failed within 600s"
  fi
  if [ "$ROUNDTRIP_MSG" = "transfer completed" ]; then
    # Same as assertion 4: the destination publishes the migrated VM
    # asynchronously (WaitResumed -> registerMigratedDest), so 'completed' on
    # the source does not yet mean the row is visible on node A. Poll.
    #
    # Both the live qemu on node A and row ownership on both nodes are
    # asserted: the QMP query-status proves the guest actually runs there, and
    # the API rows prove node A owns it and node B has let go.
    a_view=""; a_state=""; a_owner=""; qmp_a=""
    deadline=$(( $(date +%s) + 180 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      a_view="$(api a GET "/api/vms/$VM_ID")"
      a_state="$(json_get 'd.get("state") or d.get("error") or ""' "$a_view")"
      a_owner="$(json_get 'd.get("node_id") or ""' "$a_view")"
      qmp_a="$(vm_qemu_status a "$VM_ID")"
      if [ "$qmp_a" = "running" ] && [ "$a_state" = "running" ] && [ "$a_owner" = "fab-a" ]; then break; fi
      sleep 3
    done
    say "    node A after the round trip: qemu=${qmp_a:-<unprobeable>} api_state=${a_state:-?} api_node_id=${a_owner:-?}"
    if [ "$qmp_a" = "running" ] && [ "$a_state" = "running" ] && [ "$a_owner" = "fab-a" ]; then
      b_after="$(api b GET "/api/vms/$VM_ID")"
      b_after_state="$(json_get 'd.get("state") or d.get("error") or ""' "$b_after")"
      if [ "$b_after_state" != "vm not found" ]; then
        ROUNDTRIP_MSG="transfer completed but node B still lists the VM it sent back (reports '${b_after_state:-?}')"
      else
        ROUNDTRIP_OK=1
      fi
    else
      ROUNDTRIP_MSG="transfer completed but node A's qemu reports '${qmp_a:-<unprobeable>}' (api state='${a_state:-?}' node_id='${a_owner:-?}')"
    fi
  fi
  if [ "$ROUNDTRIP_OK" = "1" ]; then
    ok "round-trip migration: VM $VM_ID runs on node A again (transfer $T4_ID, qemu ${qmp_a:-unprobed})"
  else
    # The sv9 signature specifically, so a regression names itself.
    if grep -qi "permission conflict" "$WORK/node-a.log" 2>/dev/null; then
      say "    node A log: $(grep -i -m1 "permission conflict" "$WORK/node-a.log" | cut -c1-200)"
    fi
    bad "round-trip migration: $ROUNDTRIP_MSG"
  fi
fi

# --- assertion 7: crash reconcile -------------------------------------------

head2 "assertion 7: node A killed mid-migration reconciles honestly on restart"
# The crash is driven through the ASYNC MIGRATION JOB route, not /api/transfers,
# and that choice is forced by the product, not by convenience: a fabric transfer
# record is in-memory by design (fabric_transfers.go:9-16 -- "a transfer record
# does not [survive a restart]"), so it cannot come back "interrupted". The
# durable record of an in-flight migration is the migration_jobs row that the
# async route persists and the boot reconcile closes (novacron-05h). What must
# hold after the crash, and what this assertion tests:
#   a. the durable job row reads "interrupted" (or "failed"), never "running";
#   b. no node reports a transfer still RUNNING (no phantom in-flight work);
#   c. node A's reported VM state matches its qemu's real liveness (the boot
#      reconcile's contract: pidfile alive => running, dead => stopped);
#   d. exactly ONE node actually runs the guest (no split brain);
#   e. node A comes back and the fabric view of both nodes is restored.
CRASH_OK=0; CRASH_MSG=""
if [ "$ROUNDTRIP" != "1" ]; then
  skip "crash reconcile" "FABRIC_ROUNDTRIP=0"
elif [ "$HAVE_QEMU" = "0" ]; then
  skip "crash reconcile" "qemu not installed"
elif [ "${ROUNDTRIP_OK:-0}" != "1" ]; then
  skip "crash reconcile" "no VM running on node A to migrate (see the round-trip assertion)"
else
  # Slow the link first: at the default rate the guest's block migration
  # finishes faster than the poll loop can observe it, and the assertion
  # skipped instead of crashing a migration that was actually in flight.
  reshape_link "${FABRIC_CRASH_SHAPE_MBIT:-2}"
  job_json="$(api a POST "/api/vms/$VM_ID/migrate/async" "{\"target_node\":\"fab-b\",\"migration_type\":\"block\",\"target_addr\":\"$ADDR_B:$PORT_B\"}")"
  JOB_ID="$(json_get 'd.get("job_id","")' "$job_json")"
  if [ -z "$JOB_ID" ]; then
    CRASH_MSG="node A refused the async migration: $job_json"
  else
    say "    migration job $JOB_ID accepted; waiting until it is genuinely in flight"
    job_start="$(date +%s)"
    INFLIGHT=0; INFLIGHT_SRC=""; jst=""
    deadline=$(( $(date +%s) + 45 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      # Read the STRONG evidence first. The product itself marks an incoming
      # migration in flight by creating .novacron-incoming-migration in the
      # destination dir (main.go:330 prepareIncomingMigrationDir), so that
      # file appearing on node B IS the product's own "a migration is being
      # accepted right now" signal -- present from the moment the dest RPC
      # is served, long before the block copy is visible.
      if sudo test -e "$WORK/storage-b/vms/$VM_ID/.novacron-incoming-migration" 2>/dev/null; then
        INFLIGHT=1; INFLIGHT_SRC="node B holds the incoming-migration marker for $VM_ID"
        break
      fi
      if [ "$(vm_qemu_block_jobs a "$VM_ID")" != "[]" ]; then
        INFLIGHT=1; INFLIGHT_SRC="drive-mirror block job running on node A's qemu"
        break  # the source qemu is mirroring right now
      fi
      # Fallback proof the DEST side is up for THIS job: its qemu dir appeared
      # after the job started (a stale dir from an earlier migration must not
      # count as "in flight").
      for f in "$WORK/storage-b/vms/$VM_ID/qmp.sock" "$WORK/storage-b/vms/$VM_ID/qemu.pid"; do
        # sudo: node B's api-server runs as root inside the netns, so its
        # dest dir is 0700 root:root -- the harness (as the invoking user)
        # cannot stat anything inside it.
        if sudo test -e "$f" 2>/dev/null \
           && [ "$(sudo stat -c %Y "$f" 2>/dev/null || echo 0)" -ge "$job_start" ]; then
          INFLIGHT=1; INFLIGHT_SRC="fresh dest qemu state on node B ($(basename "$f"))"
        fi
      done
      [ "$INFLIGHT" = "1" ] && break
      jst="$(json_get 'd.get("status","")' "$(api a GET "/api/migrate/jobs/$JOB_ID")")"
      [ "$jst" = "running" ] || break
      sleep 1
    done
    if [ "$INFLIGHT" != "1" ]; then
      case "$jst" in
        completed)
          # No crash happened: the migration finished inside the observation
          # window, so there is nothing to crash-test. Honest skip, not a pass.
          skip "crash reconcile" "migration completed before the kill (nothing was mid-flight to crash)" ;;
        failed)
          # Not a crash-test problem: the migration itself failed before any
          # crash, which is a real product observation.
          bad "crash reconcile: the migration failed before any crash (job ${JOB_ID}: $(json_get 'd.get("error","")' "$(api a GET "/api/migrate/jobs/$JOB_ID")"))" ;;
        *)
          CRASH_MSG="migration never showed in-flight evidence (job status '${jst:-unknown}', no block job, no fresh dest qemu dir)" ;;
      esac
    fi
  fi
  if [ -z "$CRASH_MSG" ] && [ "$INFLIGHT" = "1" ]; then
    A_PID="$(tr -dc '0-9' < "$WORK/node-a.pid")"
    say "    in flight ($INFLIGHT_SRC); SIGKILLing node A's api-server (pid ${A_PID:-?}) -- its qemu keeps running, which is the point"
    kill -KILL "$A_PID" 2>/dev/null
    A_DEAD=0
    deadline=$(( $(date +%s) + 20 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://$ADDR_A:$PORT_A/health" 2>/dev/null)"
      if [ "$code" != "200" ]; then A_DEAD=1; break; fi
      sleep 1
    done
    if [ "$A_DEAD" != "1" ]; then
      CRASH_MSG="node A's api-server survived SIGKILL (health still 200) -- crash test inconclusive"
    else
      # Keep the dying process's log: start_node truncates node-a.log on restart
      # and the reconcile lines in it are the evidence.
      cp "$WORK/node-a.log" "$WORK/node-a-precrash.log" 2>/dev/null
      say "    restarting node A with the same env/DB (log: $WORK/node-a.log)"
      start_node a
      if ! wait_health "$ADDR_A:$PORT_A" 30; then
        CRASH_MSG="node A did not become healthy again within 30s of the restart"
      fi
    fi
  fi

  if [ -n "$CRASH_MSG" ]; then
    bad "crash reconcile: $CRASH_MSG"
  elif [ "$INFLIGHT" = "1" ]; then
    FAILED_PARTS=""

    # (a) the durable job row: the boot reconcile must have closed it.
    jst=""; jerr=""
    deadline=$(( $(date +%s) + 60 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      jdetail="$(api a GET "/api/migrate/jobs/$JOB_ID")"
      jst="$(json_get 'd.get("status","")' "$jdetail")"
      jerr="$(json_get 'd.get("error","")' "$jdetail")"
      case "$jst" in interrupted|failed) break;; esac
      sleep 2
    done
    say "    job $JOB_ID after restart: status=${jst:-<none>} error=${jerr:-<none>}"
    case "$jst" in
      interrupted|failed) ;;
      *) FAILED_PARTS="$FAILED_PARTS job-status(${jst:-none})";;
    esac

    # (b) nothing is still reported in flight anywhere.
    for n in a b; do
      rt="$(json_get 'len([t for t in d.get("transfers",[]) if t.get("status")=="running"])' "$(api $n GET /api/transfers)")"
      say "    node $n transfers still running after the crash: ${rt:-?}"
      [ "${rt:-0}" = "0" ] || FAILED_PARTS="$FAILED_PARTS node-$n-running-transfers($rt)"
    done
    # Why the durable-status check above uses the migration_jobs row and not
    # /api/transfers/<id>: a fabric transfer record is in-memory by design
    # (fabric_transfers.go:9-16), so a crash does not leave one "running" -- it
    # leaves NONE. Show that on the parent-visible surface (T1 completed on node
    # A before the crash) instead of asserting it, so persisting transfers later
    # would not have to fight this test.
    if [ -n "${T1_ID:-}" ]; then
      t1_code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 \
        -H "Authorization: Bearer $(cat "$WORK/token-a" 2>/dev/null)" \
        "http://$ADDR_A:$PORT_A/api/transfers/$T1_ID")"
      say "    GET /api/transfers/$T1_ID on restarted node A: HTTP ${t1_code:-?} (completed before the crash; the store is in-memory, so it is gone rather than 'interrupted')"
    fi

    # (c) A's reported state must match its qemu's REAL liveness.
    PA=0; pidfile_alive "$WORK/storage-a/vms/$VM_ID/qemu.pid" "$VM_ID" && PA=1
    a_state="$(json_get 'd.get("state") or ""' "$(api a GET "/api/vms/$VM_ID")")"
    want="running"; [ "$PA" = "1" ] || want="stopped"
    say "    node A: qemu.pid alive=$PA, API state=${a_state:-<none>}, reconcile expects=$want"
    [ "$a_state" = "$want" ] || FAILED_PARTS="$FAILED_PARTS a-state(${a_state:-none}!=${want})"

    # (d) exactly one node actually runs the guest.
    # The API's "state" is NOT ownership ground truth: liveVMState falls back to
    # the stored row when this node's manager no longer knows the VM
    # (main.go:1300-1310), and only the migrate ROUTES delete the source row
    # (main.go:1679, migrate_jobs.go:340) -- the fabric transfer runner does not
    # (fabric_transfers.go migrationTransferRunner). So a node that migrated the
    # VM away can still answer "running". Print both rows beside the qemu states
    # so the difference is visible instead of being asserted.
    for n in a b; do
      vdb="$DB_A"; [ "$n" = "b" ] && vdb="$DB_B"
      vrow="$(psql_q -c "SELECT coalesce(node_id,'-') || ':' || state FROM vms WHERE id = '$VM_ID'" "$vdb" 2>&1 | tr '\n' ' ' | cut -c1-120)"
      say "    node $n vms row: ${vrow:-<none>}"
    done
    qa="$(vm_qemu_status a "$VM_ID")"; qb="$(vm_qemu_status b "$VM_ID")"
    QA_NOTE=""; [ -n "$qa" ] || QA_NOTE=" ($(vm_qmp_note a "$VM_ID"))"
    QB_NOTE=""; [ -n "$qb" ] || QB_NOTE=" ($(vm_qmp_note b "$VM_ID"))"
    # A node whose guest was retired by the migration leaves a DEAD qmp.sock
    # behind: the socket file still exists (mode 755, root-owned) but nothing
    # is listening on it, so the QMP connect succeeds and the query times out.
    # That is a definitive "this node does not run the guest", not an
    # inconclusive probe -- so it must count as "not running" rather than
    # skipping the ownership assertion. The pidfile is the authority: if the
    # guest process is gone, there is no guest to own.
    if [ -z "$qb" ]; then
      PB=0; pidfile_alive "$WORK/storage-b/vms/$VM_ID/qemu.pid" "$VM_ID" && PB=1
      if [ "$PB" = "0" ]; then
        qb="stopped"
        QB_NOTE=" (no live guest process on node B: its qmp.sock is a leftover from the migration; counted as not-running)"
      fi
    fi
    say "    qemu query-status: node A=${qa:-<unprobeable>$QA_NOTE} node B=${qb:-<unprobeable>$QB_NOTE}"
    OWN_BASIS="unprobed"
    if [ -n "$qa" ] && [ -n "$qb" ]; then
      OWN=0; OWN_NODES=""
      [ "$qa" = "running" ] && { OWN=$((OWN+1)); OWN_NODES="fab-a"; }
      [ "$qb" = "running" ] && { OWN=$((OWN+1)); OWN_NODES="${OWN_NODES:+$OWN_NODES,}fab-b"; }
      OWN_BASIS="qemu running on ${OWN_NODES:-none}"
      [ "$OWN" = "1" ] || FAILED_PARTS="$FAILED_PARTS live-owners($OWN:${OWN_NODES:-none})"
    else
      skip "live-guest ownership" "qemu QMP probe inconclusive (A='${qa:-}'$QA_NOTE, B='${qb:-}'$QB_NOTE)"
    fi

    # (e) A is back and the fabric view is restored both ways.
    a_seen=""; b_seen=""; REG=0
    deadline=$(( $(date +%s) + 30 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
      a_seen="$(json_get '[n.get("reachable") for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"][0] if [n for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"] else False' "$(api a GET /api/cluster/nodes)")"
      b_seen="$(json_get '[n.get("reachable") for n in d.get("nodes",[]) if n.get("node_id")=="fab-a"][0] if [n for n in d.get("nodes",[]) if n.get("node_id")=="fab-a"] else False' "$(api b GET /api/cluster/nodes)")"
      [ "$a_seen" = "True" ] && [ "$b_seen" = "True" ] && { REG=1; break; }
      sleep 3
    done
    say "    fabric view after restart: A sees fab-b reachable=$a_seen, B sees fab-a reachable=$b_seen"
    [ "$REG" = "1" ] || FAILED_PARTS="$FAILED_PARTS fabric-view(A=$a_seen,B=$b_seen)"

    if [ -z "$FAILED_PARTS" ]; then
      CRASH_OK=1
      ok "crash reconcile: job $JOB_ID reads '${jst}' (never running), no transfer survives as running, VM $VM_ID state=${a_state} matches its qemu (alive=$PA), live ownership: $OWN_BASIS, fabric view restored"
    else
      bad "crash reconcile after node A's crash:$FAILED_PARTS"
    fi
  fi

  # Restore the link to the harness's normal rate. The crash assertion shapes
  # it down (FABRIC_CRASH_SHAPE_MBIT, default 2) so the in-flight migration is
  # observable, and that shape was never undone - so everything after this
  # point, INCLUDING the node-loss drill, ran on a 2 Mbit/40ms veth. Node B
  # reaches postgres through a socat relay bound on $ADDR_A, i.e. across that
  # veth, so a guest create on node B made its serial DB round trips over the
  # throttled link and could exceed the api-server's 15s WriteTimeout: Go
  # then closes the socket without writing a response and the client sees
  # "curl: (52) Empty reply from server" instead of an error it can act on.
  # The drill asserts node-loss behaviour, not DB latency over a degraded
  # link, so it must run at the normal rate.
  if [ "$SHAPE_MBIT" != "0" ]; then
    say "    restoring the link to the harness rate (${SHAPE_MBIT}mbit) for the remaining assertions"
    reshape_link "$SHAPE_MBIT"
  fi
fi

# --- node-loss drill (opt-in) ------------------------------------------------
#
# FABRIC_DRILL=1 runs the node-loss drill documented in deploy/README.md §7:
# what actually happens when a node dies with a VM on it. It lives here, after
# assertion 7 and before cleanup, because the drill needs a LIVE two-node
# fabric - the harness's own cleanup kills the node processes even under
# FABRIC_KEEP=1, so a separate script could not reuse them.
#
# The drill asserts the DOCUMENTED behaviour, including the parts that are
# deliberately not automatic: no automatic failover, reconcile-on-restart
# only, and a guest on a dead node is a single point of failure.
if [ "${FABRIC_DRILL:-0}" = "1" ]; then
  head2 "node-loss drill: what happens when a node dies with a VM on it"
  DRILL_OK=0; DRILL_PARTS=""

  # The guest under test must genuinely live on node B when node B dies, so it
  # is created pinned to B.
  # The guest boots from the image staged into node B's images directory by
  # the queue assertion; the API takes its bare file name.
  drill_img=""
  if [ -n "${IMG_NAME:-}" ] && sudo test -f "$WORK/storage-b/images/$IMG_NAME"; then
    drill_img="$IMG_NAME"
  fi
  if [ -z "$drill_img" ]; then
    bad "node-loss drill: no bootable image available to create the drill's guest (the drill did not run)"
  else
    drill_body="$(python3 -c '
import json,sys
print(json.dumps({"name":"drill-vm","image":sys.argv[1],"memory_mb":256,"vcpus":1,"disk_size_gb":1,"node_id":"fab-b"}))
' "$drill_img")"
    # Create the guest on node B, retrying a transient failure.
    #
    # Why the retry exists: this create is the only one that targets node B,
    # and node B reaches postgres through a socat relay bound on $ADDR_A -
    # i.e. across the veth. The crash-reconcile assertion shapes that veth
    # down to 2 Mbit/40ms and (until this run) never restored it, so the
    # drill's create made its serial DB round trips over a throttled link and
    # could hit a transient network error. The link is now restored to the
    # harness rate after the crash block, so the create completes normally;
    # the retry is a bounded safety net, not the fix.
    #
    # NOTE: createVMLocal mints a new VM id per call (uuid.NewString), so a
    # failed attempt whose response was lost leaves an orphaned row and disk
    # directory behind. The retry is therefore only safe because the failure
    # mode it guards (a closed socket) is now rare; it is not a general
    # retry-safe operation.
    #
    # Every attempt is reported and a genuine failure prints node B's log
    # tail, so a real fault still fails the drill - and now diagnosably.
    drill_vm=""; DRILL_VM=""
    drill_attempt=0
    while [ "$drill_attempt" -lt 3 ]; do
      drill_attempt=$((drill_attempt + 1))
      drill_vm="$(api b POST /api/vms "$drill_body" 120 2>&1)" || true
      DRILL_VM="$(json_get 'd.get("id","")' "$drill_vm")"
      if [ -n "$DRILL_VM" ]; then
        say "    drill guest created on node B (attempt $drill_attempt)"
        break
      fi
      say "    drill guest create attempt $drill_attempt did not return an id: ${drill_vm:0:200}"
      # Is node B even answering? A dead/unhealthy server must not be retried
      # silently - report it and let the drill fail with that evidence.
      drill_code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://$ADDR_B:$PORT_B/health" 2>/dev/null)"
      say "    node B health after the failed create: http ${drill_code:-none}"
      sleep 5
    done
    if [ -z "$DRILL_VM" ]; then
      say "    node B log tail:"; tail -12 "$WORK/node-b.log" 2>/dev/null | cut -c1-200
      bad "node-loss drill: could not create the drill's guest on node B after $drill_attempt attempt(s): ${drill_vm:0:200} (the drill did not run)"
    else
      # Create and start on the OWNING node: a create pinned to fab-b is
      # dispatched to node B, so its row lands in DB_B and node A has no row
      # for it - starting it through node A would 404 and no qemu would run.
      api b POST "/api/vms/$DRILL_VM/start" >/dev/null 2>&1 || true
      sleep 6
      # Confirm node B really runs it (the pidfile is the authority).
      # 180s, not 60s: this is a safety margin for a slow boot, not a
      # measured requirement. The CI run that passed the drill created the
      # guest and saw it running in well under a second of detection (after
      # an unconditional `sleep 6`), so 60s was NOT the binding constraint
      # there. It is kept generous because a boot timeout here is reported
      # as "the drill did not run", which hides which side actually failed.
      deadline=$(( $(date +%s) + 180 )); drill_owned=""
      while [ "$(date +%s)" -lt "$deadline" ]; do
        if pidfile_alive_root "$WORK/storage-b/vms/$DRILL_VM/qemu.pid" "$DRILL_VM"; then drill_owned=1; break; fi
        sleep 2
      done
      if [ -z "$drill_owned" ]; then
        bad "node-loss drill: the drill's guest never came up on node B (the drill did not run)"
      else
        ok "node-loss drill: guest $DRILL_VM is running on node B"

        # (1) detection: node A must report node B unreachable.
        # Node B's api-server is started as `sudo ip netns exec ... setsid
        # nohup $BIN`, so its recorded pid file names sudo's, not the
        # server's. Matching the binary path with pgrep -f also matches that
        # wrapper (the path is in ITS argv too), so match on the process
        # whose FIRST argv element IS the binary: only the exec'd server
        # looks like that.
        drill_a_pid="$(tr -dc '0-9' <"$WORK/node-a.pid" 2>/dev/null || true)"
        drill_b_pid=""
        for p in $(sudo pgrep -f "api-server" 2>/dev/null); do
          [ "$p" = "$drill_a_pid" ] && continue
          first_arg="$(sudo cat "/proc/$p/cmdline" 2>/dev/null | tr '\0' '\n' | head -1)"
          [ "$first_arg" = "$BIN" ] && { drill_b_pid="$p"; break; }
        done
        if [ -n "$drill_b_pid" ]; then
          say "    SIGKILLing node B's api-server (pid $drill_b_pid) -- its qemu keeps running, which is the point"
          # sudo: node B's api-server runs as root inside its namespace (the
          # harness starts it under `sudo ip netns exec`), so an unprivileged
          # kill would fail with EPERM and the node would never die.
          sudo kill -KILL "$drill_b_pid" 2>/dev/null || true
          # The heartbeat is a 30 s tick, and the cluster's own reachability
          # logic needs the link's measured_at to go stale, so detection is
          # not immediate: give it several heartbeat intervals before
          # declaring that the dead node is still reported as reachable.
          deadline=$(( $(date +%s) + 180 )); drill_reachable="unknown"
          while [ "$(date +%s)" -lt "$deadline" ]; do
            drill_reachable="$(json_get '[n.get("reachable") for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"][0] if [n for n in d.get("nodes",[]) if n.get("node_id")=="fab-b"] else False' "$(api a GET /api/cluster/nodes)")"
            [ "$drill_reachable" = "False" ] && break
            sleep 3
          done
          say "    node A reports fab-b reachable=$drill_reachable"
          [ "$drill_reachable" = "False" ] || DRILL_PARTS="$DRILL_PARTS detection($drill_reachable)"

          # (2) control-plane state: the survivor must NOT rewrite the dead
          # node's row. There is no failover.
          drill_row="$(psql_q -c "SELECT state::text || ':' || coalesce(node_id,'-') FROM vms WHERE id = '$DRILL_VM'" "$DB_B" 2>&1 | tr -d '[:space:]')"
          say "    node B's vms row for the lost guest: ${drill_row:-<none>}"
          case "$drill_row" in
            running:*) ;;
            *) DRILL_PARTS="$DRILL_PARTS row(${drill_row:-none})" ;;
          esac

          # (3) no silent migration: no qemu for the guest may run on the
          # survivor. The API row is NOT the ground truth here, so the
          # pidfile is.
          if pidfile_alive "$WORK/storage-a/vms/$DRILL_VM/qemu.pid" "$DRILL_VM"; then
            DRILL_PARTS="$DRILL_PARTS guest-moved-to-survivor"
            say "    a qemu for the guest is alive on node A - it moved without an operator"
          else
            say "    no qemu for the guest runs on node A (it stayed on the dead node)"
          fi

          # (4) reconcile-on-restart: when node B comes back it repairs its
          # own bookkeeping.
          #
          # The reconcile only fires for a row that says 'running' while its
          # qemu is GONE (main.go: reconcileVMState -> "!alive && state ==
          # running" -> "stopped"). Node B's api-server is dead, but its
          # guest qemu is still running, so the row legitimately stays
          # 'running' and the reconcile has nothing to do. To actually
          # exercise it, the guest's qemu has to be gone too - which is the
          # real "the host and everything on it died" case the README
          # describes. So the qemu is killed here, exactly as a host power
          # loss would kill it.
          drill_qemu_pid="$(sudo cat "$WORK/storage-b/vms/$DRILL_VM/qemu.pid" 2>/dev/null | tr -dc '0-9')"
          if [ -n "$drill_qemu_pid" ]; then
            say "    killing node B's guest qemu (pid $drill_qemu_pid) as a host power loss would"
            sudo kill -KILL "$drill_qemu_pid" 2>/dev/null || true
            sleep 2
          else
            DRILL_PARTS="$DRILL_PARTS no-guest-qemu-pid"
          fi

          start_node b
          if wait_health "$ADDR_B:$PORT_B" 60; then
            drill_row2="$(psql_q -c "SELECT state::text FROM vms WHERE id = '$DRILL_VM'" "$DB_B" 2>&1 | tr -d '[:space:]')"
            say "    node B after the restart: row=${drill_row2:-<none>}"
            # 'stopped' is the ONLY passing value here: the row said
            # 'running' with no live qemu, so the boot reconcile had to
            # repair it. Anything else means the reconcile did not happen
            # (or the guest was silently resurrected, which would be a
            # failover this platform does not have).
            case "$drill_row2" in
              stopped)
                say "    the 'running' row with no live qemu was reconciled to 'stopped' (repair, not failover)" ;;
              *)
                DRILL_PARTS="$DRILL_PARTS reconcile(${drill_row2:-none})"
                say "    expected the row to be reconciled to 'stopped', got '${drill_row2:-none}'" ;;
            esac
          else
            DRILL_PARTS="$DRILL_PARTS node-b-did-not-return"
            say "    node B did not come back within 60s"
          fi

          # (5) no automatic restart: the guest is not running on the peer.
          if pidfile_alive "$WORK/storage-a/vms/$DRILL_VM/qemu.pid" "$DRILL_VM"; then
            DRILL_PARTS="$DRILL_PARTS guest-auto-restarted"
            say "    a qemu for the guest is running on node A - it was auto-restarted"
          else
            say "    the guest was not auto-restarted on the peer (the documented single point of failure stands)"
          fi

          if [ -z "$DRILL_PARTS" ]; then
            DRILL_OK=1
            ok "node-loss drill: no automatic failover; the dead node's guest stayed put; reconcile-on-restart only"
          else
            bad "node-loss drill:$DRILL_PARTS"
          fi
        else
          bad "node-loss drill: could not identify node B's api-server (the pid lookup failed, so no check ran)"
        fi
      fi
    fi
  fi
fi

# --- summary ----------------------------------------------------------------

head2 "summary"
for line in "${RESULTS[@]}"; do say "  $line"; done
say ""
say "  shaping used: $SHAPING_MODE"
say "  pass=$PASS fail=$FAIL skip=$SKIP"
if [ "$FAIL" -gt 0 ]; then
  say "RESULT: FAIL"
  exit 1
fi
if [ "$REQUIRE_ALL" = "1" ] && [ "$SKIP" -gt 0 ]; then
  say "RESULT: FAIL (FABRIC_REQUIRE_ALL=1 and $SKIP assertion(s) were skipped)"
  exit 1
fi
say "RESULT: PASS${SKIP:+ ($SKIP skipped)}"
exit 0
