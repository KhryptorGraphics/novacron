# api-server performance drills

Load, query, soak, WebSocket and resilience drills for `backend/cmd/api-server`
against a seeded Postgres. Everything runs locally; nothing here is used by CI.

| File | Purpose |
|---|---|
| `seed.sql`, `seed.sh` | Realistic row volume: 20 organizations, 300 users, 4000 VM rows (rows only, no qemu), 50k `usage_events`, 10 marketplace operators / 20 nodes / 300 offers / 400 orders / ~110 reviews, 240 invoices with 960 lines. Re-runnable (deletes its own `perf-org-*` rows first); sizes are arguments. |
| `server.sh` | Build the api-server, start it in the background with the metrics listener on, stop it with SIGTERM. |
| `perfdrill.py` | Drives [vegeta](https://github.com/tsenart/vegeta) and samples the server (CPU, RSS, goroutines, DB pool, Postgres backends) during each run. Subcommands `tokens`, `load`, `report`, `soak`, `ws`, `pg-restart`, `sigterm`. Results append to `$PERF_DIR/results.jsonl`. |
| `run-all.sh` | The whole sequence below on a fresh build (build, migrate, seed, load steps, WebSocket, Postgres restart/outage, dead peer, SIGTERM): `~/.cache/novacron-pr/heavy scripts/perf/run-all.sh run2` (add `SOAK_MINUTES=15` for a soak). |

Defaults (override with the environment variables named in each script):
temp dir `PERF_DIR=/tmp/nc-pr-perf`, API `127.0.0.1:18196`, metrics
`127.0.0.1:18197`, Postgres container `nc-pr-perf-pg` on `127.0.0.1:15446`.

## Setup

```bash
export PATH=$HOME/go/bin:/snap/go/current/bin:$PATH
mkdir -p /tmp/nc-pr-perf/bin
GOBIN=/tmp/nc-pr-perf/bin go install github.com/tsenart/vegeta/v12@latest

docker run -d --name nc-pr-perf-pg -e POSTGRES_PASSWORD=postgres \
  -p 127.0.0.1:15446:5432 public.ecr.aws/docker/library/postgres:17-alpine \
  -c shared_preload_libraries=pg_stat_statements -c max_connections=200
export DB_URL='postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable'
(cd database && bash ./scripts/migrate.sh up)
scripts/perf/seed.sh                      # or: scripts/perf/seed.sh VMS=100000 EVENTS=2000000 OFFERS=5000 ORDERS=20000

scripts/perf/server.sh build
scripts/perf/server.sh start              # extra server env passes through, e.g. DB_MAX_CONNECTIONS=50
python3 scripts/perf/perfdrill.py tokens  # logs in 200 operators + 20 admins; run again after every re-seed
```

The server runs with `NOVACRON_TRUSTED_PROXIES=127.0.0.1/32` and every drill
login carries its own `X-Forwarded-For`, the way clients arrive through a
reverse proxy; without that the per-IP login limiter (10 per 5 minutes)
answers 429 to all but the first ten logins. Authenticated traffic rotates
over 200 user tokens, so the per-user API limiter (50 req/s, burst 200) is
not what is measured.

On a shared host, wrap each heavy drill in the machine-wide gate
(`~/.cache/novacron-pr/heavy`); nested gate calls inside `perfdrill.py` then
run directly.

## Load steps (50, 200, 500 req/s for 60 s per endpoint)

```bash
psql "$DB_URL" -c 'SELECT pg_stat_statements_reset()'
~/.cache/novacron-pr/heavy python3 scripts/perf/perfdrill.py load --tag run1
python3 scripts/perf/perfdrill.py report --tag run1        # markdown table
```

Endpoints: `login` (viewers 201..280, distinct client address per request),
`health`, `vms` (operator, org-scoped), `vms_admin` (all rows), `cluster_nodes`,
`billing_usage`, `billing_invoices`, `marketplace_offers`, `monitoring_alerts`,
`create_offer` (POST `/api/marketplace/offers`, the write path; run it last:
it leaves up to 45k draft offers behind, re-seed afterwards). Select a subset
with `--endpoints`, other rates with `--rates`, a shorter step with
`--duration`.

## Queries

```bash
psql "$DB_URL" -c "SELECT calls, round(total_exec_time) total_ms, round(mean_exec_time::numeric,3) mean_ms, rows, left(regexp_replace(query,'\s+',' ','g'),140) q
  FROM pg_stat_statements WHERE dbid=(SELECT oid FROM pg_database WHERE datname=current_database())
  ORDER BY total_exec_time DESC LIMIT 20"
```

Then `EXPLAIN (ANALYZE, BUFFERS)` each statement with a real organization id
(the PerfDrills evidence file lists the exact statements). For plans at larger
volume, seed a second database:

```bash
psql "$DB_URL" -c 'CREATE DATABASE perfscale'
(cd database && DB_URL=${DB_URL/\/postgres?/\/perfscale?} bash ./scripts/migrate.sh up)
DB_URL=${DB_URL/\/postgres?/\/perfscale?} scripts/perf/seed.sh VMS=100000 EVENTS=2000000 OFFERS=5000 ORDERS=20000
```

## Soak and WebSocket

```bash
~/.cache/novacron-pr/heavy python3 scripts/perf/perfdrill.py soak --minutes 15 --rate 100
python3 scripts/perf/perfdrill.py ws --count 500 --path /api/ws/alerts
python3 scripts/perf/perfdrill.py ws --count 500 --path /api/ws/metrics
```

`soak` records server figures before, during (first and last minute) and 20 s
after the run; `ws` opens the connections from 20 threads, holds them 10 s,
closes them with a close frame and samples `go_goroutines` for 15 s.

## Resilience under load

```bash
python3 scripts/perf/perfdrill.py pg-restart --rate 100     # docker restart of the Postgres container 20 s into a 60 s mixed run
python3 scripts/perf/perfdrill.py sigterm --rate 100        # SIGTERM to the server 8 s into a 20 s mixed run
scripts/perf/server.sh start                                # sigterm leaves the server stopped
```

`pg-restart` prints the per-second error timeline and checks a request after
the run without restarting the server. `sigterm` counts requests that were in
flight at the signal and how they ended, and what happened to requests sent
while the server drained.

## Dead peer

`GET /api/cluster/nodes` and `GET /api/marketplace/offers` ask every migration
peer for its capacity on each request. To measure a peer that does not answer:

```bash
scripts/perf/server.sh stop
NOVACRON_PEERS=deadpeer=192.0.2.1:18196 scripts/perf/server.sh start
python3 scripts/perf/perfdrill.py load --tag deadpeer --endpoints cluster_nodes marketplace_offers --rates 50 --duration 30
```

## Cleanup

```bash
scripts/perf/server.sh stop
docker rm -f nc-pr-perf-pg
rm -rf /tmp/nc-pr-perf
```
