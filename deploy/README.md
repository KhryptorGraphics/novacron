# Deploying NovaCron on real hardware

This directory is the operator surface: two systemd units, the install, join,
rollback, backup and restore scripts, a logrotate snippet and the soak canary.
Everything here assumes Debian/Ubuntu (apt names) on a host you control with
sudo. The procedures below were executed end to end on two Ubuntu 24.04 nodes
(systemd as PID 1, KVM guests, bubblewrap work units, TLS between the nodes):
see `docs/evidence/prod-readiness-2026-12-05/DeployArtifacts.txt`.

Both units run the **same binary** — `./backend/cmd/api-server` — because that
binary serves both roles in this repo: it is the HTTP API *and* the fabric peer
(join/heartbeat, compute jobs, transfers, VM migration). The units differ in the
role they configure:

| Unit | Role | Port | Use |
|---|---|---|---|
| `novacron-api-server.service` | control plane | 8090 | API/UI + fabric seed; accepts joins |
| `novacron-fabric-peer.service` | compute node | 9000 | joins a seed, runs jobs and VMs |

Run **one role per host**.

## 1. What you must provision

```bash
sudo apt-get install -y --no-install-recommends postgresql postgresql-client \
     qemu-system-x86 qemu-utils socat iproute2 openssl curl bubblewrap ca-certificates
# arm64: qemu-system-arm instead of qemu-system-x86
```

| Requirement | Where | Notes |
|---|---|---|
| postgres >= 13 | one per NODE (required) | Migrations create the schema and the `uuid-ossp`/`pgcrypto` extensions themselves. Each node has its own database: `vms.node_id` records the owning node and the boot reconcile only repairs rows this node owns, so a shared database would let one node's restart touch another's guests. |
| DB role + database | e.g. `sudo -u postgres psql -c "CREATE ROLE novacron LOGIN PASSWORD '...'" -c "CREATE DATABASE novacron OWNER novacron"` | `install-node.sh --create-db` can create the database, never the role. |
| `qemu-system-<arch>` + `qemu-img` | every node that runs VMs | Guests are launched directly; `qemu-system-aarch64` on arm64, `-x86_64` on x86_64. |
| `/dev/kvm` | nodes that run VMs | Device access, not a capability: the units add the `kvm` group (`SupplementaryGroups=kvm`) and allow the device (`DeviceAllow=/dev/kvm`). Without it guests fall back to TCG (very slow) and the install warns. |
| `psql` client | every node | migrations check, `backup-db.sh`, `restore-db.sh`. |
| `socat`, `tc` (`iproute2`), `curl`, `openssl` | every node | `openssl` generates secrets and the cluster's TLS certificates; `curl` carries health and join requests; `tc`/`socat` are what the acceptance harness shapes and routes with. |
| `bubblewrap` (`/usr/bin/bwrap`) | every node | Both units set `NOVACRON_PROCESS_SANDBOX=bwrap`, so fabric jobs and work units start under bubblewrap; without `/usr/bin/bwrap` their start fails with `process sandbox unavailable`. Needs unprivileged user namespaces; nothing in the units restricts them. Check with `sudo -u novacron bwrap --unshare-all --ro-bind / / true`. Where `kernel.apparmor_restrict_unprivileged_userns=1` (Ubuntu 23.10+) makes that fail, bwrap needs an AppArmor profile granting `userns` (the optional `apparmor/novacron-api` grants it to the server's bwrap) or the sysctl set to 0. The drill host had AppArmor disabled, so this case is not verified here. |
| Go >= 1.26 | build host only | Ubuntu 24.04's `golang-go` is 1.22, too old for this module. Build the two binaries anywhere with `CGO_ENABLED=0` (static, so they run on any glibc) and pass them with `--binary`/`--migrator`, or install Go from go.dev on the node and let `install-node.sh` build them. |

```bash
# on the build host, from the repo root
CGO_ENABLED=0 go build -o out/api-server ./backend/cmd/api-server
(cd database && CGO_ENABLED=0 go build -o ../out/novacron-migrate .)
```

No libvirt, no docker, no redis, no external `migrate` CLI are required.

## 2. Paths, ports, configuration

| Path | Contents |
|---|---|
| `/opt/novacron/bin/api-server` | the service binary (path matches `apparmor/novacron-api`) |
| `/opt/novacron/bin/novacron-migrate` | migrator built from `./database`, migrations embedded |
| `/opt/novacron/bin/*.previous`, `schema-version.previous` | what the last upgrade replaced, for `rollback-node.sh` |
| `/opt/novacron/deploy/` | copy of this directory and of `apparmor/` |
| `/etc/novacron/` | `0750 root:novacron`: the service may enter it to read its TLS files, nothing else |
| `/etc/novacron/novacron.env` | **all** service environment, `0600 root:root` (systemd reads it as root): `DB_URL`, `AUTH_SECRET`, `NOVACRON_MIGRATION_SECRET`, TLS settings |
| `/etc/novacron/migration.secret` | the fabric shared secret alone (`0600 root:root`), so it can be copied to the next node |
| `/etc/novacron/tls/` | `ca.pem` (cluster CA, `0644`), `ca.key` (first node only, `0600 root`), `node.pem` (`0644`), `node.key` (`0600 novacron`) |
| `/etc/novacron/admin.password` | first admin's password when installed with `--admin-email` (`0600 novacron`); delete it after the first login |
| `/var/lib/novacron` (`STORAGE_PATH`) | `vms/<id>/` (disk.qcow2, config.json, qemu.pid, console.log, QMP socket), `vms/fabric/` (work-unit artifacts and checkpoints), `volumes/`, `backups/` (VM disk backups, `NOVACRON_BACKUP_PATH` moves it) — the only node-local state that is not in postgres. `0750 novacron`, files `0640` (`UMask=0027`). |
| `/var/log/novacron` | used only when `LOG_OUTPUT` names a file (see section 13); by default logs go to journald |
| `/var/backups/novacron` | `backup-db.sh` dumps, `0700 root`, files `0600` |

`STORAGE_PATH` or `NOVACRON_BACKUP_PATH` outside `/var/lib/novacron` needs a
drop-in, because `ProtectSystem=strict` makes everything else read-only:
`sudo systemctl edit novacron-api-server` → `[Service]` →
`ReadWritePaths=/srv/novacron`.

Recognised environment (the env file wins over the unit's `Environment=`
defaults): `DB_URL`, `AUTH_SECRET`, `NOVACRON_MIGRATION_SECRET` (at least 32
characters; the server refuses to start with a shorter one),
`NOVACRON_NODE_ID`, `NOVACRON_JOIN_ADDR`, `NOVACRON_JOIN_PEERS`, `API_PORT`,
`STORAGE_PATH`, `LOG_LEVEL`, `LOG_FORMAT`, `LOG_OUTPUT`, `SHUTDOWN_TIMEOUT`
(drain grace, default `30s`; the units' `TimeoutStopSec=45` must stay above
it), the TLS variables below, `NOVACRON_METRICS_ADDR` (section 5),
`NOVACRON_ALLOW_REGISTRATION` (self-service sign-up, default off),
`NOVACRON_BOOTSTRAP_ADMIN_EMAIL` / `NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE`
(first admin, created at start-up only while no admin account exists), the
usage-metering rate card (`NOVACRON_RATE_PER_VCPU_HOUR`,
`NOVACRON_RATE_PER_GB_EGRESS`, `NOVACRON_RATE_PER_JOB_SECOND`,
`NOVACRON_RATE_PER_MIGRATION` — default `0` records usage without pricing it),
`NOVACRON_VCPU_METER_INTERVAL` (default `60s`, minimum `10s`),
`NOVACRON_PROCESS_SANDBOX` (`bwrap` in both units; `none` runs jobs
unsandboxed), the process-VM limits `NOVACRON_PROCESS_MEMORY_LIMIT_MB`,
`NOVACRON_PROCESS_PIDS_LIMIT`, `NOVACRON_PROCESS_CPU_LIMIT` (cores) and
`NOVACRON_PROCESS_LIMIT_MODE` (`auto` | `cgroup` | `watchdog`; section 5),
`NOVACRON_BACKUP_PATH`, `NOVACRON_BACKUP_TRANSFER_TIMEOUT` (budget for one
cross-node backup restore stream, default `30m`),
`NOVACRON_MIGRATION_PORT_RANGE` (default `49152-49215`), `STRIPE_SECRET_KEY` /
`STRIPE_WEBHOOK_SECRET` (optional Stripe payment links for invoices),
`NOVACRON_MARKETPLACE_TAKE_RATE` (default `0.12`), `NOVACRON_ALERT_CPU_PCT` /
`_MEM_PCT` / `_DISK_PCT` (host alert thresholds, default `90`) with
`NOVACRON_ALERT_WEBHOOK_URL`, and `NOVACRON_TRUSTED_PROXIES` (comma-separated
IPs/CIDRs whose `X-Forwarded-For` the login rate limiter trusts; unset = fail
closed). Set it to `127.0.0.1/32,::1/128` when a local nginx fronts the unit —
otherwise every request carries nginx's address and the whole node shares one
login-limiter bucket.

`AUTH_SECRET` is per node (it signs that node's sessions). Only
`NOVACRON_MIGRATION_SECRET` must be identical across the fabric; it is checked
in constant time by every `/internal/*` handler, and an empty value makes the
node refuse all peer RPCs (fail closed). `NOVACRON_NODE_ID` must be unique per
host and must not be `local` (the api-server's unconfigured default, which
collides in every peer map).

### TLS (on by default)

The shared secret travels in an `X-Migration-Secret` header on every
`/internal/*` call, so a plain-HTTP fabric hands it to anyone on the path.
`install-node.sh` therefore makes every node TLS unless you pass `--no-tls`:

- the **first** node creates a cluster CA (`/etc/novacron/tls/ca.pem` +
  `ca.key`, P-256, 10 years);
- **every** node generates its own key and a CA-signed certificate (825 days)
  for its node id, `localhost`, `127.0.0.1`, `::1`, the host of its
  `NOVACRON_JOIN_ADDR`, and any `--tls-san` names;
- the env file gets `TLS_ENABLED=true`, `TLS_CERT_FILE`, `TLS_KEY_FILE`,
  `NOVACRON_PEER_SCHEME=https` and `NOVACRON_PEER_CA_FILE=/etc/novacron/tls/ca.pem`.

With `TLS_ENABLED=true` the API listener serves only HTTPS (a plain request
gets `400`), and the server refuses to start when either file is empty. With
`NOVACRON_PEER_CA_FILE` set only that bundle is trusted for peer calls; an
unreadable file makes every peer TLS call fail rather than fall back.
`join-cluster.sh` reads the same two variables. QEMU migration and NBD streams
on `NOVACRON_MIGRATION_PORT_RANGE` are **not** encrypted by these settings:
keep that range on a private network or a WireGuard link (`deploy/p2pnet`).

Clients then use `https://` and `--cacert /etc/novacron/tls/ca.pem` (or put
`ca.pem` into the client's trust store). To put a publicly trusted certificate
in front for users, terminate it in a reverse proxy and keep the cluster CA for
peer traffic.

- **Renew a node certificate:** on a node that holds `ca.key` (the first node),
  `sudo rm /etc/novacron/tls/node.{pem,key} && sudo deploy/scripts/install-node.sh --skip-build`;
  on any other node the same plus `--tls-ca-dir <copy of ca.pem and ca.key>`.
- **Switch an existing plain-HTTP fabric to TLS:** run
  `install-node.sh --skip-build --enable-tls` on the first node, then with
  `--tls-ca-dir` on every other node. Peers cannot talk while some nodes are
  switched and others are not.
- **Lab without TLS:** `--no-tls` at first install. The secret then crosses the
  network in clear text. A node started with `ENVIRONMENT=production` refuses
  this (any of `NOVACRON_MIGRATION_SECRET`, `NOVACRON_NODE_SECRETS`,
  `NOVACRON_JOIN_PEERS`, `NOVACRON_PEERS` or `NOVACRON_JOIN_ADDR` set while
  `NOVACRON_PEER_SCHEME` is not `https`) unless `NOVACRON_ALLOW_INSECURE_PEERS=1`
  is set, which it then logs as a warning at every start.

### Firewall

| Port | Who must reach it | Why |
|---|---|---|
| API port (8090 control, 9000 compute; `API_PORT`) TCP | users (control node), every other node | REST, WebSocket (same listener; there is no separate WebSocket port), all peer RPCs |
| `NOVACRON_MIGRATION_PORT_RANGE` (49152-49215) TCP | the other nodes | incoming QEMU live migration and block-migration NBD exports; not encrypted |
| `NOVACRON_METRICS_ADDR` (e.g. 9464) TCP | your Prometheus only | unauthenticated `/metrics`; bind it to loopback or a monitoring network |
| 5432 TCP | nobody (local postgres) | each node's postgres serves only its own api-server |
| 5900-5999 TCP | nobody | QEMU VNC consoles. Builds from 6196a576 and earlier bind them to 0.0.0.0 **without a password**; later builds bind 127.0.0.1. Block the range either way and reach a console with an SSH tunnel. |
| p2pnet (optional) | see `deploy/p2pnet/README.md` | WireGuard 51820/51821 UDP and the plane-2 services |

Nothing else listens. Guests use QEMU user-mode networking (no host bridge, no
tap device) unless a catalog network says otherwise.

**Billing runs on one node.** Each node meters into its own database, so
generate invoices on one node, normally the control-plane node: `POST
/api/billing/invoices/generate` (admin JWT) first pulls every peer's usage over
`/internal/billing/usage` and then invoices it; `POST
/api/billing/usage/collect` pulls without invoicing. A peer that fails is
reported in the reply and does not stop the others; imports are idempotent, so
re-running either route is safe. For Stripe, point the webhook at `POST
/webhooks/stripe` on that same node.

## 3. Install a control-plane node

```bash
# the database URL, kept out of `ps` and shell history
sudo install -m 0600 /dev/null /root/db-url
sudo sh -c "echo 'postgresql://novacron:<password>@127.0.0.1:5432/novacron?sslmode=disable' > /root/db-url"

sudo deploy/scripts/install-node.sh --role control --node-id node1 \
     --db-url-file /root/db-url --admin-email ops@example.com \
     --binary out/api-server --migrator out/novacron-migrate
sudo rm /root/db-url
```

The script refuses to run as a non-root user, verifies `psql`, `qemu-system-*`,
`qemu-img`, `socat`, `tc`, `openssl`, `curl`, `bwrap` (and `go` when building)
with a per-binary install command in the error, then:

1. creates the `novacron` system user (in group `kvm`, created if udev has not)
   and `/opt/novacron`, `/var/lib/novacron/{vms,volumes}`, `/var/log/novacron`;
2. generates `/etc/novacron/migration.secret` and `/etc/novacron/novacron.env`
   (32-byte hex secrets via `openssl rand`), mode `0600 root:root`;
3. creates the cluster CA and this node's certificate (section 2, TLS);
4. installs both binaries (keeping replaced ones as `*.previous`);
5. applies migrations with the repo's own migrator and prints the schema
   version;
6. installs both units and `/etc/logrotate.d/novacron`, then enables and starts
   the role's unit;
7. polls `https://127.0.0.1:<port>/health` for 30s and dumps the last 20 journal
   lines if it never returns 200.

No secret is ever on a command line: psql gets the database password through
`PGPASSWORD`, the migrator gets `DB_URL` in its environment, and the join
signature is computed in bash (`deploy/scripts/lib-secrets.sh`). `--db-url
URL` still works but is visible in `ps` while the script runs.

`--admin-email` makes the api-server create that admin account at its first
start (only while no admin exists; later starts log `bootstrap admin skipped`).
The password is in `/etc/novacron/admin.password`: `sudo cat` it, log in, change
it, delete the file. Self-registration (`NOVACRON_ALLOW_REGISTRATION=true`)
only ever creates viewers, never an admin.

Re-running the script is safe: an existing env file is reused (`--force-env`
rotates the secrets — that invalidates sessions and requires re-distributing
`migration.secret`), existing certificates are kept, and migrations are
version-tracked.

Useful flags: `--role compute`, `--node-id`, `--join-addr HOST:PORT`,
`--join-peers`, `--api-port`, `--storage-path`, `--tls-san`, `--skip-build`,
`--no-start`; `--help` lists all of them.

## 4. Join a compute node to the fabric

The join protocol is HMAC-signed and fails closed: `POST
/internal/cluster/join` with `X-Join-Signature = HMAC-SHA256(secret,
"node_id|addr|ts")`, `|now-ts| < 60s`, and the seed then calls the joiner back
at its advertised addr (`/internal/cluster/capacity`, same secret) — an
unreachable or secret-less node is rejected, so a bogus address cannot poison
the peer map.

```bash
# 1. on the first node: hand over the fabric secret and the cluster CA
sudo tar -C /etc/novacron -cf /root/fabric.tar migration.secret tls/ca.pem tls/ca.key
# copy fabric.tar to the new node over a channel you trust (scp), then delete it here

# 2. on the new node
sudo install -d -m 0700 /root/fabric && sudo tar -C /root/fabric -xf /root/fabric.tar \
  && sudo mv /root/fabric/tls/* /root/fabric/
sudo deploy/scripts/install-node.sh --role compute --node-id node2 \
     --db-url-file /root/db-url --binary out/api-server --migrator out/novacron-migrate \
     --fabric-secret /root/fabric/migration.secret --tls-ca-dir /root/fabric
sudo deploy/scripts/join-cluster.sh --seed 10.0.0.1:8090
sudo rm -rf /root/fabric /root/fabric.tar /root/db-url
```

The new node signs its own certificate with the copied CA key and keeps only
`ca.pem`; once the copy is deleted, `ca.key` exists on the first node alone.

`join-cluster.sh` refuses when the node id is `local`, when the secret file and
the env file disagree (an otherwise baffling signature error), or when no seed
accepted the join. On success it writes `NOVACRON_JOIN_PEERS` into the env file
and restarts the unit, so the node rejoins by itself at boot — the in-process
join is what persists the seed in the node's own `cluster_peers` table.
`--dry-run` prints the payload and signature without sending anything;
`--no-restart` plus `--env-file` runs unprivileged.

Check from the control node: `GET /api/cluster/nodes` (admin or operator JWT)
lists the new node with `reachable:true` and, within one heartbeat (~30s), a
`link` with RTT and throughput.

## 5. Health, monitoring, work units

| Probe | Auth | Meaning |
|---|---|---|
| `GET /health` | none | `200` + `status:"healthy"` when the database answered within 2s and `STORAGE_PATH` exists; `503` + `status:"unhealthy"` with the error in `checks.database` when the DB ping fails. A missing `STORAGE_PATH` only warns (`checks.storage`). |
| `GET /livez` | none | the process is serving (builds after 6196a576) |
| `GET /readyz` | none | `503` while starting, while draining on shutdown, or when the database ping fails; use it for load balancers (builds after 6196a576) |
| `GET /metrics` on `NOVACRON_METRICS_ADDR` | none, separate listener | Prometheus: `novacron_http_requests_total{method,route,status_class}`, DB pool, Go runtime and WebSocket counters. Unset = not served. |
| `GET /api/cluster/nodes`, `/api/cluster/links` | operator JWT | per-peer `reachable`, capacity, RTT and directional throughput with measurement age (`stale`) |

```bash
curl -sS --cacert /etc/novacron/tls/ca.pem https://127.0.0.1:8090/health
# {"checks":{"database":"ok","storage":"ok"},"service":"novacron-api","status":"healthy",...}
```

What to alert on: `/health` or `/readyz` not 200 for a minute; a peer with
`reachable:false` or a `stale` link; `systemctl show -p NRestarts` growing (the
units restart on failure, at most 5 times in 5 minutes before systemd gives up);
the host alerts the server publishes itself (CPU, memory, disk above
`NOVACRON_ALERT_*_PCT`, optionally POSTed to `NOVACRON_ALERT_WEBHOOK_URL`);
postgres disk usage; `/var/lib/novacron` free space; certificate expiry
(`openssl x509 -enddate -noout -in /etc/novacron/tls/node.pem`).

**Fabric work units** (admin JWT) run the workload as a **native process in
the api-server's account**. Under the units it runs inside bubblewrap
(`NOVACRON_PROCESS_SANDBOX=bwrap`): no network, a cleared environment,
read-only `/usr` and the work unit's artifact directory, its checkpoint
directory writable, and a private work directory (verified: a unit's
`/dev/tcp` connect fails with `Network is unreachable`, and `DB_URL`,
`AUTH_SECRET`, `NOVACRON_MIGRATION_SECRET` are empty inside). Resource limits:
the units set `Delegate=yes`, so the server moves itself into
`<unit cgroup>/novacron-server` and runs each process VM in
`<unit cgroup>/novacron-vm-<id>` with `memory.max`, `cpu.max` and `pids.max`;
without a delegated cgroup a watchdog enforces memory and process count only.
Defaults come from `NOVACRON_PROCESS_MEMORY_LIMIT_MB`,
`NOVACRON_PROCESS_PIDS_LIMIT`, `NOVACRON_PROCESS_CPU_LIMIT`; a work unit's own
`limits` override them; `NOVACRON_PROCESS_LIMIT_MODE=cgroup` refuses to start
process VMs without the cgroup. `docker-compose.yml` sets
`NOVACRON_PROCESS_SANDBOX=none` because its hardened container cannot create
namespaces. The caller must send the `X-NovaCron-Trusted-Operator` header to
opt in explicitly. The header is an intent marker, not an authorization
control: the admin JWT is what authorizes the call.

```bash
# 1. Store an input; the response's sha256 is its cache address.
curl -sS -X POST "$API/api/compute/work-units/artifacts" \
  -H "Authorization: Bearer $TOKEN" -H "X-NovaCron-Trusted-Operator: 1" \
  --data-binary @input.tar
# {"sha256":"<64 hex>","size_bytes":1234,"cached":false}

# 2. Submit. The unit is placed, inputs are staged only where missing, and the
#    runner gets NOVACRON_ARTIFACT_DIR / _ARTIFACTS / _CHECKPOINT_PATH /
#    _ATTEMPT_FILE / _WORK_UNIT_ID. `attempt_limit` caps retries.
curl -sS -X POST "$API/api/compute/work-units" -H "Authorization: Bearer $TOKEN" \
  -H "X-NovaCron-Trusted-Operator: 1" \
  -H 'Content-Type: application/json' -d '{
    "command":"/usr/local/bin/my-job","artifact_hashes":["<64 hex>"],"attempt_limit":3}'

# 3. Inspect (driver-truth status, attempts, checkpoint availability), then retry.
curl -sS "$API/api/compute/work-units/<id>" -H "Authorization: Bearer $TOKEN"
curl -sS -X POST "$API/api/compute/work-units/<id>/retry" -H "Authorization: Bearer $TOKEN" \
  -H "X-NovaCron-Trusted-Operator: 1"
```

A retry restarts the same VM with the same checkpoint path and an advanced
attempt number (read it from `$NOVACRON_ATTEMPT_FILE`), so the workload resumes
where it stopped.

Each node keeps inputs in a content-addressed cache under
`$STORAGE_PATH/vms/fabric/artifacts`. It is bounded by
`NOVACRON_WORK_UNIT_CACHE_BYTES` (default 10 GiB): after an upload the oldest
artifacts are evicted, but never one that a work-unit row still references, and
never one younger than 10 minutes (it may be an upload whose submit is in
flight). Submission and retry are admin-only.

## 6. Backups and restore

```bash
sudo deploy/scripts/backup-db.sh                     # -> /var/backups/novacron/<db>-<stamp>.dump (+.sha256, +.meta)
sudo deploy/scripts/backup-db.sh --keep 14 --out /srv/backups

sudo systemctl stop novacron-api-server
sudo deploy/scripts/restore-db.sh --from /var/backups/novacron/novacron-20260922T101500Z.dump --force
sudo systemctl start novacron-api-server
```

Both scripts read `DB_URL` from `--db-url`, `$DB_URL`, or the env file (in that
order), so they always target the database the units use, and pass its password
to the postgres tools through `PGPASSWORD`. `backup-db.sh` writes pg_dump's
custom format (checksummed, and re-read with `pg_restore --list` to prove it is
restorable) and records the golang-migrate schema version in the `.meta` file;
dumps hold password hashes and tokens, so the directory is `0700` and every
file `0600`. `restore-db.sh` verifies the checksum, refuses to run while a
NovaCron unit is active or while the target database still has tables (unless
`--force`, which drops and recreates the dumped objects), and restores in a
single transaction so a failure leaves the previous state intact. Copy dumps
off the host (they are only as durable as the disk they are on); a nightly
`systemd` timer or cron entry running `backup-db.sh --keep 14` is enough for
one node.

**VM disks are not in that backup.** `backup-db.sh` covers the node's database
only. A KVM guest's disk is backed up through the API: `POST
/api/vms/{id}/backups` (operator JWT) pauses the guest, copies its disk with
`qemu-img convert` into `<STORAGE_PATH>/backups` (or `NOVACRON_BACKUP_PATH`),
resumes it and records the size and SHA-256; `POST /api/backups/{id}/restore`
creates a new VM from the file on the node that holds it, or on another node
(`node_id`), which streams the file from the holder within
`NOVACRON_BACKUP_TRANSFER_TIMEOUT`. A backup still running when the api-server
restarts is marked `failed`. These copies stay on the node's own disk: to
survive a disk failure, copy them off the host or use host snapshots
(LVM/ZFS). Nothing in this repo replicates guest disks.

## 7. Node-loss drill

This procedure is executable: `deploy/scripts/node-loss-drill.sh` runs it
against a real two-node fabric and writes the transcript to a report file.

```bash
deploy/scripts/node-loss-drill.sh --report docs/evidence/node-loss-drill-$(date -u +%F).txt
```

The drill is implemented as an env-gated section of the acceptance harness
(`FABRIC_DRILL=1`) rather than a standalone fabric of its own, because it needs
a LIVE two-node fabric and the harness's cleanup kills the node processes even
under `FABRIC_KEEP=1`. The wrapper sets the flag and tees the transcript. The
last run is committed at `docs/evidence/node-loss-drill-2026-10-29.txt`
(`pass=20 fail=0 skip=0`).

It asserts the behaviour documented below, including the parts that are
deliberately not automatic.

There is **no automatic failover of a guest today**. What actually happens when
a node dies with a VM on it:

1. **Detection.** The dead node's heartbeat stops; within ~30s the surviving
   nodes report it `reachable:false` in `GET /api/cluster/nodes` and its
   `link.measured_at` goes stale. Its postgres rows do not change.
2. **Control-plane state.** The VM row still says `state='running'`,
   `node_id='<dead node>'`, and the disk it depends on
   (`/var/lib/novacron/vms/<id>/disk.qcow2`) is on the dead host. No other node
   rewrites that row when a peer disappears.
3. **Why you cannot just migrate it.** A migration is driven by the source
   node (`/vms/{id}/migrate` on the source; the destination only accepts an
   `-incoming` connection). No source qemu, no migration.
4. **If the host comes back.** On start, the api-server reconciles its own rows
   against its own pidfiles: a row marked `running` with no live qemu becomes
   `stopped`, a live qemu is re-adopted into the manager (so stop/delete still
   reach it), and a migration destination whose registration goroutine died
   before it wrote a row is registered from its `config.json`. That is
   reconcile-on-restart (commit `bebc0071`), not HA: it repairs bookkeeping,
   it never restarts a guest somewhere else.
5. **If the host does not come back.** The guest is gone unless you snapshotted
   its disks. Operator actions: restore the control-plane database onto the
   surviving cluster from a `backup-db.sh` dump if the database itself was lost;
   restore the disk image from your host-level snapshot onto a live node, create
   the VM there with the same disk; clear the stale row from any node with
   `DELETE /api/vms/{id}` (the delete path only stops/deletes a VM the *local*
   manager knows, so it cannot reach the dead host's disks).
6. **What we do not have:** no fencing/quorum, no replicated guest storage, no
   automatic restart of guests on a peer, no cross-node disk checksums. Treat a
   node with running guests as a single point of failure and size the blast
   radius accordingly.

## 8. Soak test (canary)

`scripts/fabric/two-node-fabric-test.sh` is the end-to-end proof: two real
api-servers (one inside a network namespace behind a `tc`-shaped veth), real
postgres, real qemu, a signed join, then membership, peer-job, admission-queue,
cross-node migration and usage-metering assertions against live traffic. One
green run proves a commit works once; the canary reruns it, because the fabric's
real failure modes (heartbeat races, admission-queue state, migration reconcile
across a restart) are the kind that pass by luck.

```bash
sudo deploy/scripts/soak-test.sh              # default: 2 consecutive clean runs, 14+ assertions
sudo deploy/scripts/soak-test.sh --iterations 5 --consecutive 3 --min-pass 14
```

Each iteration runs the harness with `FABRIC_REQUIRE_ALL=1` (a skipped
assertion counts as a failure) and `FABRIC_KEEP=1` (nodes, netns, veth pair and
databases stay up for inspection), shifting `FABRIC_PORT_A/B` per iteration so
preserved nodes do not collide. Per-iteration logs land in `/var/log/novacron/soak/`; the leftovers each run
keeps are printed at the end together with the exact commands that remove them
(`ip netns del`, `ip link del veth-fh-<pid>`, `DROP DATABASE`). `--clean` runs
with `FABRIC_KEEP=0` if you would rather leave nothing behind.

**Exit criteria for calling a build soak-clean:**

- every run reports `fail=0` **and** `skip=0` with `--min-pass 14`
  (14 = the assertion count once the migration-shape assertions land; bump
  `--min-pass` as new assertions are added — the number is checked, never
  assumed), and
- **two consecutive clean runs** (`--consecutive 2`), i.e. the canary exits `0`
  only after the fabric has been built, joined, migrated across and torn down
  twice in a row with nothing skipped.

A run that fails the criteria exits `1` and stops the loop immediately, leaving
the failing fabric up — inspect the preserved nodes and the log before cleaning
up. The script exits `2` without starting anything when sudo, postgres, or the
harness itself is missing.

## 9. Hardening: what the units do, and what they deliberately do not

`systemd-analyze security` rates both units `2.9 OK` (it was `5.1 MEDIUM`
before this hardening). Both set `NoNewPrivileges`, `ProtectSystem=strict` with
`ReadWritePaths=/var/lib/novacron /var/log/novacron`, `ProtectHome`,
`PrivateTmp`, `ProtectKernelTunables`, `ProtectKernelModules`,
`ProtectKernelLogs`, `ProtectClock`, `ProtectHostname`, `ProtectProc=invisible`,
`RestrictRealtime`, `RestrictSUIDSGID`, `LockPersonality`, `RemoveIPC`,
`KeyringMode=private`, `UMask=0027`, `SystemCallArchitectures=native`, a
system-call deny list (`~@clock @cpu-emulation @debug @module @obsolete
@raw-io @reboot @swap`), `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
AF_NETLINK`, `DevicePolicy=closed` with `DeviceAllow=/dev/kvm` and `char-pts`,
`CapabilityBoundingSet=CAP_NET_BIND_SERVICE`, `Delegate=yes`,
`LimitNOFILE=65536`, `TasksMax=16384`, `Restart=on-failure` with a start limit
(5 in 300s), `TimeoutStopSec=45`, `KillMode=control-group` and journald
logging. All of it was exercised with a KVM guest and bubblewrap work units
running under the units.

Deliberate omissions, each because a directive that breaks the guests is worse
than no directive:

- **No `MemoryMax`/`CPUQuota`.** `qemu-system-*` runs in this unit's cgroup, so
  any limit sized for the API process throttles or OOM-kills the guests. Cap
  guests through per-VM configuration instead.
- **No `PrivateDevices` and no `MemoryDenyWriteExecute`.** The first hides
  `/dev/kvm` from those children; the second breaks qemu's TCG (no-KVM) JIT.
  PCI passthrough (`NOVACRON_PCI_ALLOWLIST`, not tested on hardware) needs more
  than this unit grants: it runs as `novacron` with `/sys` read-only, so it
  cannot rebind devices. Bind every allowlisted device, and the rest of its
  IOMMU group, to `vfio-pci` before the service starts (for example with
  `driverctl set-override`), let the `kvm` group open `/dev/vfio/*` (a udev
  rule), and add a drop-in with `DeviceAllow=/dev/vfio/vfio rw`,
  `DeviceAllow=char-vfio rw` and `LimitMEMLOCK=infinity` (guest memory is
  pinned).
- **No `RestrictNamespaces` or `PrivateUsers`.** bubblewrap creates user,
  mount, pid, net, ipc, uts and cgroup namespaces for every job.
- **`ProtectControlGroups=no`.** `yes` mounts `/sys/fs/cgroup` read-only,
  which blocks the delegated subtree the process-VM limits use (systemd >= 257
  has `ProtectControlGroups=private`; Ubuntu 24.04 ships 255).
- **No `ProcSubset=pid`, `PrivateNetwork`, `IPAddressDeny`.** Host alerts read
  `/proc/meminfo` and `/proc/stat`; peers, users and migrations need the network.
- **No `ExecReload`.** The server handles `SIGTERM`/`SIGINT` only — a `SIGHUP`
  reload would kill it. Reload means `systemctl restart`.
- **No capability beyond `CAP_NET_BIND_SERVICE`,** which is only there so you
  can move the API below 1024. Guests use qemu's user networking (no tap
  devices), and the netns/veth/tc work belongs to the harness, not the service.
  The filesystem/secrets scan endpoint reads operator-supplied paths as the
  `novacron` user and therefore cannot read files that user cannot read.

**AppArmor (optional, not verified in enforce mode).** `apparmor/novacron-api`
(copied to `/opt/novacron/deploy/apparmor/`) confines
`/opt/novacron/bin/api-server` and gives its children their own profiles:
`qemu-system-*` and `qemu-img` run in `novacron-api//qemu`, `/usr/bin/bwrap` in
`novacron-api//sandbox` (with the `userns` rule Ubuntu 23.10+ requires), and the
cloud-init seed tools in `novacron-api-child`. It compiles with Ubuntu 24.04's
parser (`apparmor_parser -Q -K`), but it has never run against real guests in
enforce mode: the host it was written on has AppArmor disabled. Load it in
complain mode first and watch the denials before enforcing:

```bash
sudo install -m 0644 /opt/novacron/deploy/apparmor/novacron-api /etc/apparmor.d/novacron-api
sudo apparmor_parser -r -W /etc/apparmor.d/novacron-api
sudo aa-complain novacron-api            # apparmor-utils
sudo journalctl -k | grep 'apparmor="ALLOWED"'   # run guests and work units, then fix the profile
sudo aa-enforce novacron-api
sudo systemctl edit novacron-api-server  # [Service] AppArmorProfile=novacron-api
```

The profile assumes `NOVACRON_PROCESS_SANDBOX=bwrap`: unsandboxed process VMs
would exec arbitrary commands, which it denies. systemd refuses to start a unit
whose `AppArmorProfile=` is not loaded, which is why the units do not name it.

## 10. Permissions

`install-node.sh`, `join-cluster.sh` (in its default mode), `rollback-node.sh`,
`backup-db.sh`, `restore-db.sh` and `soak-test.sh` all need **root** — they
write `/etc/novacron` (0600 secrets), `/opt/novacron`, `/var/lib/novacron`,
systemd units, and the harness additionally needs passwordless sudo for
netns/veth/tc. `join-cluster.sh --env-file <file> --no-restart` and
`--dry-run`, plus all `--help` paths, run unprivileged. `systemd-analyze
verify` and `bash -n` need no privileges.

## 11. Upgrade and rollback

```bash
sudo deploy/scripts/backup-db.sh                       # 1. a dump to fall back to
# 2. on every node, the role it already has
sudo deploy/scripts/install-node.sh \
     --binary out/api-server --migrator out/novacron-migrate
```

An upgrade is a re-run of `install-node.sh` with the new binaries (or from the
new checkout without `--binary`). It keeps the env file, certificates and
secrets, keeps the replaced binaries as `api-server.previous` and
`novacron-migrate.previous`, records the schema version they ran on in
`schema-version.previous`, stops the running unit, applies the new migrations,
installs the new unit files and starts the unit again, then checks `/health`.
Upgrade every node; nodes of different releases talk to each other only as long
as the peer RPCs they use did not change.

Rollback, when the new release misbehaves:

```bash
sudo /opt/novacron/deploy/scripts/rollback-node.sh      # asks before acting; --yes skips the question
```

It stops the unit, migrates the schema down to the recorded version **with the
new migrator** (the previous one does not know the newer migrations), swaps the
binaries back (the rolled-back ones become `*.previous`, so re-running
`install-node.sh --skip-build` after re-installing the new binary moves forward
again) and checks `/health`. The down migrations drop what the newer release
added, including its rows (invoices, marketplace data, backup records ...). If
that data matters, restore the pre-upgrade dump instead: stop the unit,
`restore-db.sh --from <dump> --force`, put `api-server.previous` and
`novacron-migrate.previous` back by hand, start the unit.

Releases without TLS support (a93b6477 and earlier; 6196a576 has it) ignore
`TLS_ENABLED`: rolling back to one means removing the TLS
lines from the env file on every node.

## 12. Drain and remove a node

```bash
# on the control node, admin JWT. The request is passed on to node2, which
# drains itself; 409 when node2 cannot be reached.
curl -sS --cacert /etc/novacron/tls/ca.pem -X POST https://127.0.0.1:8090/api/nodes/node2/drain \
     -H "Authorization: Bearer $TOKEN"
# repeat until the answer has BOTH "drain_state":"drained" AND "vm_count":0
curl -sS --cacert /etc/novacron/tls/ca.pem https://127.0.0.1:8090/api/nodes/node2 \
     -H "Authorization: Bearer $TOKEN"

# only then, on the node being removed (this kills any guest still on it)
sudo systemctl disable --now novacron-fabric-peer

# on every remaining node: forget the peer (the secret is read from the file,
# never put on the command line)
curl -sS --cacert /etc/novacron/tls/ca.pem -X POST https://127.0.0.1:8090/internal/cluster/leave \
     -H @<(printf 'X-Migration-Secret: %s\n' "$(sudo cat /etc/novacron/migration.secret)") \
     -H 'Content-Type: application/json' -d '{"node_id":"node2"}'
# {"left":true,"node_id":"node2"}
```

Drain moves the node's running and stopped VMs, through that node's own
transfers (`GET /api/transfers` on `node2`), to peers of the same CPU
architecture. Fabric jobs and work units cannot move: drain waits for the
running ones and ignores finished ones. From the first request on, `node2`
takes no new VMs, jobs or inbound migrations and starts no job. `503` means
that no peer could take any VM: the drain did not start.
`POST /api/nodes/node2/activate` abandons a drain.

- `drain_state` stays `draining`: a job is still running (`jobs_running`), or
  `node2` holds a VM it has not moved. No peer has room for it (it shows as
  `migrating`), it has PCI devices passed through, or its transfer failed (see
  `journalctl -u novacron-fabric-peer` on `node2`) or was lost to a restart.
  Make room on a peer or delete the VM on `node2` if it cannot move, then
  activate and drain again.
- `drained` with `vm_count` above 0: paused or failed VMs, which drain leaves
  in place. Resume or delete them on `node2` and drain again.

VMs on `node2` are managed through its own API (port 9000) and accounts. The
node must be stopped before the `leave` calls, or its heartbeat re-registers
it. Then wipe the host: `/etc/novacron`, `/opt/novacron`, `/var/lib/novacron`,
its database. Job logs, outputs and work-unit checkpoints do not move; copy
what you need first.

## 13. Logs

The units log to journald (`StandardOutput=journal`), tagged `novacron-api`
and `novacron-fabric-peer`:

```bash
journalctl -u novacron-api-server -f
journalctl -u novacron-fabric-peer --since -1h
```

journald rotates by itself; cap it with `SystemMaxUse=` in
`/etc/systemd/journald.conf`. `LOG_OUTPUT=/var/log/novacron/api.log` sends the
structured logger's lines (start-up, shutdown) to that file, `0640 novacron`,
while everything else stays in journald; `install-node.sh` installs
`/etc/logrotate.d/novacron` (`copytruncate`, safe because the file is opened
with `O_APPEND`: lines written after a rotation start at offset 0 of the new
file). The QEMU serial console of each guest is
`/var/lib/novacron/vms/<id>/console.log`.

## 14. Files

| File | Purpose |
|---|---|
| `systemd/novacron-api-server.service` | control-plane unit (8090) |
| `systemd/novacron-fabric-peer.service` | compute-node unit (9000) |
| `scripts/install-node.sh` | install or upgrade a role: prereqs, secrets, TLS, user, dirs, binaries, migrations, units, health |
| `scripts/join-cluster.sh` | signed join to a seed; verifies it took effect; persists `NOVACRON_JOIN_PEERS` |
| `scripts/rollback-node.sh` | undo the last upgrade: down migrations, previous binaries, health |
| `scripts/lib-secrets.sh` | helpers that keep passwords and the fabric secret off command lines |
| `scripts/backup-db.sh` | pg_dump custom-format backup + checksum + schema version |
| `scripts/restore-db.sh` | verified restore with a service-active and non-empty-DB guard |
| `scripts/node-loss-drill.sh` | the section 7 drill |
| `scripts/soak-test.sh` | canary loop around the two-node harness with the exit criteria |
| `logrotate/novacron` | rotation for the optional file log |
| `../apparmor/novacron-api` | optional AppArmor profile (section 9) |
| `p2pnet/` | optional WireGuard/MPTCP plane between nodes (its own README) |
