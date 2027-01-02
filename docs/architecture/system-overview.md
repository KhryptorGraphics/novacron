# NovaCron system architecture

NovaCron manages virtual machines and native compute jobs on Linux hosts. **One
canonical Go `api-server` runs on each fabric node.** It serves user requests,
controls the guests on that host, and asks peers to do work on theirs. The seed
accepts joins; it is not a global database, an elected leader, or a separate
scheduler service. Each node has its own PostgreSQL database and local runtime
files. The fabric coordinates those independent nodes; it does not turn them
into one hypervisor.

This guide follows the source at `9f985f3f` and describes the repository's
runnable paths, not a claim that every integration is deployed. Use the
[canonical contract matrix](../CANONICAL_CONTRACT_MATRIX.md) and
[OpenAPI description](../../backend/api/openapi.yaml) for the current route
surface, [STATUS](../../STATUS.md) for dated verification and limitations, and
the [deployment runbook](../../deploy/README.md) for operator procedures. Older
architecture reports in this directory and in `docs/archive/` do not establish
what the canonical process runs.

## Topology

```mermaid
flowchart LR
    browser[Browser] --> edge[nginx in Compose]
    edge -->|Pages and assets| web[Next.js frontend]
    edge -->|REST, GraphQL, WebSocket| api[Canonical API node A]
    client[CLI or SDK] -->|REST| api
    api -->|SQL| dbA[(Node A PostgreSQL)]
    api -->|Local runtime| hostA[Node A QEMU and native processes]
    api <-->|Node RPC| peer[Canonical API node B]
    peer -->|SQL| dbB[(Node B PostgreSQL)]
    peer -->|Local runtime| hostB[Node B QEMU and native processes]
    hostA -->|QEMU migration and optional NBD| hostB
```

The public nginx front door is the Compose topology; host fabric nodes can run
the API directly on TLS. `/internal/*` is on the Go listener, but
[nginx does not forward it](../../nginx/nginx.conf). The API serves REST,
GraphQL and WebSocket upgrades on `API_PORT` (default `8090`); Prometheus and
optional pprof are on a **separate**, explicitly enabled metrics listener. Guest
state, disk transfers and peer control do not go through the Next.js process.

## From a client to an authenticated request

- **Browser.** The [Next.js App Router layout](../../frontend/src/app/layout.tsx)
  supplies auth, query/cache, theme and presentation-level role state; the
  [Next proxy](../../frontend/src/proxy.ts) supplies a per-request CSP nonce.
  Authenticated data loads in the browser. The
  [origin helper](../../frontend/src/lib/api/origin.ts) derives REST and socket
  URLs from `NEXT_PUBLIC_API_URL`, or uses the browser's origin for deployments
  behind nginx. `NEXT_PUBLIC_WS_URL` is a deprecated override, not a separate
  socket deployment. The [API client](../../frontend/src/lib/api/client.ts)
  reads the current bearer token on requests. Feature hooks such as
  [VM inventory](../../frontend/src/lib/api/hooks/useVMs.ts) use TanStack Query
  for cache and invalidation; other views fetch or poll. Realtime is selective,
  not a replacement for REST. Role-aware controls avoid calls the user cannot
  make, but the API decides authorization.
- **Login and restore.** `POST /api/auth/login` resolves the email or username,
  checks the password and returns a pending TOTP challenge where required.
  `/api/auth/2fa/verify-login` completes it before a normal session is issued.
  [AuthProvider](../../frontend/src/hooks/useAuth.tsx) uses the
  [auth service](../../frontend/src/lib/auth.ts) to keep access and refresh
  tokens in browser local storage, restore the session through `/api/auth/me`
  and refresh if needed. The local fabric is the admitted cluster in the
  canonical API, not a federated sign-on service. Password is the advertised
  provider; account recovery and email verification delivery require SMTP.
- **Request authority.** [Session middleware](../../backend/cmd/api-server/auth_session.go#L156)
  checks the access JWT, active user and whether account changes invalidated
  the token. Current access tokens carry a session ID (`sid`); a missing,
  expired or revoked *session row* invalidates those tokens. Older tokens
  without `sid` skip only that session-row check on ordinary protected routes.
  Refresh tokens are opaque and stored as hashes; refresh rotates the current
  token atomically and reuse of the immediately previous token revokes the
  session. Login limits use the client IP determined from the actual proxy
  trust configuration (`NOVACRON_TRUSTED_PROXIES`).
- **CLI and SDKs.** The [Cobra CLI](../../cli/internal/commands/root.go)
  addresses a named API origin, persists a per-cluster session and renews an
  expired access token before commands that need it. The
  [Go SDK](../../sdk/go/novacron), [Python SDK](../../sdk/python/novacron) and
  [TypeScript SDK](../../sdk/typescript/src/index.ts) are clients of the same
  REST contracts, not agents or drivers. Go and Python include VM lifecycle
  and backups; TypeScript exposes fabric/billing and marketplace clients. The
  client name `novacron` is not the separate Go node-agent binary of the same
  name.

The [router](../../backend/cmd/api-server/main.go#L314) separates public
login/probes, user routes, signed messages (join and Stripe webhook), and
node RPC. `/api/v1` is the canonical VM, network, backup and monitoring prefix;
`/api` also carries fabric, billing, marketplace, account and admin surfaces
and compatibility aliases. [HTTP middleware](../../backend/cmd/api-server/server_middleware.go#L446)
handles request IDs, logging, metrics, CORS and limits; route gates handle
identity, roles and organization scope. Operator or higher can mutate VMs;
admin endpoints require admin or super-admin. Tenant isolation is implemented
in application queries/checks, not Postgres row-level security. A tenant sees
its own rows; another org's resource is normally indistinguishable from a
missing one. Admins can act across organizations. The RBAC catalog is stored
in Postgres; assigning custom permission records does not change the named
role gates on canonical routes.

## Process lifecycle and ownership

[`run`](../../backend/cmd/api-server/main.go#L82) validates environment config,
opens the database and checks `schema_migrations`, optionally bootstraps the
first admin, then constructs auth, VM, security, volume, WebSocket and
orchestration services. It reconciles the host's catalog bridges before guests
can be restarted, starts VM and metrics loops, and reconciles persisted VM
inventory against the host's QEMU processes. It then restores known peers and
starts fabric heartbeat, billing metering, host alerts and audit retention.
It opens the API listener **before** boot join so the seed can call the node
back. With no reachable seed it can serve as a single node.

[Configuration](../../backend/pkg/config/config.go#L203) and the
[migrator](../../database/migrate.go) are separate from the HTTP server. The
server will not create its own tables: it requires a clean schema at least at
[`requiredSchemaVersion`](../../backend/cmd/api-server/main.go#L583) (`000028`
at this revision). The [migration directory](../../database/migrations) is
where durable types evolve.

| Where state lives | What that layer owns |
| --- | --- |
| Node PostgreSQL | Users, roles, sessions, organizations, VM inventory and ownership, network catalog, known peers and measured links, job/attempt metadata, asynchronous migration jobs, backup metadata, sampled metrics, audit/scan records, usage, invoices and marketplace accounting. No general replication between node databases. |
| Owning host | VM config, QEMU PID and sockets, disk images, guest console logs; process work directories and logs; work-unit artifacts and checkpoints; GraphQL volume files and metadata; full backup images and their sidecars. A DB dump does not contain these files. |
| Running `api-server` | VM handles, current peer-capacity cache, bounded transfer queue and records, orchestration event bus and subscriptions, alert inbox and WebSocket connections. Persisting VM or job metadata does not make these runtime objects durable. |

`/livez` answers while the process serves. `/readyz` also requires startup to
be complete, no HTTP drain, and a working DB; legacy `/health` checks DB and
storage. [Shutdown](../../backend/cmd/api-server/server_lifecycle.go#L217)
first drops readiness, then drains HTTP and stops background services before
closing the DB. This process shutdown is different from fabric **node drain**,
which attempts to move guests. On reboot or API restart,
[VM reconciliation](../../backend/cmd/api-server/main.go#L2255) reloads saved
VM configurations and re-adopts surviving local QEMU guests instead of
trusting the DB's old running flag. A separate pass can adopt a live incoming
migration destination that never registered its VM row. The
[restart supervisor](../../backend/core/vm/restart_supervisor.go) applies VM
restart policy; neither mechanism is cluster-wide failover.

## From a VM request to the host

1. `POST /api/v1/vms` enters
   [`clusteredCreateHandler`](../../backend/cmd/api-server/cluster.go#L650).
   The operator role and organization constrain the request. The scheduler
   best-fits an automatic request to reachable, in-service capacity. Requests
   can also name a known peer. `network_id` binds placement to this node's
   bridge; PCI device selection is admin-only, pins automatic placement here
   and is checked against the creating node's allowlist.
2. The owner node resolves an image **name** under its own images directory;
   no caller-selected host path is forwarded. A remote create goes to
   `/internal/vms/create`. The owner uses
   [`createVMLocal`](../../backend/cmd/api-server/cluster.go#L438) to allocate
   runtime state through the [VM manager](../../backend/core/vm/vm_manager.go)
   and persist its VM row. A failed inventory insert attempts to remove the
   new runtime. A peer can learn the request's organization in its own DB
   transaction; it preserves a foreign owner ID as a requested owner instead
   of inventing a local user. The ingress forwards the placement outcome but
   does not create a second VM row. Ordinary VM inventory is node-local; the
   cluster inventory aggregates **capacity**, not a shared VM table.
3. The [KVM driver](../../backend/core/vm/driver_kvm_enhanced.go#L323) prepares
   the qcow2 disk using `qemu-img`; a power-on launches the architecture's
   `qemu-system-*`. The manager and driver implement power actions and update
   inventory with the resulting state; QEMU's local monitor socket uses QMP
   (QEMU Machine Protocol). A job selects the Process driver instead. The
   [guest serial console](../../backend/cmd/api-server/vm_console.go) bridges
   an authenticated operator's `/api/ws/console/{vmId}` connection to the
   running guest's local serial socket; QEMU separately writes `console.log`.

There are three distinct storage/network operations:

- **Network catalog:** [network routes](../../backend/cmd/api-server/networks.go)
  provision a host bridge, optional VLAN uplink and bridge-helper ACL in step
  with a DB row. A VM may use its organization's network or a shared network.
  [VM NIC arguments](../../backend/core/vm/driver_kvm_network.go) attach to the
  chosen bridge at boot; the VM interface REST records do **not** change the
  host or hot-plug a guest NIC. Bridge provisioning needs host privileges that
  a default stripped-down container does not grant.
- **Volumes:** the admin-only `POST /graphql` has a bounded
  [volume handler](../../backend/api/graphql/http.go#L41), not a generic
  fleet graph. List/create/delete and tier metadata use the local volume
  store under `STORAGE_PATH/volumes`. This is separate from the VM boot disk
  and from backup records; the routed storage UI does not expose pool,
  snapshot or storage realtime features.
- **Backups:** [VM backup handlers](../../backend/cmd/api-server/vm_backups.go)
  take a full qcow2 disk copy on the owner node, pausing the running guest
  during `qemu-img convert`. Metadata and a sidecar identify the backup; it
  is not a running-memory snapshot. A restore creates a new VM. For a
  [peer restore](../../backend/cmd/api-server/backup_transfer.go#L286), the
  holder asks the registered target to restore; the target streams from
  `/internal/backups/{id}/file`, checks byte count and SHA-256, creates the VM
  from the verified copy and removes the staging file. This is node HTTPS
  traffic when peer TLS is enabled, not the QEMU migration channel. Database
  backups and database restore are separate [operator tools](../../scripts/ops).

## Fabric: membership, compute and migration

[Membership and link sampling](../../backend/cmd/api-server/cluster_join.go)
use static peers (`NOVACRON_PEERS`) and/or seed join (`NOVACRON_JOIN_PEERS`). A
joining node signs its identity, address and timestamp with HMAC-SHA256; the
seed verifies them and makes an authenticated capacity callback **before**
admitting it. Accepted peers enter the node's peer map and `cluster_peers`.
A heartbeat about every 30 seconds updates capacity, RTT and measured
inbound/outbound throughput; failed probes do not overwrite a last good
throughput sample. There is liveness and staleness tracking. Aggregated
capacity is a sum over individual nodes, and sensitive topology details are
admin-only. A peer request can still fail after a healthy heartbeat; receivers
recheck capacity-sensitive state such as maintenance.

Peer RPC uses the receiving node's `NOVACRON_NODE_SECRETS` entry if configured,
with the fabric-wide `NOVACRON_MIGRATION_SECRET` supported for a shared-secret
fabric or during rollout. A peer credential is not a user JWT. The
[peer transport](../../backend/core/netutil/peer.go) can verify a separate
cluster CA. HTTPS for peer RPC does **not** encrypt the QEMU/NBD migration
streams; put the migration port range on a private network or a protected
underlay such as WireGuard.

### Native jobs and work units

[`/api/compute/jobs`](../../backend/cmd/api-server/fabric_jobs.go#L117)
accepts trusted-operator submissions from admins with explicit execution
opt-in. Placement honors a pin first, then a reachable in-service input node
that fits, otherwise estimated transfer cost among eligible nodes. The local
or remote executor creates/starts a Process-driver VM. The submitter's DB
stores the job-to-node/VM mapping; live status, exit reason, logs and stop go
to the executing node. Unanswered refreshes can show the stored status marked
stale. Plain job locality and byte-count hints do not themselves copy inputs.

[Work units](../../backend/cmd/api-server/fabric_work_units.go#L27) add
content-addressed input bytes and attempt/checkpoint metadata. The executor
checks or fetches artifacts by SHA-256 before running the same Process
runtime. A retry preserves the VM and its checkpoint path on that node and
advances its attempt; application code is responsible for writing and reading
a meaningful checkpoint. This is not cross-node process migration. Host units
opt into bubblewrap isolation; Compose sets it to `none`. Separate
[process limits](../../backend/core/vm/driver_process_limits.go) use delegated
cgroup v2 for CPU, memory and PID enforcement, or a memory/PID watchdog where
configured or needed; the watchdog does not enforce CPU. These are native
trusted workloads, not a public untrusted-compute service.

### Move a running VM

The synchronous API path is shown below. The asynchronous route returns a job
ID and performs the same handoff in the background.

```mermaid
sequenceDiagram
    actor Client as Operator
    participant Source as Source API and manager
    participant Target as Target API and manager
    participant QEMU as Source and target QEMU
    Client->>Source: Request live or block migration
    Source->>Target: Prepare incoming VM (authenticated RPC)
    Target-->>Source: Approved listener and disk target if needed
    Source->>QEMU: Drive migration with QMP
    Note over QEMU: Live sends RAM and device state. Block also mirrors the disk via NBD.
    QEMU-->>Target: Destination guest resumes
    Target->>Target: Record destination VM in target database
    Source->>Target: Poll registration outcome
    Target-->>Source: Registered, pending or failed
    Source-->>Client: Complete only after registration or report failure
```

The [internal migration handlers](../../backend/cmd/api-server/main.go#L1782)
prepare an incoming QEMU destination with `-incoming defer`. The
[VM manager](../../backend/core/vm/vm_manager.go#L1046) uses a registered
peer and the server-chosen migration URI. The
[driver](../../backend/core/vm/driver_kvm_migrate.go#L614) implements block
migration with a destination-owned disk and NBD drive mirroring, in addition
to the shared-disk live path. Known architecture mismatches, in-maintenance
nodes, PCI passthrough guests and unsupported modes are refused. The QEMU
cutover and [DB handoff](../../backend/cmd/api-server/migration_registration.go#L185)
are separate: QEMU completion alone does not prove the destination VM is
listed. If registration is unconfirmed, the API reports failure and retains
the source **row**, not a guarantee that the source guest remains running.

`/api/transfers` is a separate [admission layer](../../backend/cmd/api-server/fabric_transfers.go#L149)
for migrations: one active transfer per destination link on the source,
FIFO waiters, ETA only with a measured rate. The default compression policy
uses QEMU zstd multifd below 500 Mbps when its payload sample compresses at
least 1.3×. The queue is in memory; it is not the persisted
`/api/v1/migrate/jobs/{job_id}` record from the direct asynchronous VM route.
Transfers cannot move a native job. [Maintenance drain](../../backend/cmd/api-server/node_admin.go)
reuses migration transfers for eligible VMs and waits for running jobs/work
units; it excludes the node from new placement while draining or drained.

## Observability and operational control

- **Recorded metrics.** The [monitoring service](../../backend/pkg/services/monitoring_service.go)
  samples the local Linux host and running VM processes into `node_metrics`
  and `vm_metrics` every 30 seconds, retaining seven days by default. Kernel
  observations that cannot be collected are not made up. Metrics endpoints
  expose current host readings, latest VM samples and SQL-bucketed history;
  [Analytics](../../frontend/src/app/analytics/page.tsx#L108) requests actual
  host and VM history for `1h`, `6h`, `24h` or `7d`, with empty and missing
  samples represented rather than synthesized. Host history is **this node's**
  data; VM history is filtered by organization. This path is independent of
  Prometheus scraping the Go service and PostgreSQL exporter.
- **Alerts, logs and audit.** The [realtime bridge](../../backend/cmd/api-server/realtime_events.go#L371)
  connects VM manager callbacks and in-process orchestration events to alert
  delivery; host thresholds are another producer. The alert inbox and its
  acknowledgments are transient; the audit log and scan records are SQL.
  [Registered WebSockets](../../backend/api/websocket/handlers.go) offer
  sampled metrics, VM/alert events, logs, guest serial console and security
  events. Browser handshakes carry the bearer token via subprotocols; the
  server checks origin, role, organization/audience and connection limits.
  Infra alerts and logs are for admins. Security events and logs are not an
  alternate durable event store. Unregistered channels such as `/api/ws/admin`
  and AI, jobs, storage or generic VM streams are [deferred](../CANONICAL_CONTRACT_MATRIX.md#deferred-channels).
- **Orchestration.** [Service wiring](../../backend/cmd/api-server/main.go#L2402)
  injects an in-process event bus into the separate orchestration module.
  Admin routes expose placement, policy, autoscaling and healing controls;
  placement sees fabric nodes, autoscaling reads host metrics, and VM healing
  can request a restart or migration through the VM integrations. This is
  not the automatic VM-create placement path and is not distributed
  orchestration via NATS. The canonical wiring does not implement general
  service/cluster scaling, outage failover or cross-region evacuation.

## From capacity and usage to billing

[Usage recording](../../backend/cmd/api-server/billing_usage.go) is local to
where the work is measured: KVM vCPU time, native job seconds, migration count
and measured egress. An invoicing node pulls peer events over
`/internal/billing/usage`; [collection](../../backend/cmd/api-server/billing_collect.go#L262)
tracks origin node/event IDs to avoid double import and returns per-peer
outcomes. [Invoice generation](../../backend/cmd/api-server/billing_invoices.go#L413)
collects first, then aggregates available rows into organization/period
invoices with persisted line items. A failed peer collection is visible in
the response; generation is not a cluster-wide transaction. The rate card
prices measured usage (`0` is unpriced, not a free price quote).

[Marketplace orders](../../backend/cmd/api-server/marketplace_orders.go#L266)
connect these same runtime paths to rented capacity: an operator publishes an
offer on an assigned node; ordering creates a KVM guest on that node and
snapshots prices and take rate. Live order status is refreshed against the
guest at its owner, with a bounded stale fallback if that node cannot answer.
Invoice lines price marketplace usage with the order snapshot. Only paid
invoice lines enter the [operator payout flow](../../backend/cmd/api-server/marketplace_payouts.go):
accrue to an operator, then settle by an explicit manual reference or Stripe
Connect. A Stripe payout persists `paying` before the external call so a retry
can reconcile the same transfer instead of starting a new payment.

[Stripe Checkout and the signed webhook](../../backend/cmd/api-server/billing_stripe.go)
are optional. A checkout URL is not a paid invoice: a paid completion event
or an explicit admin mark-paid action updates the ledger. Billing, orders and
payouts enforce org/role visibility; these are not peer-owned replicated
tables. The frontend's [billing](../../frontend/src/app/billing/page.tsx) and
[marketplace](../../frontend/src/app/marketplace/page.tsx) pages and the CLI
read the same stored results. Mock and test-provider coverage is not proof of
real money settlement.

## Deployment, adjacent code and verification

| Surface | How it relates to the canonical system |
| --- | --- |
| [Production Compose](../../docker-compose.yml) | Single-host UI/control plane: nginx terminates public TLS, one-shot migrate waits for Postgres and API waits for migration success. Prometheus and Grafana are loopback-bound externally. The [API image](../../docker/api.Dockerfile) ships `qemu-img`, not `qemu-system-*`, and Compose does not pass `/dev/kvm`. Use host deployment for actual KVM guest execution. |
| [Host/systemd fabric](../../deploy/README.md) | Control/seed (`8090`) and worker (`9000` by default) are roles of the **same** API binary. Each host has its own DB, storage, node identity, arch-matched QEMU, and configured fabric transport. The installer provisions peer TLS by default; the units provide KVM access and delegated cgroups for job limits. |
| [p2pnet](../../deploy/p2pnet/README.md) | Separate host deployment toolkit for WireGuard, VXLAN, QoS, MPTCP, replication and its own libvirt workflows. Can carry the fabric's traffic; it is not a required API dependency, and canonical VM lifecycle does not call libvirt. |
| [Python AI engine](../../ai-engine/ai_engine/api/main.py) | Optional Compose `ai` profile and independent FastAPI service, default port `8093`. It loads models for failure prediction, placement recommendations, anomaly detection and resource optimization. `/health` can be up without models; `/ready` and model-dependent requests refuse readiness when they are missing. [Bootstrap](../../ai-engine/ai_engine/bootstrap.py) generates synthetic training data, not real-fleet validation. Its [NovaCron client](../../ai-engine/ai_engine/integrations/novacron_client.py) can read canonical metrics. The canonical Go server does not call the engine for scheduling; it does not require AI or Redis to run. |
| [Alternate node agent](../../backend/core/cmd/novacron/main.go) and libraries | The YAML-configured hypervisor agent has its own runtime/scheduler/API and is not what canonical systemd units, Compose or release install. The [Go scheduler](../../backend/core/scheduler), [DWCP](../../backend/core/network/dwcp), [migration orchestrator](../../backend/core/migration), [consensus](../../backend/core/consensus), [federation](../../backend/core/federation) and [multicloud](../../backend/core/multicloud) trees contain separate capabilities, not alternate implementations secretly chosen by the default API. The API *does* import VM, auth, audit, volume storage, network provisioning and the orchestration submodule. |
| Build and clients | The [root Go module](../../go.mod) builds the API against local `backend/core`, `backend/core/orchestration` and logger modules. Database migrator, CLI, examples and Go SDK have separate `go.mod` files. The Next.js frontend and TypeScript SDK have separate npm packages; the Python SDK and AI service have independent Python packages. |

The architecture has more than one test boundary. The
[route inventory test](../../backend/cmd/api-server/route_inventory_test.go#L264)
compares the live router to the contract and OpenAPI and probes its role
access. [Postgres integration tests](../../backend/cmd/api-server/sql_paths_db_test.go)
exercise real migrations and queries. The
[Playwright workflow](../../.github/workflows/e2e-tests.yml) checks mocked
browser contracts and a seeded live stack. The
[two-node acceptance harness](../../scripts/fabric/two-node-fabric-test.sh)
uses separate DBs and shaped links to exercise peer admission, placement,
remote jobs/logs, transfer admission and migration. The
[canonical CI workflow](../../.github/workflows/ci.yml) also builds images,
checks core/clients/AI independently and runs architecture-specific build and
boot checks. [Release](../../.github/workflows/release.yml) builds Linux API
binaries, cross-platform CLI archives, multi-arch API/frontend/migrator images,
SBOM and checksums. These are the proofs to update when changing a boundary;
they do not turn deferred or separately built code into canonical features.
