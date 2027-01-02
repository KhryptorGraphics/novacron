# NovaCron system architecture

NovaCron manages virtual machines and native compute jobs on Linux hosts. **One
canonical Go `api-server` runs on each fabric node.** It serves user requests,
controls the guests on that host, and asks peers to do work on theirs. The seed
accepts joins; it is not a global database, an elected leader, or a separate
scheduler service. Each node has its own PostgreSQL database and local runtime
files. The fabric coordinates those independent nodes; it does not turn them
into one hypervisor.

This guide describes the canonical runtime as reviewed at `1e74de53`, not
which integrations are enabled on a particular installation. Use the
[canonical contract matrix](../CANONICAL_CONTRACT_MATRIX.md) and
[OpenAPI description](../../backend/api/openapi.yaml) for the current route
surface, [STATUS](../../STATUS.md) for dated verification and limitations, and
the [deployment runbook](../../deploy/README.md) for operator procedures. Older
architecture reports in this directory and in `docs/archive/` do not establish
what the canonical process runs.

- [Client and request authority](#from-a-client-to-an-authenticated-request)
- [Startup and state ownership](#process-lifecycle-and-ownership)
- [Guest lifecycle and storage](#from-a-vm-request-to-the-host)
- [Membership, jobs and migration](#fabric-membership-compute-and-migration)
- [Telemetry and operational control](#observability-and-operational-control)
- [Metering, invoices and marketplace](#from-capacity-and-usage-to-billing)
- [Deployment and verification](#deployment-adjacent-code-and-verification)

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

### Session restore is not a retry for every API call

On page load, authenticated routes wait for `AuthProvider` to restore state.
[`restoreSession`](../../frontend/src/lib/auth.ts#L481) asks `/api/auth/me`
for current user, cluster membership and session data. If that fails and
stored credentials exist, it attempts `/api/auth/refresh`, then retries
`/api/auth/me`; an unsuccessful restore clears the session. Logout clears
the browser even if the network call
fails; a successful server logout revokes the session, using the refresh
credential where available. Self-service registration is off by default and
creates its own organization when enabled. An account can belong to a local
organization without the same user record existing on a peer.

Feature requests are a separate path. `apiGet` sends the stored bearer and
returns an error envelope on HTTP or transport failures; it does not replay
the request after a refresh. The VM inventory hook normalizes pagination
before it hands data to the view. The [organization gate](../../backend/cmd/api-server/main.go#L1184)
filters VM reads, updates and deletes using the organization's ID. A legacy
caller with no organization sees only unscoped rows, not every tenant's.
Request IDs correlate an edge error with server logs; a frontend role hint
cannot grant access.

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

[Configuration](../../backend/pkg/config/config.go#L204) and the
[migrator](../../database/migrate.go) are separate from the HTTP server. The
server will not create its own tables: it requires a clean schema at least at
[`requiredSchemaVersion`](../../backend/cmd/api-server/main.go#L583) (`000028`
at this revision). The [migration directory](../../database/migrations) is
where durable types evolve.

### Where to look for each record

| Record or signal | Authority and lookup key | What is not in that record |
| --- | --- | --- |
| Login and session | Authenticating node's SQL: `users.id`, `users.organization_id`, `sessions.id`; the JWT's `sid` refers to that session. | Peer enrollment does not replicate accounts or their sessions. |
| VM | Owner's `vms.id` is the VM UUID, `vms.node_id` the fabric node ID (not the `nodes` table's UUID); `organization_id` controls visibility. `owner_id` refers to a user on this node; `requested_owner_id` can preserve a foreign user ID. | The disk and runtime live at `STORAGE_PATH/vms/<id>/`. The manager's live state can differ from the SQL `state`. |
| Host and peers | `cluster_peers.node_id` identifies a peer and its persisted address/link observations; `cluster_nodes` stores maintenance state. The `nodes` rows used by monitoring have their own UUIDs. | Current reachability and placement capacity come from probes and runtime caches, not a replicated fleet inventory. |
| Native job or work unit | Submitting node's `fabric_jobs.id` points to `node_id` and `vm_id` on the executor. Work units add digests, attempt counters and checkpoint metadata. | The executor's Process VM, logs and checkpoint bytes live on the host. |
| Migration | Source SQL stores an [async `migration_jobs` row](../../database/migrations/000003_add_migration_jobs.up.sql) when that route was used. The destination's `vms.id` is the same VM UUID. | Fabric queue entries and pending registration outcomes are in memory; neither a job row nor a transfer record contains a recoverable guest image. |
| Network, volume or backup | `networks.id` identifies a local catalog bridge. GraphQL volumes have local filesystem metadata. `vm_backups.id` tracks a copy on its holder; only a completed copy is restorable. | A catalog row is not a bridge device. A DB dump does not contain volume files, backup images or their sidecars. |
| Metrics, logs and alerts | `node_metrics` and `vm_metrics` store samples against local IDs. Security audits and scans have SQL records. | Alert acknowledgments, WebSocket queues and event subscriptions are process-local. Log streams have no durable replay; configured file or journal logging is separate. |
| Commerce | The invoicing node owns collected `usage_events`, `invoices` and `invoice_lines`; marketplace orders link `offer_id` to `vm_id`, and eligible paid lines link to `payout_id`. | The order ledger does not own a remote guest's files or report payment merely because the guest was created. |

For host paths and service privileges, see the
[systemd deployment layout](../../deploy/README.md#2-paths-ports-configuration).
Back up the database and the applicable storage roots separately. There is no
general-purpose replication of either.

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

An API process crash and a deliberate systemd restart are not identical.
Reconciliation can re-adopt a QEMU process that survived a crash; the shipped
[systemd unit](../../deploy/systemd/novacron-api-server.service) uses
`KillMode=control-group`, so stopping the unit also stops its QEMU children.
The supervised grace period is for HTTP drain, not guest evacuation.

## From a VM request to the host

1. `POST /api/v1/vms` enters
   [`clusteredCreateHandler`](../../backend/cmd/api-server/cluster.go#L650).
   The operator role and organization constrain the request. The scheduler
   uses [`placeVM`](../../backend/cmd/api-server/cluster.go#L303) for automatic
   requests: exclude unreachable and out-of-service nodes and those without
   memory or disk for the request, then minimize projected allocated memory
   as a fraction of RAM. This is a capacity snapshot, not a reservation shared
   by concurrent creators. If a remote node rejects an automatic create
   because it just entered maintenance, ingress can try another candidate.
   An explicit known peer bypasses automatic selection; an unrecognized
   `node_id` still creates locally for compatibility if no pinned resource
   rejects it. `network_id` requires a bridge on the ingress node and pins
   the VM there. PCI device selection is admin-only, pins **automatic**
   placement locally and is checked against the creating node's allowlist.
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
   inventory with the resulting state. QEMU's human monitor (`monitor.sock`),
   machine-protocol socket (`qmp.sock`) and guest serial socket are separate.
   The driver records `qemu.pid` and launch hints alongside `config.json`;
   the PID and runtime directory support re-adoption. A job selects the
   Process driver instead. The
   [guest serial console](../../backend/cmd/api-server/vm_console.go) bridges
   an authenticated operator's `/api/ws/console/{vmId}` connection to the
   running guest's local serial socket; QEMU separately writes `console.log`.

### Read, power and delete after creation

[`listVMsHandler`](../../backend/cmd/api-server/vm_list.go#L120) pages **this
node's database**, applies SQL search/state filters, then overlays live state
where the local manager knows the guest. An authorized request to another
node does not discover or proxy a remote VM by UUID. Use `placed_on`/`node_id`
from creation to locate the owner; the cluster capacity endpoint does not
replace inventory.

[`registerVMPowerRoute`](../../backend/cmd/api-server/main.go#L1674) checks
organization scope and runtime availability, then delegates to the manager.
Starting an already-running VM or stopping an already-stopped VM is
idempotent; a state conflict such as resuming a stopped VM returns `409`.
Restart stops then starts. An intentional stop tells the restart supervisor
not to treat that exit as a crash. The handler persists the resulting state
**after** the runtime action. If that SQL update fails, an error response
does not imply that the QEMU action was undone.

Deletion also acts on the runtime first when the manager knows the VM. If
teardown fails the handler keeps the VM row. The runtime operation and SQL
write are not one atomic transaction.

### Boot disks, networks, volumes and backup copies

Do not confuse these interfaces with the VM's boot disk:

- **Network catalog:** [network routes](../../backend/cmd/api-server/networks.go)
  provision a host bridge, optional VLAN uplink and bridge-helper ACL in step
  with a DB row. A VM may use its organization's network or a shared network.
  [VM NIC arguments](../../backend/core/vm/driver_kvm_network.go) attach to the
  chosen bridge at boot. Without a catalog network QEMU uses its user-mode
  NIC. The VM interface REST records do **not** configure the host or hot-plug
  a guest NIC. Bridge provisioning needs host privileges: the default Compose
  API container and stock hardened systemd unit do not grant `CAP_NET_ADMIN`.
- **Volumes:** the admin-only `POST /graphql` has a bounded
  [volume handler](../../backend/api/graphql/http.go#L44), not a generic
  fleet graph. List/create/delete and tier metadata use the local volume
  store under `STORAGE_PATH/volumes`. The
  [routed storage UI](../../frontend/src/components/storage/StorageManagementUI.tsx#L31)
  shows these standalone volumes; a tier change changes a label, not where
  bytes live. There is no VM attachment, pool, volume snapshot, volume backup
  or storage realtime surface. The separate VM disk backup below is supported.
- **Backups:** [VM backup handlers](../../backend/cmd/api-server/vm_backups.go)
  take a full qcow2 disk copy on the owner node, pausing the running guest
  during `qemu-img convert`. Metadata and a sidecar identify the backup; it
  is not a running-memory snapshot. A restore creates a new VM. For a
  [peer restore](../../backend/cmd/api-server/backup_transfer.go#L287), the
  holder asks the registered target to restore; the target streams from
  `/internal/backups/{id}/file`, checks byte count and SHA-256, creates the VM
  from the verified copy and removes the staging file. This is node HTTPS
  traffic when peer TLS is enabled, not the QEMU migration channel. Database
  dumps and restores are separate [operator tools](../../deploy/scripts/backup-db.sh).

A backup start returns a backup ID while the copy runs. The
[copy worker](../../backend/cmd/api-server/vm_backups.go#L117) records byte
count and digest as part of completion and then writes a sidecar. On boot,
interrupted `running` rows are marked failed and partial copies are removed.
The sidecar allows a surviving file to be re-registered after losing its DB
metadata. A peer restore requires a completed backup with a recorded digest;
it does not register a target VM from a truncated or mismatched copy.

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

The membership data is an address book and observations, not consensus.
The API advertises one identity (`NOVACRON_NODE_ID`) and one callback
address (`NOVACRON_JOIN_ADDR`). On restart it loads static and persisted peers
before sampling them; deleting a peer, marking it unreachable and putting a
node into maintenance are distinct operations. Reachability answers whether
the node can respond; maintenance says whether it may accept placement.
Neither says that its guests have been moved or that its database has
replicated elsewhere.

### Native jobs and work units

[`/api/compute/jobs`](../../backend/cmd/api-server/fabric_jobs.go#L117)
accepts trusted-operator submissions from admins with explicit execution
opt-in. Placement honors a pin first, then a reachable in-service input node
that fits, otherwise estimated transfer cost among eligible nodes. The local
or remote executor creates/starts a Process-driver VM. The submitter's DB
stores the job-to-node/VM mapping; live status, exit reason, logs and stop go
to the executing node. Unanswered refreshes can show the stored status marked
stale. Plain job locality and byte-count hints do not themselves copy inputs.

[Work units](../../backend/cmd/api-server/fabric_work_units.go#L136) add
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

For a remote work unit the submitter validates the input digests against its
cache; the [staging step](../../backend/cmd/api-server/fabric_work_units.go#L639)
probes the executor's cache and uploads only missing content. The receiver
checks the uploaded digest and stages the job with artifact and checkpoint
paths. If staging fails, it does not launch an incomplete job. Status joins
the durable attempt counters with a live checkpoint probe; an old checkpoint
flag is not proof the file is still present. The work-unit result and the VM
process result therefore answer different questions.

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
[driver](../../backend/core/vm/driver_kvm_migrate.go#L634) implements block
migration with a destination-owned disk and NBD drive mirroring, in addition
to the shared-disk live path. Known architecture mismatches, in-maintenance
nodes, PCI passthrough guests and unsupported modes are refused. The QEMU
cutover and [DB handoff](../../backend/cmd/api-server/migration_registration.go#L185)
are separate: QEMU completion alone does not prove the destination VM is
listed. If registration is unconfirmed, the API reports failure and retains
the source **row**, not a guarantee that the source guest remains running.

Live (shared disk) requires the destination to open the shared image;
block (independent disks) prepares a new destination image, mirrors disk
writes and then transfers machine state. The incoming VM keeps its UUID.
The destination records the manager handle and organization-scoped `vms`
row after the guest resumes. Source confirmation is bounded; it consults
the destination's registration outcome, which can also be resolved from a
durable VM row if the in-memory result was lost. Incoming QEMU that did not
resume can be cleaned up; a live orphaned destination can be adopted by
[boot reconciliation](../../backend/cmd/api-server/main.go#L2304). If the source
cannot confirm the handoff, inspect both nodes before assuming a rollback or
submitting another migration.

`/api/transfers` is a separate [admission layer](../../backend/cmd/api-server/fabric_transfers.go#L365)
for migrations: one active transfer per destination link on the source,
FIFO waiters, ETA only with a measured rate. The default compression policy
uses QEMU zstd multifd below 500 Mbps when its payload sample compresses at
least 1.3×. The queue is in memory; it is not the persisted
`/api/v1/migrate/jobs/{job_id}` record from the direct asynchronous VM route.
Transfers cannot move a native job. [Maintenance drain](../../backend/cmd/api-server/node_admin.go)
reuses migration transfers for eligible VMs and waits for running jobs/work
units; it excludes the node from new placement while draining or drained.

| Entry point | Completion and recovery contract |
| --- | --- |
| Synchronous VM migrate | Request waits for transport plus destination registration; a success is an ownership change, not just an accepted request. |
| [Asynchronous VM migrate](../../backend/cmd/api-server/migrate_jobs.go#L270) | Runs the same operation after `202`; poll by `job_id` on the source. It persists status, not a resumable migration. After a server restart a formerly running job is marked `interrupted`. |
| Fabric transfer and drain | Transfer records retain queue position, ETA and the compression decision while the API runs. Drain schedules eligible guests through that queue; ineligible or unplaced guests and running native work can prevent completion. Restart loses the queue, not the persisted maintenance state. |

## Observability and operational control

The [monitoring service](../../backend/pkg/services/monitoring_service.go)
samples the local Linux host and running VM processes into `node_metrics`
and `vm_metrics` every 30 seconds and prunes them hourly (seven days' retention
by default). Missing kernel observations stay missing. The
[realtime bridge](../../backend/cmd/api-server/realtime_events.go#L371) passes
VM manager callbacks and orchestration events to alert delivery; the
[host alert loop](../../backend/cmd/api-server/host_alerts.go#L232) supplies
CPU, memory and disk threshold events.

[Service wiring](../../backend/cmd/api-server/main.go#L2402) injects an
in-process event bus into the separate orchestration module. Admin routes
expose placement, policy, autoscaling and healing controls; placement sees
fabric nodes, autoscaling reads host metrics, and VM healing can request a
restart or migration through the VM integrations. This is not the automatic
VM-create placement path and is not distributed orchestration via NATS.
Canonical wiring does not implement general service/cluster scaling, outage
failover or cross-region evacuation.

### Three different measurements

| Consumer | Data path | Reading the result correctly |
| --- | --- | --- |
| Dashboard and [Analytics](../../frontend/src/app/analytics/page.tsx#L108) host readings | The monitoring handler returns a current host reading. [`nodeMetricHistory`](../../backend/cmd/api-server/monitoring_metrics.go#L77) adds up to seven days of that node's SQL history when a range is supplied. | CPU, memory and disk are percentages. Network history is combined RX/TX in MiB/s from counter deltas; resets and collection gaps are missing data, not zero traffic. |
| VM cards and Analytics VM charts | VM detail can read the latest sample; [`vmMetricsHistoryHandler`](../../backend/cmd/api-server/vm_metrics_history.go#L65) separately reads org-scoped history. | `1h`, `6h`, `24h` and `7d` use 30-second, two-minute, five-minute and 30-minute buckets respectively. SQL averages measured values and omits empty bins; a missing bin is not an idle VM. |
| Operator Prometheus and Grafana | Prometheus scrapes the separate [metrics listener](../../backend/cmd/api-server/server_metrics.go#L84) and, in Compose, the PostgreSQL exporter. | HTTP counters, duration histograms and DB pool metrics describe services. They are distinct from user-facing guest history and from metered billing events. |

### Realtime delivery and security records

The [socket route registrar](../../backend/api/websocket/handlers.go#L327)
mounts metrics, alerts, logs and console under `/api/ws` (with compatibility
aliases); security events have separate admin wiring. Browsers send the
bearer in the WebSocket subprotocol negotiation, not a query parameter;
the upgrade applies role, origin and connection limits. The metrics
connection pushes sampled updates; alerts are audience-filtered; logs are
an admin-only live stream; the console is bidirectional guest serial I/O.
Infra alerts are admin-only even though tenant alerts use the same channel.

Reconnecting does not replay logs or alerts. REST metrics history, the
current alert inbox and durable audit/scan records cover different periods
and are not interchangeable. The [security router](../../backend/cmd/api-server/main.go#L2885)
gates audit records, compliance checks and scans to admins; interrupted
scans fail on the next boot rather than resuming. The frontend fails closed
for [deferred channels](../CANONICAL_CONTRACT_MATRIX.md#deferred-channels)
such as `/api/ws/admin` and generic VM, AI, job and storage streams.

## From capacity and usage to billing

### Meter on the executor, invoice on one node

1. The node that measures the work writes [usage events](../../backend/cmd/api-server/billing_usage.go):
   KVM vCPU time, native job seconds, migration count and measured egress.
   The [vCPU meter](../../backend/cmd/api-server/billing_metering.go#L97) samples
   running KVM guests every 60 seconds by default and records configured
   vCPUs × elapsed seconds. This is allocated compute time, not CPU load or
   an exact start/stop timeline.
2. The designated invoicing node pulls locally produced events from peers
   over `/internal/billing/usage`. The [collector](../../backend/cmd/api-server/billing_collect.go#L262)
   imports by `(origin_node_id, origin_event_id)` to avoid duplicates.
   A marketplace guest's `vm_id` maps the event to the order's buyer.
   Otherwise the collector keeps a known organization and uses the default
   organization if it cannot resolve that ID locally.
3. Invoice generation collects first and reports each peer's outcome; it is
   not a cluster-wide transaction. [`generateInvoice`](../../backend/cmd/api-server/billing_invoices.go#L262)
   prices available usage for the organization and period. A zero regular
   rate records usage without pricing it. PostgreSQL serializes the period
   decision and commits the invoice and lines together. Existing exact
   windows are not repriced; overlapping non-void windows are rejected.
   Check collection outcomes before issuing a period: later imports do not
   silently update its invoice.

### Order, buyer payment and seller payout

1. An approved operator publishes an offer on an assigned node. The
   [order handoff](../../backend/cmd/api-server/marketplace_orders.go#L266)
   validates the offer and current capacity, stores the offer's prices and
   configured take rate on the order, and asks that node to
   provision a guest. On success it records `vm_id` and marks the order
   active; a rejected provision is recorded as failed. Guest creation and
   order activation are not one transaction. Status refresh reads the owner's
   VM state; an unreachable owner can leave the order showing stale status.
2. Invoice lines price marketplace usage with the order snapshot. A Stripe
   Checkout URL is not payment. A manual mark-paid action can settle an
   invoice, or a [verified Stripe completion](../../backend/cmd/api-server/billing_stripe.go#L312)
   can settle it when the invoice is open and the recorded checkout session,
   exact total and currency match. A webhook acknowledgment does not itself
   prove the invoice changed.
3. [Payout accrual](../../backend/cmd/api-server/marketplace_payouts.go)
   stamps eligible lines of **paid** invoices with `payout_id` in SQL, so a
   concurrent run cannot claim them twice. Net proceeds are gross less the
   fee calculated from the order's take rate. An administrator can settle
   with a manual reference or Stripe Connect. Stripe first persists `paying`;
   a retry checks for the existing transfer group and uses the same payout
   idempotency key. It cannot fall back to manual payment while Stripe
   settlement is unresolved.

The [billing](../../frontend/src/app/billing/page.tsx) and
[marketplace](../../frontend/src/app/marketplace/page.tsx) pages and CLI read
these same org/role-scoped records. Mock or test-provider coverage is not
evidence of real money settlement.

## Deployment, adjacent code and verification

| Surface | How it relates to the canonical system |
| --- | --- |
| [Production Compose](../../docker-compose.yml) | Single-host UI/control plane: nginx terminates public TLS, one-shot migrate waits for Postgres and API waits for migration success. Prometheus and Grafana are loopback-bound externally. The [API image](../../docker/api.Dockerfile) ships `qemu-img`, not `qemu-system-*`, and Compose does not pass `/dev/kvm`. Use host deployment for actual KVM guest execution. |
| [Host/systemd fabric](../../deploy/README.md) | Control/seed (`8090`) and worker (`9000` by default) are roles of the **same** API binary. Each host has its own DB, storage, node identity, arch-matched QEMU, and configured fabric transport. The installer provisions peer TLS by default; the units provide KVM access and delegated cgroups for job limits. |
| [p2pnet](../../deploy/p2pnet/README.md) | Separate host deployment toolkit for WireGuard, VXLAN, QoS, MPTCP, replication and its own libvirt workflows. Can carry the fabric's traffic; it is not a required API dependency, and canonical VM lifecycle does not call libvirt. |
| [Python AI engine](../../ai-engine/ai_engine/api/main.py) | Optional Compose `ai` profile and independent FastAPI service, default port `8093`. It loads models for failure prediction, placement recommendations, anomaly detection and resource optimization. `/health` can be up without models; `/ready` and model-dependent requests refuse readiness when they are missing. [Bootstrap](../../ai-engine/ai_engine/bootstrap.py) generates synthetic training data, not real-fleet validation. Its [NovaCron client](../../ai-engine/ai_engine/integrations/novacron_client.py) can read canonical metrics. The canonical Go server does not call the engine for scheduling; it does not require AI or Redis to run. |
| [Alternate node agent](../../backend/core/cmd/novacron/main.go) and libraries | The YAML-configured hypervisor agent has its own runtime/scheduler/API and is not what canonical systemd units, Compose or release install. The [Go scheduler](../../backend/core/scheduler), [DWCP](../../backend/core/network/dwcp), [migration orchestrator](../../backend/core/migration), [consensus](../../backend/core/consensus), [federation](../../backend/core/federation) and [multicloud](../../backend/core/multicloud) trees contain separate capabilities, not alternate implementations secretly chosen by the default API. The API *does* import VM, auth, audit, volume storage, network provisioning and the orchestration submodule. |
| Build and clients | The [root Go module](../../go.mod) builds the API against local `backend/core`, `backend/core/orchestration` and logger modules. Database migrator, CLI, examples and Go SDK have separate `go.mod` files. The Next.js frontend and TypeScript SDK have separate npm packages; the Python SDK and AI service have independent Python packages. |

### Deploy and verify by boundary

A host deployment brings up a local migrated PostgreSQL database and the
same API binary on every node. The web/API listener carries peer RPC over TLS
in the default production deployment; `NOVACRON_MIGRATION_PORT_RANGE`
(default `49152–49215`) carries QEMU and NBD on the private network.
`NOVACRON_METRICS_ADDR` controls a third listener; keep it on loopback or
on a monitoring network. A proxy `/health` success does not mean the API is
ready. Check API `/readyz` on the owner, peer capacity for an inter-node
operation, and QEMU/process state on the executor. Keep the systemd stop
grace longer than HTTP drain and
use fabric drain before host maintenance when guests should move.

| Changed boundary | Evidence closest to it |
| --- | --- |
| Public route, role or response shape | The [route inventory test](../../backend/cmd/api-server/route_inventory_test.go#L264) compares live registrations to the contract and OpenAPI and probes access. [Canonical Surface Contract](../../.github/workflows/integration-tests.yml) also tests the GraphQL, security and WebSocket packages. |
| Queries and schema | [Postgres integration tests](../../backend/cmd/api-server/sql_paths_db_test.go) apply the real migrations and execute the queries. SQL mocks do not validate schema constraints. |
| Browser → API | The [Playwright workflow](../../.github/workflows/e2e-tests.yml) checks the mocked browser contract and runs seeded login and browsing against the real API. |
| Guest, peer and recovery | [QEMU re-adoption tests](../../backend/cmd/api-server/main_reconcile_orphan_test.go) check local recovery. The [two-node acceptance harness](../../scripts/fabric/two-node-fabric-test.sh) uses separate DBs and shaped links for admission, placement, remote jobs/logs, transfers and real guest migration. |
| Build and deployment | The [canonical CI workflow](../../.github/workflows/ci.yml) checks the modules, clients and AI independently, builds images and runs host-architecture-specific boot checks. [Release](../../.github/workflows/release.yml) builds Linux API binaries, cross-platform CLI archives, multi-arch API/frontend/migrator images, SBOM and checksums. |
