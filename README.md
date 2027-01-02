# NovaCron

NovaCron is a KVM hypervisor manager with a peer-to-peer fabric. One
`api-server` process owns VM lifecycle on a node and speaks to its peers:
signed cluster join (HMAC-SHA256 over `node_id|addr|ts`, with a reachability
callback before admission), a 30 s heartbeat that measures each link's
throughput and RTT, bandwidth-aware placement and job dispatch (a job is a
Process-driver VM placed on one node, chosen by pin > locality > measured-link
cost), live and block (non-shared-storage) VM migration with a compression
decision taken from measured link state, and persisted usage metering behind an
organization-scoped billing API. Most other subsystems in this tree are libraries
the canonical binary never imports; see [Limitations](#limitations).

## Quickstart — one node

Prerequisites: Go 1.26 or newer (every `go.mod` declares `go 1.26.0`; CI builds
with 1.27.4), a reachable PostgreSQL, and the arch-matched `qemu-system-*`
binary on `PATH` for real VMs (`defaultQEMUBinary()` in `backend/core/vm/`:
`qemu-system-x86_64` on amd64, `qemu-system-aarch64` on arm64).

```bash
# 1. Build the canonical server (entrypoint: backend/cmd/api-server)
CGO_ENABLED=1 go build -o bin/novacron-api ./backend/cmd/api-server

# 2. Create the schema
cd database && DB_URL="postgres://postgres:postgres@127.0.0.1:5432/novacron?sslmode=disable" \
  bash ./scripts/migrate.sh up && cd ..

# 3. Run
export DB_URL="postgres://postgres:postgres@127.0.0.1:5432/novacron?sslmode=disable"
export AUTH_SECRET="$(openssl rand -hex 32)"   # required; the default and secrets <16 chars are rejected
export STORAGE_PATH=/srv/novacron/vms          # VM runtime/disk root
export NOVACRON_MIGRATION_SECRET="$(openssl rand -hex 32)"   # node-to-node RPC + cluster join; unset = fail closed
export NOVACRON_NODE_ID=node-a
./bin/novacron-api   # REST and WebSocket on API_PORT (8090)
```

`DB_URL`, `AUTH_SECRET` and `STORAGE_PATH` are read by `backend/pkg/config`
(`config.go`). `NOVACRON_MIGRATION_SECRET`, `NOVACRON_NODE_ID`,
`NOVACRON_JOIN_PEERS` / `NOVACRON_PEERS` and the `NOVACRON_RATE_*` rate card are
read directly by `backend/cmd/api-server` (`cluster_join.go`,
`migration_auth.go`, `billing_usage.go`).

For the fabric rather than a lone node: `bash scripts/fabric/two-node-fabric-test.sh`
provisions two real api-servers (separate databases, storage and ports; node B
inside a network namespace behind a `tc`-shaped veth), joins them through the
signed join protocol, and asserts membership plus a measured link profile, a
job dispatched to the peer with its stdout fetched back, a second transfer to a
busy link queued with an ETA, and a cross-node migration. `FABRIC_REQUIRE_ALL=1`
turns SKIP into failure — that is how CI runs it (`.github/workflows/ci.yml`).

## Architecture

Start with the [current system architecture](docs/architecture/system-overview.md)
for request and data flows from the browser, CLI and SDKs through the API to
hosts, peers, PostgreSQL and external services.

- **Fabric control plane** — `backend/cmd/api-server/`: `cluster_join.go`
  (signed join, peer-map poisoning rejected, link profiles persisted in
  `cluster_peers`), `fabric_jobs.go` (placement order: pin > locality >
  measured-link cost > default), `fabric_transfers.go` (one transfer per link,
  later ones queued with an ETA; compression is enabled only when the link is
  below 500 Mbps and the sampled payload ratio exceeds 1.3), `migration_auth.go`
  (internal RPC secret, fail-closed).
  Metering lives here too: `billing_usage.go` writes `usage_events` and serves
  `GET /api/billing/usage` and `/api/billing/usage/summary`.
- **VM lifecycle and migration** — `backend/core/vm/`: KVM driver over QMP,
  shared-storage and block live migration, `-incoming defer` for every
  destination, boot-time reconciliation of interrupted jobs and orphaned
  migration destinations.
- **Auth and access control** — `backend/core/auth/` (JWT, bcrypt, TOTP 2FA)
  and `backend/api/security/` (Postgres-backed RBAC).
- **Schema** — `database/migrations/`, applied with
  `database/scripts/migrate.sh`. The server refuses to start on a dirty schema
  or one older than its [`requiredSchemaVersion`](backend/cmd/api-server/main.go#L583).
- **User surfaces** — `frontend/` (Next.js; dashboard, VMs, fabric, billing,
  marketplace, admin), `cli/` (`novacron vm|fabric|marketplace|backup ...`),
  and SDKs in `sdk/go`, `sdk/python` and `sdk/typescript`.

## Production

- **Single host, containers:** `docker-compose.yml` runs Postgres, a one-shot
  migration, the api-server, the frontend, nginx (TLS on 443) and loopback-only
  Prometheus/Grafana; `--profile ai` adds the optional FastAPI engine. Copy
  `.env.production.example` to `.env.production`, fill every secret
  (`openssl rand -hex 32`), then `make prod-config` and `make prod-up`.
- **Fabric nodes on hosts:** `deploy/README.md` covers `install-node.sh`
  (systemd units, TLS between nodes by default), joining, draining, upgrade,
  rollback and backup/restore.
- Container images are published by `.github/workflows/release.yml` on a tag
  (`novacron-api`, `novacron-frontend`, `novacron-migrate`).

## Development

CI (`.github/workflows/ci.yml`) is the gate: the root module under `-race`
against Postgres and stripe-mock, the full `backend/core` short census (with
ONNX Runtime) on x86 and arm64, the frontend (type-check, the full Jest suite,
lint, build), the CLI and SDKs, the AI engine's pytest, the three images, the
compose files, an x86 cirros boot and the two-node fabric acceptance harness.
Locally:

```bash
go build ./... && go vet ./... && go test -race ./...        # root module (set FABRIC_PG*, STRIPE_MOCK_URL for the DB/Stripe tests)
cd backend/core && go vet ./... && go test -short ./...      # core library census
cd frontend && npx tsc --noEmit && npm test && npm run lint && npm run build
sudo bash scripts/fabric/two-node-fabric-test.sh             # live two-node acceptance
```

The two-node harness needs root for namespace/veth work and real qemu; run it
when nothing else on the host is using it. `STATUS.md` records the latest runs.

## Limitations

Not generally available; read `STATUS.md` first — it is the authoritative dated
state record and supersedes `docs/archive/**` (fabricated figures; do not cite).

- **GPU/PCI passthrough: opt-in per node and per VM, never run on hardware.**
  An admin passes host devices to a KVM guest with `pci_devices` (BDFs, at most
  8) on `POST /api/v1/vms`, `novacron vm create --pci-device`, the create
  dialog, or the Go and Python SDKs. Every BDF must be in the creating node's
  `NOVACRON_PCI_ALLOWLIST` (empty, the default, disables passthrough). At start
  the KVM driver (`backend/core/vm/drivers_pci_passthrough.go`) moves each
  device and the other devices of its IOMMU group (which must be listed too;
  NVMe controllers and PCI bridges stay on the host) to `vfio-pci`, all or
  none, and releases them on stop. A passthrough VM cannot be migrated, and a
  backup restore does not carry the devices over. Only tests against a fake
  sysfs tree cover the binding. The shipped systemd unit cannot rebind devices
  (see `deploy/README.md`). `NOVACRON_GPU_PASSTHROUGH=0` only hides the
  advertised capability.
- **Tenancy is enforced in the server.** `vms.organization_id` is written on
  create, and VM, job, transfer, work-unit, migration, network and backup
  routes resolve visibility through `requireOrgScope` / `orgVisible`
  (`backend/cmd/api-server/main.go`; admins are unscoped, other organizations
  get 404). There is no row-level security in postgres.
- **Billing meters, invoices and takes payment links.** Egress, vCPU time
  (`NOVACRON_VCPU_METER_INTERVAL`, KVM guests only), job seconds and migrations
  are recorded in `usage_events`. Each node has its own database, so the node
  that invoices pulls its peers' usage (`POST /api/billing/usage/collect`, or
  implicitly `POST /api/billing/invoices/generate`). Invoices are priced from
  the `NOVACRON_RATE_*` rate card (default 0: unpriced, not free) and can be
  marked paid by an admin or paid through a Stripe Checkout link
  (`STRIPE_SECRET_KEY`, webhook `POST /webhooks/stripe` with
  `STRIPE_WEBHOOK_SECRET`). Stripe has been exercised only against stripe-mock
  and a fake server, never with real keys; there is no dunning.
- **Marketplace.** Operators register, are assigned fabric nodes by an admin,
  and publish offers; buyers order KVM guests on an offer's node
  (`/api/marketplace/*`, pages under `/marketplace` and `/admin/marketplace`,
  `novacron marketplace` in the CLI, `MarketplaceClient` in the TypeScript SDK).
  Usage is invoiced at the offer's snapshot prices and paid out to the operator
  less `NOVACRON_MARKETPLACE_TAKE_RATE` (default 0.12). Orders are KVM guests
  only; fabric jobs and work units stay admin-only.
- **Work units and fabric jobs are native commands, optionally sandboxed.**
  Submission needs an admin JWT and the `X-NovaCron-Trusted-Operator` header.
  With `NOVACRON_PROCESS_SANDBOX=bwrap` the Process driver runs each command
  under bubblewrap: no network, a cleared environment, read-only `/usr` and
  declared paths, a private work directory. The systemd units set it; anywhere
  else it is off unless you set it (`docker-compose.yml` sets `none`). The
  sandbox adds no CPU or memory limit. Input artifacts are SHA-256-addressed and
  verified on arrival, and retries reuse the same checkpoint path, but the
  platform cannot validate what a workload wrote into that checkpoint.
- **VM backups pause the guest and restore locally or onto a peer.** `POST
  /api/vms/{id}/backups` copies a KVM guest's disk with `qemu-img convert`
  while the guest is paused, into `NOVACRON_BACKUP_PATH` (default
  `<STORAGE_PATH>/backups`); `POST /api/v1/backups/{id}/restore` with no
  `node_id` (or this node's) restores locally, and with a registered peer's
  `node_id` that peer fetches the file over `/internal/backups/{id}/file`,
  verifies its size and SHA-256 and builds the VM there (502 when the peer is
  unreachable or the transfer/verification fails, 409 when the file is missing
  or the holder is not registered on the target).
- **Federation and multi-cloud are not built.** `backend/core/federation` and
  `backend/core/multicloud` compile but no import path reaches them from
  `api-server`, because their cloud provider calls cannot be verified without
  a paid cloud account.
- Anything here older than 2026-09-20 is unverified by the current sessions
  (check STATUS.md).