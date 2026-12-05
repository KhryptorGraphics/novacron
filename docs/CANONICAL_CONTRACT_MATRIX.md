# NovaCron Canonical Contract Matrix

This document is the current source of truth for the shipped control-plane surface.
Treat older README sections, feature reports, and alternate entrypoints as historical context unless they match this matrix.

## Environment

| Key | Status | Notes |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | live | Single supported frontend origin input. Example: `http://localhost:8090`. |
| `NEXT_PUBLIC_WS_URL` | compat | Deprecated override still honored by `frontend/src/lib/api/origin.ts`; no deployment sets it. WebSocket origins derive from `NEXT_PUBLIC_API_URL`. |
| `NEXT_PUBLIC_API_BASE_URL` | retired | Do not use for new code. `/api/v1` is derived from `NEXT_PUBLIC_API_URL`. |
| `AUTH_SECRET` | live | Required by the canonical Go API server. |
| `DB_URL` | live | Required by the canonical Go API server. |
| `STORAGE_PATH` | live | Required by the canonical Go API server. |
| `API_PORT` | live | Single listener (default `8090`) serving HTTP, GraphQL and every WebSocket route. There is no separate WebSocket port; `WS_PORT` is retired. |
| `CORS_ALLOWED_ORIGINS` | live | Comma-separated browser origins for CORS and the WebSocket `Origin` check (no-Origin and same-origin requests are always allowed; `*` allows all). |
| `NOVACRON_TRUSTED_PROXIES` | live | Comma-separated IPs/CIDRs of reverse proxies. Only a peer in this list may supply `X-Forwarded-For`/`X-Real-IP`; the client IP is the first untrusted hop walking `X-Forwarded-For` right to left. Unset = trust nobody (the peer address is the client). MUST be set wherever a proxy fronts the API, or every client shares the proxy's login rate-limit bucket. |
| `NOVACRON_LOGIN_RATE_LIMIT` / `NOVACRON_LOGIN_RATE_WINDOW_S` | live | Per-client login attempts per window (default 10 per 300 s; `0` disables). |
| `NOVACRON_MIGRATION_PORT_RANGE` | live | Inclusive LO-HI TCP range for incoming QEMU migration and NBD block-migration listeners; default 49152-49215 (libvirt's default range). Keep it a power-of-two-aligned block so deploy/p2pnet QoS classifies it with one mask. |

## HTTP Surface

| Route | Status | Notes |
| --- | --- | --- |
| `GET /health` | live | Canonical health endpoint. |
| `GET /api/info` | live | Canonical service metadata endpoint. `auth.providers` lists enabled login providers (`["password"]` on this server); the frontend shows provider buttons only for advertised providers. |
| `POST /api/auth/login` | live | Canonical login route. Returns the frontend `AuthResponse`: `token` (HS256 access token carrying a `sid` session claim), `refreshToken` (opaque; only its SHA-256 is stored), `expiresAt`, `user`, `admission`, `memberships`, `selectedCluster`, `session`. The local fabric is the single admitted cluster. |
| `POST /api/auth/register` | live | Canonical registration route. |
| `GET /api/auth/check-email` | live | Canonical email availability route. |
| `POST /api/auth/2fa/verify-login` | live | Completes pending 2FA login challenge; returns the same `AuthResponse` as login. Pending-2FA tokens are rejected by every other authenticated route. |
| `GET /api/auth/me` | live | Authenticated. Current user, memberships, selected cluster and session; requires a token with a live `sid` session. |
| `POST /api/auth/refresh` | live | Public (called when the access token is missing/expired). Body `{refreshToken}`. Rotates the refresh token (compare-and-swap); reusing a rotated token revokes the session. Re-reads the user row: inactive users or credentials changed after the session started → 401. |
| `POST /api/auth/logout` | live | Public. Revokes the session identified by `{refreshToken}`, falling back to the bearer token's `sid`, so logout works with an expired access token. |
| `GET /api/auth/sessions` | live | Authenticated. The caller's unrevoked, unexpired sessions. |
| `GET /api/cluster/admissions` | live | Authenticated. Cluster admissions for the caller (the local fabric). |
| `POST /api/cluster/admissions/select` | live | Authenticated. Selects the admitted cluster for the session. |
| `POST /api/auth/2fa/setup` | live | Authenticated route. |
| `GET /api/auth/2fa/qr` | live | Authenticated route. |
| `POST /api/auth/2fa/verify` | live | Authenticated route. |
| `POST /api/auth/2fa/enable` | live | Authenticated route. |
| `POST /api/auth/2fa/disable` | live | Authenticated route. |
| `GET /api/auth/2fa/status` | live | Authenticated route. |
| `GET/POST /api/auth/2fa/backup-codes` | live | Authenticated route. |
| `POST /auth/login` | compat | Legacy alias retained during gradual cutover. |
| `POST /auth/register` | compat | Legacy alias retained during gradual cutover. |
| `POST /api/auth/forgot-password` | live | Issues a single-use `password_reset` token (sha256-hashed in `auth_tokens`), emails a reset link; always returns a generic success message. 503 when SMTP is unconfigured. |
| `POST /api/auth/reset-password` | live | Consumes a live `password_reset` token: rotates the password hash, revokes sessions, marks the token used. |
| `POST /api/auth/verify-email` | live | Consumes a live `email_verification` token: sets `email_verified = TRUE` and promotes `pending` users to `active`. |
| `POST /api/auth/resend-verification` | live | Re-issues a verification email for unverified accounts; always returns `{"success":true}`. 503 when SMTP is unconfigured. |
| `GET/POST /api/v1/vms` | live | Canonical VM list/create route set. |
| `GET/DELETE /api/v1/vms/{id}` | live | Canonical VM detail/delete route set. |
| `POST /api/v1/vms/{id}/start` | live | Canonical VM action route. |
| `POST /api/v1/vms/{id}/stop` | live | Canonical VM action route. |
| `POST /api/v1/vms/{id}/pause` | live | Canonical VM action route. |
| `POST /api/v1/vms/{id}/resume` | live | Canonical VM action route. |
| `POST /api/v1/vms/{id}/restart` | live | Canonical VM action route. |
| `GET /api/v1/vms/{id}/metrics` | live | Canonical VM metrics route. |
| `POST /api/v1/vms/{id}/backups` | live | Operator role, VM in the caller's org scope (404 otherwise). KVM guests on this node only (400 for process VMs, 409 `vm is not on this node`, 409 `vm has no disk image`, 409 while another backup of the VM is running). Answers 202 `{backup_id, status:"running"}`; the guest is paused while `qemu-img convert` copies its disk to `NOVACRON_BACKUP_PATH`. |
| `GET /api/v1/vms/{id}/backups` | live | `{"backups":[...]}` newest first, org-scoped. |
| `GET /api/v1/backups` | live | `{"backups":[...]}` newest first, org-scoped; admins see all and the file `path`. |
| `GET/DELETE /api/v1/backups/{id}` | live | Org-scoped (404 outside it). Delete: operator role; removes the file and the row; 409 while running or when the backup lives on another node. |
| `POST /api/v1/backups/{id}/restore` | live | Operator role. Body `{name}` (required). 409 unless completed, 409 `backup lives on node <id>` unless held by this node, 409 when the file is missing. Creates a new VM from the backup on this node; 201 with the VM. |
| `GET /api/v1/monitoring/metrics` | live | Canonical monitoring summary route used by the routed monitoring dashboard. |
| `GET /api/v1/monitoring/vms` | live | Canonical monitoring VM summary route used by the routed monitoring dashboard. |
| `GET /api/v1/monitoring/alerts` | live | Recent alerts from the in-process alert store (VM errors, healing events and host CPU/memory/disk threshold alerts), the same events pushed on `/api/ws/alerts`. Each carries `id` and `acknowledged`. |
| `POST /api/v1/monitoring/alerts/{id}/acknowledge` | live | Operator/admin marks a stored alert acknowledged (`acknowledged`, `acknowledged_by`, `acknowledged_at`; a repeat keeps the first). 404 when the alert is no longer held, 403 for viewers. Also on `/api/...`. |
| `GET /api/v1/networks` | live | Networks catalog (migration `000018_networks`): NovaCron-managed host bridges of this node. `vm_count` is org-scoped for non-admins. |
| `POST /api/v1/networks` | live | Admin/super-admin. Body `{name, cidr, gateway?, vlan_id?, mtu?}`; inserts the row and provisions the bridge (`ncbr-<id prefix>`, optional 802.1Q port on `NOVACRON_NETWORK_UPLINK`, qemu-bridge-helper ACL) in one transaction. 409 on duplicate name / overlapping CIDR / host conflicts. |
| `GET/DELETE /api/v1/networks/{id}` | live | Delete is admin-only and refused (409, `vm_ids`) while any VM has `network_id` set to it; otherwise removes the bridge and the row together. |
| `POST /api/v1/vms` `network_id` | live | Bridges the KVM guest's primary NIC onto that catalog network (`-netdev bridge`); persisted in `vms.network_id`. Forces local placement (the catalog is node-local). |
| `GET/POST /api/v1/vms/{vm_id}/interfaces` | live | Canonical VM interface list/attach route set. |
| `GET/PUT/DELETE /api/v1/vms/{vm_id}/interfaces/{id}` | live | Canonical VM interface detail/update/delete route set. |
| `/api/vms*` and `/api/monitoring/*` | compat | Legacy secure aliases retained during gradual cutover. |
| `/api/networks*` and `/api/vms/{vm_id}/interfaces*` | compat | Legacy secure aliases retained during gradual cutover. |
| `/api/security/*` | live | Canonical admin/security surface. Requires auth and admin/super-admin roles. Includes event acknowledgement, compliance recheck/export, manual incidents, audit export, and RBAC assignment. |
| `/api/admin/security/*` | live | Canonical alias for admin/security UI. Requires auth and admin/super-admin roles and mirrors `/api/security/*`. |
| `/api/admin/users*` | live | Canonical admin-only user management surface. Supports list/create/update/delete plus role assignment. |
| `POST /graphql` | live | Public release GraphQL surface is storage-backed volume operations only: `volumes`, `createVolume`, and `changeVolumeTier`. VM/cluster resolvers, subscriptions and `schema.graphql` were removed. |
| `/api/orchestration/*` | live | Admin/super-admin only (autoscaling, policies, placement, healing). Healing: only VM targets are healed: restart goes through the VM restart supervisor (honors user stops, restart policy `no`, and exhausted retries); migrate queues a fabric transfer to a reachable peer. Service/node/cluster targets, scaling and failover return an explicit unsupported error. |

## Billing & Invoicing Surface

Metering is real and node-local: each node books its own guests into its own
`usage_events` table (migration `000010`), and an invoice on the control-plane
node first pulls the other nodes' events over the internal RPC below. Routes
are on `/api` (the authenticated router).

| Route | Status | Notes |
| --- | --- | --- |
| `GET /api/billing/usage` | live | Authenticated. Raw measured events for the caller's org (admins: all orgs, or `?org_id=`). |
| `GET /api/billing/usage/summary` | live | Authenticated. Aggregates + estimated cost for the caller's org over a window; the rate card is operator-configured via `NOVACRON_RATE_*` (0 = unpriced, not free). |
| `POST /api/billing/usage/collect` | live | Admin/super-admin. Pulls every peer's locally-produced usage events into this node (idempotent via `origin_node_id`/`origin_event_id`); returns per-peer `{imported, error}`. |
| `GET /internal/billing/usage` | live | Node-to-node (shared internal secret, off-JWT). Paged read of this node's local events (`?after=&limit=`, capped 5000). |
| `POST /api/billing/invoices/generate` | live | Admin/super-admin. Body `{org_id?, period_start?, period_end?}`; empty period = previous UTC month, empty org = every org with usage. Collects peers first. Idempotent per (org, period). |
| `GET /api/billing/invoices` | live | Authenticated. The caller's org's invoices (admins: all, or `?org_id=`), newest first, `?status=` filter. |
| `GET /api/billing/invoices/{id}` | live | Authenticated, org-scoped; another org's invoice answers 404. Includes priced `lines`. |
| `POST /api/billing/invoices/{id}/pay` | live | Authenticated, org-scoped. Stripe checkout session; 503 when no gateway is configured, 409 unless the invoice is open. |
| `POST /api/billing/invoices/{id}/mark-paid` | live | Admin/super-admin. Body `{reference}` (required); 409 unless open. |
| `POST /api/billing/invoices/{id}/void` | live | Admin/super-admin. 409 unless open. |
| `POST /webhooks/stripe` | live | Public (no JWT). Signature-verified (`Stripe-Signature`); a completed checkout session marks the open invoice paid. |
| `GET /api/marketplace/operators` | live | Admin/super-admin. `{"operators":[...]}` newest first. |
| `POST /api/marketplace/operators` | live | Operator role. Registers the caller's organization (`display_name` 3..80 required, `description`, `contact_email`, `stripe_account_id` acct_...); 409 if already registered. |
| `GET/PUT /api/marketplace/operators/me` | live | Operator role. Read or update the caller's operator profile; 404 when not registered. |
| `PUT /api/marketplace/operators/{org_id}/status` | live | Admin/super-admin. Body `{"status":"active"|"suspended"}`; suspension hides the operator's offers and blocks new orders. |
| `GET /api/marketplace/nodes` | live | Authenticated. Admin: every fabric node with its operator or null; others: nodes assigned to their organization. `{"nodes":[...]}`. |
| `PUT /api/marketplace/nodes/{node_id}` | live | Admin/super-admin. Body `{"operator_organization_id"}` assigns (400 unknown operator); empty releases; 409 while a non-retired offer uses the node or a retired one has order history. |
| `GET /api/marketplace/offers` | live | Authenticated. Active offers of active operators (`?mine=1`: the caller's own in any status); filters `q, arch, min_vcpus, min_memory_mb, max_price, tag`; `sort=price|rating|capacity`. |
| `GET /api/marketplace/offers/{id}` | live | Authenticated. Offer plus newest 50 `reviews`; unlisted offers only to their operator and admins (else 404). |
| `POST /api/marketplace/offers` | live | Operator role, registered and active operator; `node_id` must be assigned to the caller's organization (403). Created as draft. |
| `PUT /api/marketplace/offers/{id}` | live | Operator role, owning organization (else 404). Existing orders keep their price snapshot. |
| `POST /api/marketplace/offers/{id}/status` | live | Owning organization: draft->active, active<->paused, any->retired (else 409); admins may only pause another operator's offer (403). |
| `POST /api/marketplace/orders` | live | Operator role. Creates a KVM guest on the offer's node with a price and take-rate snapshot: 404 unlisted offer, 400 over maxima, 503 node unreachable, 409 no capacity, 502 create failed (order marked failed). |
| `GET /api/marketplace/orders` | live | Authenticated. `?role=buyer` (default) own purchases, `?role=operator` orders on own offers; admin without role (or `role=all`) sees all. Active orders are refreshed against their guest (`vm_state`). |
| `GET /api/marketplace/orders/{id}` | live | Buyer organization, the offer's operator, or admin (else 404); refreshed `vm_state`. |
| `POST /api/marketplace/orders/{id}/stop`, `/start`, `/cancel` | live | Operator role, buyer organization or admin; 409 unless active. Local VM manager or peer RPC; cancel deletes the guest and its vms row, then marks the order cancelled. |
| `POST /api/marketplace/orders/{id}/review` | live | Buyer organization. `rating` 1..5, `comment` <= 2000; order must have started and be completed/cancelled (409); one review per order (409). |
| `POST /api/marketplace/payouts/generate` | live | Admin/super-admin. One accrued payout per operator from marketplace lines of paid invoices not yet paid out; stamps those lines. `{"payouts":[...new]}`. |
| `GET /api/marketplace/payouts` | live | Operator role: own payouts; admin: all. |
| `POST /api/marketplace/payouts/{id}/pay` | live | Admin/super-admin. 409 unless accrued. Stripe transfer when configured and the operator has a Stripe account, else body `{"reference"}` required (400) and provider `manual`. |
| `GET /api/marketplace/earnings` | live | Operator role. Net `pending_cents`, `accrued_cents`, `paid_cents`, `by_offer[]`, `monthly[]` (last 12 months). |
| `GET /api/marketplace/admin/stats` | live | Admin/super-admin. `gmv_cents`, `fee_cents`, `operators`, `active_offers`, order counts by status. |

## WebSocket Surface

WebSocket routes are served on `API_PORT`. Authentication: an `Authorization: Bearer <token>` header, or, for browsers (which cannot set handshake headers), the subprotocol pair `Sec-WebSocket-Protocol: bearer, <token>`; the server echoes `bearer`. Tokens in query strings are not accepted. Same fail-closed rules as HTTP (expired/revoked/pending-2FA tokens → 401 before upgrade). The `Origin` header must be absent, same-origin, or listed in `CORS_ALLOWED_ORIGINS`.

| Route | Status | Notes |
| --- | --- | --- |
| `GET /api/ws/console/{vmId}` | live | Canonical console channel. |
| `GET /api/ws/metrics` | live | Canonical metrics stream: `{type:"metric", source, metrics, timestamp}` per client at `?interval=` (1–300 s), filtered by `?sources=`. Host metrics are sampled by one shared sampler. |
| `GET /api/ws/alerts` | live | Canonical alert stream: `{type, data, timestamp}` with `type` `security_alert` (VM errors, healing events, heartbeat-detected node unreachable/reachable after 3 missed/1 good probe, triggered autoscaler scale-up/down) or `vm_status` (`data.id/status/previous_status`). Fanned out to every subscriber; slow clients are disconnected. |
| `GET /api/ws/logs` | live | Canonical log stream: api-server log entries at or above `LOG_STREAM_LEVEL` (default `info`) as `{type:"log", source:"system", level, message, timestamp, component:"api-server", vm_id?, labels}`; filters `?level=`, `?components=`, `?vm_id=`. Best-effort: entries are dropped when the broadcast queue is full. |
| `GET /api/ws/logs/{source}` | live | Canonical source-scoped log stream. |
| `GET /api/ws/security/events` | live | Canonical security event stream. |
| `/ws/console/*`, `/ws/metrics`, `/ws/alerts`, `/ws/logs*` | compat | Legacy websocket aliases retained during gradual cutover. |
| `GET /api/security/events/stream` | compat | Legacy security websocket alias retained during gradual cutover. |
| `GET /api/ws/admin` | deferred | Frontend code still references this channel, but the canonical server does not expose it. |
| `GET /ws/events/v1` | deferred | Legacy generic event stream is not part of the canonical server. |
| `GET /api/ws/vms*` | deferred | Frontend assumptions exist; canonical server does not expose these channels yet. |
| `GET /api/ws/network*` | deferred | Frontend assumptions exist; canonical server does not expose these channels yet. |
| `GET /api/ws/storage*` | deferred | Frontend assumptions exist; canonical server does not expose these channels yet. |
| `GET /api/ws/jobs*` | deferred | Frontend assumptions exist; canonical server does not expose these channels yet. |
| `GET /api/ws/ai/*` | deferred | Frontend assumptions exist; canonical server does not expose these channels yet. |

## Notes for Implementation

- New frontend work should build URLs through `frontend/src/lib/api/origin.ts`.
- Frontend realtime helpers should fail closed for `deferred` websocket channels instead of opening speculative connections.
- The routed dashboard should expose only canonical VM, monitoring, storage, and security surfaces. Experimental fabric, AI, topology, mobile, and deferred realtime views are not part of the release path.
- The routed admin surface is restricted to canonical `security`, `roles & permissions`, and `audit` tabs. `/admin/users`, `/admin/analytics`, and `/admin/config` redirect back to `/admin`.
- The routed `/users` page is admin-only and backed exclusively by `/api/admin/users*`.
- The routed `/network` page is narrowed to live inventory and interface attachment operations only. Topology, QoS, and traffic analytics remain deferred.
- The routed `/analytics` page is read-only and composed from live dashboard domains; it must not synthesize historical trends or mock charts.
- The routed `/settings` page is limited to account and security controls, including the canonical 2FA flow.
- `/core/vms` is a compatibility route that intentionally renders the same canonical implementation as `/vms`.
- The routed storage surface is volume-only. Pools, snapshots, deletion, and storage realtime channels are intentionally out of scope for the release candidate. VM disk backups are full qcow2 copies taken with the guest paused (`/api/v1/vms/{id}/backups`); restores are local to the node that holds the backup file.
- New backend work should extend canonical paths first and add compat aliases only when required by the gradual cutover plan.
- If a route or channel is not marked `live` or `compat` here, treat it as unsupported until it is explicitly implemented and promoted.
- The API server refuses to boot unless golang-migrate's `schema_migrations` reports a clean (non-dirty) version at or above the migration it requires (currently `000018_networks`). Apply `database/migrations` first (the `novacron/migrate` image / `database/migrate.go`).
- Catalog networks are re-provisioned at api-server boot (`reconcileNetworks`), since host bridges do not survive a reboot. Provisioning needs `CAP_NET_ADMIN`; the qemu-bridge-helper allow list is kept under `NOVACRON_QEMU_BRIDGE_ACL_DIR` (default `/etc/qemu`, `none` to manage `bridge.conf` by hand).
- `backend/cmd/api-server` is the only control-plane server binary. `backend/cmd/core-server` and its `backend/api/vm` handlers were retired; `backend/core/cmd/novacron` is the hypervisor node agent (`-listen`, health at `/healthz`).
