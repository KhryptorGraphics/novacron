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
| `AUTH_MAX_SESSIONS_PER_USER` | live | Live sessions (refresh tokens) per user, 1..1000, default 5. Each new session revokes the user's oldest live sessions beyond it. |
| `NOVACRON_AUDIT_RETENTION` | live | Security audit events older than this Go duration are deleted hourly (default `8760h`, minimum `24h`, `0` keeps all); manual incidents and acknowledgements are kept. |
| `NOVACRON_MIGRATION_PORT_RANGE` | live | Inclusive LO-HI TCP range for incoming QEMU migration and NBD block-migration listeners; default 49152-49215 (libvirt's default range). Keep it a power-of-two-aligned block so deploy/p2pnet QoS classifies it with one mask. |

## HTTP and WebSocket Surface

Every route the canonical server registers has exactly one row below, and every `live`/`compat`/`unsupported` row is registered: `backend/cmd/api-server/route_inventory_test.go` walks the live router, compares it with these tables and with `backend/api/openapi.yaml` in both directions, and probes each route anonymously, as a viewer and as an operator to check the Access column. A row is one method and one path template (gorilla/mux syntax).

Access: `public` no credential; `user` any authenticated account (pending-2FA, expired or revoked tokens answer 401); `operator` role operator, admin or super-admin; `admin` role admin or super-admin; `node` node-to-node credential in `X-Migration-Secret`; `signed` a signed message instead of a credential (fabric join, Stripe webhook). Roles: `viewer`, `readonly` and `user` read; `operator` also mutates; `admin`/`super-admin` see every organization. Gates check role names only: a custom role passes none of them (like `readonly`), and role permissions are not enforced. Status: `live` canonical, `compat` alias kept for the gradual cutover, `unsupported` registered but always answers 501 (left out of `openapi.yaml`).

### Probes and service metadata

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | public | live | Backward-compatible health: database ping plus storage check; 200 healthy, 503 otherwise. |
| `GET` | `/livez` | public | live | 200 while the process serves requests. |
| `GET` | `/readyz` | public | live | 200 once startup finished, the server is not draining and the database answers; 503 otherwise. |
| `GET` | `/api/info` | public | live | Version and `auth.providers` (`["password"]`); the frontend shows provider buttons only for advertised providers. |

### Authentication and sessions

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `POST` | `/api/auth/login` | public | live | Returns the frontend `AuthResponse`: `token` (HS256 access token with a `sid` session claim), `refreshToken` (opaque; only its SHA-256 is stored), `expiresAt`, `user`, `admission`, `memberships`, `selectedCluster`, `session`. Rate-limited per client (`NOVACRON_LOGIN_RATE_LIMIT`). A 2FA account gets a pending challenge instead. Each new session revokes the user's oldest live sessions beyond `AUTH_MAX_SESSIONS_PER_USER` (default 5, 1..1000). |
| `POST` | `/api/auth/register` | public | live | Body `{email, password, username?, firstName?, lastName?, phone?, organizationName?}`. Creates a `viewer` account in a new organization of its own, named `organizationName` (else the username), stores the name and phone, and returns the stored values (over-long values answer 400). The username defaults to the email's local part, suffixed while taken; only a taken email or explicit `username` answers 409. Off unless `NOVACRON_ALLOW_REGISTRATION` is set (403 `registration is disabled`); rate-limited per client. |
| `GET` | `/api/auth/check-email` | public | live | `?email=`; answers whether the address is free. |
| `POST` | `/api/auth/2fa/verify-login` | public | live | Body `{temp_token, code}` from the pending challenge; returns the same `AuthResponse` as login. Pending-2FA tokens are refused by every other authenticated route (401 for a wrong or mismatched token). |
| `GET` | `/api/auth/me` | user | live | User (including `firstName`, `lastName`, `phone`, `organizationName`), memberships, selected cluster and session; needs a token with a live `sid` session. |
| `POST` | `/api/auth/refresh` | public | live | Body `{refreshToken}`. Compare-and-swap rotation; reusing a rotated token revokes the session. Inactive users or credentials changed after the session started answer 401. |
| `POST` | `/api/auth/logout` | public | live | Revokes the session named by `{refreshToken}`, falling back to the bearer token's `sid`, so logout works with an expired access token. |
| `GET` | `/api/auth/sessions` | user | live | The caller's unrevoked, unexpired sessions, with the sign-in `ipAddress` and `userAgent` and `current` marking the request's own. |
| `DELETE` | `/api/auth/sessions/{id}` | user | live | Revokes one of the caller's live sessions: its access and refresh tokens stop working. Any other id, including another user's, answers 404. |
| `POST` | `/api/auth/sessions/revoke-others` | user | live | Revokes every live session of the caller except the request's own; `{"revoked": n}`. |
| `POST` | `/api/auth/forgot-password` | public | live | Issues a single-use `password_reset` token (SHA-256 in `auth_tokens`) and emails a link; always a generic success. 503 when SMTP is unconfigured. |
| `POST` | `/api/auth/reset-password` | public | live | Consumes a live `password_reset` token: rotates the hash, revokes sessions, marks the token used. |
| `POST` | `/api/auth/verify-email` | public | live | Consumes a live `email_verification` token: `email_verified = TRUE`, `pending` users become `active`. |
| `POST` | `/api/auth/resend-verification` | public | live | Always `{"success":true}`; 503 when SMTP is unconfigured. |
| `POST` | `/api/auth/2fa/setup` | user | live | Creates a TOTP secret for the caller. |
| `GET` | `/api/auth/2fa/qr` | user | live | QR code for the pending TOTP secret. |
| `POST` | `/api/auth/2fa/verify` | user | live | Checks a code against the caller's secret. |
| `POST` | `/api/auth/2fa/enable` | user | live | Enables 2FA after a valid code. |
| `POST` | `/api/auth/2fa/disable` | user | live | Disables 2FA for the caller. |
| `GET` | `/api/auth/2fa/status` | user | live | Whether 2FA is enabled for the caller. |
| `GET` | `/api/auth/2fa/backup-codes` | user | live | The caller's unused backup codes. |
| `POST` | `/api/auth/2fa/backup-codes` | user | live | Replaces the caller's backup codes. |
| `GET` | `/api/cluster/admissions` | user | live | The caller's admissions (the local fabric is the single admitted cluster). |
| `POST` | `/api/cluster/admissions/select` | user | live | Selects the admitted cluster for the session. |

### Virtual machines

Canonical under `/api/v1`; every route here is also mounted under `/api` as a compat alias (listed in [Compat aliases](#compat-aliases)). Mutations need the operator role; every VM is scoped to the caller's organization (another organization's VM answers 404) and admins see all.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/vms` | user | live | `{"vms":[...], "limit", "offset", "has_more"}`: VMs of the caller's organization (admins: all), newest first. Paged: `?limit=` (default 100, max 1000; out of range 400) and `?offset=`. |
| `POST` | `/api/v1/vms` | operator | live | Body `name` (required), `vcpus` (1..256), `cpu_shares`, `memory_mb`, `disk_size_gb`, `image`, `tags`, `node_id` (`""`/`auto`/`cluster` = best-fit placement across the fabric; a peer id dispatches there), `network_id` (forces local placement), `organization_id` (admins only; others must match their claim, else 403), `pci_devices` (host PCI BDFs passed through to the guest, at most 8: admin/super-admin only, else 403; each in the creating node's `NOVACRON_PCI_ALLOWLIST`, else 400; automatic placement then stays on this node, and the VM cannot be migrated). A node in maintenance (draining or drained, see `/api/nodes/{id}/drain`) takes no new VMs: automatic placement skips it, and a `node_id` (or local placement) on one answers 409 `node_out_of_service`. `image` is the FILE NAME of a boot image in the creating node's images directory (`<storage>/images`, see `GET /api/images`): anything else (a path, `..`, a QEMU protocol string, a symlink, a directory) answers 400 `image must be the name of a file in the node's image directory`; empty = blank disk. 201 with the VM, `placed_on`, `placed_by`. |
| `GET` | `/api/v1/vms/{id}` | user | live | Org-scoped detail including `vcpus`. |
| `DELETE` | `/api/v1/vms/{id}` | operator | live | Deletes the guest, then its row; a driver failure keeps the row (500). |
| `POST` | `/api/v1/vms/{id}/start` | operator | live | Drives the VM manager and persists the resulting state. A fabric job's VM on a node in maintenance answers 409 `node_out_of_service`. |
| `POST` | `/api/v1/vms/{id}/stop` | operator | live | Stop a VM. |
| `POST` | `/api/v1/vms/{id}/pause` | operator | live | Pause a VM. |
| `POST` | `/api/v1/vms/{id}/resume` | operator | live | Resume a VM. |
| `POST` | `/api/v1/vms/{id}/restart` | operator | live | Restart a VM. A fabric job's VM on a node in maintenance answers 409 `node_out_of_service` and keeps running. |
| `GET` | `/api/v1/vms/{id}/metrics` | user | live | Org-scoped (404 otherwise). Latest `vm_metrics` sample: `{id, cpu_usage, memory_usage}`, both percent; 204 when no sample exists. |
| `GET` | `/api/v1/vms/{id}/metrics/history` | user | live | Org-scoped (404 otherwise). `?range=` `1h` (default), `6h`, `24h` or `7d` (anything else 400): `{id, range, step_seconds, points:[{timestamp, cpu_usage, memory_usage}]}`, percentages averaged into bins of 30 s, 2 min, 5 min or 30 min (at most 337 points), oldest first; a bin without samples is absent and an unmeasured average is `null`. |
| `POST` | `/api/v1/vms/{id}/migrate` | operator | live | Body `{target_node, migration_type?, target_addr?}`. `uri` is never accepted (400 `uri is not accepted; the migration URI is chosen by the server`). A VM with PCI passthrough devices answers 409. `migration_type` is `live` (default) or `block` (copies the disk too); anything else, `offline` included, is 400 (also on `migrate/async` and `/api/transfers`). `target_node` must be a registered fabric peer other than this node (400 otherwise); a node in maintenance answers 409 `node_out_of_service`. `target_addr` must equal the registered address of a fabric peer (400 otherwise, before any outbound request). Same-architecture gate: 422 `migration_arch_mismatch`; an unknown target architecture adds a `warnings` entry. On success the source row is removed once the destination reports the VM registered (`/internal/migrate/registration`, up to 60 s); otherwise 502 `migration completed but the destination did not confirm the VM registration; the source VM row was kept`. The destination learns an organization it has not seen (a row with the same id) in the transaction that registers the VM. |
| `POST` | `/api/v1/vms/{id}/migrate/async` | operator | live | Same body, refusals and registration check as the synchronous route; answers 202 `{job_id}`. A job's `error` has peer addresses redacted. |
| `GET` | `/api/v1/migrate/jobs/{job_id}` | user | live | Org-scoped job record (persisted; survives restarts). |
| `GET` | `/api/v1/vms/{vm_id}/interfaces` | user | live | List a VM's interface records, each with `network_id` and `bridge_name` of the catalog network it names (`null` when none) and `status: "recorded"`. |
| `POST` | `/api/v1/vms/{vm_id}/interfaces` | operator | live | Record an interface (`{name, mac_address, ip_address?, network_id?}`). Records are bookkeeping: nothing changes on the host or in the guest (a VM's network is chosen at create). `network_id` must be a catalog network of the VM's organization or a shared one (400 otherwise); its bridge name is stored. |
| `GET` | `/api/v1/vms/{vm_id}/interfaces/{id}` | user | live | Get an interface record. |
| `PUT` | `/api/v1/vms/{vm_id}/interfaces/{id}` | operator | live | Update a record (`name`, `ip_address`, `network_id`, same rule as create); answers the stored record. |
| `DELETE` | `/api/v1/vms/{vm_id}/interfaces/{id}` | operator | live | Delete an interface record. |
| `GET` | `/api/v1/networks` | user | live | Catalog networks (NovaCron-managed host bridges of this node, migrations `000018`, `000024`). Each carries `organization_id` and `shared`; non-admins see their organization's networks and shared ones (admins all); `vm_count` is org-scoped for non-admins. |
| `POST` | `/api/v1/networks` | admin | live | Body `{name, cidr, gateway?, vlan_id?, mtu?, organization_id?, shared?}`; `organization_id` defaults to the admin's organization, else the default organization (400 when it names none); inserts the row and provisions the bridge (`ncbr-<id prefix>`, optional 802.1Q port on `NOVACRON_NETWORK_UPLINK`, qemu-bridge-helper ACL) in one transaction. 409 on a duplicate name, overlapping CIDR or host conflict. A VM (`POST /vms` `network_id`) attaches only to a network of its own organization or a shared one; any other answers 400 like an unknown network. |
| `GET` | `/api/v1/networks/{id}` | user | live | Get a network; 404 outside the caller's organization unless shared. |
| `PATCH` | `/api/v1/networks/{id}` | admin | live | Body `{"shared": bool}`. Making a network private is refused with 409 (`vm_ids`) while VMs of other organizations use it. Networks that existed before `000024` belong to the default organization and are not shared. |
| `DELETE` | `/api/v1/networks/{id}` | admin | live | Refused with 409 (`vm_ids`) while a VM uses it; otherwise removes the bridge and the row together. |

### VM backups

Canonical under `/api/v1`, compat under `/api`. A backup is a full qcow2 copy taken with the guest paused (`qemu-img convert`) into `NOVACRON_BACKUP_PATH`; the file lives on the node that took it.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/vms/{id}/backups` | operator | live | KVM guests on this node only (400 for process VMs, 409 `vm is not on this node`, 409 `vm has no disk image`, 409 while another backup of the VM runs). 202 `{backup_id, status:"running"}`. |
| `GET` | `/api/v1/vms/{id}/backups` | user | live | `{"backups":[...], "limit", "truncated"}` newest first, org-scoped; `?limit=` (default 1000, max 10000). |
| `GET` | `/api/v1/backups` | user | live | Org-scoped, newest first; admins see all and the file `path`. `?limit=` (default 1000, max 10000); answers `{backups, limit, truncated}`. |
| `GET` | `/api/v1/backups/{id}` | user | live | Org-scoped (404 outside it). |
| `DELETE` | `/api/v1/backups/{id}` | operator | live | Removes the file and the row; 409 while running or when the backup lives on another node. |
| `POST` | `/api/v1/backups/{id}/restore` | operator | live | Body `{name, node_id?}` (`name` required). Empty or this node's `node_id`: the backup must be held here and is restored locally. A registered peer's `node_id`: that peer fetches the file over `/internal/backups/{id}/file`, verifies size and SHA-256 and builds the VM (cross-node restore). 400 unknown node; 409 unless completed, when the file is missing, or when the holder is not registered on the target; 502 `peer node <id> unreachable`, or transfer/verification or peer create failure (`restore on node <id> failed (peer answered <status>): <message>`, the peer's message with addresses redacted; a peer 4xx keeps its status); 503 no node credential. 409 `node_out_of_service` when the restoring node is in maintenance. 201 with the VM. |
| `POST` | `/api/v1/backups/import` | admin | live | Re-registers backup files from their `<id>.json` sidecars in this node's backup directory after verifying SHA-256; answers `{imported, skipped, rejected}` with reasons; idempotent. |

### Monitoring and alerts

Canonical under `/api/v1`, compat under `/api`.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/monitoring/metrics` | user | live | This node's CPU, memory, disk, network (MiB/s) and load sample used by the routed dashboard. `?timeRange=<seconds>` (60 to 604800) adds `history`: `{rangeSeconds, bucketSeconds, points:[{timestamp, cpuUsage, memoryUsage, diskUsage, networkUsage}]}` averaged from this node's `node_metrics` samples (7 days kept by default); a bucket without samples has null values. |
| `GET` | `/api/v1/monitoring/vms` | user | live | `{"vms":[...], "limit", "offset", "has_more"}`: org-scoped VMs with their latest sample (`cpuUsage`, `memoryUsage` omitted when unmeasured), newest first. Paged like `GET /api/v1/vms`. |
| `GET` | `/api/v1/monitoring/alerts` | user | live | The in-process alert store (VM errors, healing events, host CPU/memory/disk threshold alerts): the same events pushed on `/api/ws/alerts`; each carries `id`, `acknowledged` and, for a VM's alert, `organization_id`. Non-admins see only their organization's VM alerts; host, node and autoscaler alerts are admin-only. |
| `POST` | `/api/v1/monitoring/alerts/{id}/acknowledge` | operator | live | Sets `acknowledged`, `acknowledged_by`, `acknowledged_at` (a repeat keeps the first); 404 when the alert is no longer held or is outside the caller's scope (another organization's alert, or an infrastructure alert for a non-admin). |

### Fabric: cluster, images, compute and transfers

Under `/api` only. Addresses of peers and per-node VM counts are fabric-internal: only admins see them on the inventory routes.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/cluster` | user | live | Per-node capacity plus an aggregate (the SUM of independent nodes, not one pool). Admins also get each node's `addr` and `vm_count` and the aggregate `vm_count`. A node in maintenance carries `drain_state` (`draining` or `drained`). |
| `GET` | `/api/cluster/nodes` | user | live | Capacity, reachability and measured link profile (RTT, inbound/outbound throughput, staleness) per node; `addr` and `vm_count` for admins only; `drain_state` for a node in maintenance. |
| `GET` | `/api/cluster/links` | user | live | Directional throughput and measurement ages per peer; `addr` for admins only. |
| `GET` | `/api/images` | user | live | `?node_id=` (default this node; a peer must be registered, else 404): `{node_id, images:[{name, size_bytes, format}]}` from that node's images directory (`<storage>/images`); `format` is `qcow2` or `raw` by magic. A peer is asked over `/internal/images`; 502 when it does not answer. |
| `GET` | `/api/nodes/{id}` | admin | live | `{node_id, drain_state, vm_count, jobs_running}` (`vm_count` leaves out finished job VMs), from this node's database for itself; a registered peer is asked over `/internal/nodes/{id}` and its own answer is relayed. 404 when `{id}` is neither this node nor a registered peer; 409 when the peer cannot be asked. |
| `POST` | `/api/nodes/{id}/drain` | admin | live | Moves every drainable VM off the node through the transfer machinery (median-bandwidth peer first, same-architecture peers in service only); 202 with `migration_ids` and counts; 409 when already draining. Fabric jobs and work units cannot migrate: the drain waits for the running ones (`jobs_running`) and ignores finished ones. A peer id is forwarded to that peer, which drains itself (`migration_ids` are that node's transfers); 409 when it cannot be asked, and nothing is reported drained from this node's database. While draining or drained the node takes no new VMs or inbound migrations (409 `node_out_of_service`). |
| `POST` | `/api/nodes/{id}/activate` | admin | live | Returns a draining or drained node to service (also one left `draining` by a restart); the drain's queued migrations are cancelled and VMs it parked as `migrating` get their state back. 200 `{node_id, drain_state, migrations_cancelled, vms_restored}`; 404 unknown; 409 when not draining or drained. A peer id is forwarded to that peer; 409 when it cannot be asked. |
| `GET` | `/api/transfers` | user | live | Admission-controlled migrations with the measured link budget and compression decision; org-scoped. |
| `POST` | `/api/transfers` | operator | live | Body `{kind:"migration", vm_id, target_node, bytes_estimated?, migration_type?, compression_override?}`; org-scoped VM (404 outside it); same-architecture gate (422); a target in maintenance answers 409 `node_out_of_service`. 202 with the transfer. |
| `GET` | `/api/transfers/{id}` | user | live | Org-scoped. |
| `GET` | `/api/compute/jobs` | user | live | Org-scoped. Each job's `status` comes from its executing node, asked once per job within a 3 s budget: concurrently per node (at most 4 calls per node), skipping a peer the heartbeat holds as unreachable and the rest of a node's jobs after its first failed call; a job not answered (or whose node is not registered) keeps its stored `status` with `status_stale: true`. `placed_by` records the placement decision. |
| `POST` | `/api/compute/jobs` | admin | live | Native command run by the process driver on the placed node (sandboxed with `NOVACRON_PROCESS_SANDBOX=bwrap`). Admins only, and only from trusted operator hosts. 503 when no node fits or a pinned node is unreachable; 409 `node_out_of_service` for a pinned node in maintenance (placement skips such nodes); other failures are a 500 with a request id. |
| `GET` | `/api/compute/jobs/{id}` | user | live | Org-scoped; live status from the executing node, log tails, `placed_by` (the placement decision), and `exit_reason` when the process driver ended the job (e.g. a memory limit). |
| `POST` | `/api/compute/jobs/{id}/cancel` | user | live | Org-scoped; 502 when the executing node cannot stop it. |
| `POST` | `/api/compute/work-units` | admin | live | Content-addressed inputs, checkpoint/retry; body includes `limits: {memory_mb, cpus, pids}` (process-driver resource limits). Admins only, trusted operator hosts. 409 `node_out_of_service` for a pinned node in maintenance. |
| `POST` | `/api/compute/work-units/artifacts` | admin | live | Stores an input by SHA-256. |
| `GET` | `/api/compute/work-units/{id}` | user | live | Org-scoped; attempts, checkpoint state, logs and `exit_reason`. |
| `POST` | `/api/compute/work-units/{id}/retry` | admin | live | Restarts from the checkpoint; 409 when attempts are exhausted or it still runs, and 409 `node_out_of_service` while the unit's node is in maintenance (no attempt is spent). |

### Administration, security and orchestration

`/api/admin/security/*` mirrors `/api/security/*` for the admin UI.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/admin/users` | admin | live | List users. |
| `POST` | `/api/admin/users` | admin | live | Create a user. |
| `PUT` | `/api/admin/users/{id}` | admin | live | `role` is any role in the roles catalog, stored as given; unknown roles answer 400. |
| `DELETE` | `/api/admin/users/{id}` | admin | live | Delete a user. |
| `POST` | `/api/admin/users/{id}/roles` | admin | live | `{"roles":[role]}`: exactly one catalog role (a user holds one), else 400. |
| `POST` | `/graphql` | admin | live | Storage-backed volume operations only: `volumes`, `createVolume`, `changeVolumeTier`, `deleteVolume`. Volumes are standalone files, not attached to VMs (`createVolume` with `vmId` is 400); a tier is a label (`changeVolumeTier` moves no data); `deleteVolume` returns once the file is removed. Volumes carry no organization, so the API is admin-only (403 otherwise). Body at most 64 KiB (413), no batched (array) requests, query at most 8 KiB and selection depth 8; `pagination.page` is 1-based (1..1000000), `pageSize` 1..100; `createVolume` `size` 1..16384 GiB, `name` at most 128 characters. |
| `GET` | `/api/security/audit/events` | admin | live | Audit events, persisted in `audit_logs`. |
| `GET` | `/api/security/audit/export` | admin | live | Streams the whole audit log, oldest first; `?format=csv`, else JSON. |
| `GET` | `/api/security/audit/statistics` | admin | live | Audit statistics; `?period=` `last_24_hours`, `last_7_days` or `last_30_days` (default), else 400. |
| `GET` | `/api/security/cluster/{clusterId}/state` | admin | unsupported | Answers 501: no cluster-wide security state exists (TLS and sandbox settings are per node). |
| `GET` | `/api/security/compliance` | admin | live | Compliance report. |
| `POST` | `/api/security/compliance/check` | admin | live | Re-run compliance checks. |
| `GET` | `/api/security/compliance/export` | admin | live | Export compliance report. |
| `GET` | `/api/security/events` | admin | live | Security events. |
| `POST` | `/api/security/events/{eventId}/acknowledge` | admin | live | Acknowledge a security event. |
| `GET` | `/api/security/incidents` | admin | live | List incidents. |
| `POST` | `/api/security/incidents` | admin | live | Open a manual incident. |
| `GET` | `/api/security/rbac/permissions` | admin | live | List permissions. |
| `GET` | `/api/security/rbac/roles` | admin | live | List roles. |
| `POST` | `/api/security/rbac/roles` | admin | live | Create a role. |
| `PUT` | `/api/security/rbac/roles/{roleId}` | admin | live | Update a role; an empty `description` clears it. |
| `DELETE` | `/api/security/rbac/roles/{roleId}` | admin | live | Delete a custom role; 409 for a built-in role or one still assigned to a user. |
| `GET` | `/api/security/rbac/user/{userId}/permissions` | admin | live | A user's permissions. |
| `GET` | `/api/security/rbac/user/{userId}/roles` | admin | live | A user's roles. |
| `POST` | `/api/security/rbac/user/{userId}/roles` | admin | live | Assign the user's role: `{"roles":[role]}` with exactly one catalog role, else 400. |
| `POST` | `/api/security/scan` | admin | live | Scan existing absolute paths on this server; `scan_types` `secrets`, `filesystem`, `dependencies` (default the first two). Unknown type or inaccessible path answers 400. |
| `GET` | `/api/security/scan/{scanId}` | admin | live | Scan result; records persist in `security_scans`. |
| `GET` | `/api/security/threats` | admin | live | Threats. |
| `GET` | `/api/security/vulnerabilities` | admin | live | Current findings and severity counts (newest completed scan of each target and type; also what threats and compliance rate) plus the newest 100 scan records (`scans`). |
| `GET` | `/api/admin/security/audit/events` | admin | live | Alias of `/api/security/audit/events`. |
| `GET` | `/api/admin/security/audit/export` | admin | live | Alias of `/api/security/audit/export`. |
| `GET` | `/api/admin/security/audit/statistics` | admin | live | Alias of `/api/security/audit/statistics`. |
| `GET` | `/api/admin/security/cluster/{clusterId}/state` | admin | unsupported | Alias of `/api/security/cluster/{clusterId}/state`; answers 501. |
| `GET` | `/api/admin/security/compliance` | admin | live | Alias of `/api/security/compliance`. |
| `POST` | `/api/admin/security/compliance/check` | admin | live | Alias of `/api/security/compliance/check`. |
| `GET` | `/api/admin/security/compliance/export` | admin | live | Alias of `/api/security/compliance/export`. |
| `GET` | `/api/admin/security/events` | admin | live | Alias of `/api/security/events`. |
| `POST` | `/api/admin/security/events/{eventId}/acknowledge` | admin | live | Alias of `/api/security/events/{eventId}/acknowledge`. |
| `GET` | `/api/admin/security/incidents` | admin | live | Alias of `/api/security/incidents`. |
| `POST` | `/api/admin/security/incidents` | admin | live | Alias of `/api/security/incidents`. |
| `GET` | `/api/admin/security/rbac/permissions` | admin | live | Alias of `/api/security/rbac/permissions`. |
| `GET` | `/api/admin/security/rbac/roles` | admin | live | Alias of `/api/security/rbac/roles`. |
| `POST` | `/api/admin/security/rbac/roles` | admin | live | Alias of `/api/security/rbac/roles`. |
| `PUT` | `/api/admin/security/rbac/roles/{roleId}` | admin | live | Alias of `/api/security/rbac/roles/{roleId}`. |
| `DELETE` | `/api/admin/security/rbac/roles/{roleId}` | admin | live | Alias of `/api/security/rbac/roles/{roleId}`. |
| `GET` | `/api/admin/security/rbac/user/{userId}/permissions` | admin | live | Alias of `/api/security/rbac/user/{userId}/permissions`. |
| `GET` | `/api/admin/security/rbac/user/{userId}/roles` | admin | live | Alias of `/api/security/rbac/user/{userId}/roles`. |
| `POST` | `/api/admin/security/rbac/user/{userId}/roles` | admin | live | Alias of `/api/security/rbac/user/{userId}/roles`. |
| `POST` | `/api/admin/security/scan` | admin | live | Alias of `/api/security/scan`. |
| `GET` | `/api/admin/security/scan/{scanId}` | admin | live | Alias of `/api/security/scan/{scanId}`. |
| `GET` | `/api/admin/security/threats` | admin | live | Alias of `/api/security/threats`. |
| `GET` | `/api/admin/security/vulnerabilities` | admin | live | Alias of `/api/security/vulnerabilities`. |
| `GET` | `/api/orchestration/status` | admin | live | Orchestration status. `metrics` carries the latest scaling recommendation per target (`scaling.<id>.recommended_action`). |
| `GET` | `/api/orchestration/autoscaling/status` | admin | live | Autoscaling status and the state of the trend model. Autoscaling only recommends: there is no actuator. |
| `GET` | `/api/orchestration/autoscaling/targets` | admin | live | List autoscaling targets. |
| `POST` | `/api/orchestration/autoscaling/targets` | admin | live | Create an autoscaling target. Its thresholds apply to it alone; usage thresholds are fractions (0 to 1), else 400. |
| `GET` | `/api/orchestration/autoscaling/targets/{id}` | admin | live | Get an autoscaling target. |
| `PUT` | `/api/orchestration/autoscaling/targets/{id}` | admin | live | Replace an autoscaling target; a rejected body (400) leaves it as it was. |
| `DELETE` | `/api/orchestration/autoscaling/targets/{id}` | admin | live | Delete an autoscaling target. |
| `GET` | `/api/orchestration/autoscaling/targets/{id}/decision` | admin | live | A scaling recommendation (`recommendation_only: true`); nothing is scaled. Based on the CPU and memory use of the host the server runs on, whatever the target; current values only until the model is trained, which `reason` says. Direction only (`scale_up`, `scale_down`, `no_action`): replicas are not counted, so `current_scale`/`target_scale` are omitted and the replica bounds do not apply. |
| `GET` | `/api/orchestration/autoscaling/targets/{id}/prediction` | admin | live | A linear trend of the host's CPU and memory use over the last 30 minutes, extended over `horizon` minutes. Needs 10 samples spanning 5 minutes (503 before that). |
| `GET` | `/api/orchestration/healing/status` | admin | live | Healing status. |
| `GET` | `/api/orchestration/healing/targets` | admin | live | List healing targets. |
| `POST` | `/api/orchestration/healing/targets` | admin | live | Create a healing target. |
| `GET` | `/api/orchestration/healing/targets/{id}` | admin | live | Get a healing target. |
| `PUT` | `/api/orchestration/healing/targets/{id}` | admin | live | Update a healing target. |
| `DELETE` | `/api/orchestration/healing/targets/{id}` | admin | live | Delete a healing target. |
| `POST` | `/api/orchestration/healing/targets/{id}/heal` | admin | live | Healing restarts VM targets through the restart supervisor or queues a fabric transfer; service/node/cluster targets, scaling and failover answer an explicit unsupported error. |
| `GET` | `/api/orchestration/healing/targets/{id}/health` | admin | live | Health of a target. `uptime_percentage` is `healthy_checks` of `total_checks` since registration, null before the first check. |
| `GET` | `/api/orchestration/healing/targets/{id}/history` | admin | live | Healing history. |
| `POST` | `/api/orchestration/placement` | admin | live | Scores this fabric's nodes (their measured cores, memory and storage) for a VM spec; creates nothing. `strategy` is `balanced` (most room left) or `consolidated` (fill nodes first, the default); anything else is 400. Optional `request_id` (1-128 of letters, digits, `._:-`, starting alphanumeric; else 400), assigned when omitted; the decision is stored under it. `constraints` are enforced by the scorers: `resource_limit` (`max_cpu_utilization`, `max_memory_utilization`), `availability` (`min_health`), `network_latency` (`max_latency_ms`, compared with the peer's measured heartbeat RTT; the local node is 0 ms and an unmeasured node fails a hard budget), `cost` (`max_cost_per_hour`), `affinity`/`anti_affinity` (labels/zone/region). Unknown types, `compliance`, and a missing required parameter answer 400. `preferences` (`low_latency`, `high_bandwidth`, `low_cost`, `local_storage`, `gpu_optimized`) weight the score. |
| `GET` | `/api/orchestration/placement/{id}` | admin | live | The decision stored under a `request_id`; 404 when unknown. Kept in memory by the serving node (newest 1000, lost on restart). |
| `GET` | `/api/orchestration/policies` | admin | live | List policies. |
| `POST` | `/api/orchestration/policies` | admin | live | Create a policy. `cel_expression` is boolean CEL (cel-go), compiled here; an invalid policy is 400. |
| `POST` | `/api/orchestration/policies/evaluate-all` | admin | live | Evaluate all policies. A result lists what could not be evaluated in `errors`; those parts count as not matched. |
| `GET` | `/api/orchestration/policies/{id}` | admin | live | Get a policy. |
| `PUT` | `/api/orchestration/policies/{id}` | admin | live | Update a policy; an invalid one is 400, an unknown id 404. |
| `DELETE` | `/api/orchestration/policies/{id}` | admin | live | Delete a policy. |
| `POST` | `/api/orchestration/policies/{id}/evaluate` | admin | live | Evaluate a policy; `errors` as for `evaluate-all`. 404 for an unknown id. |
| `POST` | `/api/orchestration/policies/{id}/validate` | admin | live | Validates the body (the `id` segment is ignored): 200 `{valid, errors, warnings}`, also when invalid; 400 when the body is not a policy document. |

### Billing and invoicing

Metering is node-local: each node books its own guests into its `usage_events` (migration `000010`); an invoice on the control-plane node first pulls the other nodes' events over `/internal/billing/usage`. The rate card is `NOVACRON_RATE_*` (0 = unpriced, not free).

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/billing/usage` | user | live | Raw measured events for the caller's organization (admins: all, or `?org_id=`). Paged: `?limit=` (default 100, max 1000; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `GET` | `/api/billing/usage/summary` | user | live | Aggregates and estimated cost over a window. |
| `POST` | `/api/billing/usage/collect` | admin | live | Pulls every peer's locally produced events (idempotent via `origin_node_id`/`origin_event_id`); per-peer `{imported, error}`. |
| `POST` | `/api/billing/invoices/generate` | admin | live | Body `{org_id?, period_start?, period_end?}`; empty period = previous UTC month, empty org = every org with usage. Collects peers first; idempotent per (org, period). |
| `GET` | `/api/billing/invoices` | user | live | The caller's organization's invoices (admins: all, or `?org_id=`), newest first, `?status=`. Paged: `?limit=` (default 50, max 500; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `GET` | `/api/billing/invoices/{id}` | user | live | Org-scoped (404 otherwise), with priced `lines`. |
| `POST` | `/api/billing/invoices/{id}/pay` | user | live | Org-scoped. Stripe checkout session URL; 503 when no gateway is configured, 409 unless open, 502 `payment gateway error`. |
| `POST` | `/api/billing/invoices/{id}/mark-paid` | admin | live | Body `{reference}` (required); 409 unless open. |
| `POST` | `/api/billing/invoices/{id}/void` | admin | live | 409 unless open. |
| `POST` | `/webhooks/stripe` | signed | live | No JWT. `Stripe-Signature` verified (5 minute tolerance); 503 without `STRIPE_WEBHOOK_SECRET`, 400 on a bad signature. A paid `checkout.session.completed` marks the open invoice paid. |

### Marketplace

Under `/api/marketplace`. Rows of another organization answer 404.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/marketplace/operators` | admin | live | `{"operators":[...]}` newest first. Paged: `?limit=` (default 50, max 500; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `POST` | `/api/marketplace/operators` | operator | live | Registers the caller's organization (`display_name` 3..80 required, `description`, `contact_email`, `stripe_account_id` `acct_...`); 409 if already registered. |
| `GET` | `/api/marketplace/operators/me` | operator | live | 404 when not registered. |
| `PUT` | `/api/marketplace/operators/me` | operator | live | 404 when not registered. |
| `PUT` | `/api/marketplace/operators/{org_id}/status` | admin | live | Body `{"status":"active"\|"suspended"}`; suspension hides its offers and blocks new orders. |
| `GET` | `/api/marketplace/nodes` | user | live | Admins: every fabric node with its operator or null; others: nodes assigned to their organization. |
| `PUT` | `/api/marketplace/nodes/{node_id}` | admin | live | Body `{operator_organization_id}` (400 unknown operator); empty releases (409 while a non-retired offer uses the node or a retired one has order history). |
| `GET` | `/api/marketplace/offers` | user | live | Active offers of active operators (`?mine=1`: the caller's own in any status); filters `q, arch, min_vcpus, min_memory_mb, max_price, tag` (`max_price=0`: free offers only); `sort=price\|rating\|capacity`. Offers on a node in maintenance are left out; `mine=1` keeps them, with `node.drain_state`. An offer's `link` carries only measured `rtt_ms` / `throughput_bps` (`null` when neither is). Paged: `?limit=` (default 50, max 500; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `POST` | `/api/marketplace/offers` | operator | live | Registered, active operator; `node_id` must be assigned to the caller's organization (403). Created as draft. |
| `GET` | `/api/marketplace/offers/{id}` | user | live | With the newest 50 `reviews`; unlisted offers only to their operator and admins. |
| `PUT` | `/api/marketplace/offers/{id}` | operator | live | Owning organization; existing orders keep their price snapshot. |
| `POST` | `/api/marketplace/offers/{id}/status` | operator | live | Owner: draft->active, active<->paused, any->retired (else 409); admins may only pause another operator's offer (403). |
| `POST` | `/api/marketplace/orders` | operator | live | Body `{offer_id, name, vcpus, memory_mb, disk_size_gb, image?}`; `image` follows the VM image rule (400 before the order exists). Creates a KVM guest on the offer's node with a price and take-rate snapshot: 404 unlisted offer, 400 over maxima, 503 node unreachable, 409 node in maintenance or no capacity, 502 create failed (order marked failed; a peer's 4xx is relayed). |
| `GET` | `/api/marketplace/orders` | user | live | `?role=buyer` (default) or `operator`; admins without a role see all. Active orders are refreshed against their guest (`vm_state`) within a 3 s budget: concurrently per node (at most 4 calls per node), skipping a peer the heartbeat holds as unreachable and the rest of a node's orders after its first failed call; an order not refreshed keeps its stored `status` with `vm_state: "unreachable"` and `vm_state_stale: true`. Paged: `?limit=` (default 50, max 500; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `GET` | `/api/marketplace/orders/{id}` | user | live | Buyer organization, the offer's operator or an admin; refreshed `vm_state` (same budget and `vm_state_stale` as the list). |
| `POST` | `/api/marketplace/orders/{id}/stop` | operator | live | Buyer organization or admin; 409 unless active; 502 when the node does not answer. |
| `POST` | `/api/marketplace/orders/{id}/start` | operator | live | Buyer organization or admin; 409 unless active. |
| `POST` | `/api/marketplace/orders/{id}/cancel` | operator | live | Deletes the guest and its row, then marks the order cancelled; 409 unless active. |
| `POST` | `/api/marketplace/orders/{id}/review` | user | live | Buyer organization; `rating` 1..5, `comment` <= 2000; the order must have started and ended (409); one review per order (409). |
| `POST` | `/api/marketplace/payouts/generate` | admin | live | One accrued payout per operator from marketplace lines of paid invoices not yet paid out. |
| `GET` | `/api/marketplace/payouts` | operator | live | Operators: their own; admins: all. Paged: `?limit=` (default 50, max 500; out of range 400) and `?offset=`; the answer adds `limit`, `offset`, `has_more`. |
| `POST` | `/api/marketplace/payouts/{id}/pay` | admin | live | 409 unless `accrued`, or `paying` (a Stripe transfer not yet recorded, which this resumes). Stripe transfer when configured and the operator has a Stripe account, else body `{reference}` (400 without it) and provider `manual`. |
| `GET` | `/api/marketplace/earnings` | operator | live | Net `pending_cents`, `accrued_cents`, `paid_cents`, `by_offer[]`, `monthly[]` (last 12 months). |
| `GET` | `/api/marketplace/admin/stats` | admin | live | `gmv_cents`, `fee_cents`, `operators`, `active_offers`, order counts by status. |

### WebSocket

Served on `API_PORT`. Authentication: `Authorization: Bearer <token>`, or for browsers the subprotocol pair `Sec-WebSocket-Protocol: bearer, <token>` (the server echoes `bearer`); query-string tokens are refused. The `Origin` must be absent, same-origin or in `CORS_ALLOWED_ORIGINS`.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/ws/console/{vmId}` | operator | live | Console channel of a VM. |
| `GET` | `/api/ws/metrics` | user | live | `{type:"metric", source, metrics, timestamp}` per client at `?interval=` (1-300 s), filtered by `?sources=`. |
| `GET` | `/api/ws/alerts` | user | live | `{type, data, timestamp}`: `security_alert` (VM errors, healing, node unreachable/reachable, autoscaler) or `vm_status`. A VM's events and alerts go only to its organization's clients; host, node and autoscaler alerts only to admins. Slow clients are disconnected. Every `/api/ws/*` endpoint caps connections at `NOVACRON_WS_MAX_CONNECTIONS_PER_USER` (default 32) per user and `NOVACRON_WS_MAX_CONNECTIONS` (default 4096) in total; an over-limit upgrade is closed with code 1013 and the reason. |
| `GET` | `/api/ws/logs` | admin | live | api-server log entries at or above `LOG_STREAM_LEVEL`; filters `?level=`, `?components=`, `?vm_id=`. Best effort. |
| `GET` | `/api/ws/logs/{source}` | admin | live | Source-scoped log stream. |
| `GET` | `/api/ws/security/events` | admin | live | Security event stream. |

### Node-to-node RPC

Off the JWT router and not proxied by the production nginx configuration. `node` access uses the receiving node's `NOVACRON_NODE_SECRETS` credential (or the fabric-wide `NOVACRON_MIGRATION_SECRET` while set) in `X-Migration-Secret`. `signed` on the join route uses HMAC-SHA256 keyed by the joining node's credential; the seed calls the joiner back before admitting it. Leave uses `node` access.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `POST` | `/internal/cluster/join` | signed | live | Signed join; the seed calls the joiner back with the joiner's credential before registering it. |
| `POST` | `/internal/cluster/leave` | node | live | Leave the fabric. |
| `GET` | `/internal/cluster/capacity` | node | live | Capacity, architecture and VM count of this node, and `drain_state` while it is in maintenance. |
| `GET` | `/internal/nodes/{id}` | node | live | This node's `{node_id, drain_state, vm_count}`, for a peer's admin request; 409 when `{id}` is not this node (also on the two routes below). |
| `POST` | `/internal/nodes/{id}/drain` | node | live | Drain this node: what a peer's `/api/nodes/{id}/drain` forwards to, with the same answers. |
| `POST` | `/internal/nodes/{id}/activate` | node | live | Return this node to service: what a peer's `/api/nodes/{id}/activate` forwards to. |
| `GET` | `/internal/cluster/probe` | node | live | Streams up to `?bytes=` of incompressible payload. |
| `POST` | `/internal/cluster/probe` | node | live | Receives a payload and reports the receive time. |
| `POST` | `/internal/vms/create` | node | live | Placement dispatch; the `image` name is resolved in THIS node's images directory (400 otherwise); 409 `node_out_of_service` while this node is in maintenance. |
| `GET` | `/internal/images` | node | live | Image list for a peer. |
| `POST` | `/internal/migrate/incoming` | node | live | Prepare an incoming migration; 409 `node_out_of_service` while this node is in maintenance. |
| `POST` | `/internal/migrate/abort` | node | live | Abort an incoming migration. |
| `GET` | `/internal/migrate/registration` | node | live | `?vm_id=`: this node's registration outcome for an incoming migration, `{vm_id, status: pending\|registered\|failed, error?}`; without a recorded outcome a row this node owns answers `registered`, else 404 `unknown`. The source polls it before retiring its row. |
| `POST` | `/internal/fabric/vm-start` | node | live | Start a fabric VM; a job's answers 409 `node_out_of_service` while this node is in maintenance. |
| `POST` | `/internal/fabric/vm-stop` | node | live | Stop a fabric VM. |
| `POST` | `/internal/fabric/vm-delete` | node | live | Deletes the guest and this node's row. |
| `GET` | `/internal/fabric/vm-status/{id}` | node | live | `{state, exit_code?, exit_reason?, error?}`. |
| `GET` | `/internal/fabric/vm-logs/{id}` | node | live | Fabric VM logs. |
| `POST` | `/internal/fabric/work-units/prepare` | node | live | Prepare a work unit. |
| `HEAD` | `/internal/fabric/work-units/artifacts/{hash}` | node | live | Artifact present?. |
| `PUT` | `/internal/fabric/work-units/artifacts/{hash}` | node | live | Store an artifact. |
| `GET` | `/internal/fabric/work-units/{id}/checkpoint` | node | live | Work-unit checkpoint. |
| `GET` | `/internal/billing/usage` | node | live | `?after=&limit=` (capped 5000). |
| `POST` | `/internal/backups/restore` | node | live | The holder asks this node to restore: it streams the file, verifies size and SHA-256, creates the VM and removes the copy. |
| `GET` | `/internal/backups/{id}/file` | node | live | Streams a completed backup held here. |

### Compat aliases

Kept during the gradual cutover; new clients use the canonical route. Every `/api/v1` route above is also mounted under `/api`.

| Method | Path | Access | Status | Notes |
| --- | --- | --- | --- | --- |
| `GET` | `/api/vms` | user | compat | Alias of `GET /api/v1/vms`. |
| `POST` | `/api/vms` | operator | compat | Alias of `POST /api/v1/vms`. |
| `GET` | `/api/vms/{id}` | user | compat | Alias of `GET /api/v1/vms/{id}`. |
| `DELETE` | `/api/vms/{id}` | operator | compat | Alias of `DELETE /api/v1/vms/{id}`. |
| `POST` | `/api/vms/{id}/start` | operator | compat | Alias of `POST /api/v1/vms/{id}/start`. |
| `POST` | `/api/vms/{id}/stop` | operator | compat | Alias of `POST /api/v1/vms/{id}/stop`. |
| `POST` | `/api/vms/{id}/pause` | operator | compat | Alias of `POST /api/v1/vms/{id}/pause`. |
| `POST` | `/api/vms/{id}/resume` | operator | compat | Alias of `POST /api/v1/vms/{id}/resume`. |
| `POST` | `/api/vms/{id}/restart` | operator | compat | Alias of `POST /api/v1/vms/{id}/restart`. |
| `GET` | `/api/vms/{id}/metrics` | user | compat | Alias of `GET /api/v1/vms/{id}/metrics`. |
| `GET` | `/api/vms/{id}/metrics/history` | user | compat | Alias of `GET /api/v1/vms/{id}/metrics/history`. |
| `POST` | `/api/vms/{id}/migrate` | operator | compat | Alias of `POST /api/v1/vms/{id}/migrate`. |
| `POST` | `/api/vms/{id}/migrate/async` | operator | compat | Alias of `POST /api/v1/vms/{id}/migrate/async`. |
| `GET` | `/api/migrate/jobs/{job_id}` | user | compat | Alias of `GET /api/v1/migrate/jobs/{job_id}`. |
| `GET` | `/api/vms/{vm_id}/interfaces` | user | compat | Alias of `GET /api/v1/vms/{vm_id}/interfaces`. |
| `POST` | `/api/vms/{vm_id}/interfaces` | operator | compat | Alias of `POST /api/v1/vms/{vm_id}/interfaces`. |
| `GET` | `/api/vms/{vm_id}/interfaces/{id}` | user | compat | Alias of `GET /api/v1/vms/{vm_id}/interfaces/{id}`. |
| `PUT` | `/api/vms/{vm_id}/interfaces/{id}` | operator | compat | Alias of `PUT /api/v1/vms/{vm_id}/interfaces/{id}`. |
| `DELETE` | `/api/vms/{vm_id}/interfaces/{id}` | operator | compat | Alias of `DELETE /api/v1/vms/{vm_id}/interfaces/{id}`. |
| `GET` | `/api/networks` | user | compat | Alias of `GET /api/v1/networks`. |
| `POST` | `/api/networks` | admin | compat | Alias of `POST /api/v1/networks`. |
| `GET` | `/api/networks/{id}` | user | compat | Alias of `GET /api/v1/networks/{id}`. |
| `DELETE` | `/api/networks/{id}` | admin | compat | Alias of `DELETE /api/v1/networks/{id}`. |
| `PATCH` | `/api/networks/{id}` | admin | compat | Alias of `PATCH /api/v1/networks/{id}`. |
| `POST` | `/api/vms/{id}/backups` | operator | compat | Alias of `POST /api/v1/vms/{id}/backups`. |
| `GET` | `/api/vms/{id}/backups` | user | compat | Alias of `GET /api/v1/vms/{id}/backups`. |
| `GET` | `/api/backups` | user | compat | Alias of `GET /api/v1/backups`. |
| `GET` | `/api/backups/{id}` | user | compat | Alias of `GET /api/v1/backups/{id}`. |
| `DELETE` | `/api/backups/{id}` | operator | compat | Alias of `DELETE /api/v1/backups/{id}`. |
| `POST` | `/api/backups/{id}/restore` | operator | compat | Alias of `POST /api/v1/backups/{id}/restore`. |
| `POST` | `/api/backups/import` | admin | compat | Alias of `POST /api/v1/backups/import`. |
| `GET` | `/api/monitoring/metrics` | user | compat | Alias of `GET /api/v1/monitoring/metrics`. |
| `GET` | `/api/monitoring/vms` | user | compat | Alias of `GET /api/v1/monitoring/vms`. |
| `GET` | `/api/monitoring/alerts` | user | compat | Alias of `GET /api/v1/monitoring/alerts`. |
| `POST` | `/api/monitoring/alerts/{id}/acknowledge` | operator | compat | Alias of `POST /api/v1/monitoring/alerts/{id}/acknowledge`. |
| `POST` | `/auth/login` | public | compat | Legacy alias of `POST /api/auth/login`. |
| `POST` | `/auth/register` | public | compat | Legacy alias of `POST /api/auth/register`. |
| `GET` | `/api/security/events/stream` | admin | compat | Legacy WebSocket alias of `GET /api/ws/security/events`. |
| `GET` | `/ws/console/{vmId}` | operator | compat | Legacy alias of `GET /api/ws/console/{vmId}`. |
| `GET` | `/ws/metrics` | user | compat | Legacy alias of `GET /api/ws/metrics`. |
| `GET` | `/ws/alerts` | user | compat | Legacy alias of `GET /api/ws/alerts`. |
| `GET` | `/ws/logs` | admin | compat | Legacy alias of `GET /api/ws/logs`. |
| `GET` | `/ws/logs/{source}` | admin | compat | Legacy alias of `GET /api/ws/logs/{source}`. |

### Deferred channels

Not served; realtime helpers in the frontend must fail closed for these instead of opening speculative connections.

| Channel | Status | Notes |
| --- | --- | --- |
| `GET /api/ws/admin` | deferred | Frontend realtime helpers fail closed for this channel; nothing consumes it. |
| `GET /ws/events/v1` | deferred | Legacy generic event stream; not part of the server. |
| `GET /api/ws/vms*` | deferred | Frontend assumptions exist; not exposed. |
| `GET /api/ws/network*` | deferred | Frontend assumptions exist; not exposed. |
| `GET /api/ws/storage*` | deferred | Frontend assumptions exist; not exposed. |
| `GET /api/ws/jobs*` | deferred | Frontend assumptions exist; not exposed. |
| `GET /api/ws/ai/*` | deferred | Frontend assumptions exist; not exposed. |

## Notes for Implementation

- New frontend work should build URLs through `frontend/src/lib/api/origin.ts`.
- Frontend realtime helpers should fail closed for `deferred` websocket channels instead of opening speculative connections.
- The routed dashboard should expose only canonical VM, monitoring, storage, and security surfaces. Experimental fabric, AI, topology, mobile, and deferred realtime views are not part of the release path.
- The routed admin surface is restricted to canonical `security`, `roles & permissions`, and `audit` tabs. `/admin/users`, `/admin/analytics`, and `/admin/config` redirect back to `/admin`.
- The routed `/users` page is admin-only and backed exclusively by `/api/admin/users*`.
- The routed `/network` page is narrowed to live inventory and interface attachment operations only. Topology, QoS, and traffic analytics remain deferred.
- The routed `/analytics` page is read-only; it shows current state plus only the recorded history from `/api/v1/monitoring/metrics?timeRange=` and `/api/v1/vms/{id}/metrics/history`, and must not synthesize trends or mock charts.
- The routed `/settings` page is limited to account and security controls, including the canonical 2FA flow.
- `/core/vms` is a compatibility route that intentionally renders the same canonical implementation as `/vms`.
- The routed storage surface is volume-only: listing, creation, deletion and tier labels. Pools, snapshots, volume backups, and storage realtime channels are intentionally out of scope for the release candidate. VM disk backups are full qcow2 copies taken with the guest paused (`/api/v1/vms/{id}/backups`); a restore runs on the holding node or, with `node_id`, on a registered peer that fetches and verifies the file.
- Guest disks start from a boot image FILE NAME in the creating node's images directory (`<storage>/images`, listed by `GET /api/images`); no route accepts a host path, and only server code (backup restores) sets a trusted disk source.
- New backend work should extend canonical paths first and add compat aliases only when required by the gradual cutover plan.
- If a route or channel is not marked `live` or `compat` here, treat it as unsupported until it is explicitly implemented and promoted.
- The API server refuses to boot unless golang-migrate's `schema_migrations` reports a clean (non-dirty) version at or above [`requiredSchemaVersion`](../backend/cmd/api-server/main.go#L583). Apply `database/migrations` first (the `novacron-migrate` image / `database/migrate.go`).
- Catalog networks are re-provisioned at api-server boot (`reconcileNetworks`), since host bridges do not survive a reboot. Provisioning needs `CAP_NET_ADMIN`; the qemu-bridge-helper allow list is kept under `NOVACRON_QEMU_BRIDGE_ACL_DIR` (default `/etc/qemu`, `none` to manage `bridge.conf` by hand).
- `backend/cmd/api-server` is the only control-plane server binary. `backend/cmd/core-server` and its `backend/api/vm` handlers were retired; `backend/core/cmd/novacron` is the hypervisor node agent (`-listen`, health at `/healthz`).

### Contract changes: 2FA step-up and billing/payout hardening (2026-12-05)

These rows supersede the earlier rows for the same routes.

| Method | Path | Auth | Status | Notes |
|---|---|---|---|---|
| `POST` | `/api/auth/2fa/setup` | user | live | When 2FA is already enabled the body must also carry `{password, code, is_backup_code?}` (current TOTP or a backup code): 400 when missing, 403 when wrong, 429 after repeated failures. Backup codes appear only in this response. |
| `GET` | `/api/auth/2fa/qr` | user | live | Only while the setup is pending; 409 once 2FA is enabled. |
| `POST` | `/api/auth/2fa/disable` | user | live | Body `{password, code, is_backup_code?}` (400 missing, 403 wrong, 429 rate limited). Revokes every other session of the caller; answers `{success, message, revoked_sessions}`. |
| `GET` | `/api/auth/2fa/backup-codes` | user | live | `{backup_codes_remaining}` only: codes are stored as digests and are never readable after generation. |
| `POST` | `/api/auth/2fa/backup-codes` | user | live | Body `{password, code, is_backup_code?}`; returns the new `backup_codes` once. |
| `GET` | `/api/auth/2fa/status` | user | live | Adds `backup_codes_remaining`; 503 when the 2FA state cannot be read (no longer reported as "not set up"). A TOTP code is accepted at most once per time step on every 2FA route and at login. |
| `POST` | `/api/billing/invoices/generate` | admin | live | 400 when `period_end <= period_start`. A window overlapping another non-void invoice of the org is refused: 409 naming that invoice when `org_id` is given, else listed in `skipped` with `overlapping_invoice_id`/`_number`. One org's failure no longer aborts the run: it is listed in `failed`. |
| `POST` | `/api/billing/invoices/{id}/pay` | user | live | Reuses the stored checkout session while Stripe reports it `open`; 409 `payment already submitted; awaiting confirmation` once it is `complete`; a new session only after expiry. Non-https session URLs are refused (502). 409 when another pay replaced the session concurrently. |
| `POST` | `/webhooks/stripe` | signed | live | A paid `checkout.session.completed` settles the invoice only if its `id` equals the invoice's stored `payment_reference` and `amount_total`/`currency` equal the invoice's `total_cents`/`currency`; anything else is logged and ignored with 200. |
| `POST` | `/api/billing/usage/collect` | admin | live | Per peer `{imported, skipped, rejected[], error}`: events with an unknown type, a unit other than the type's, a quantity that is not finite and in (0, 1e15], a malformed vm/job id or no timestamp are skipped. |
| `POST` | `/api/marketplace/payouts/{id}/pay` | admin | live | Stripe path: the payout is committed `paying` before the transfer, the transfer carries `Idempotency-Key: payout-<id>`, and the result is recorded even if the client disconnects. A `paying` payout is resumed by a retry (existing transfer looked up by `transfer_group`, else the same key), 502 leaves it `paying`; manual settlement is refused (409) for a `paying` payout. Earnings count `paying` as accrued. |
