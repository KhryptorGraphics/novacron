# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NovaCron is a KVM hypervisor manager with a peer-to-peer fabric: signed cluster join, measured-link placement and job dispatch, live and block VM migration, usage metering, invoices with Stripe checkout, and an operator marketplace. Go backend (every `go.mod` declares `go 1.26.0`; CI builds with 1.27.4) and a Next.js 15.5 / React 19.3 frontend (Node 26 in CI and the image; frontend TypeScript stays 5.x, the root e2e type check uses TypeScript 7). `STATUS.md` is the dated state record.

## Build & Development Commands

### Backend (Go)

**One server binary:** `backend/cmd/api-server` (package `main`, root module) is the canonical control plane and fabric peer; there is no `core-server`. `make` with no target prints help.

```bash
# Run / build the canonical server (:8090, REST + WebSocket on one listener)
make serve              # cd backend/cmd/api-server && go run .
make api-build          # -> bin/novacron-api
go build ./backend/cmd/api-server   # from the repo root

# One test, one package (cwd inside the owning module)
cd backend/core && go test -v -run "TestVMDriverFactory" ./vm/

# CI-style gates
cd backend/core && go build ./... && go vet ./... && go test -short -race ./vm/ ./auth/...
go test -short -race ./backend/cmd/api-server/ ./backend/api/graphql/ ./backend/api/security/ \
  ./backend/api/websocket/ ./backend/pkg/config/

# Orchestration module only
make core-build         # cd backend/core/orchestration && go build ./...
make core-test          # cd backend/core/orchestration && go test -v ./...

# Docker-based targets (GO_IMAGE=golang:1.27-bookworm)
make test               # test-unit + test-benchmarks
make test-unit          # backend/core ./vm/ ./auth/..., -short (test-unit-race adds -race)
make test-unit-coverage # same, with coverage.out/coverage.html
make test-benchmarks    # backend/tests/benchmarks
make test-local         # test-unit with the local Go toolchain

# Quality checks
make lint-backend       # golangci-lint via Docker (default ruleset, no config file)
make security-scan      # gosec via Docker
make ci-quality         # lint-backend + security-scan + vulnerability-check (govulncheck)
```

### Frontend (Next.js)
```bash
cd frontend
npm run dev             # Start dev server on :8092
npm run build           # Production build
npm run lint            # ESLint
npm run test            # Jest unit tests
npm run test:watch      # Jest watch mode
npm run test:coverage   # With coverage report
# E2E (Playwright) runs from the repo root, not frontend/:
#   npm run test:e2e:smoke   # mocked-API smoke spec
#   npm run test:e2e:live    # against a live api-server + frontend
npm run test:unit       # Unit tests only
npm run test:components # Component tests only
```

### Database
```bash
make db-migrate         # Run migrations
make db-rollback        # Rollback last migration
make db-reset           # Drop, migrate, seed
make db-seed            # Seed dev data
make db-test-setup      # Setup test database
make db-migrate-create  # Create new migration (interactive)
```

### Docker
```bash
make prod-config / prod-up / prod-down   # docker-compose.yml with PROD_ENV_FILE=.env.production
                                         # (template: .env.production.example; never commit the filled file)
make test-env-up / test-env-down         # docker-compose.test.yml (postgres :11432, redis :16379, loopback only)
docker compose -f docker-compose.dev.yml up -d   # dev stack on loopback ports
```

## Go Module Structure

The repo has 8 `go.mod` files: the root module `github.com/khryptorgraphics/novacron` (`backend/cmd/*`, `backend/api/*`, `backend/pkg/*` except `pkg/logger`, `adapters/`), `backend/core`, `backend/core/orchestration`, `backend/pkg/logger`, `backend/examples`, `cli/`, `database/` and `sdk/go`. All declare `go 1.26.0`. `backend/core/network/dwcp/v3` is a package of `backend/core`, not its own module. The root `go.mod` reaches `backend/core`, `backend/core/orchestration`, `backend/pkg/logger` and `sdk/go` through `replace` directives. Run `go test`/`go get` with cwd inside the owning module.

**Note:** The parked `*.disabled` files were deleted (commit `ba8002c3`); none remain. Files ending in `.go.backup` are excluded from compilation.

## Architecture

### Backend Structure (`backend/`)
```
backend/
├── api/                  # handlers outside the server binary's main package
│   ├── graphql/         # Hand-rolled GraphQL dispatch (no gqlgen codegen)
│   ├── orchestration/   # Orchestration engine API
│   ├── security/        # Postgres-backed RBAC, 2FA routes
│   ├── websocket/       # Real-time WebSocket handlers (org-scoped delivery)
│   └── openapi.yaml     # REST contract (with docs/CANONICAL_CONTRACT_MATRIX.md)
├── core/                 # Library module; only part of it is linked into the server
│   ├── vm/              # VM types, KVM/process drivers, migration, sandbox (server path)
│   ├── auth/            # SimpleAuthManager, sessions, TOTP 2FA, RBAC/tenant stores (server path)
│   ├── netutil/         # Peer HTTP client, client-IP, fixed exec paths (server path)
│   ├── scheduler/       # Placement policies; calls the AI engine on :8093
│   ├── orchestration/   # Event-driven engine (own module; the server uses an in-process bus)
│   ├── migration/, consensus/, federation/, multicloud/, network/dwcp/, templates/, shared/
│   │                    # Libraries NOT wired into the server; each README says what is real
│   └── cmd/novacron/    # Hypervisor node agent
├── pkg/                  # Root module (pkg/logger is its own module)
│   ├── config/          # Environment-variable config and validation
│   ├── logger/          # Structured logging
│   └── services/        # Metrics persistence (node_metrics, vm_metrics, retention)
├── tests/                # Root-module benchmarks and comprehensive tests
└── cmd/
    └── api-server/      # Canonical server: VM routes, fabric, billing, marketplace, backups
```

### Frontend Structure (`frontend/src/`)
```
frontend/src/
├── app/                 # Next.js App Router pages
│   ├── vms/            # VM management UI
│   ├── monitoring/     # Metrics dashboards
│   ├── network/        # SDN/network topology
│   ├── storage/        # Storage management
│   ├── security/       # Security & compliance
│   └── admin/          # Admin panel
├── components/          # React components (Radix UI based)
│   ├── ui/             # Base design system components
│   ├── vm/             # VM-specific components
│   ├── monitoring/     # Monitoring charts/widgets
│   └── flows/          # React Flow diagrams
├── lib/                 # API clients, utilities
├── hooks/               # Custom React hooks
└── contexts/            # React contexts (auth, theme)
```

### Key Architectural Patterns

**VM Driver Abstraction:** `backend/core/vm/driver_factory.go` provides a factory that creates drivers based on `VMType` (KVM, Container, Containerd, Process). Drivers implement the `VMDriver` interface. KVM is the primary production driver; Container/Containerd drivers exist for dev environments.

**RBAC Pattern:** `backend/cmd/api-server/main.go` gates routes with `requireAnyRole(...)` / `requireAnyRoleMiddleware(...)` (gorilla/mux) and checks roles inside handlers with `hasAnyRole(ctx, ...)`; `requireAuth` puts `user_id`/`tenant_id`/`token_claims` in the context. Roles: `viewer | operator | admin | super-admin | readonly | user`. Node-to-node `/internal/*` routes are off the JWT router behind the shared-secret gate. There is no `require(role, handler)` wrapper.

**Config:** Configuration comes from environment variables, loaded and validated in `backend/pkg/config/config.go` (invalid values refuse startup, naming the variable). Key vars: `API_PORT` (8090; REST and WebSocket share it), `DB_URL`, `AUTH_SECRET`, `NOVACRON_MIGRATION_SECRET`, `STORAGE_PATH`, `NOVACRON_METRICS_ADDR` (private metrics listener), `AUTH_MAX_SESSIONS_PER_USER`, `NOVACRON_2FA_ENCRYPTION_KEY`. `.env.example` (development) and `.env.production.example` (compose) document them.

**Orchestration Engine:** `backend/core/orchestration/` (own module) is event-driven; the api-server wires it with an in-process event bus (`events.NewInProcessEventBus`), not NATS.

**Migration:** the server migrates through `VMManager.MigrateVM` (`backend/core/vm`) plus the arch gate; only `tcp:` migration URIs are accepted and the target must be a registered peer. `backend/core/migration`'s `LiveMigrationOrchestrator` is a library the server does not use.

**Monitoring:** `backend/pkg/services` persists node and VM metrics (pruned after `NOVACRON_METRICS_RETENTION`); Prometheus metrics are served on `NOVACRON_METRICS_ADDR`.

## Service Ports
| Service | Port |
|---------|------|
| API (REST + WebSocket) | 8090 |
| Frontend | 8092 (dev; 3000 inside the container) |
| AI Engine | 8093 |
| PostgreSQL | 11432 (dev/test compose, loopback) / 5432 (internal; not published in production) |
| Redis | 16379 (test compose, loopback); production `ai` profile only, unpublished |
| Prometheus | 9090 (loopback) |
| Grafana | 3001 (loopback) |
| nginx (production entry) | 80 / 443 |

## Testing Patterns
- Go unit tests: `cd backend/core && go test -v -run "TestName" ./package/...`
- Real-Postgres tests run when `FABRIC_PGHOST/PORT/USER/PASSWORD`, `NOVACRON_TEST_DATABASE_URL` and `DB_TEST_URL` point at a Postgres server (they create throwaway databases and apply `database/migrations`); Stripe tests need `STRIPE_MOCK_URL` (stripe-mock). CI sets all of them (`.github/workflows/ci.yml`).
- Real-QEMU tests in `backend/core/vm` need `qemu-system-*` and a cirros image; privileged ones (tmpfs, cgroup delegation, CAP_NET_ADMIN) skip with the reason when not root.
- Frontend tests use Jest + Testing Library; E2E uses Playwright from the repo root.
- `scripts/fabric/two-node-fabric-test.sh` is the two-node acceptance harness (needs root); `scripts/perf/` holds the load and resilience drills.

## File Organization Rules
- Source code → `backend/`, `frontend/src/`
- Documentation → `docs/`
- Configuration → `configs/`, `config/`
- Database migrations → `database/migrations/`
- **Never save working files to repo root**

## AI/Claude-Flow Integration

```bash
# SPARC methodology commands
npx claude-flow sparc run <mode> "<task>"
npx claude-flow sparc tdd "<feature>"
```

When using Claude Code's Task tool for agent spawning, batch all operations in single messages.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **novacron** (137752 symbols, 245584 relationships, 682 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).
> On query/context/impact/cypher object results, read staleness.status and branch/lastCommit. Re-analyze only for behind or diverged — current is clone HEAD, not main.

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/novacron/context` | Codebase overview, check index freshness |
| `gitnexus://repo/novacron/clusters` | All functional areas |
| `gitnexus://repo/novacron/processes` | All execution flows |
| `gitnexus://repo/novacron/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
