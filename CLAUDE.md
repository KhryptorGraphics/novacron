# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NovaCron is a distributed virtual machine management platform with live migration, real-time monitoring, intelligent scheduling, multi-cloud orchestration, and enterprise security. Built on Go 1.24+ backend and Next.js 13.5 frontend.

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

# Docker-based targets (leaf targets run golang:1.25 in Docker)
make test               # test-unit test-integration test-benchmarks test-multicloud test-cache test-sdk test-chaos; needs make test-env-up
make test-unit          # only -run "Test.*Fixed" under backend/core ./vm/... (not a full suite)
make test-unit-coverage # coverage over backend/core
make test-cache         # Redis cache tests
make test-multicloud
make test-chaos

# Quality checks
make lint-backend       # golangci-lint via Docker (default ruleset, no config file)
make security-scan      # gosec via Docker
make ci-quality         # lint-backend + security-scan + vulnerability-check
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
npm run test:e2e        # Puppeteer E2E tests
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
docker-compose up -d                    # Start all services
docker-compose -f docker-compose.test.yml up -d  # Test environment
make test-env-up        # Start test env (postgres + redis)
make test-env-down      # Stop test env
```

## Go Module Structure

The repo has 21 `go.mod` files. `backend/cmd/*`, `backend/api/*` (except `api/backup`) and `backend/pkg/*` (except `pkg/logger`) belong to the root module `github.com/khryptorgraphics/novacron` (go 1.25.0). `backend/core` (go 1.24.0, toolchain go1.24.6) and `backend/core/orchestration` are separate modules; `backend/core/network/dwcp/v3` is a package of `backend/core`, not its own module. `cli/`, `database/` and `sdk/go` have their own modules. The root `go.mod` reaches `backend/core`, `backend/core/orchestration` and `backend/pkg/logger` through `replace` directives. Run `go test`/`go get` with cwd inside the owning module.

**Note:** The parked `*.disabled` files were deleted (commit `ba8002c3`); none remain. Files ending in `.go.backup` are excluded from compilation.

## Architecture

### Backend Structure (`backend/`)
```
backend/
├── api/                  # handlers outside the server binary's main package
│   ├── auth/            # Authentication routes
│   ├── backup/          # Backup handlers (own module)
│   ├── graphql/         # Hand-rolled GraphQL dispatch (no gqlgen codegen)
│   ├── monitoring/      # Monitoring handlers
│   ├── orchestration/   # Orchestration engine API
│   ├── security/        # Postgres-backed RBAC
│   └── websocket/       # Real-time WebSocket handlers
├── core/                 # Business logic (primary Go module)
│   ├── vm/              # VM types, state machine, driver abstraction, scheduler,
│   │                    #   live migration, predictive prefetching
│   ├── auth/            # JWT, OAuth2, 2FA, zero-trust, RBAC, tenant management
│   ├── backup/          # CBT-based incremental backup library (not on the server path)
│   ├── consensus/       # Raft implementation, distributed locks, split-brain detection
│   ├── federation/      # Multi-cluster federation, multicloud orchestration
│   ├── hypervisor/      # KVM/libvirt integration
│   ├── migration/       # Live migration orchestrator, WAN optimizer, rollback
│   ├── monitoring/      # Telemetry, Prometheus, OpenTelemetry tracing, dashboards
│   ├── network/         # SDN, load balancing, DWCP WAN protocol, QoS
│   ├── scheduler/       # Multi-policy resource scheduling (LARS, NILAS, LAVA, GBDT)
│   └── orchestration/   # Event-driven orchestration engine (NATS-backed)
├── pkg/                  # Shared utilities (root module; pkg/logger is its own module)
│   ├── config/          # Environment-variable-based config
│   ├── logger/          # Structured logging (logrus-based)
│   ├── middleware/       # Auth/RBAC middleware
│   └── database/        # DB helpers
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

**Config:** All configuration via environment variables, loaded in `backend/pkg/config/config.go`. Key vars: `API_PORT` (8090), `WS_PORT` (8091), `DB_URL`, `AUTH_SECRET`, `STORAGE_PATH`, `HYPERVISOR_ADDRS`.

**Orchestration Engine:** Event-driven, NATS-backed, in `backend/core/orchestration/`. Orchestrates VM placement, evacuation, and healing. Injected into servers via `OrchestrationAdapters`.

**Migration:** `LiveMigrationOrchestrator` in `backend/core/migration/` handles pre-copy/post-copy live migration with WAN optimization, AI-assisted scheduling, and automatic rollback.

**Monitoring:** `NovaCronMonitoringSystem` integrates Prometheus exporters, OpenTelemetry tracing, ML-based anomaly detection, and dashboard widgets.

## Service Ports
| Service | Port |
|---------|------|
| API (REST) | 8090 |
| API (WebSocket) | 8091 |
| Frontend | 8092 |
| AI Engine | 8093 |
| PostgreSQL | 11432 (external) / 5432 (internal) |
| Redis | 6379 |
| Prometheus | 9090 |
| Grafana | 3001 |

## Testing Patterns
- Go unit tests: `cd backend/core && go test -v -run "TestName" ./package/...`
- Integration tests require Docker: `make test-integration-setup` first, then `make test-integration`
- Cache tests require running Redis: `make test-cache-performance`
- Frontend tests use Jest + Testing Library; E2E uses Puppeteer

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
