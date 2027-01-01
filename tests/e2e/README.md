# NovaCron browser tests (Playwright)

Two specs, run by `.github/workflows/e2e-tests.yml` on every push and pull
request that touches the frontend, the backend, the database or this suite.
Configuration: `playwright.config.ts` at the repository root (Chromium only, no
retries, one worker, reports in `tests/e2e/reports/`).

| Spec | Backend | What it proves |
|---|---|---|
| `canonical-release-smoke.spec.ts` | none: every `/api/*` and `/graphql` call is answered by a route mock that mirrors the server contract | the release pages (dashboard, VMs, analytics, settings, users, network, storage, security, admin) render and their create/update flows call the right endpoints; fails on any unmocked API call and on any browser console error |
| `live-stack.spec.ts` | a real api-server and Postgres | the seeded admin signs in through the form, sees the dashboard, the VM list from `/api/v1/vms`, the billing usage cards, generates last month's invoice from metered usage, finds a marketplace offer it published through the API, signs out, and the old token is rejected; fails on any browser console error. Skips unless `NOVACRON_E2E_LIVE=1`. |

## Run locally

Install the suite once at the repository root:

```bash
npm ci --ignore-scripts
npx playwright install --with-deps chromium
```

### WSL hosts

`playwright.config.ts` appends `--disable-gpu-compositing --disable-software-rasterizer`
when it detects a WSL kernel (`/proc/version` names Microsoft), because
WSLg's compositor can leave Chromium without animation frames (Playwright
clicks then time out at "element is not stable"). CI is not WSL and launches
unmodified. Force it on or off with `NOVACRON_E2E_GPU_FLAGS=1` or `=0`. The
toggle was verified both ways on the WSL host: default (flags on) the smoke
spec passes; `NOVACRON_E2E_GPU_FLAGS=0` reproduces the `/users` "Add User"
stability timeout. If the flags are not enough, running under
`env -u DISPLAY -u WAYLAND_DISPLAY` also avoids the WSLg display.

### Smoke (no backend)

```bash
cd frontend && npm ci && npm run build && npx next start --port 3000 &
PLAYWRIGHT_BASE_URL=http://127.0.0.1:3000 npm run test:e2e:smoke
```

### Live stack

```bash
# Postgres, migrated and seeded
docker run -d --name e2e-pg -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:15432:5432 postgres:17-alpine
export DB_URL='postgres://postgres:postgres@127.0.0.1:15432/postgres?sslmode=disable'
(cd database && bash ./scripts/migrate.sh up)
for f in database/seeds/01_organizations.sql database/seeds/02_users.sql tests/e2e/fixtures/live-usage.sql; do
  psql "$DB_URL" -v ON_ERROR_STOP=1 -q -f "$f"
done

# api-server (a migration rate above 0 makes the seeded usage billable)
go build -o /tmp/novacron-api ./backend/cmd/api-server
AUTH_SECRET=$(openssl rand -hex 32) NOVACRON_MIGRATION_SECRET=$(openssl rand -hex 32) \
  API_PORT=8090 STORAGE_PATH=/tmp/novacron-e2e/vms CORS_ALLOWED_ORIGINS=http://127.0.0.1:3000 \
  NOVACRON_RATE_PER_MIGRATION=0.5 DB_URL="$DB_URL" /tmp/novacron-api &

# frontend bundle pointed at that api-server
(cd frontend && NEXT_PUBLIC_API_URL=http://127.0.0.1:8090 npm run build && npx next start --hostname 127.0.0.1 --port 3000 &)

PLAYWRIGHT_BASE_URL=http://127.0.0.1:3000 NOVACRON_E2E_API_URL=http://127.0.0.1:8090 npm run test:e2e:live
```

The smoke also passes against a bundle built with `NEXT_PUBLIC_API_URL`, which is
how CI runs both specs from one build.

Variables read by the live spec: `NOVACRON_E2E_LIVE` (must be `1`),
`NOVACRON_E2E_API_URL` (default `http://127.0.0.1:8090`),
`NOVACRON_E2E_ADMIN_EMAIL` / `NOVACRON_E2E_ADMIN_PASSWORD` (default: the
`admin@novacron.io` account from `database/seeds/02_users.sql`).

The live spec is re-runnable against the same database: the operator profile
and last month's invoice are reused, and each run publishes one new offer.

## Notes

- `npm run typecheck:e2e` type-checks the suite and `playwright.config.ts`.
