# NovaCron database

PostgreSQL schema for the api-server, managed with
[golang-migrate](https://github.com/golang-migrate/migrate) (v4.20.1, the
version the migrate image pins). Each node runs its own database; the
api-server refuses to start unless `schema_migrations` reports a clean version
at or above the one it requires.

## Layout

```
database/
├── migrations/        NNNNNN_name.up.sql / NNNNNN_name.down.sql pairs (golang-migrate order)
├── seeds/             development data: 01_organizations .. 05_metrics, clean.sql
├── scripts/
│   ├── migrate.sh     migration commands (up, down, create, drop, validate, ...)
│   └── seed.sh        seed, clean, summary
├── migrate.go         the same migrations embedded in a Go binary (up, down, force, version, -create)
├── Dockerfile.migrate the migrate image (golang-migrate + scripts, runs as uid 10001)
└── docker-compose.yml standalone PostgreSQL + migrate service for working on the schema
```

Requirements: PostgreSQL 14 or newer (migrations are tested on 15 and 17),
`psql`, and `migrate` on PATH (`migrate.sh` installs the pinned version with
`go install` when it is missing).

## Migrations

```bash
export DB_URL='postgres://postgres:postgres@localhost:5432/novacron?sslmode=disable'
make db-migrate                               # apply pending migrations
make db-rollback                              # revert the last one
make db-version                               # current version
make db-status                                # version and migration files
make db-validate                              # NNNNNN_name.(up|down).sql pairs, no duplicate numbers
make db-migrate-create MIGRATION_NAME=add_x   # next numbered pair (prompts when MIGRATION_NAME is empty)
```

`database/scripts/migrate.sh` offers the same commands plus `down -n N`,
`down-all`, `force VERSION` (after a failed migration left the version dirty)
and `drop`. `drop` and `down-all` ask for confirmation; `ASSUME_YES=1` (or
`-y`) answers it for scripts. `drop` removes and recreates the `public`
schema, so enum types, functions and extensions go too (golang-migrate's own
drop deletes tables only, after which `up` fails on the leftover types).

Rules every migration follows:

- A down file reverts exactly what its up file adds. After `up` to the latest
  version and `down -all`, `public` holds nothing but `schema_migrations`, and
  for every N the schema after `up N; down 1` equals the schema at N-1.
- A down that cannot represent newer data in the old schema says so in its
  header and states what it does with it (for example 000017 deletes sessions
  without a stored token, 000023 deletes host samples recorded under a cluster
  node id that is not a `nodes` row).
- Migration 000023's column comments define the units of `node_metrics` and
  `vm_metrics`; the api-server's collector
  (`backend/pkg/services/monitoring_service.go`) is their only writer and
  prunes rows older than `NOVACRON_METRICS_RETENTION` (default 168h) hourly
  through the timestamp indexes.

## Development seed data

The seeds create five organizations, nine users, nine legacy `nodes` rows, ten
VMs with snapshots, volumes and interfaces, and 24 hours of metrics for them.
Every seeded user's password is `Password123!` (admin login: `admin` /
`admin@novacron.io`).

Because that password is published, seeding is refused unless it is asked for
explicitly, and refused on a database that already has users the seeds did
not create:

```bash
NOVACRON_ALLOW_DEV_SEEDS=1 make db-seed     # 01..05 in order; repeating it changes nothing
make db-clean                               # removes exactly the seeded rows, in one transaction
NOVACRON_ALLOW_DEV_SEEDS=1 ASSUME_YES=1 make db-reset   # drop, migrate, seed
```

`make db-seed` without the flag exits 2; with real users present it exits 3.
`clean.sql` fails, and removes nothing, when billing records (usage events,
invoices, marketplace orders) reference a seeded organization: billing history
is never seed data.

## Test database

```bash
make db-test-setup DB_TEST_URL='postgres://postgres:postgres@localhost:11432/novacron_test?sslmode=disable'
make db-test-clean DB_TEST_URL=...
```

`db-test-setup` migrates and seeds (it sets `NOVACRON_ALLOW_DEV_SEEDS=1`,
since that URL names a test database); `db-test-clean` drops its `public`
schema without asking. The database itself must exist.

The real-Postgres Go tests read their server from the environment:
`NOVACRON_TEST_DATABASE_URL` (metric store tests in `backend/pkg/services`)
and `FABRIC_PG*` (api-server tests); each test creates and drops its own
database.

## Backup and restore

```bash
make db-backup DB_BACKUP_DIR=/var/backups/novacron   # plain pg_dump of DB_URL
make db-restore BACKUP_FILE=/var/backups/novacron/novacron_<ts>.sql
```

`db-restore` stops at the first error. Restore into an empty database (after
`migrate.sh drop`), since the dump recreates the schema.

## Environment

| Variable | Used by | Meaning |
|---|---|---|
| `DB_URL` / `DATABASE_URL` | scripts, Makefile, migrate.go | PostgreSQL connection string |
| `DB_TEST_URL` | `db-test-*` | test database |
| `MIGRATIONS_DIR` | migrate.sh | migration directory (default `database/migrations`) |
| `SEED_DIR` | seed.sh | seed directory (default `database/seeds`) |
| `NOVACRON_ALLOW_DEV_SEEDS` | seed.sh, `db-seed`, `db-reset` | must be `1` to seed |
| `ASSUME_YES` | migrate.sh | `1` answers the drop/down-all confirmation |
| `DB_BACKUP_DIR`, `BACKUP_FILE` | `db-backup`, `db-restore` | dump directory, file to restore |

## Go tool

```bash
cd database
go build -o /tmp/novacron-migrate .
/tmp/novacron-migrate -db "$DB_URL" -direction up      # or down, force -version N, version
/tmp/novacron-migrate -create add_x                    # next numbered pair in ./migrations
```
