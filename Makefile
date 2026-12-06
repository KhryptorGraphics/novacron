# NovaCron Makefile
#
# `make` (no target) prints help. Docker-based targets need only Docker;
# go/npm targets run with the local toolchains.

.PHONY: all help build docker-build serve api-build core-build core-test \
	prod-config prod-up prod-down prod-ps prod-logs prod-backup prod-restore \
	test test-local test-unit test-unit-race test-unit-coverage go-caches \
	test-benchmarks test-benchmarks-vm \
	test-env-up test-env-down test-env-logs test-env-reset \
	lint-backend security-scan vulnerability-check \
	ci-test ci-test-full ci-quality examples run-example \
	clean clean-test clean-all

# Default target when invoked as `make all`
all: build

# ============================================================================
# Production stack (docker-compose.yml)
# ============================================================================

# Real values live in .env.production (gitignored); the tracked template is
# .env.production.example. See the header of docker-compose.yml.
PROD_ENV_FILE ?= .env.production
PROD_COMPOSE = docker compose --env-file $(PROD_ENV_FILE) -f docker-compose.yml

define require_prod_env
	@test -f "$(PROD_ENV_FILE)" || { echo "$(PROD_ENV_FILE) not found: copy .env.production.example and fill it in (or set PROD_ENV_FILE)" >&2; exit 1; }
endef

# Build the production images (api, frontend, migrate)
build docker-build:
	$(require_prod_env)
	$(PROD_COMPOSE) build

prod-config:
	$(require_prod_env)
	$(PROD_COMPOSE) config -q && echo "docker-compose.yml: valid"

prod-up:
	$(require_prod_env)
	$(PROD_COMPOSE) up -d --build --wait

prod-down:
	$(require_prod_env)
	$(PROD_COMPOSE) down

prod-ps:
	$(require_prod_env)
	$(PROD_COMPOSE) ps

prod-logs:
	$(require_prod_env)
	$(PROD_COMPOSE) logs -f --tail=200

# pg_dump of the running stack's database into BACKUP_DIR (default ./backups)
prod-backup:
	$(require_prod_env)
	COMPOSE_ENV_FILE=$(PROD_ENV_FILE) scripts/ops/pg-backup.sh $(or $(BACKUP_DIR),backups)

# Restore FILE=<dump> into the running stack (stops the api while restoring)
prod-restore:
	$(require_prod_env)
	@test -n "$(FILE)" || { echo "usage: make prod-restore FILE=backups/<dump>" >&2; exit 1; }
	COMPOSE_ENV_FILE=$(PROD_ENV_FILE) scripts/ops/pg-restore.sh "$(FILE)"

# ============================================================================
# Local Go targets
# ============================================================================

# Build a stable core subset (orchestration and minimal VM types) without experimental modules
core-build:
	@echo "Building core subset (orchestration)..."
	cd backend/core/orchestration && go build ./...

# Run core unit tests (orchestration)
core-test:
	@echo "Running core unit tests (orchestration)..."
	cd backend/core/orchestration && go test -v ./...

# Canonical server targets (primary entrypoint: backend/cmd/api-server)
serve:
	@echo "Starting NovaCron API Server (canonical entrypoint) on :8090"
	cd backend/cmd/api-server && go run .

api-build:
	@echo "Building NovaCron API Server -> bin/novacron-api"
	go build -o bin/novacron-api ./backend/cmd/api-server


# ============================================================================
# Database Management
# ============================================================================

# Database URL configuration
DB_URL ?= postgres://postgres:postgres@localhost:5432/novacron?sslmode=disable
DB_TEST_URL ?= postgres://postgres:postgres@localhost:11432/novacron_test?sslmode=disable
DB_BACKUP_DIR ?= backups

.PHONY: db-help db-migrate db-rollback db-migrate-create db-version db-status db-seed db-clean db-reset \
	db-test-setup db-test-clean db-validate db-console db-backup db-restore

db-help:
	@echo "Database (DB_URL=postgres://..., default localhost:5432/novacron):"
	@echo "  db-migrate         Apply pending migrations (database/migrations)"
	@echo "  db-rollback        Revert the last migration"
	@echo "  db-migrate-create  Create the next numbered migration pair (MIGRATION_NAME=snake_case, or prompts)"
	@echo "  db-version         Show the migration version"
	@echo "  db-status          Show the version and the migration files"
	@echo "  db-validate        Check migration file names and up/down pairs"
	@echo "  db-seed            Insert development seed data; requires NOVACRON_ALLOW_DEV_SEEDS=1"
	@echo "                     (seed users share the password Password123!; refused on a database with real users)"
	@echo "  db-clean           Remove exactly the seeded rows"
	@echo "  db-reset           Drop everything in the public schema, migrate, seed"
	@echo "                     (asks for confirmation, ASSUME_YES=1 skips it; requires NOVACRON_ALLOW_DEV_SEEDS=1)"
	@echo "  db-test-setup      Migrate and seed DB_TEST_URL (a test database: seeding is allowed there)"
	@echo "  db-test-clean      Drop everything in DB_TEST_URL's public schema"
	@echo "  db-console         psql on DB_URL"
	@echo "  db-backup          pg_dump DB_URL into DB_BACKUP_DIR (default ./backups)"
	@echo "  db-restore         psql BACKUP_FILE=<dump.sql> into DB_URL, stopping at the first error"

# Run database migrations up
db-migrate:
	@echo "Running database migrations..."
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/migrate.sh up

# Rollback last migration
db-rollback:
	@echo "Rolling back last migration..."
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/migrate.sh down

# Create the next numbered migration pair: make db-migrate-create MIGRATION_NAME=add_thing
# (not NAME: make imports the environment, and NAME is often set by the login shell)
db-migrate-create:
	@name="$(MIGRATION_NAME)"; \
	if [ -z "$$name" ]; then printf 'Enter migration name: '; read -r name; fi; \
	cd database && bash ./scripts/migrate.sh create "$$name"

# Show current migration version
db-version:
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/migrate.sh version

# Show migration status
db-status:
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/migrate.sh status

# Seed development data (refused unless NOVACRON_ALLOW_DEV_SEEDS=1; see db-help)
db-seed:
	@echo "Seeding database with development data..."
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/seed.sh seed

# Remove exactly the seeded rows
db-clean:
	@echo "Cleaning seed data..."
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/seed.sh clean

# Reset database (drop, migrate, seed). The seed guard is checked first so a
# refused seed never follows a completed drop.
db-reset:
	@if [ "$$NOVACRON_ALLOW_DEV_SEEDS" != "1" ]; then \
		echo "db-reset drops the database and seeds users with a published password;" >&2; \
		echo "run it only on a development database, with NOVACRON_ALLOW_DEV_SEEDS=1" >&2; \
		exit 2; \
	fi
	@echo "Resetting database..."
	@cd database && DB_URL="$(DB_URL)" bash ./scripts/migrate.sh drop
	@$(MAKE) --no-print-directory db-migrate
	@$(MAKE) --no-print-directory db-seed

# Setup test database: DB_TEST_URL names a test database, so seeding is allowed
db-test-setup:
	@echo "Setting up test database..."
	@cd database && DB_URL="$(DB_TEST_URL)" bash ./scripts/migrate.sh up
	@cd database && DB_URL="$(DB_TEST_URL)" NOVACRON_ALLOW_DEV_SEEDS=1 bash ./scripts/seed.sh seed

# Clean test database
db-test-clean:
	@echo "Cleaning test database..."
	@cd database && DB_URL="$(DB_TEST_URL)" ASSUME_YES=1 bash ./scripts/migrate.sh drop

# Validate migration files
db-validate:
	@echo "Validating migration files..."
	@cd database && bash ./scripts/migrate.sh validate

# Database console
db-console:
	@echo "Opening database console..."
	@psql "$(DB_URL)"

# Backup database
db-backup:
	@mkdir -p "$(DB_BACKUP_DIR)"
	@file="$(DB_BACKUP_DIR)/novacron_$$(date +%Y%m%d_%H%M%S).sql"; \
	pg_dump "$(DB_URL)" > "$$file" && echo "Backup saved to $$file"

# Restore database from backup: make db-restore BACKUP_FILE=backups/novacron_<ts>.sql
db-restore:
	@file="$(BACKUP_FILE)"; \
	if [ -z "$$file" ]; then printf 'Enter backup file path: '; read -r file; fi; \
	echo "Restoring database from $$file..."; \
	psql "$(DB_URL)" -X -v ON_ERROR_STOP=1 -f "$$file"

# ============================================================================
# Go tests in Docker
# ============================================================================

# Go toolchain image for the Docker-based targets. The containers run as the
# invoking user with module/build caches under ~/.cache, so nothing in the
# tree ends up owned by root.
GO_IMAGE ?= golang:1.27-bookworm
GO_MOD_CACHE ?= $(HOME)/.cache/novacron-docker/gomod
GO_BUILD_CACHE ?= $(HOME)/.cache/novacron-docker/gobuild
DOCKER_GO = docker run --rm -u $(shell id -u):$(shell id -g) \
	-e HOME=/tmp -e GOMODCACHE=/gomod -e GOCACHE=/gocache -e GOFLAGS=-buildvcs=false \
	-v $(GO_MOD_CACHE):/gomod -v $(GO_BUILD_CACHE):/gocache -v $(CURDIR):/app

# Packages of backend/core covered by the unit targets (the CI gate's set)
UNIT_PKGS ?= ./vm/ ./auth/...

GOLANGCI_LINT_VERSION ?= v2.15.0
GOSEC_VERSION ?= v2.30.0
GOVULNCHECK_VERSION ?= v1.10.0

go-caches:
	@mkdir -p $(GO_MOD_CACHE) $(GO_BUILD_CACHE)

# Run all tests
test: test-unit test-benchmarks
	@echo "All tests completed"

# Run the unit packages with the local Go toolchain (Go 1.26+)
test-local:
	cd backend/core && go test -short $(UNIT_PKGS)

test-unit: go-caches
	@echo "Running unit tests ($(UNIT_PKGS) in backend/core)..."
	$(DOCKER_GO) -w /app/backend/core $(GO_IMAGE) go test -short $(UNIT_PKGS)

test-unit-race: go-caches
	@echo "Running unit tests with race detection..."
	$(DOCKER_GO) -w /app/backend/core $(GO_IMAGE) go test -short -race $(UNIT_PKGS)

# Writes coverage.out and coverage.html at the repository root
test-unit-coverage: go-caches
	@echo "Running unit tests with coverage..."
	$(DOCKER_GO) -w /app/backend/core $(GO_IMAGE) sh -c '\
		go test -short -covermode=atomic -coverprofile=/app/coverage.out $(UNIT_PKGS) && \
		go tool cover -func=/app/coverage.out | tail -1 && \
		go tool cover -html=/app/coverage.out -o /app/coverage.html'
	@echo "Coverage report generated: coverage.html"

test-benchmarks: go-caches
	@echo "Running performance benchmarks..."
	$(DOCKER_GO) -w /app $(GO_IMAGE) go test -run '^$$' -bench=. -benchtime=1s -timeout 15m ./backend/tests/benchmarks/...

test-benchmarks-vm: go-caches
	@echo "Running VM benchmark tests..."
	$(DOCKER_GO) -w /app $(GO_IMAGE) go test -run '^$$' -bench='BenchmarkVM.*' -timeout 10m ./backend/tests/benchmarks/...

# ============================================================================
# Test environment (docker-compose.test.yml)
# ============================================================================

TEST_COMPOSE = docker compose -f docker-compose.test.yml

test-env-up:
	@echo "Starting test environment..."
	$(TEST_COMPOSE) up -d --build --wait
	@echo "Test environment ready"

test-env-down:
	@echo "Stopping test environment..."
	$(TEST_COMPOSE) down -v

test-env-logs:
	$(TEST_COMPOSE) logs -f

test-env-reset:
	$(MAKE) test-env-down
	$(MAKE) test-env-up

# ============================================================================
# Code Quality & Security
# ============================================================================

# golangci-lint (default ruleset) over the root module's backend packages
lint-backend: go-caches
	@echo "Linting backend code..."
	$(DOCKER_GO) -w /app $(GO_IMAGE) \
		go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@$(GOLANGCI_LINT_VERSION) run ./backend/...

security-scan: go-caches
	@echo "Running gosec..."
	$(DOCKER_GO) -w /app $(GO_IMAGE) \
		go run github.com/securego/gosec/v2/cmd/gosec@$(GOSEC_VERSION) -quiet ./backend/...

# govulncheck over the root module and backend/core
vulnerability-check: go-caches
	@echo "Checking for known vulnerabilities..."
	$(DOCKER_GO) -w /app $(GO_IMAGE) \
		go run golang.org/x/vuln/cmd/govulncheck@$(GOVULNCHECK_VERSION) ./...
	$(DOCKER_GO) -w /app/backend/core $(GO_IMAGE) \
		go run golang.org/x/vuln/cmd/govulncheck@$(GOVULNCHECK_VERSION) ./...

# ============================================================================
# CI/CD Integration
# ============================================================================

ci-test:
	@echo "Running CI test suite..."
	$(MAKE) test-unit-coverage
	$(MAKE) test-benchmarks

ci-test-full:
	@echo "Running full CI test suite..."
	$(MAKE) test-env-up
	$(MAKE) ci-test || { $(MAKE) test-env-down; exit 1; }
	$(MAKE) test-env-down

ci-quality:
	@echo "Running CI quality checks..."
	$(MAKE) lint-backend
	$(MAKE) security-scan
	$(MAKE) vulnerability-check

# ============================================================================
# Examples
# ============================================================================

examples: run-example

run-example: go-caches
	@echo "Running VM migration example in Docker..."
	$(DOCKER_GO) -w /app/backend/examples $(GO_IMAGE) go run ./vm_migration

# ============================================================================
# Cleanup
# ============================================================================

clean:
	@echo "Cleaning build artifacts..."
	rm -rf bin/
	find . \( -path ./node_modules -o -path ./frontend/node_modules -o -path ./.git \) -prune -o \
		\( -name "*.test" -o -name "*.prof" \) -type f -print -delete

clean-test:
	@echo "Cleaning test artifacts..."
	rm -f coverage.out coverage.html test-results.json
	rm -rf test-results/

# Removes build/test artifacts and the test environment (with its volumes).
# Never prunes Docker system-wide: other projects share the daemon.
clean-all:
	$(MAKE) clean
	$(MAKE) clean-test
	$(MAKE) test-env-down

# ============================================================================
# Help
# ============================================================================

help:
	@echo "NovaCron"
	@echo "========"
	@echo ""
	@echo "Production stack (docker-compose.yml, env from PROD_ENV_FILE=$(PROD_ENV_FILE)):"
	@echo "  build              Build the production images"
	@echo "  prod-config        Validate docker-compose.yml with the env file"
	@echo "  prod-up            Build and start the stack, wait until healthy"
	@echo "  prod-down          Stop the stack (volumes kept)"
	@echo "  prod-ps / prod-logs  Status / follow logs"
	@echo "  prod-backup        pg_dump the stack database into ./backups"
	@echo "  prod-restore FILE=<dump>  Restore a dump into the stack"
	@echo ""
	@echo "Development:"
	@echo "  serve              Run the api-server locally (:8090)"
	@echo "  api-build          Build bin/novacron-api"
	@echo "  core-build / core-test  Orchestration module build / tests"
	@echo "  db-*               Database migrations and seeds (db-migrate, db-seed, db-reset, ...)"
	@echo ""
	@echo "Tests (Docker, GO_IMAGE=$(GO_IMAGE)):"
	@echo "  test               test-unit + test-benchmarks"
	@echo "  test-unit          backend/core $(UNIT_PKGS), -short"
	@echo "  test-unit-race     Same with -race"
	@echo "  test-unit-coverage Same with coverage.out/coverage.html"
	@echo "  test-benchmarks    backend/tests/benchmarks"
	@echo "  test-local         test-unit with the local Go toolchain"
	@echo ""
	@echo "Test environment (docker-compose.test.yml):"
	@echo "  test-env-up / test-env-down / test-env-logs / test-env-reset"
	@echo ""
	@echo "Quality & Security:"
	@echo "  lint-backend       golangci-lint $(GOLANGCI_LINT_VERSION)"
	@echo "  security-scan      gosec $(GOSEC_VERSION)"
	@echo "  vulnerability-check govulncheck $(GOVULNCHECK_VERSION)"
	@echo ""
	@echo "CI: ci-test, ci-test-full, ci-quality"
	@echo "Utilities: examples, clean, clean-test, clean-all, help"
	@echo ""
	@$(MAKE) --no-print-directory db-help

# Default help if no target specified
.DEFAULT_GOAL := help
