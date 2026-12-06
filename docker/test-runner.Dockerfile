# Go test runner for backend/core (docker-compose.test.yml, profile `testing`).
# glibc (bookworm), NOT alpine: `-race` in GO_TEST_FLAGS does not work on musl.
# The compose file bind-mounts ./backend to /app, so /app/core is the
# backend/core module; its deps (e.g. backend/pkg/logger pseudo-versions)
# resolve from the module proxy and are cached in the go_mod_cache volume.
FROM golang:1.27-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git gcc libc6-dev libibverbs-dev \
    && rm -rf /var/lib/apt/lists/*

# Run as uid 1000, the usual owner of the bind-mounted checkout, so `go test`
# (with -mod=mod it may update go.sum) and the log in ./test-results are
# written as that user; ./test-results must exist and be writable by uid 1000.
# /go/pkg/mod is created here so a fresh go_mod_cache volume inherits the
# owner.
RUN useradd --create-home --uid 1000 tester \
    && mkdir -p /go/pkg/mod /test-results \
    && chown tester:tester /go/pkg/mod /test-results

WORKDIR /app/core

ENV CGO_ENABLED=1 \
    GOFLAGS=-mod=mod

USER tester

# Run the short test census; the service depends_on api-server/postgres/
# redis-master health, so integration-style tests can reach them.
CMD ["sh", "-c", "mkdir -p /test-results && go test -short ${GO_TEST_FLAGS:-} ./... 2>&1 | tee /test-results/go-test.log"]