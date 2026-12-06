# NovaCron canonical api-server image (backend/cmd/api-server).
#
# Built by CI (ci.yml), published by release.yml as novacron-api, and run by
# docker-compose.yml. The image holds the static Go binary plus the two
# runtime tools the server shells out to inside a container: qemu-img (VM
# disk images and backups) and busybox wget (HEALTHCHECK).

FROM golang:1.27-alpine AS go-builder

WORKDIR /app

# backend/core, backend/core/orchestration and backend/pkg/logger are replace
# targets of the root go.mod, so they must be present before `go mod download`.
COPY go.mod go.sum ./
COPY backend ./backend

RUN --mount=type=cache,target=/go/pkg/mod \
    go mod download

RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" \
    -o /out/novacron-api ./backend/cmd/api-server

FROM alpine:3.24.4

RUN apk add --no-cache ca-certificates qemu-img tzdata && \
    addgroup -g 1000 -S novacron && \
    adduser -u 1000 -S -D -H -G novacron novacron && \
    mkdir -p /var/lib/novacron/vms /var/lib/novacron/backups && \
    chown -R novacron:novacron /var/lib/novacron && \
    chmod 0700 /var/lib/novacron

COPY --from=go-builder /out/novacron-api /usr/local/bin/novacron-api

# STORAGE_PATH holds VM disks; NOVACRON_BACKUP_PATH defaults to its sibling
# /var/lib/novacron/backups. Mount one volume at /var/lib/novacron.
ENV API_PORT=8090 \
    LOG_LEVEL=info \
    STORAGE_PATH=/var/lib/novacron/vms \
    TZ=UTC

VOLUME ["/var/lib/novacron"]

USER novacron:novacron

EXPOSE 8090

# /livez answers whenever the process can serve HTTP; /readyz also needs the
# database (see server_lifecycle.go).
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD wget -q -O /dev/null "http://127.0.0.1:${API_PORT}/livez" || exit 1

ENTRYPOINT ["/usr/local/bin/novacron-api"]
