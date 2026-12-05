# Multi-stage Docker build for the canonical NovaCron API server
FROM golang:1.25-alpine AS builder

# Install build dependencies
RUN apk add --no-cache git ca-certificates tzdata

# Set working directory
WORKDIR /app

# Copy the module files, then the trees go.mod replaces with local paths
# (./backend/core, ./sdk/go): `go mod download` needs them present.
COPY go.mod go.sum ./
COPY sdk ./sdk
COPY backend ./backend

# Download dependencies
RUN go mod download

# Build the canonical API server
WORKDIR /app/backend/cmd/api-server
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build \
    -ldflags='-w -s -extldflags "-static"' \
    -a -installsuffix cgo \
    -o api-server \
    .

# The server creates its VM, volume and backup directories under
# /var/lib/novacron at startup; scratch has no mkdir, so the directory is made
# here and copied below with the runtime uid as owner.
RUN mkdir -p /out/var/lib/novacron

# Production stage
FROM scratch

# Copy timezone data and certificates from builder
COPY --from=builder /usr/share/zoneinfo /usr/share/zoneinfo
COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/

# Copy the binary
COPY --from=builder /app/backend/cmd/api-server/api-server /api-server

# Writable state directory for the unprivileged user (mount a volume here to
# keep VM disks and backups)
COPY --from=builder --chown=65532:65532 /out/var/lib/novacron /var/lib/novacron

# Set environment variables
ENV TZ=UTC
ENV GIN_MODE=release

# Run as an unprivileged numeric uid (scratch has no /etc/passwd)
USER 65532:65532

# Expose port
EXPOSE 8090

# No HEALTHCHECK: the image holds only the server binary (no shell, curl or
# health subcommand); probe GET /health from the orchestrator instead.

# Run the server
ENTRYPOINT ["/api-server"]