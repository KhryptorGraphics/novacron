#!/usr/bin/env bash
# NovaCron node install: binaries, secrets, database, systemd units, health.
#
# Installs one NovaCron *role* on this host. Both roles run the same binary
# (backend/cmd/api-server); they differ in the port they serve and in what the
# operator expects of the node:
#
#   control  the API/fabric control plane on 8090 (accepts joins, serves users)
#   compute  a fabric compute node on 9000 (runs jobs and VMs, joins a seed)
#
# Everything the service reads at runtime lives in /etc/novacron/novacron.env
# (mode 0600, root-owned); the fabric shared secret is also kept as its own
# file, /etc/novacron/migration.secret, so it can be copied to the next node
# without handing over the rest of the environment.
#
# The fabric is TLS by default: the first node creates a cluster CA in
# /etc/novacron/tls (ca.key never leaves that node unless you copy it), every
# node generates its own key and a CA-signed certificate, and the env file
# switches the API listener and every peer call to HTTPS. --no-tls opts out
# (a lab on a trusted network only: the fabric secret then crosses the wire in
# clear text).
#
# Usage:  sudo deploy/scripts/install-node.sh --db-url URL [options]
# Exit:   0 = installed (and started, unless --no-start), 1 = failed,
#         2 = usage error.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=deploy/scripts/lib-secrets.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib-secrets.sh"
UNIT_DIR="/etc/systemd/system"
OPT_DIR="/opt/novacron"
BIN_DIR="$OPT_DIR/bin"
CONF_DIR="/etc/novacron"
ENV_FILE="$CONF_DIR/novacron.env"
SECRET_FILE="$CONF_DIR/migration.secret"
TLS_DIR="$CONF_DIR/tls"
VAR_DIR="/var/lib/novacron"
LOG_DIR="/var/log/novacron"
SERVICE_USER="novacron"

ROLE=""
DB_URL_ARG=""
NODE_ID=""
JOIN_ADDR=""
JOIN_PEERS=""
API_PORT=""
# The api-server keeps VM disks in $STORAGE_PATH/vms and disk backups in
# $STORAGE_PATH/backups.
STORAGE_PATH="$VAR_DIR"
PREBUILT=""
PREBUILT_MIGRATOR=""
SKIP_BUILD=0
NO_START=0
CREATE_DB=0
FORCE_ENV=0
TLS=1
ENABLE_TLS=0
TLS_CA_SRC=""
TLS_SANS=""
FABRIC_SECRET=""
ROTATED=0
ADMIN_EMAIL=""

log()  { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
warn() { printf '%s WARNING: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
die()  { printf '%s ERROR: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; exit 1; }

usage() {
  sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --db-url URL        postgres URL for this node's database (required on first
                      install; ignored once the env file exists). It is visible
                      to other local users in `ps` while this script runs:
                      prefer --db-url-file.
  --db-url-file FILE  read that URL from FILE (e.g. a 0600 file you delete
                      afterwards)
  --role control|compute
                      which unit this host runs (default: the role whose unit
                      is already enabled here, else control). compute writes
                      NOVACRON_JOIN_ADDR for port 9000; control for 8090.
  --node-id ID        cluster node id (default: short hostname). Must be unique
                      across the fabric and must not be "local".
  --join-addr HOST:PORT
                      addr this node advertises to peers (default: first
                      non-loopback IPv4 + the role port). HOST goes into this
                      node's certificate.
  --join-peers LIST   comma-separated seed addrs to join at boot, e.g.
                      10.0.0.1:8090 (also settable later by join-cluster.sh)
  --api-port PORT     write API_PORT into the env file, overriding the unit's
                      role default for every NovaCron unit on this host
  --storage-path DIR  storage root: VM disks in DIR/vms, disk backups in
                      DIR/backups (default /var/lib/novacron)
  --binary PATH       install this prebuilt api-server instead of building from
                      source; the replaced binary is kept as api-server.previous
  --migrator PATH     install this prebuilt novacron-migrate (built from
                      ./database) instead of building it; with --binary too, no
                      Go toolchain is needed on this host
  --skip-build        reuse the binaries already in /opt/novacron/bin
  --create-db         create the database when it does not exist yet
  --force-env         rewrite the env file (rotates secrets; a running fabric
                      will reject joins until the secret is re-distributed)
  --tls-ca-dir DIR    every node after the first: DIR holds a copy of the first
                      node's /etc/novacron/tls/ca.pem and ca.key. This node
                      signs its own certificate with them and keeps only
                      ca.pem; delete DIR afterwards.
  --admin-email EMAIL first install: have the api-server create the first admin
                      account (it only does so while no admin exists). A random
                      password is written to /etc/novacron/admin.password
                      (0600, readable only by the service account and root).
  --fabric-secret FILE
                      every node after the first: FILE is a copy of the first
                      node's /etc/novacron/migration.secret (the fabric's shared
                      secret; peers refuse each other without the same value)
  --tls-san NAMES     extra comma-separated DNS names or IPs for this node's
                      certificate (a load-balancer name, a second address)
  --enable-tls        switch an existing plain-HTTP install to TLS (adds the
                      TLS lines to the env file; every node of the fabric must
                      be switched before peers can talk again)
  --no-tls            lab only: serve and call peers over plain HTTP. The
                      fabric secret then crosses the network in clear text.
  --no-start          install everything but do not enable/start the unit
  -h, --help          this text
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --db-url)       DB_URL_ARG="${2:?--db-url needs a value}"; shift 2 ;;
    --db-url-file)  [ -r "${2:?--db-url-file needs a value}" ] || die "cannot read --db-url-file $2"
                    DB_URL_ARG="$(head -n 1 "$2" | tr -d '\r\n')"; shift 2 ;;
    --role)         ROLE="${2:?--role needs a value}"; shift 2 ;;
    --node-id)      NODE_ID="${2:?--node-id needs a value}"; shift 2 ;;
    --join-addr)    JOIN_ADDR="${2:?--join-addr needs a value}"; shift 2 ;;
    --join-peers)   JOIN_PEERS="${2:?--join-peers needs a value}"; shift 2 ;;
    --api-port)     API_PORT="${2:?--api-port needs a value}"; shift 2 ;;
    --storage-path) STORAGE_PATH="${2:?--storage-path needs a value}"; shift 2 ;;
    --binary)       PREBUILT="${2:?--binary needs a value}"; shift 2 ;;
    --migrator)     PREBUILT_MIGRATOR="${2:?--migrator needs a value}"; shift 2 ;;
    --skip-build)   SKIP_BUILD=1; shift ;;
    --create-db)    CREATE_DB=1; shift ;;
    --force-env)    FORCE_ENV=1; shift ;;
    --tls-ca-dir)   TLS_CA_SRC="${2:?--tls-ca-dir needs a value}"; shift 2 ;;
    --tls-san)      TLS_SANS="${2:?--tls-san needs a value}"; shift 2 ;;
    --fabric-secret) [ -r "${2:?--fabric-secret needs a value}" ] || die "cannot read --fabric-secret $2"
                    FABRIC_SECRET="$(head -n 1 "$2" | tr -d '\r\n')"
                    [ -n "$FABRIC_SECRET" ] || die "--fabric-secret $2 is empty"
                    [ "${#FABRIC_SECRET}" -ge 32 ] || die "--fabric-secret $2 holds ${#FABRIC_SECRET} characters; the api-server refuses a NOVACRON_MIGRATION_SECRET shorter than 32 (install-node.sh generates 64 hex characters)"
                    shift 2 ;;
    --admin-email)  ADMIN_EMAIL="${2:?--admin-email needs a value}"; shift 2 ;;
    --enable-tls)   ENABLE_TLS=1; shift ;;
    --no-tls)       TLS=0; shift ;;
    --no-start)     NO_START=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              usage >&2; die "unknown argument: $1" ;;
  esac
done
[ "$TLS" = "1" ] || [ "$ENABLE_TLS" = "0" ] || die "--no-tls and --enable-tls contradict each other"

# A re-run (upgrade) without --role keeps the role this host already runs: the
# enabled unit says which. A fresh host defaults to control.
if [ -z "$ROLE" ]; then
  ROLE="control"
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl is-enabled --quiet novacron-fabric-peer.service 2>/dev/null \
       && ! systemctl is-enabled --quiet novacron-api-server.service 2>/dev/null; then
      ROLE="compute"
    fi
  fi
fi
case "$ROLE" in
  control) ROLE_PORT=8090; ROLE_UNIT="novacron-api-server.service"; OTHER_UNIT="novacron-fabric-peer.service" ;;
  compute) ROLE_PORT=9000; ROLE_UNIT="novacron-fabric-peer.service"; OTHER_UNIT="novacron-api-server.service" ;;
  *)       die "--role must be control or compute, got '$ROLE'" ;;
esac
[ -z "$API_PORT" ] && API_PORT="$ROLE_PORT"
case "$API_PORT" in ''|*[!0-9]*) die "--api-port must be a number, got '$API_PORT'";; esac

# --- root and prerequisites -------------------------------------------------

[ "$(id -u)" = "0" ] || die "must run as root: sudo $0 $*"

req() { # req <binary> <what needs it and how to install it>
  command -v "$1" >/dev/null 2>&1 || MISSING+=("$1: $2")
}

ARCH_QEMU="qemu-system-$(uname -m | sed 's/x86_64/x86_64/; s/aarch64/aarch64/')"
MISSING=()
req psql         "postgres client — the migrations run through it: apt-get install -y postgresql-client"
req "$ARCH_QEMU" "the hypervisor binary — guests cannot boot without it: apt-get install -y qemu-system-$(uname -m)"
req qemu-img     "disk image handling for VM create/convert/migrate: apt-get install -y qemu-utils"
req socat        "peer/postgres plumbing in tests and cross-node debugging: apt-get install -y socat"
req tc           "link shaping (the fabric's measured RTT/throughput work is meaningless unshaped): apt-get install -y iproute2"
req openssl      "HMAC signing for join-cluster.sh and secret generation: apt-get install -y openssl"
req curl         "post-install /health check and join verification: apt-get install -y curl"
req bwrap        "sandbox for fabric jobs and work units (the systemd units set NOVACRON_PROCESS_SANDBOX=bwrap): apt-get install -y bubblewrap"
if [ "$SKIP_BUILD" = "0" ] && { [ -z "$PREBUILT" ] || [ -z "$PREBUILT_MIGRATOR" ]; }; then
  req go         "builds the api-server and migrator from source (or pass --binary and --migrator, or --skip-build): apt-get install -y golang-go"
fi
if [ "${#MISSING[@]}" -gt 0 ]; then
  printf '%s ERROR: missing required prerequisites:\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >&2
  printf '  - %s\n' "${MISSING[@]}" >&2
  exit 1
fi

if [ ! -e /dev/kvm ]; then
  warn "/dev/kvm is missing: guests will run under qemu TCG (an order of magnitude slower). Enable virtualization in firmware, 'modprobe kvm', and confirm the CPU exposes it."
fi

# --- service user and directories ------------------------------------------

if ! getent passwd "$SERVICE_USER" >/dev/null; then
  log "creating system user $SERVICE_USER"
  useradd --system --home-dir "$OPT_DIR" --shell /usr/sbin/nologin "$SERVICE_USER"
fi
# The units grant this group via SupplementaryGroups=, and systemd refuses to
# start a unit whose supplementary group does not exist (status=216/GROUP).
# udev creates "kvm" on a normal install; a host without udev (a container, a
# minimal image) does not have it, so create it rather than ship a unit that
# cannot start. Adding the account too keeps a manual
# `sudo -u novacron qemu-system-...` working.
if ! getent group kvm >/dev/null; then
  log "creating system group kvm (no udev on this host; the units name it in SupplementaryGroups=)"
  groupadd --system kvm
fi
usermod -aG kvm "$SERVICE_USER"
if [ -e /dev/kvm ] && [ "$(stat -c %G /dev/kvm)" != "kvm" ]; then
  warn "/dev/kvm is group $(stat -c %G /dev/kvm), not kvm: the service cannot open it. Fix the udev rule (KERNEL==\"kvm\", GROUP=\"kvm\", MODE=\"0660\") or chgrp kvm /dev/kvm"
fi

install -d -o root       -g root       -m 0755 "$OPT_DIR" "$BIN_DIR"
install -d -o root       -g root       -m 0755 "$OPT_DIR/deploy"
install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0750 "$VAR_DIR" "$VAR_DIR/vms" "$VAR_DIR/volumes"
install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0750 "$LOG_DIR"
# Group novacron may traverse /etc/novacron so the service can read its TLS
# files; the env file and the fabric secret inside stay 0600 root.
install -d -o root       -g "$SERVICE_USER" -m 0750 "$CONF_DIR"
cp -a "$REPO_ROOT/deploy/README.md" "$REPO_ROOT/deploy/scripts" "$REPO_ROOT/deploy/systemd" "$OPT_DIR/deploy/"
if [ -d "$REPO_ROOT/apparmor" ]; then
  cp -a "$REPO_ROOT/apparmor" "$OPT_DIR/deploy/"
fi
# Only matters when LOG_OUTPUT names a file under /var/log/novacron; journald
# (the default) rotates by itself.
if [ -d /etc/logrotate.d ]; then
  install -m 0644 -o root -g root "$REPO_ROOT/deploy/logrotate/novacron" /etc/logrotate.d/novacron
fi

# --- secrets and environment ------------------------------------------------

machine_ip() {
  ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n 1
}

env_get() { sed -n "s/^$1=//p" "$ENV_FILE" | tail -n 1 | sed 's/^"\(.*\)"$/\1/'; }

tls_env_lines() {
  printf '\n# TLS for the API listener and for every peer call (join, capacity, jobs,\n'
  printf '# transfers, migrations, billing collection). QEMU migration and NBD streams\n'
  printf '# on NOVACRON_MIGRATION_PORT_RANGE are not covered.\n'
  printf 'TLS_ENABLED=true\n'
  printf 'TLS_CERT_FILE=%s\n' "$TLS_DIR/node.pem"
  printf 'TLS_KEY_FILE=%s\n' "$TLS_DIR/node.key"
  printf 'NOVACRON_PEER_SCHEME=https\n'
  printf 'NOVACRON_PEER_CA_FILE=%s\n' "$TLS_DIR/ca.pem"
}

san_entry() { # san_entry <host>: an IP: or DNS: subjectAltName entry
  local h="$1"
  h="${h#[}"; h="${h%]}"
  case "$h" in
    *:*) printf 'IP:%s' "$h" ;;                          # IPv6
    *[!0-9.]*) printf 'DNS:%s' "$h" ;;
    *) printf 'IP:%s' "$h" ;;
  esac
}

# ensure_tls: the CA certificate (and, on the first node, the CA key) plus a key
# and CA-signed certificate for this node in $TLS_DIR. Existing files are kept;
# delete node.pem and node.key and re-run to renew.
ensure_tls() {
  local ca_key="$TLS_DIR/ca.key" ca_pem="$TLS_DIR/ca.pem" key="$TLS_DIR/node.key" pem="$TLS_DIR/node.pem"
  local signing_key="" host sans ext
  install -d -o root -g "$SERVICE_USER" -m 0750 "$TLS_DIR"
  if [ -n "$TLS_CA_SRC" ]; then
    [ -r "$TLS_CA_SRC/ca.pem" ] || die "--tls-ca-dir $TLS_CA_SRC has no readable ca.pem"
    if [ -e "$ca_pem" ] && ! cmp -s "$TLS_CA_SRC/ca.pem" "$ca_pem"; then
      die "$ca_pem differs from $TLS_CA_SRC/ca.pem: this node already trusts another cluster CA"
    fi
    install -m 0644 -o root -g root "$TLS_CA_SRC/ca.pem" "$ca_pem"
    [ -e "$pem" ] || { [ -r "$TLS_CA_SRC/ca.key" ] || die "--tls-ca-dir $TLS_CA_SRC has no readable ca.key to sign this node's certificate"; }
    signing_key="$TLS_CA_SRC/ca.key"
  elif [ ! -e "$ca_pem" ]; then
    log "creating the cluster CA in $TLS_DIR (first node; copy ca.pem and ca.key to the next node's --tls-ca-dir)"
    ( umask 077
      openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
        -keyout "$ca_key" -out "$ca_pem" -days 3650 -subj "/CN=NovaCron fabric CA ($NODE_ID)" \
        -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
        2>/dev/null ) || die "openssl could not create the cluster CA"
    chown root:root "$ca_key" "$ca_pem"
    chmod 0600 "$ca_key"
    chmod 0644 "$ca_pem"
    signing_key="$ca_key"
  elif [ -r "$ca_key" ]; then
    signing_key="$ca_key"
  fi

  if [ ! -e "$pem" ] || [ ! -e "$key" ]; then
    [ -n "$signing_key" ] || die "$pem is missing and this node has no CA key to sign one: re-run with --tls-ca-dir <copy of the first node's ca.pem and ca.key>"
    host="${JOIN_ADDR%:*}"
    sans="DNS:$NODE_ID,DNS:localhost,IP:127.0.0.1,IP:::1,$(san_entry "$host")"
    if [ -n "$TLS_SANS" ]; then
      local extra
      IFS=',' read -r -a extra <<< "$TLS_SANS"
      for h in "${extra[@]}"; do [ -n "$h" ] && sans="$sans,$(san_entry "$h")"; done
    fi
    ext="$(mktemp)"
    printf 'subjectAltName=%s\nbasicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth,clientAuth\n' "$sans" > "$ext"
    ( umask 077
      openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
        -keyout "$key" -out "$TLS_DIR/node.csr" -subj "/CN=$NODE_ID" 2>/dev/null &&
      openssl x509 -req -in "$TLS_DIR/node.csr" -CA "$ca_pem" -CAkey "$signing_key" \
        -set_serial "0x$(openssl rand -hex 16)" -days 825 -extfile "$ext" -out "$pem" 2>/dev/null ) \
      || { rm -f "$ext" "$TLS_DIR/node.csr"; die "openssl could not issue this node's certificate"; }
    rm -f "$ext" "$TLS_DIR/node.csr"
    log "issued $pem for $sans"
  fi
  openssl verify -CAfile "$ca_pem" "$pem" >/dev/null 2>&1 || die "$pem does not verify against $ca_pem"
  # The service reads its key as $SERVICE_USER; nobody else may.
  chown "$SERVICE_USER:$SERVICE_USER" "$key"
  chmod 0600 "$key"
  chown root:root "$pem"
  chmod 0644 "$pem"
}

if [ -e "$ENV_FILE" ] && [ "$FORCE_ENV" = "0" ]; then
  log "keeping existing $ENV_FILE (use --force-env to rotate secrets and rewrite it)"
  # Read back what the running node actually uses, so the checks below judge the
  # real configuration rather than this invocation's defaults.
  ENV_DB_URL="$(env_get DB_URL)"
  ENV_STORAGE="$(env_get STORAGE_PATH)"
  ENV_NODE_ID="$(env_get NOVACRON_NODE_ID)"
  ENV_JOIN_ADDR="$(env_get NOVACRON_JOIN_ADDR)"
  ENV_JOIN_PEERS="$(env_get NOVACRON_JOIN_PEERS)"
  ENV_API_PORT="$(env_get API_PORT)"
  if [ -n "$ENV_DB_URL" ]; then DB_URL_ARG="$ENV_DB_URL"; fi
  if [ -n "$ENV_STORAGE" ]; then STORAGE_PATH="$ENV_STORAGE"; fi
  if [ -z "$NODE_ID" ] && [ -n "$ENV_NODE_ID" ]; then NODE_ID="$ENV_NODE_ID"; fi
  if [ -z "$JOIN_ADDR" ] && [ -n "$ENV_JOIN_ADDR" ]; then JOIN_ADDR="$ENV_JOIN_ADDR"; fi
  if [ -z "$JOIN_PEERS" ] && [ -n "$ENV_JOIN_PEERS" ]; then JOIN_PEERS="$ENV_JOIN_PEERS"; fi
  if [ -n "$ENV_API_PORT" ]; then API_PORT="$ENV_API_PORT"; fi
fi

[ -n "$DB_URL_ARG" ] || die "--db-url is required on first install, e.g. --db-url 'postgresql://novacron:secret@127.0.0.1:5432/novacron?sslmode=disable'"

if [ -z "$NODE_ID" ]; then
  NODE_ID="$(hostname -s)"
fi
case "$NODE_ID" in
  local) die "node id 'local' is the api-server's fallback for an unconfigured node and collides with every other unconfigured node — pass --node-id" ;;
  ""|*)   : ;;
esac

HOST_IP="$(machine_ip)"
[ -n "$HOST_IP" ] || HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$HOST_IP" ] || HOST_IP="127.0.0.1"
if [ -z "$JOIN_ADDR" ]; then
  JOIN_ADDR="$HOST_IP:$API_PORT"
fi

if [ ! -e "$ENV_FILE" ] || [ "$FORCE_ENV" = "1" ]; then
  AUTH_SECRET="$(openssl rand -hex 32)"
  if [ -n "$FABRIC_SECRET" ]; then
    MIGRATION_SECRET="$FABRIC_SECRET"
  else
    MIGRATION_SECRET="$(openssl rand -hex 32)"
  fi
  install -m 0600 -o root -g root /dev/null "$SECRET_FILE"
  printf '%s\n' "$MIGRATION_SECRET" > "$SECRET_FILE"
  install -m 0600 -o root -g root /dev/null "$ENV_FILE"
  {
    printf '# NovaCron node environment — read by %s and %s.\n' \
      "novacron-api-server.service" "novacron-fabric-peer.service"
    printf '# Secrets live here: keep it root-only (0600). Written by deploy/scripts/install-node.sh;\n'
    printf '# edit by hand for anything the installer does not cover, then systemctl restart the unit.\n\n'
    printf 'DB_URL=%s\n' "$DB_URL_ARG"
    printf 'AUTH_SECRET=%s\n' "$AUTH_SECRET"
    # Fail-closed fabric auth: an empty secret makes this node refuse every
    # peer RPC (migrations, jobs, capacity probes) instead of accepting any.
    printf 'NOVACRON_MIGRATION_SECRET=%s\n' "$MIGRATION_SECRET"
    printf 'NOVACRON_NODE_ID=%s\n' "$NODE_ID"
    printf 'NOVACRON_JOIN_ADDR=%s\n' "$JOIN_ADDR"
    if [ -n "$JOIN_PEERS" ]; then
      printf 'NOVACRON_JOIN_PEERS=%s\n' "$JOIN_PEERS"
    fi
    if [ -n "$API_PORT" ]; then
      printf '\n# Overrides the per-role port default (control 8090 / compute 9000) for\n'
      printf '# every NovaCron unit on this host. NOVACRON_JOIN_ADDR must match it.\n'
      printf 'API_PORT=%s\n' "$API_PORT"
    fi
    printf 'STORAGE_PATH=%s\n' "$STORAGE_PATH"
    printf 'LOG_LEVEL=info\n'
    printf 'LOG_FORMAT=json\n'
    if [ "$TLS" = "1" ]; then
      tls_env_lines
    else
      printf '\n# Installed with --no-tls: API and peer calls are plain HTTP, and the fabric\n'
      printf '# secret crosses the network in clear text. Lab use only.\n'
    fi
    printf '\n# Set when a reverse proxy (e.g. a local nginx) fronts this node, so the login\n'
    printf '# rate limiter trusts its X-Forwarded-For. Unset = fail closed (peer address).\n'
    printf '# NOVACRON_TRUSTED_PROXIES=127.0.0.1/32,::1/128\n'
    printf '\n# Prometheus /metrics on a separate, unauthenticated listener (unset = not served).\n'
    printf '# Keep it on loopback or a private monitoring network.\n'
    printf '# NOVACRON_METRICS_ADDR=127.0.0.1:9464\n'
    printf '\n# Optional usage-metering rate card (defaults are 0 = recorded, unpriced).\n'
    printf '# NOVACRON_RATE_PER_VCPU_HOUR=0\n'
    printf '# NOVACRON_RATE_PER_GB_EGRESS=0\n'
    printf '# NOVACRON_RATE_PER_JOB_SECOND=0\n'
    printf '# NOVACRON_RATE_PER_MIGRATION=0\n'
  } > "$ENV_FILE"
  log "wrote $ENV_FILE and $SECRET_FILE (0600 root:root)"
else
  log "reusing $SECRET_FILE"
  if [ -n "$FABRIC_SECRET" ] && [ "$(env_get NOVACRON_MIGRATION_SECRET)" != "$FABRIC_SECRET" ]; then
    # sed would put the secret on its command line; rewrite the file in bash.
    tmp_env="$(mktemp "$CONF_DIR/.novacron.env.XXXXXX")"
    while IFS= read -r line || [ -n "$line" ]; do
      case "$line" in
        NOVACRON_MIGRATION_SECRET=*) printf 'NOVACRON_MIGRATION_SECRET=%s\n' "$FABRIC_SECRET" ;;
        *) printf '%s\n' "$line" ;;
      esac
    done < "$ENV_FILE" > "$tmp_env"
    chmod 0600 "$tmp_env"
    mv -f "$tmp_env" "$ENV_FILE"
    printf '%s\n' "$FABRIC_SECRET" > "$SECRET_FILE"
    log "--fabric-secret: replaced NOVACRON_MIGRATION_SECRET in $ENV_FILE and $SECRET_FILE"
  fi
  if [ "$(env_get TLS_ENABLED)" != "true" ]; then
    if [ "$ENABLE_TLS" = "1" ]; then
      tls_env_lines >> "$ENV_FILE"
      log "--enable-tls: added the TLS settings to $ENV_FILE"
    else
      TLS=0
      warn "$ENV_FILE has no TLS_ENABLED=true: this node serves and calls peers over plain HTTP. Re-run with --enable-tls on every node to encrypt the fabric."
    fi
  fi
fi
chmod 0600 "$ENV_FILE" "$SECRET_FILE"

# First admin: the api-server creates it at start-up while no admin exists
# (NOVACRON_BOOTSTRAP_ADMIN_*); the password file must be readable by the
# service account, which runs the server.
ADMIN_PW_FILE="$CONF_DIR/admin.password"
if [ -n "$ADMIN_EMAIL" ]; then
  if [ ! -s "$ADMIN_PW_FILE" ]; then
    install -m 0600 -o "$SERVICE_USER" -g "$SERVICE_USER" /dev/null "$ADMIN_PW_FILE"
    # base64 plus a fixed tail, so every character class the admin password
    # policy asks for (upper, lower, digit, symbol) is present.
    printf '%s%s\n' "$(openssl rand -base64 18 | tr -d '\n/+=')" 'Aa1!' > "$ADMIN_PW_FILE"
    log "wrote the first admin's password to $ADMIN_PW_FILE (0600 $SERVICE_USER)"
  fi
  if [ "$(env_get NOVACRON_BOOTSTRAP_ADMIN_EMAIL)" != "$ADMIN_EMAIL" ]; then
    {
      printf '\n# First admin, created at start-up only while no admin account exists.\n'
      printf 'NOVACRON_BOOTSTRAP_ADMIN_EMAIL=%s\n' "$ADMIN_EMAIL"
      printf 'NOVACRON_BOOTSTRAP_ADMIN_PASSWORD_FILE=%s\n' "$ADMIN_PW_FILE"
    } >> "$ENV_FILE"
  fi
fi

# A storage root outside /var/lib/novacron must exist and belong to the service
# (and needs a ReadWritePaths= drop-in, see deploy/README.md).
install -d -o "$SERVICE_USER" -g "$SERVICE_USER" -m 0750 "$STORAGE_PATH"

# --- TLS: cluster CA and this node's certificate ------------------------------

if [ "$(env_get TLS_ENABLED)" = "true" ]; then
  ensure_tls
fi

# --- binaries ---------------------------------------------------------------

install_bin() { # install_bin <source> <name>: keep the replaced binary as <name>.previous
  local src="$1" name="$2" tmp
  # Copy first: <source> may be the .previous file this function rotates.
  tmp="$(mktemp "$BIN_DIR/.$name.XXXXXX")"
  install -m 0755 -o root -g root "$src" "$tmp"
  if [ -e "$BIN_DIR/$name" ] && ! cmp -s "$tmp" "$BIN_DIR/$name"; then
    cp -p "$BIN_DIR/$name" "$BIN_DIR/$name.previous"
    log "kept the replaced $name as $BIN_DIR/$name.previous"
    ROTATED=1
  fi
  mv -f "$tmp" "$BIN_DIR/$name"
}

if [ "$SKIP_BUILD" = "0" ]; then
  BUILD_DIR="$(mktemp -d)"
  trap 'rm -rf "$BUILD_DIR"' EXIT
  if [ -n "$PREBUILT" ]; then
    [ -x "$PREBUILT" ] || die "--binary $PREBUILT is not executable"
    install_bin "$PREBUILT" api-server
  else
    # CGO_ENABLED=0: a static binary, so one built on a newer distro runs here.
    log "building api-server (CGO_ENABLED=0 go build ./backend/cmd/api-server)"
    ( cd "$REPO_ROOT" && CGO_ENABLED=0 go build -o "$BUILD_DIR/api-server" ./backend/cmd/api-server )
    install_bin "$BUILD_DIR/api-server" api-server
  fi
  if [ -n "$PREBUILT_MIGRATOR" ]; then
    [ -x "$PREBUILT_MIGRATOR" ] || die "--migrator $PREBUILT_MIGRATOR is not executable"
    install_bin "$PREBUILT_MIGRATOR" novacron-migrate
  else
    # ./database is its own module with the migrations embedded, so this binary
    # needs no network and no golang-migrate CLI at install time.
    log "building the migrator (cd database && go build .)"
    ( cd "$REPO_ROOT/database" && CGO_ENABLED=0 go build -o "$BUILD_DIR/novacron-migrate" . )
    install_bin "$BUILD_DIR/novacron-migrate" novacron-migrate
  fi
else
  [ -x "$BIN_DIR/api-server" ] || die "--skip-build requested but $BIN_DIR/api-server does not exist"
  [ -x "$BIN_DIR/novacron-migrate" ] || die "--skip-build requested but $BIN_DIR/novacron-migrate does not exist"
fi
chmod 0755 "$BIN_DIR/api-server" "$BIN_DIR/novacron-migrate"

# --- database ---------------------------------------------------------------

# The password goes to psql through PGPASSWORD and to the migrator through
# DB_URL in its environment: neither shows up in `ps`, and messages print the
# URL with the password masked.
pg_use_url "$DB_URL_ARG"
DB_URL_SAFE="$(redact_url "$DB_URL_ARG")"

maintenance_url() { # password-less postgres URL of the same cluster's "postgres" database
  local url="$PG_URL" query="" base dbname
  case "$url" in *"://"*) : ;; *) die "DB_URL must look like postgresql://user:pass@host:port/dbname, got '$DB_URL_SAFE'" ;; esac
  case "$url" in *\?*) query="?${url#*\?}"; url="${url%%\?*}" ;; esac
  base="${url%/*}"   # scheme://user@host:port
  dbname="${url##*/}"
  case "$base" in *"://"*) : ;; *) die "DB_URL has no database name: '$DB_URL_SAFE'" ;; esac
  [ -n "$dbname" ] || die "DB_URL has no database name: '$DB_URL_SAFE'"
  printf '%s/postgres%s' "$base" "$query"
}

connect_err=""
if ! connect_err="$(psql "$PG_URL" -tAqc 'SELECT 1' 2>&1)"; then
  case "$connect_err" in
    *"does not exist"*)
      if [ "$CREATE_DB" = "1" ]; then
        log "creating the database named in DB_URL"
        psql "$(maintenance_url)" -v ON_ERROR_STOP=1 \
          -c "CREATE DATABASE \"$(printf '%s' "$PG_URL" | sed 's/[?#].*$//; s|.*/||')\"" \
          || die "CREATE DATABASE failed — the DB_URL role needs CREATEDB on this cluster"
      else
        die "database does not exist yet. Create it as the cluster's admin, e.g.
  psql '$(maintenance_url)' -c 'CREATE DATABASE novacron'
or re-run with --create-db (needs CREATEDB for the DB_URL role)"
      fi ;;
    *) die "cannot reach postgres with DB_URL $DB_URL_SAFE: $connect_err" ;;
  esac
fi

# An upgrade (the role's unit already running) stops the old binary before the
# schema changes under it; the unit is started again below.
if [ "$NO_START" = "0" ] && systemctl is-active --quiet "$ROLE_UNIT"; then
  log "stopping $ROLE_UNIT for the upgrade"
  systemctl stop "$ROLE_UNIT"
fi

# On an upgrade, remember the schema version the replaced binaries ran on:
# rollback-node.sh migrates back down to it before restoring them.
if [ "$ROTATED" = "1" ]; then
  prev_schema="$(DB_URL="$DB_URL_ARG" "$BIN_DIR/novacron-migrate" -direction version 2>/dev/null \
    | sed -n 's/^Current version: \([0-9]*\), Dirty: false$/\1/p' || true)"
  if [ -n "$prev_schema" ]; then
    printf '%s\n' "$prev_schema" > "$BIN_DIR/schema-version.previous"
    log "recorded schema version $prev_schema for rollback-node.sh"
  fi
fi

log "applying migrations (novacron-migrate -direction up)"
DB_URL="$DB_URL_ARG" "$BIN_DIR/novacron-migrate" -direction up 2>&1 | sed 's/^/  /' \
  || die "migration failed — fix the database and re-run (migrations are re-runnable; golang-migrate records the version)"
log "schema version: $(DB_URL="$DB_URL_ARG" "$BIN_DIR/novacron-migrate" -direction version 2>&1 | tail -n 1)"

# --- systemd units ----------------------------------------------------------

log "installing units into $UNIT_DIR"
install -m 0644 -o root -g root "$REPO_ROOT/deploy/systemd/novacron-api-server.service" "$UNIT_DIR/"
install -m 0644 -o root -g root "$REPO_ROOT/deploy/systemd/novacron-fabric-peer.service" "$UNIT_DIR/"
systemctl daemon-reload

if systemctl is-active --quiet "$OTHER_UNIT"; then
  warn "$OTHER_UNIT is also active on this host; both NovaCron roles now share $ENV_FILE — give them separate API_PORT/NOVACRON_NODE_ID values with 'systemctl edit' drop-ins"
fi

if [ "$NO_START" = "1" ]; then
  log "--no-start: not enabling $ROLE_UNIT"
else
  systemctl enable "$ROLE_UNIT" >/dev/null
  systemctl restart "$ROLE_UNIT"
fi

# --- health -----------------------------------------------------------------

if [ "$NO_START" = "0" ]; then
  CURL_TLS=()
  scheme=http
  if [ "$(env_get TLS_ENABLED)" = "true" ]; then
    scheme=https
    CURL_TLS=(--cacert "$(env_get NOVACRON_PEER_CA_FILE)")
  fi
  health_url="$scheme://127.0.0.1:$API_PORT/health"
  for _ in $(seq 1 30); do
    code="$(curl -sS "${CURL_TLS[@]}" -o /dev/null -w '%{http_code}' --max-time 3 "$health_url" 2>/dev/null || true)"
    [ "$code" = "200" ] && break
    sleep 1
  done
  if [ "${code:-}" != "200" ]; then
    warn "$health_url did not return 200 (last code: ${code:-none}). Recent logs:"
    journalctl -u "$ROLE_UNIT" -n 20 --no-pager >&2 || true
    die "install finished but $ROLE_UNIT is not healthy"
  fi
  log "health ok: $health_url"
fi

cat <<EOF
$(date -u +%Y-%m-%dT%H:%M:%SZ) install complete
  role          $ROLE ($ROLE_UNIT)
  node id       $NODE_ID
  advertised    $JOIN_ADDR
  binaries      $BIN_DIR/api-server, $BIN_DIR/novacron-migrate
  config        $ENV_FILE (0600 root:root)
  tls           $(if [ "$(env_get TLS_ENABLED)" = "true" ]; then echo "on: $TLS_DIR (ca.pem, node.pem, node.key 0600 $SERVICE_USER)"; else echo "OFF (plain HTTP)"; fi)
  secret        $SECRET_FILE — every other node gets a copy through
                install-node.sh --fabric-secret <copy>; then run
                deploy/scripts/join-cluster.sh there
  vm storage    $STORAGE_PATH
  first admin   $(if [ -n "$(env_get NOVACRON_BOOTSTRAP_ADMIN_EMAIL)" ]; then echo "$(env_get NOVACRON_BOOTSTRAP_ADMIN_EMAIL), password in $ADMIN_PW_FILE (delete it after the first login)"; else echo "none requested (--admin-email)"; fi)
EOF