# shellcheck shell=bash
# Helpers sourced by the deploy scripts so that no secret ever appears in a
# process's argv (visible to every local user through `ps`) or in a log line.
#
#   pg_use_url URL   export PGPASSWORD from URL's password and set PG_URL to the
#                    same URL without it; psql/pg_dump/pg_restore then get
#                    "$PG_URL" on the command line and the password from the
#                    environment. A URL without a password is used unchanged.
#   redact_url URL   URL with its password replaced by ***, for messages.
#   hmac_sha256_hex KEY MSG
#                    HMAC-SHA256 of MSG keyed by KEY's bytes, as lowercase hex.
#                    Only bash builtins see KEY; openssl hashes the padded key
#                    blocks from stdin, so the key is never an argument.

# PG_URL is read by the scripts that source this file.
# shellcheck disable=SC2034
pg_use_url() {
  local url="$1" scheme rest userinfo hostpart user pw
  PG_URL="$url"
  case "$url" in *"://"*) : ;; *) return 0 ;; esac
  scheme="${url%%://*}"
  rest="${url#*://}"
  case "${rest%%/*}" in *@*) : ;; *) return 0 ;; esac
  userinfo="${rest%%@*}"
  hostpart="${rest#*@}"
  case "$userinfo" in *:*) : ;; *) return 0 ;; esac
  user="${userinfo%%:*}"
  pw="${userinfo#*:}"
  # libpq URL passwords are percent-encoded; PGPASSWORD takes the raw value.
  pw="$(printf '%b' "${pw//%/\\x}")"
  export PGPASSWORD="$pw"
  PG_URL="$scheme://$user@$hostpart"
}

redact_url() {
  local url="$1" rest userinfo
  case "$url" in *"://"*) : ;; *) printf '%s' "$url"; return 0 ;; esac
  rest="${url#*://}"
  case "${rest%%/*}" in *@*) : ;; *) printf '%s' "$url"; return 0 ;; esac
  userinfo="${rest%%@*}"
  case "$userinfo" in
    *:*) printf '%s://%s:***@%s' "${url%%://*}" "${userinfo%%:*}" "${rest#*@}" ;;
    *)   printf '%s' "$url" ;;
  esac
}

hmac_sha256_hex() {
  local key="$1" msg="$2" i c k ipad="" opad="" inner
  if [ "${#key}" -gt 64 ]; then
    # RFC 2104: a key longer than the block is replaced by its digest.
    key="$(printf '%s' "$key" | openssl dgst -sha256 -binary | od -An -v -tx1 | tr -d ' \n')"
    local bytes=""
    for ((i = 0; i < ${#key}; i += 2)); do bytes+="\\x${key:i:2}"; done
    key=""
    # Rebuild the 32 raw digest bytes as escapes for the pads below.
    for ((i = 0; i < 32; i++)); do
      k=$((16#${bytes:i*4+2:2}))
      ipad+="$(printf '\\x%02x' $((k ^ 0x36)))"
      opad+="$(printf '\\x%02x' $((k ^ 0x5c)))"
    done
    i=32
  else
    for ((i = 0; i < ${#key}; i++)); do
      printf -v c '%d' "'${key:i:1}"
      ipad+="$(printf '\\x%02x' $((c ^ 0x36)))"
      opad+="$(printf '\\x%02x' $((c ^ 0x5c)))"
    done
  fi
  for (( ; i < 64; i++)); do
    ipad+='\x36'
    opad+='\x5c'
  done
  inner="$({ printf '%b' "$ipad"; printf '%s' "$msg"; } | openssl dgst -sha256 -binary | od -An -v -tx1 | tr -d ' \n')"
  local innerb=""
  for ((i = 0; i < ${#inner}; i += 2)); do innerb+="\\x${inner:i:2}"; done
  { printf '%b' "$opad"; printf '%b' "$innerb"; } | openssl dgst -sha256 -r | awk '{print $1}'
}
