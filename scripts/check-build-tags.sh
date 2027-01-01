#!/usr/bin/env bash
# Compile the default build and every supported build-tag variant this
# repository claims to support.
#
# The product build (no tags) is covered by CI's own build steps. This script
# covers the *variant* builds: the legacy `novacron_*` tags that gate
# alternate implementations.
#
# A supported tag that stops compiling is a regression and fails here.
#
# Usage: scripts/check-build-tags.sh
#
# Exit codes: 0 every check passed; 1 a check failed; 2 the script could not
# run at all (backend/core missing).
set -u

cd "$(dirname "$0")/.." || exit 2
ROOT="$(pwd)"
CORE="$ROOT/backend/core"

[ -d "$CORE" ] || { echo "backend/core not found" >&2; exit 2; }

# Tags whose sources are meant to compile.
SUPPORTED_TAGS=(
  novacron_enhanced
  novacron_improved
  novacron_multicloud
  novacron_production
  novacron_real_backend
  novacron_secure
  novacron_working
  novacron_simple_api
)

pass=0
fail=0
ok()   { echo "PASS $*"; pass=$((pass + 1)); }
bad()  { echo "FAIL $*"; fail=$((fail + 1)); }

echo "== build matrix for backend/core"
cd "$CORE" || exit 2

if out="$(go build ./... 2>&1)" && [ -z "$out" ]; then
  ok "default build (no tags) compiles"
else
  bad "default build (no tags) does not compile"
  echo "$out" | head -20 | sed 's/^/      /'
fi

for tag in "${SUPPORTED_TAGS[@]}"; do
  if out="$(go build -tags "$tag" ./... 2>&1)" && [ -z "$out" ]; then
    ok "tag $tag compiles"
  else
    bad "tag $tag does not compile"
    echo "$out" | head -20 | sed 's/^/      /'
  fi
done

echo
echo "RESULT: pass=$pass fail=$fail"
[ "$fail" -eq 0 ] || exit 1
