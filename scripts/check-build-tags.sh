#!/usr/bin/env bash
# Compile every build-tag variant this repository claims to support and pin
# the two feature cohorts that are known-broken.
#
# The product build (no tags) is covered by CI's own build steps. This script
# covers the *variant* builds: the legacy `novacron_*` tags that gate
# alternate implementations, and the two feature cohorts behind
# `novacron_vm_advanced_migration` / `novacron_vm_distribution` that no
# Makefile target, CI job, Dockerfile or script sets.
#
# A supported tag that stops compiling is a regression and fails here. The two
# feature cohorts are asserted to FAIL: when someone fixes them, this pin
# fails and tells them to update backend/core/vm/README.md.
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

# Feature cohorts with no build entry point: kept in the tree, known broken.
KNOWN_BROKEN_TAGS=(
  novacron_vm_advanced_migration
  novacron_vm_distribution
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

for tag in "${KNOWN_BROKEN_TAGS[@]}"; do
  if out="$(go build -tags "$tag" ./... 2>&1)"; then
    bad "tag $tag now compiles - update backend/core/vm/README.md and drop it from KNOWN_BROKEN_TAGS"
  else
    ok "tag $tag is known-broken, as documented (first error: $(echo "$out" | grep -m1 -E '\.go:[0-9]+' | sed 's/^ *//'))"
  fi
done

echo
echo "RESULT: pass=$pass fail=$fail"
[ "$fail" -eq 0 ] || exit 1
