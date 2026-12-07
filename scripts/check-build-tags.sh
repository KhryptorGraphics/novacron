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
# A supported tag that stops compiling is a regression and fails here.
#
# The two feature cohorts are expected to FAIL. "Fails" alone is not enough:
# a tool error, a missing module or an unrelated regression would also make
# the build fail and would then be reported as the documented state. So the
# gate matches the diagnostics that backend/core/vm/README.md records, and
# fails when they change:
#
#   - the cohort compiles            -> someone fixed it: update the README
#                                       and drop the tag from this list
#   - it fails without Go compile
#     diagnostics (.go:NN)           -> a tool or dependency problem, not the
#                                       documented failure
#   - it fails but a documented
#     diagnostic is gone             -> the cohort drifted: update the README
#                                       and the fingerprints below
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

# Feature cohorts with no build entry point. Each fingerprint below must
# still appear in that cohort's compiler output, or the gate fails.
declare -A KNOWN_BROKEN_FINGERPRINTS=(
  [novacron_vm_advanced_migration]="MigrationMetrics redeclared|undefined: PredictivePrefetchingEngine|undefined: sync.Waitex|undefined: MigrationOptions|undefined: PrefetchPolicy"
  [novacron_vm_distribution]="InvalidationMessage redeclared|UpdateMessage redeclared|AccessPredictions redeclared|MigrationStrategy redeclared|PredictiveCache redeclared|AccessPattern redeclared|StateConflict redeclared|MemoryDistributionMetrics redeclared"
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

for tag in "${!KNOWN_BROKEN_FINGERPRINTS[@]}"; do
  out="$(go build -gcflags=-e -tags "$tag" ./... 2>&1)"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    bad "tag $tag now compiles - update backend/core/vm/README.md and drop it from KNOWN_BROKEN_TAGS"
    continue
  fi
  if ! printf '%s' "$out" | grep -qE '\.go:[0-9]+'; then
    bad "tag $tag failed without Go compile diagnostics (tool or dependency error, not the documented failure)"
    printf '%s\n' "$out" | head -10 | sed 's/^/      /'
    continue
  fi
  missing=""
  IFS='|' read -r -a fingerprints <<< "${KNOWN_BROKEN_FINGERPRINTS[$tag]}"
  for fp in "${fingerprints[@]}"; do
    printf '%s' "$out" | grep -qF "$fp" || missing="$missing '$fp'"
  done
  if [ -n "$missing" ]; then
    bad "tag $tag still fails, but the documented diagnostics drifted (missing:$missing) - update backend/core/vm/README.md and the fingerprints in this script"
    printf '%s\n' "$out" | grep -E '\.go:[0-9]+' | head -5 | sed 's/^/      /'
  else
    ok "tag $tag is known-broken with the documented diagnostics (${#fingerprints[@]} fingerprints matched)"
  fi
done

echo
echo "RESULT: pass=$pass fail=$fail"
[ "$fail" -eq 0 ] || exit 1
