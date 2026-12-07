#!/usr/bin/env bash
# Compile every build-tag variant this repository claims to support and pin
# the two feature cohorts that are known-broken.
#
# The product build (no tags) is covered by CI's own build steps. This script
# covers the *variant* builds: the legacy `novacron_*` tags that gate
# alternate implementations, and the two feature cohorts behind
# `novacron_vm_advanced_migration` / `novacron_vm_distribution` that no
# product build or deployment target enables - only this script and its
# baseline build them, deliberately, to prove they stay broken.
#
# A supported tag that stops compiling is a regression and fails here.
#
# The two feature cohorts are expected to FAIL, and "fails" is not enough:
# a tool error or a missing module would also make the build fail and would
# then be reported as the documented state. So the gate compares the FULL
# normalized diagnostic set of each cohort against the baseline recorded in
# scripts/build-tag-baseline.txt:
#
#   - the cohort compiles            -> someone fixed it: empty its baseline
#                                       section and update the README
#   - it fails without Go compile
#     diagnostics (.go:NN)           -> a tool or dependency problem, not the
#                                       documented failure
#   - it fails with a diagnostic the
#     baseline does not have         -> a new tag-specific regression: drift
#   - it fails without a diagnostic
#     the baseline has              -> a documented failure was changed: drift
#
# Any drift fails the gate, so a new regression cannot hide behind the known
# errors, and the known errors cannot silently disappear either.
#
# Usage: scripts/check-build-tags.sh [baseline-file]
#
# Exit codes: 0 every check passed; 1 a check failed; 2 the script could not
# run at all (backend/core or the baseline missing).
set -u

cd "$(dirname "$0")/.." || exit 2
ROOT="$(pwd)"
CORE="$ROOT/backend/core"
BASELINE="${1:-$ROOT/scripts/build-tag-baseline.txt}"

[ -d "$CORE" ] || { echo "backend/core not found" >&2; exit 2; }
[ -f "$BASELINE" ] || { echo "baseline not found: $BASELINE" >&2; exit 2; }

NORMALIZER="$ROOT/scripts/normalize-build-errors.awk"
[ -f "$NORMALIZER" ] || { echo "normalizer not found: $NORMALIZER" >&2; exit 2; }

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

# Feature cohorts with no build entry point. Each one has a section in the
# baseline file holding its expected diagnostics. The third entry compiles
# both cohorts together, which is a distinct invocation: a type that only
# collides when both are present is invisible to the two single-cohort runs.
KNOWN_BROKEN_TAGS=(
  novacron_vm_advanced_migration
  novacron_vm_distribution
  "novacron_vm_advanced_migration,novacron_vm_distribution"
)

pass=0
fail=0
ok()   { echo "PASS $*"; pass=$((pass + 1)); }
bad()  { echo "FAIL $*"; fail=$((fail + 1)); }

baseline_section() { # <tag> -> the expected signatures, one per line
  awk -v want="## $1" '
    /^## / { inside = ($0 == want); next }
    inside && !/^#/ && NF { print }
  ' "$BASELINE"
}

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

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

for tag in "${KNOWN_BROKEN_TAGS[@]}"; do
  label="$tag"
  case "$tag" in *,*) label="combined tags ($tag)";; esac
  out="$(go build -gcflags=-e -tags "$tag" ./... 2>&1)"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    bad "tag $label now compiles - empty its baseline section in scripts/build-tag-baseline.txt and update backend/core/vm/README.md"
    continue
  fi
  if ! printf '%s' "$out" | grep -qE '\.go:[0-9]+'; then
    bad "tag $label failed without Go compile diagnostics (tool or dependency error, not the documented failure)"
    printf '%s\n' "$out" | head -10 | sed 's/^/      /'
    continue
  fi

  printf '%s\n' "$out" | awk -f "$NORMALIZER" | LC_ALL=C sort > "$tmp/actual.$tag"
  baseline_section "$tag" | LC_ALL=C sort > "$tmp/expected.$tag"

  new_count=$(LC_ALL=C comm -23 "$tmp/actual.$tag" "$tmp/expected.$tag" | wc -l)
  missing_count=$(LC_ALL=C comm -13 "$tmp/actual.$tag" "$tmp/expected.$tag" | wc -l)

  if [ "$new_count" -ne 0 ] || [ "$missing_count" -ne 0 ]; then
    bad "tag $label diagnostics drifted from the baseline ($new_count new, $missing_count missing) - a new tag-specific regression or a changed documented failure; update scripts/build-tag-baseline.txt and backend/core/vm/README.md"
    LC_ALL=C comm -23 "$tmp/actual.$tag" "$tmp/expected.$tag" | head -8 | sed 's/^/      new:     /'
    LC_ALL=C comm -13 "$tmp/actual.$tag" "$tmp/expected.$tag" | head -8 | sed 's/^/      missing: /'
  else
    ok "tag $label is known-broken with exactly the $(wc -l < "$tmp/expected.$tag") documented diagnostics"
  fi
done

echo
echo "RESULT: pass=$pass fail=$fail"
[ "$fail" -eq 0 ] || exit 1
