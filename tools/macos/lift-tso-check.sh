#!/bin/bash
# TSO check of the arm64 lift (#745, D1.1; docs/recompiler.md, "Checking the TSO lift"). Runs the recompiler's
# synthetic fixtures twice, built as the default lift (-DRT_TSO: the guest stack and gs: stay plain) and as the strict
# lift (-DRT_TSO_ALL, what BAREMETAL_LIFT_TSO=strict lifts: every access ordered):
#   1. the differential suites, which must match x86 under Rosetta 2 bit for bit in both builds, so the two agree;
#   2. the litmus tests, which must show no outcome TSO forbids in either build (the test asserts it).
# No title data. Usage: tools/macos/lift-tso-check.sh [extra clang flags, e.g. -mcpu=apple-m4 -DRT_FPCR_AH]
# LITMUS_ITERS sets the litmus iterations (default here 2000000). Prints one line per build and suite.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
export LITMUS_ITERS=${LITMUS_ITERS:-2000000}
suites=(--test diff --test diff_vex --test diff_legacy --test diff_bits --test kat --test e2e)
log=$(mktemp -d "${TMPDIR:-/tmp}/lift-tso-check.XXXXXX")
status=0
for build in default:-DRT_TSO strict:-DRT_TSO_ALL; do
  name=${build%%:*} def=${build#*:}
  flags="$def${*:+ $*}"
  if RECOMP_TEST_CFLAGS=$flags cargo test --locked --release -p baremetal-recomp "${suites[@]}" > "$log/$name-diff.log" 2>&1; then
    echo "$name ($flags): differential suites match x86"
  else
    echo "$name ($flags): differential suites FAILED (see $log/$name-diff.log)"
    status=1
  fi
done
# The litmus test builds plain, RT_TSO and RT_TSO_ALL itself; the extra flags apply to all three.
if RECOMP_TEST_CFLAGS="$*" cargo test --locked --release -p baremetal-recomp --test litmus -- --nocapture > "$log/litmus.log" 2>&1; then
  echo "litmus ($LITMUS_ITERS iterations): no forbidden outcome in the default or the strict build"
else
  echo "litmus: FAILED (see $log/litmus.log)"
  status=1
fi
grep -E '^(plain lifted weak|store buffering)' "$log/litmus.log" || true
echo "logs: $log"
exit $status
