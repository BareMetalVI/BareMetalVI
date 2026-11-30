#!/bin/sh
# The verification gate for native baremetal on a Mac: every check a change
# must pass before it goes into a pull request.
#
# usage: tools/macos/verify.sh [quick|full]
#
#   quick  the test suites: CONTRIBUTING.md's two, and baremetal-gpu, baremetal-metal and
#          baremetal-rt natively, with the GPU tests on (`--features gpu-tests`, #514)
#   full   quick + cargo xtask policy + the switch check + the CI clippy gates: the Windows target, and on a Mac
#          the host target (default)
#
# Prints one PASS/FAIL line per gate and exits non-zero if any gate failed,
# so a caller (CI, a hook, a human) can gate a pull request on it.
set -u
cd "$(dirname "$0")/../.." || exit 1

GATE="${1:-full}"
RUNNER="rustup run 1.98.1"
fail=0

run_gate() {
    name="$1"; shift
    printf '%-14s ... ' "$name"
    log=$(mktemp)
    if "$@" >"$log" 2>&1; then
        # Summarize: last "test result:" lines carry the counts.
        counts=$(grep -h "^test result:" "$log" | awk '{p+=$4; f+=$6} END {printf "%d passed, %d failed", p, f}')
        echo "PASS (${counts:-ok})"
    else
        echo "FAIL"
        # The panic line and the assertion are what a reader needs; the header alone is not.
        grep -E "^(error|failures:|---- )|panicked at|called .Result|assertion|left:|right:" "$log" | head -12 | sed 's/^/    /'
        tail -3 "$log" | sed 's/^/    /'
        fail=1
    fi
    rm -f "$log"
}

echo "== native baremetal verification gate ($GATE) =="

# The HLE suite builds for x86_64-apple-darwin on an Apple Silicon Mac (the
# tests run x86_64 binaries under Rosetta); on any other host the hostless
# build (#316) lets it run for the host target.
if [ "$(uname)" = "Darwin" ]; then
    HLE_TARGET="--target x86_64-apple-darwin"
else
    HLE_TARGET=""
fi

# The native baremetal-gpu tests convert DXIL through Apple's Metal Shader
# Converter; without its dylib they fail with an indirect panic that looks
# like a GPU bug, so fail fast on the prerequisite first on a Mac (#379).
# (GPTK's bundled copy of the dylib is not a substitute for Apple's.)
MSC="${BAREMETAL_MSC_DYLIB:-/usr/local/lib/libmetalirconverter.dylib}"
if [ "$(uname)" = "Darwin" ] && [ ! -f "$MSC" ]; then
    echo "FAIL: no Metal Shader Converter at $MSC"
    echo "install Apple's Metal Shader Converter (https://developer.apple.com/metal/metal-shader-converter/)"
    echo "or set BAREMETAL_MSC_DYLIB to its libmetalirconverter.dylib"
    exit 1
fi

# One test thread for suite-hle and the GPU suites: their tests share process-wide
# memory state, and running them in parallel segfaults (#148).
run_gate "suite-hle" sh -c \
    "$RUNNER cargo test $HLE_TARGET -p baremetal-hle -p baremetal-loader -p baremetal --locked -- --test-threads=1"

run_gate "suite-shader" sh -c \
    "$RUNNER cargo test -p baremetal-shader --locked"

# On a Mac, suite-hle is x86_64: the arm64-only tests of baremetal-hle (title::arm64, abi) run
# here, for the host target. Elsewhere suite-hle is the host target already.
if [ -n "$HLE_TARGET" ]; then
    run_gate "suite-hle-arm" sh -c \
        "$RUNNER cargo test -p baremetal-hle --locked -- --test-threads=1"
fi

# The tests that need a GPU and the converter are ignored unless the crate's
# gpu-tests feature is on; with it, a missing converter fails them (#514).
run_gate "suite-gpu" sh -c \
    "$RUNNER cargo test -p baremetal-gpu --features gpu-tests --locked -- --test-threads=1"

run_gate "suite-metal" sh -c \
    "$RUNNER cargo test -p baremetal-metal --features gpu-tests --locked -- --test-threads=1"

# Runtime tests over lifted images; they build their PE files with Homebrew's llvm and lld.
run_gate "suite-rt" sh -c \
    "$RUNNER cargo test -p baremetal-rt --locked -- --test-threads=1"

if [ "$GATE" = "full" ]; then
    run_gate "policy" sh -c \
        "$RUNNER cargo xtask policy"
    run_gate "switches" sh -c \
        "$RUNNER cargo xtask switches --check"
    run_gate "clippy-win" sh -c \
        "$RUNNER cargo clippy --workspace --all-targets --locked --target x86_64-pc-windows-gnullvm -- -D warnings"
    # The native host's code, which the Windows build leaves out (#514).
    if [ "$(uname)" = "Darwin" ]; then
        run_gate "clippy-mac" sh -c \
            "$RUNNER cargo clippy --workspace --all-targets --locked -- -D warnings"
    fi
fi

echo "== gate $([ $fail -eq 0 ] && echo PASSED || echo FAILED) =="
exit $fail
