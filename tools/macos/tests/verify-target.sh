#!/bin/bash
# verify.sh builds the HLE suite for x86_64-apple-darwin on a Mac and for the
# host target elsewhere (the hostless build, #316). Game-free; stubs `uname`
# and `rustup`.
# Run: /bin/bash tools/macos/tests/verify-target.sh
set -euo pipefail
scripts=$(cd "$(dirname "$0")/.." && pwd)
root=$(mktemp -d "${TMPDIR:-/tmp}/baremetal verify-target.XXXXXX")
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/bin"

printf '#!/bin/sh\necho "${FAKE_UNAME:-Linux}"\n' > "$root/bin/uname"
# Record each gate's command line instead of running cargo.
printf '#!/bin/sh\necho "$*" >> "$MARKER"\nexit 1\n' > "$root/bin/rustup"
chmod +x "$root/bin/uname" "$root/bin/rustup"
# verify.sh stops early on a Mac without the shader converter (#379): give it a stand-in.
touch "$root/msc.dylib"

check() { # check <fake-os> <expected-substring> <forbidden-substring> [gate]
  local os="$1" want="$2" forbid="$3" gate="${4:-quick}"
  : > "$root/marker"
  PATH="$root/bin:$PATH" FAKE_UNAME="$os" MARKER="$root/marker" BAREMETAL_MSC_DYLIB="$root/msc.dylib" \
    sh "$scripts/verify.sh" "$gate" >/dev/null 2>&1 || true
  if ! grep -qF -- "$want" "$root/marker"; then
    echo "FAIL: $os: no '$want' in:" >&2; cat "$root/marker" >&2; exit 1
  fi
  if [ -n "$forbid" ] && grep -qF -- "$forbid" "$root/marker"; then
    echo "FAIL: $os: unexpected '$forbid' in:" >&2; cat "$root/marker" >&2; exit 1
  fi
}

# On a Mac the HLE suite is built for x86_64-apple-darwin.
check Darwin "cargo test --target x86_64-apple-darwin -p baremetal-hle -p baremetal-loader -p baremetal" ""
# Elsewhere (Linux agents, #316) it runs for the host target: no --target.
check Linux "cargo test -p baremetal-hle -p baremetal-loader -p baremetal" "--target"
# The GPU suites run their GPU tests (#514): without the feature they are only ignored.
check Darwin "cargo test -p baremetal-gpu --features gpu-tests" ""
check Darwin "cargo test -p baremetal-metal --features gpu-tests" ""
check Darwin "cargo test -p baremetal-rt" ""
# baremetal-hle is not run with baremetal-shader. On a Mac it runs a second time for the host
# target (its arm64-only tests); elsewhere suite-hle is the host target already.
check Darwin "cargo test -p baremetal-shader --locked" "-p baremetal-shader -p baremetal-hle"
check Darwin "cargo test -p baremetal-hle --locked" ""
check Linux "cargo test -p baremetal-hle -p baremetal-loader -p baremetal" "cargo test -p baremetal-hle --locked"
# `full` adds the clippy gates: the Windows target everywhere, the host target on a Mac (#514).
check Darwin "cargo clippy --workspace --all-targets --locked -- -D warnings" "" full
check Darwin "--target x86_64-pc-windows-gnullvm -- -D warnings" "" full
check Linux "--target x86_64-pc-windows-gnullvm -- -D warnings" "cargo clippy --workspace --all-targets --locked -- -D warnings" full

echo "verify host target: ok"
