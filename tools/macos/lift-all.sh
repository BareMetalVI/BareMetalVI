#!/bin/bash
# Builds the lifted title for the arm64 host (docs/recompiler.md, "Running the lifted title on dev"):
# every image of the game folder lifted with lift-split into <lift dir>/<stem>/, the runtime built once as
# <lift dir>/rt/librt.dylib (-DRT_MULTI), and each image as <lift dir>/<stem>/lib<stem>.dylib with rt_unit.c.
# The main executable is lifted from a patched copy (examples/lift_input, "Lifting what the title runs"),
# made with the same BAREMETAL_* switches as the runs (default BAREMETAL_UPSCALER=6 BAREMETAL_OUTPUT=1280x720).
# Incremental: lift-split rewrites only changed units, and only changed units recompile.
# Usage: tools/macos/lift-all.sh <game folder> <lift dir> [jobs]
# The lift dir holds game-derived code: keep it outside the repository, never share it.
set -euo pipefail
GAME=$(cd "$1" && pwd); LIFT=$(mkdir -p "$2" && cd "$2" && pwd); JOBS=${3:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo build --release --manifest-path "$ROOT/Cargo.toml" -p baremetal-recomp >&2
cargo build --release --manifest-path "$ROOT/Cargo.toml" -p baremetal --example lift_input >&2
TARGET=$(cargo metadata --manifest-path "$ROOT/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
RECOMP=$TARGET/release/baremetal-recomp
CFLAGS=(-arch arm64 -O2 -ffp-contract=off -mcpu=apple-m1 -mllvm -disable-machine-sink -mllvm -enable-misched=false -DRT_TSO -Wno-unused -w)
log() { echo "$(date +%H:%M:%S) $*"; }
mkdir -p "$LIFT/rt" "$LIFT/input"
cp "$ROOT/crates/baremetal-recomp/src/rt_host.c" "$ROOT/crates/baremetal-recomp/src/rt_unit.c" "$LIFT/rt/"

# 1. Lift every image; the main executable from its patched copy.
shopt -s nullglob
for pe in "$GAME"/*.exe "$GAME"/*.dll; do
  name=$(basename "$pe"); stem=$(echo "${name%.*}" | tr '[:upper:]' '[:lower:]'); known=()
  if [[ $name == *.exe ]]; then
    BAREMETAL_UPSCALER=${BAREMETAL_UPSCALER:-6} BAREMETAL_OUTPUT=${BAREMETAL_OUTPUT:-1280x720} \
      "$TARGET/release/examples/lift_input" "$pe" "$LIFT/input/$name" | sed 's/^/  /'
    pe=$LIFT/input/$name
    known=(--known "$pe.known")   # written by lift_input
  fi
  mkdir -p "$LIFT/$stem"
  log "lift $stem"
  "$RECOMP" lift-split "$pe" "$LIFT/$stem" 2000 ${known[@]+"${known[@]}"} > "$LIFT/$stem/lift.log" 2>&1 \
    || { log "lift FAILED $stem (see $LIFT/$stem/lift.log)"; exit 1; }
  # lift-split also writes the runtime source here; the runtime lives in rt/librt.dylib only.
  rm -f "$LIFT/$stem/rt_host.c" "$LIFT/$stem/rt_host.o"
done

# 2. The runtime alone.
cp "$(ls "$LIFT"/*/rt.h | head -1)" "$LIFT/rt/rt.h"
log "runtime"
clang "${CFLAGS[@]}" -DRT_MULTI -dynamiclib -I "$LIFT/rt" "$LIFT/rt/rt_host.c" -o "$LIFT/rt/librt.dylib"

# 3. Units to objects, changed ones only, in parallel.
log "compile with $JOBS jobs"
export CF="${CFLAGS[*]}"
find "$LIFT" -mindepth 2 -maxdepth 2 -name '*.c' ! -path "$LIFT/rt/*" | while read -r c; do
  o=${c%.c}.o; [[ -f $o && $o -nt $c ]] || echo "$c"
done | xargs -P "$JOBS" -n 1 sh -c 'clang $CF -I "$(dirname "$0")" -c "$0" -o "${0%.c}.o" || { rm -f "${0%.c}.o"; echo "COMPILE FAILED $0" >&2; exit 255; }'

# 4. One dylib per image.
for d in "$LIFT"/*/; do
  stem=$(basename "$d"); [[ $stem == rt || $stem == input ]] && continue
  clang "${CFLAGS[@]}" -I "$d" -c "$LIFT/rt/rt_unit.c" -o "$d/rt_unit.o"
  log "link $stem"
  clang -arch arm64 -dynamiclib -Wl,-undefined,dynamic_lookup "$d"/*.o -o "$d/lib$stem.dylib"
done
log "done: tools/macos/run-native.sh --lifted $LIFT $GAME"
