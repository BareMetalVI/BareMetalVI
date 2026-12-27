#!/bin/bash
# Builds the folder BAREMETAL_PRESENT_ANR takes, from two downloads of your own:
#   tools/macos/anr-setup.sh <fsr4-native-macos folder> <anr-fg-V.B20-addon.zip> [output folder]
# - the Metal port of ANR (MIT), release crossover-v4.7 of https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos
# - the model, release FG-V.B20 of https://github.com/apex-compute/ANR
# Nothing is downloaded, and nothing it makes belongs in the repository. It needs Xcode's metal compiler,
# python3 with the zstandard module (or the zstd command) and spirv-cross (brew install spirv-cross).
set -euo pipefail
port=${1:-} addon=${2:-} out=${3:-$HOME/.cache/baremetal/anr}
[[ -f "$port/hook/anr_metalfx.mm" && -f "$addon" ]] || { sed -n '2,7s/^# //p' "$0"; exit 2; }
command -v spirv-cross >/dev/null || { echo "spirv-cross is missing: brew install spirv-cross"; exit 1; }
[[ ! -e "$out" ]] || { echo "$out is there already: move it away first"; exit 1; }
mkdir -p "$(dirname "$out")"
new=$(mktemp -d "$(dirname "$out")/.anr.XXXXXXXX")
trap 'rm -rf "$new"' EXIT
mkdir -p "$new/build" "$new/dist/crossover" # the library writes its counters to dist/crossover/fg-status.conf
python3 "$port/tools/anr/prepare.py" --addon "$addon" --output "$new/runtime"
xcrun metal -std=metal3.0 -O2 -c "$port/src/anr/anr_helpers.metal" -o "$new/build/helpers.air"
xcrun metallib "$new/build/helpers.air" -o "$new/build/anr_helpers_ui_v2.metallib"
xcrun clang++ -arch arm64 -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=26.0 -dynamiclib \
  -I"$port/src" -I"$port/src/common" -I"$port/src/live" -I"$port/src/anr" \
  "$port/src/anr/anr_live.mm" "$port/src/anr/anr_runtime.mm" "$port/hook/anr_metalfx.mm" \
  -framework Metal -framework Foundation -framework MetalFX -framework QuartzCore -o "$new/libanr.dylib"
mv "$new" "$out"
echo "Done. Play with: BAREMETAL_PRESENT_INTERPOLATION=scene BAREMETAL_PRESENT_ANR=\"$out\" tools/macos/run-native.sh"
