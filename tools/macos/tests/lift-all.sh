#!/bin/bash
# Exercise cache invalidation and seed routing without title data or a compiler.
set -euo pipefail
script=${1:-$(cd "$(dirname "$0")/.." && pwd -P)/lift-all.sh}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/lift-test.XXXXXX")
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/repo"
dump="$tmp/input files"
lift="$tmp/lift files"
export fixture="$tmp" PATH="$tmp/bin:$PATH"
mkdir -p "$repo/tools/macos" "$repo/crates/baremetal-recomp/src" "$dump" "$tmp/bin" "$tmp/target/release/examples"
cp "$script" "$repo/tools/macos/lift-all.sh"
cp "$(dirname "$script")/native-binary.sh" "$repo/tools/macos/"
touch "$repo/crates/baremetal-recomp/src/"{rt_host.c,rt_unit.c}
touch "$dump"/sample.exe "$dump"/helper.dll

cat > "$tmp/bin/rustup" <<'FIXTURE'
#!/bin/bash
printf '%s\n' "$fixture"
FIXTURE
cat > "$tmp/bin/cargo" <<'FIXTURE'
#!/bin/bash
if [[ $1 == metadata ]]; then printf '{"target_directory":"%s/target"}\n' "$fixture"; fi
FIXTURE
cat > "$tmp/target/release/examples/lift_input" <<'FIXTURE'
#!/bin/bash
cat "$1" > "$2"
: > "$2.known"
FIXTURE
cat > "$tmp/target/release/baremetal-recomp" <<'FIXTURE'
#!/bin/bash
set -eu
if [[ -e "$fixture/refuse" ]]; then echo 'warning: noise'; echo 'Error: 3 stubbed functions not in the known list' >&2; exit 1; fi
header="$3/rt.h"
cmp -s "$fixture/header" "$header" || { cp "$fixture/header" "$header"; sleep 1; } # macOS's bash compares whole seconds
for file in tu_00000.c table.c rt_unit.c; do
  [[ -f "$3/$file" ]] || touch "$3/$file"
done
if [[ "${5:-}" == *.txt ]]; then cat "$5" > "$fixture/$(basename "$3").seeds"; fi
FIXTURE
cat > "$tmp/bin/clang" <<'FIXTURE'
#!/bin/bash
set -eu
if [[ $1 == --version ]]; then echo "fixture clang"; exit; fi
printf '%s\n' "$*" >> "$fixture/clang.log"
if [[ -e "$fixture/fail" && "$*" == *" -c "*/rt_unit.c* ]]; then exit 1; fi
for arg in "$@"; do
  [[ "$arg" != */obsolete.o ]] || exit 9
  if [[ ${output:-} == next ]]; then printf 'dylib or object\n' > "$arg"; exit; fi
  if [[ "$arg" == -o ]]; then output=next; fi
done
exit 1
FIXTURE
chmod +x "$tmp/bin/"* "$tmp/target/release/baremetal-recomp" "$tmp/target/release/examples/lift_input"
printf 'initial header\n' > "$tmp/header"

run_lift() {
  "$repo/tools/macos/lift-all.sh" "$dump" "$lift" 1 > "$tmp/output" 2>&1 ||
    { cat "$tmp/output" >&2; return 1; }
}

# Reject an output inside the read-only input before making directories.
if "$repo/tools/macos/lift-all.sh" "$dump" "$dump/lift" 1 >/dev/null 2>&1; then
  echo 'lift output inside the input was accepted' >&2
  exit 1
fi
[[ ! -e "$dump/lift" ]]

BAREMETAL_OUTPUT=1920x1080 run_lift
# The baked switches are recorded for run-native.sh (#7).
grep -qx 'BAREMETAL_OUTPUT=1920x1080' "$lift/.settings"
grep -qx 'BAREMETAL_UPSCALER=6' "$lift/.settings"
rm "$tmp/clang.log" "$lift/.settings"
BAREMETAL_OUTPUT=1920x1080 run_lift
grep -qF 'lift is current' "$tmp/output"
[[ ! -f "$tmp/clang.log" ]]
grep -qx 'BAREMETAL_OUTPUT=1920x1080' "$lift/.settings"

# Only the relevant unit gets a seed. Do not link abandoned objects.
touch "$lift/sample/obsolete.o"
printf '%s\n' 'sample 0x128 caller helper+0x12' 'sample 0x128 caller sample+0x30' > "$lift/runtime-seeds.txt"
sleep 1
printf 'updated header\n' > "$tmp/header"
printf '# translator update\n' >> "$tmp/target/release/baremetal-recomp"
run_lift
[[ $(cat "$tmp/sample.seeds") == 0x128 && ! -s "$tmp/helper.seeds" ]]
grep -F -- "-c $lift/sample/tu_00000.c" "$tmp/clang.log" >/dev/null

rm "$tmp/clang.log" "$lift/sample/libsample.dylib"
run_lift
[[ -s "$lift/sample/libsample.dylib" ]]

# Another size in a finished lift compiles only the units it changes, and links with no abandoned part.
rm "$tmp/clang.log"
sleep 1
printf 'other size\n' > "$lift/sample/tu_00000.c"
sleep 1
rm "$lift/.inputs"
run_lift
[[ $(grep -c -- ' -c ' "$tmp/clang.log") == 1 ]]
grep -qF -- "-c $lift/sample/tu_00000.c" "$tmp/clang.log"
grep -qF 'compile 1 of 6 units' "$tmp/output"
[[ -z $(find "$lift" -name '*.part') ]]

# A lift that was cut off leaves an empty object, newer than its source: never reused.
rm "$tmp/clang.log" "$lift/.inputs"
: > "$lift/helper/table.o"
run_lift
[[ $(grep -c -- ' -c ' "$tmp/clang.log") == 1 && -s "$lift/helper/table.o" ]]
grep -qF -- "-c $lift/helper/table.c" "$tmp/clang.log"

# Another compiler reuses nothing, and a lift stopped halfway goes on where it was.
rm "$lift/.inputs"
sed -i '' 's/fixture clang/newer clang/' "$tmp/bin/clang"
touch "$tmp/fail"
if run_lift 2>/dev/null; then echo 'a failed compile was accepted' >&2; exit 1; fi
grep -qF 'compile 6 of 6 units' "$tmp/output"
[[ ! -e "$lift/.inputs" ]]
rm "$tmp/fail"
run_lift
grep -qF 'compile 4 of 6 units' "$tmp/output"

# A translator that stops says why in its own file: the output shows the end of it.
rm "$lift/.inputs"
touch "$tmp/refuse"
if run_lift 2>/dev/null; then echo 'a failed lift was accepted' >&2; exit 1; fi
grep -qF 'lift FAILED ' "$tmp/output"
[[ $(tail -1 "$tmp/output") == 'Error: 3 stubbed functions not in the known list' ]] || exit 1
! grep -qF noise "$tmp/output" || exit 1
echo 'lift-all fixture passed'
