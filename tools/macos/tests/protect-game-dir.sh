#!/bin/bash
# Game-free checks of BAREMETAL_PROTECT_GAME_DIR in run-native.sh, under stock macOS Bash 3.2.
# Run: /bin/bash tools/macos/tests/protect-game-dir.sh
# The game folder, the lift step and the program are made up, in a folder of their own.
set -eu
here="$(cd "$(dirname "$0")/.." && pwd)"
dir=$(mktemp -d "${TMPDIR:-/tmp}/protect-game.XXXXXX")
trap 'rm -rf "$dir"' EXIT
fail() { echo "FAIL: $*" >&2; cat "$dir/out" "$dir"/repo/runs/*/baremetal.log >&2 2>/dev/null; exit 1; }
game="$dir/a \"game\" \\ it's (here)"
mkdir -p "$game" "$dir/home" "$dir/bin" "$dir/repo/tools/macos" "$dir/target/release" "$dir/lift"
: > "$game/game_master.exe"
ln -s "$game" "$dir/link"
cp "$here/run-native.sh" "$here/native-binary.sh" "$here/launcher-settings.sh" "$dir/repo/tools/macos/"
# Both try to write into the game folder and beside it, and say in $DONE what worked.
try='for f in "$GAME/by-$who" "$DONE/$who"; do { : > "$f"; } 2>/dev/null || true; done'
printf '#!/bin/bash\nwho=lift; %s\n: > "$2/.inputs"\n' "$try" > "$dir/repo/tools/macos/lift-all.sh"
printf '#!/bin/bash\nprintf %s\n' "'{\"target_directory\":\"$dir/target\"}'" > "$dir/bin/cargo"
chmod +x "$dir/bin/cargo"
program() { # <a line of its text>: the program of the next runs
  rm -rf "$dir/target/release"; mkdir -p "$dir/target/release"
  printf '#!/bin/bash\n# %s\nwho=program; %s\n' "$1" "$try" > "$dir/target/release/baremetal"
  chmod +x "$dir/target/release/baremetal"
}
run() { # <folder to protect>: its exit code
  rm -rf "$dir/done" "$game"/by-*; mkdir "$dir/done"
  HOME="$dir/home" PATH="$dir/bin:$PATH" GAME="$game" DONE="$dir/done" BAREMETAL_PROTECT_GAME_DIR="$1" \
    /bin/bash "$dir/repo/tools/macos/run-native.sh" --headless --relift --lifted "$dir/lift" "$game" > "$dir/out" 2>&1
}
for folder in "$game" "$dir/link"; do
  program "a program of before"
  run "$folder" || fail "an older program does not run"
  [[ -e "$dir/done/lift" && -e "$dir/done/program" ]] || fail "a step did not run"
  [[ ! -e "$game/by-lift" ]] || fail "the lift step wrote into the game folder"
  [[ ! -e "$game/by-program" ]] || fail "an older program wrote into the game folder"
done
# One that knows the variable must lock itself, so it starts outside the fence; the steps stay inside.
program BAREMETAL_PROTECT_GAME_DIR
run "$game" || fail "the program does not run"
[[ ! -e "$game/by-lift" ]] || fail "the lift step wrote into the game folder"
[[ -e "$game/by-program" ]] || fail "the program was started inside the fence, where it cannot lock itself"
for folder in "" "$dir/missing"; do
  if run "$folder"; then fail "started without the folder '$folder'"; fi
  [[ ! -e "$dir/done/lift" ]] || fail "a step ran without the folder '$folder'"
done
echo "protect-game-dir: ok"
