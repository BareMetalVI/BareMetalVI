#!/bin/bash
# Game-free regressions using real Cargo configuration and stock macOS Bash 3.2.
# Run: /bin/bash tools/macos/tests/target-directory.sh
set -euo pipefail
scripts=$(cd "$(dirname "$0")/.." && pwd)
sysroot=$(rustc --print sysroot)
real_cargo="$sysroot/bin/cargo"
root=$(mktemp -d "${TMPDIR:-/tmp}/baremetal scripts.XXXXXX")
root=$(cd "$root" && pwd -P)
trap 'rm -rf "$root"' EXIT

fail() { echo "FAIL: $*" >&2; cat "$root/output" >&2; exit 1; }
contains() { grep -F -- "$1" "$root/output" >/dev/null || fail "missing diagnostic: $1"; }

# Each test runs in a fresh subshell and fresh workspace. Do not read or change
# the user's Cargo config, compile anything, or invoke a real baremetal binary.
prepare() {
  local variable
  for variable in $(compgen -e); do
    case "$variable" in CARGO_*|RUST*|BAREMETAL_*) unset "$variable" ;; esac
  done
  repo="$root/$1/workspace with spaces"
  mkdir -p "$repo/tools/macos" "$repo/src" "$root/$1/home/.cargo" "$root/$1/bin"
  cp "$scripts/"*.sh "$repo/tools/macos/"
  export HOME="$root/$1/home" CARGO_HOME="$root/$1/home/.cargo"
  export PATH="$root/$1/bin:$sysroot/bin:/usr/bin:/bin:/usr/sbin:/sbin"
  export RECORD="$root/$1/invocation"
  bin_dir="$root/$1/bin"
  cat > "$bin_dir/sysctl" <<'FIXTURE'
#!/bin/bash
case "$*" in
  "-n hw.memsize") printf '%s\n' "${LAUNCH_TEST_RAM_BYTES:-34359738368}" ;;
  "-n machdep.cpu.brand_string") printf '%s\n' "${LAUNCH_TEST_CHIP:-Apple M5 Pro}" ;;
  *) exec /usr/sbin/sysctl "$@" ;;
esac
FIXTURE
  chmod +x "$bin_dir/sysctl"
  default="$repo/target"
  shared="$root/$1/shared \"quoted\" target"
  input="$root/$1/harmless input.txt"
  printf 'not a game\n' > "$input"
  printf '[package]\nname = "fixture"\nversion = "0.1.0"\nedition = "2021"\n[workspace]\n' > "$repo/Cargo.toml"
  printf 'fn main() {}\n' > "$repo/src/main.rs"
  # For Series S, and for a plain start with 32 GB (Series X or automatic: with the interface's plane).
  finished_lift "$input" > /dev/null
  lift=$(BAREMETAL_INTERFACE_PLANE=1 finished_lift "$input")
  cd "$root"
}

# A finished lift (lift-all.sh writes .inputs last) in run-native.sh's default folder for $1.
finished_lift() {
  local dir
  dir=$(source "$repo/tools/macos/native-binary.sh" && default_lift_dir "$1")
  mkdir -p "$dir"
  (source "$repo/tools/macos/native-binary.sh" && lift_settings) > "$dir/.settings"
  : > "$dir/.inputs"
  printf '%s\n' "$dir"
}

fixture() {
  mkdir -p "$1/release"
  cat > "$1/release/baremetal" <<'FIXTURE'
#!/bin/bash
printf '%s\n' "$0" "$@" > "$RECORD"
exit "${CHILD_STATUS:-0}"
FIXTURE
  chmod +x "$1/release/baremetal"
}

configure() {
  mkdir -p "$1"
  printf "[build]\ntarget-dir = '%s'\n" "$2" > "$1/config.toml"
}

run_script() {
  rc=0
  /bin/bash "$repo/tools/macos/$1" "${@:2}" > "$root/output" 2>&1 || rc=$?
}

launch() {
  local target="$1"
  shift
  if [[ "$target" != "$default" ]]; then fixture "$default"; fi
  fixture "$target"
  run_script run-native.sh --console series-x "$@" "$input"
  [[ "$rc" == "${CHILD_STATUS:-0}" ]] || fail "child status: $rc"
  /usr/bin/plutil -lint "$target/release/baremetal.app/Contents/Info.plist" >/dev/null || fail "invalid Info.plist"
  printf '%s\n' "$target/release/baremetal.app/Contents/MacOS/baremetal" run --execute --console series-x "$@" --unimplemented zero "$input" > "$root/expected"
  cmp "$RECORD" "$root/expected" || fail "wrong executable or arguments"
}

reject_launch() {
  fixture "$default" # A stale default must never conceal an error.
  run_script run-native.sh --console series-s "$input"
  [[ "$rc" != 0 && ! -e "$RECORD" ]] || fail "launched despite resolution failure"
}

test_default() { launch "$default"; }
test_invalid_run_options() {
  printf 'native_binary() { touch "$RECORD"; return 1; }\n' > "$repo/tools/macos/native-binary.sh"
  local value option
  for value in abc -1 '' 18446744073709551616; do
    run_script run-native.sh --seconds "$value" "$input"
    [[ "$rc" == 2 ]] || fail "expected status 2 for --seconds=$value, got $rc"
    contains '--seconds '
  done
  for option in --seconds --console; do
    run_script run-native.sh "$option"
    [[ "$rc" == 2 ]] || fail "expected status 2 for missing $option value, got $rc"
    contains "$option"
  done
  run_script run-native.sh --settings "$input"
  [[ "$rc" == 2 ]] || fail "expected status 2 for --settings with a game path"
  contains '--settings takes no game path'
  [[ ! -e "$RECORD" && ! -e "$repo/runs" ]] || fail "invalid option reached launcher setup"
}
test_decimal_seconds() {
  fixture "$default"
  # Give the timer a bounded child to stop and record its requested duration.
  printf '#!/bin/bash\nexec /bin/sleep 2\n' > "$default/release/baremetal"
  printf '#!/bin/bash\necho "$1" > "$RECORD"\n' > "$bin_dir/sleep"
  chmod +x "$bin_dir/sleep"
  run_script run-native.sh --seconds 08 "$input"
  [[ "$rc" == 143 && -f "$RECORD" && $(cat "$RECORD") == 8 ]] || fail "expected an 8-second timer"
  run_script run-native.sh --seconds=09 "$input"
  [[ "$rc" == 143 && $(cat "$RECORD") == 9 ]] || fail "expected a 9-second timer"
}
test_same_second_logs() {
  printf '#!/bin/bash\necho 20260101-120000\n' > "$bin_dir/date"
  chmod +x "$bin_dir/date"
  launch "$default"
  local first=("$repo"/runs/*/baremetal.log)
  echo 'first run marker' >> "${first[0]}"
  launch "$default"
  local logs=("$repo"/runs/*/baremetal.log)
  [[ ${#logs[@]} == 2 ]] || fail "two runs in the same second shared a log"
  grep -Fxq 'first run marker' "${first[0]}" || fail "first log was overwritten"
}
test_global() { configure "$CARGO_HOME" "$shared"; launch "$shared"; }
test_home_global() { configure "$CARGO_HOME" "$shared"; unset CARGO_HOME; launch "$shared"; }
test_global_without_default() {
  configure "$CARGO_HOME" "$shared"
  fixture "$shared"
  run_script run-native.sh --console series-s "$input"
  [[ "$rc" == 0 && -f "$RECORD" ]] || fail "configured executable not launched"
}
test_environment() {
  configure "$CARGO_HOME" "$root/global decoy"
  configure "$repo/.cargo" 'project decoy'
  export CARGO_TARGET_DIR="$shared" CHILD_STATUS=37
  launch "$shared" --headless
}
test_build_environment() { export CARGO_BUILD_TARGET_DIR="$shared"; launch "$shared"; }
test_relative_environment() { export CARGO_TARGET_DIR='relative target'; launch "$repo/relative target"; }
test_project() {
  configure "$CARGO_HOME" "$shared"
  configure "$repo/.cargo" 'relative target'
  launch "$repo/relative target"
}
test_missing() {
  configure "$CARGO_HOME" "$shared"
  reject_launch
  contains "$shared/release/baremetal"
  contains 'native-setup.sh'
}
test_not_executable() {
  configure "$CARGO_HOME" "$shared"
  fixture "$shared"
  chmod -x "$shared/release/baremetal"
  reject_launch
  contains "$shared/release/baremetal"
  contains 'native-setup.sh'
}
test_invalid_config() {
  printf '[build\n' > "$CARGO_HOME/config.toml"
  reject_launch
  contains Cargo
  contains config.toml
}
test_bad_metadata() {
  local body
  for body in 'exit 19' 'echo invalid-json' \
    "echo '{\"target_directory\": \"\"}'" \
    "echo '{\"target_directory\": 42}'" \
    "echo '{\"target_directory\": \"/tmp\"}'; exit 19" \
    "echo '{\"target_directory\": \"relative\"}'"; do
    printf '#!/bin/bash\n%s\n' "$body" > "$bin_dir/cargo"
    chmod +x "$bin_dir/cargo"
    reject_launch
    contains Cargo
  done
}

prepare_setup() {
  # Stub prerequisites and the expensive build, but keep real Cargo metadata.
  export TEST_SYSROOT="$root/fake toolchain" REAL_CARGO="$real_cargo"
  mkdir -p "$TEST_SYSROOT/bin"
  cat > "$bin_dir/rustup" <<'STUB'
#!/bin/bash
if [[ "$1" == run ]]; then echo "$TEST_SYSROOT"; fi
STUB
  cat > "$bin_dir/uname" <<'STUB'
#!/bin/bash
if [[ "$1" == -m ]]; then echo arm64; else echo Darwin; fi
STUB
  printf '#!/bin/bash\nexit 0\n' > "$bin_dir/xcode-select"
  cat > "$TEST_SYSROOT/bin/cargo" <<'STUB'
#!/bin/bash
if [[ "$1" == build ]]; then
  printf '%s\n' "$@" > "$RECORD"
  exit "${BUILD_STATUS:-0}"
fi
exec "$REAL_CARGO" "$@"
STUB
  chmod +x "$bin_dir/"* "$TEST_SYSROOT/bin/cargo"
}
test_setup() {
  prepare_setup
  configure "$CARGO_HOME" "$shared"
  run_script native-setup.sh
  [[ "$rc" == 0 ]] || fail "setup failed"
  contains "built $shared/release/baremetal"
  printf '%s\n' build --release -p baremetal > "$root/expected"
  cmp "$RECORD" "$root/expected" || fail "build arguments changed"
  launch "$shared"
}
test_setup_sysroot_failure() {
  prepare_setup
  printf '#!/bin/bash\nif [[ "$1" == run ]]; then exit 47; fi\n' > "$bin_dir/rustup"
  cp "$TEST_SYSROOT/bin/cargo" "$bin_dir/cargo"
  run_script native-setup.sh
  [[ "$rc" == 47 && ! -e "$RECORD" ]] || fail "setup continued after sysroot lookup failed (status $rc)"
}
test_setup_metadata_failure() {
  prepare_setup
  printf '[build\n' > "$CARGO_HOME/config.toml"
  run_script native-setup.sh
  [[ "$rc" != 0 && ! -e "$RECORD" ]] || fail "build ran despite invalid config"
  contains Cargo
}
test_setup_build_failure() {
  prepare_setup
  export BUILD_STATUS=41
  run_script native-setup.sh
  [[ "$rc" == 41 ]] || fail "setup concealed build failure"
  if grep -F 'built ' "$root/output"; then fail "setup claimed success"; fi
}

# rustup is installed but not on PATH: right after the rustup.rs installer, or
# Homebrew's keg-only formula. A fake Homebrew prefix keeps a real one out.
rustup_off_path() {
  export HOMEBREW_PREFIX="$HOME/homebrew"
  mkdir -p "$1"
  if [[ -e "$bin_dir/rustup" ]]; then mv "$bin_dir/rustup" "$1/rustup"; fi
}
setup_with_rustup_in() {
  prepare_setup
  rustup_off_path "$1"
  configure "$CARGO_HOME" "$shared"
  run_script native-setup.sh
  [[ "$rc" == 0 ]] || fail "setup failed"
  contains "rustup is in $1 but not on your PATH"
  contains "built $shared/release/baremetal"
}
test_setup_rustup_in_cargo_home() { setup_with_rustup_in "$CARGO_HOME/bin"; }
test_setup_rustup_in_homebrew() { setup_with_rustup_in "$HOME/homebrew/opt/rustup/bin"; }
test_setup_without_rustup() {
  prepare_setup
  rustup_off_path "$HOME/empty"
  rm "$HOME/empty/rustup"
  run_script native-setup.sh
  [[ "$rc" != 0 && ! -e "$RECORD" ]] || fail "setup went on without rustup"
  contains 'rustup is missing'
}
# The launcher finds rustup's cargo when nothing else puts cargo on PATH.
test_launch_rustup_in_cargo_home() {
  export PATH="$bin_dir:/usr/bin:/bin:/usr/sbin:/sbin"
  rustup_off_path "$CARGO_HOME/bin"
  printf '#!/bin/bash\nexit 0\n' > "$CARGO_HOME/bin/rustup"
  printf '#!/bin/bash\nPATH="%s/bin:$PATH" exec "%s" "$@"\n' "$sysroot" "$real_cargo" > "$CARGO_HOME/bin/cargo"
  chmod +x "$CARGO_HOME/bin/"*
  launch "$default"
}
test_launch_without_cargo() {
  export PATH="$bin_dir:/usr/bin:/bin:/usr/sbin:/sbin"
  rustup_off_path "$HOME/empty"
  reject_launch
  contains 'Cargo is not on your PATH'
  contains 'https://rustup.rs'
}
test_game_mode_bundle() {
  launch "$default"
  local plist="$default/release/baremetal.app/Contents/Info.plist"
  [[ $(/usr/bin/plutil -extract LSApplicationCategoryType raw -o - "$plist") == "public.app-category.games" ]] || fail "wrong category"
  [[ $(/usr/bin/plutil -extract LSSupportsGameMode raw -o - "$plist") == "true" ]] || fail "Game Mode not enabled"
  [[ $(/usr/bin/plutil -extract CFBundleExecutable raw -o - "$plist") == "baremetal" ]] || fail "wrong bundle executable"
  [[ $(/usr/bin/plutil -extract CFBundleName raw -o - "$plist") == "baremetal" ]] || fail "wrong bundle name"
  # Rebuilding baremetal refreshes the staged bundle copy on the next run.
  cat > "$default/release/baremetal" <<'UPDATED'
#!/bin/bash
printf 'updated:%s\n' "$0" > "$RECORD"
exit 0
UPDATED
  chmod +x "$default/release/baremetal"
  run_script run-native.sh --console series-s "$input"
  [[ "$rc" == 0 ]] || fail "re-run failed: $rc"
  [[ $(cat "$RECORD") == "updated:$default/release/baremetal.app/Contents/MacOS/baremetal" ]] || fail "bundle copy was not refreshed"

  # On a real Mach-O binary, ad-hoc codesign rewrites Contents/MacOS/baremetal so `cmp -s`
  # differs; the SHA-256 stamp (kept outside Contents/ so strict bundle verification stays
  # clean across rebuilds) must avoid re-signing unchanged builds and retry if signing fails.
  local macho_dir="$root/macho-check"
  mkdir -p "$macho_dir"
  cp /usr/bin/true "$macho_dir/baremetal"
  local staged1 staged2 inode1 inode2
  staged1=$(source "$repo/tools/macos/native-binary.sh" && stage_native_bundle "$macho_dir/baremetal") || fail "macho stage 1 failed"
  if [[ -x /usr/bin/codesign ]]; then
    if cmp -s "$macho_dir/baremetal" "$staged1"; then
      fail "expected codesign to rewrite the ad-hoc signature of Mach-O bundle binary"
    fi
    /usr/bin/codesign --verify --deep --strict "$macho_dir/baremetal.app" || fail "strict codesign verify failed after stage 1"
  fi
  inode1=$(stat -f '%i' "$staged1")
  staged2=$(source "$repo/tools/macos/native-binary.sh" && stage_native_bundle "$macho_dir/baremetal") || fail "macho stage 2 failed"
  inode2=$(stat -f '%i' "$staged2")
  [[ "$inode1" == "$inode2" ]] || fail "unchanged Mach-O binary was deleted and re-signed ($inode1 != $inode2)"
  if [[ -x /usr/bin/codesign ]]; then
    cp /usr/bin/false "$macho_dir/baremetal"
    (source "$repo/tools/macos/native-binary.sh" && stage_native_bundle "$macho_dir/baremetal" >/dev/null) || fail "macho rebuild stage failed"
    /usr/bin/codesign --verify --deep --strict "$macho_dir/baremetal.app" || fail "strict codesign verify failed after rebuild"
    touch "$macho_dir/baremetal.app/Contents/unsealed"
    cp /usr/bin/true "$macho_dir/baremetal"
    (source "$repo/tools/macos/native-binary.sh" && stage_native_bundle "$macho_dir/baremetal" >/dev/null) || fail "stage with failed codesign exited non-zero"
    [[ ! -f "$macho_dir/baremetal.app.sha256" ]] || fail "stamp should not be written when codesign fails"
    rm -f "$macho_dir/baremetal.app/Contents/unsealed"
    (source "$repo/tools/macos/native-binary.sh" && stage_native_bundle "$macho_dir/baremetal" >/dev/null) || fail "retry stage after failed codesign failed"
    [[ -f "$macho_dir/baremetal.app.sha256" ]] || fail "stamp should be written after retry succeeds"
    /usr/bin/codesign --verify --deep --strict "$macho_dir/baremetal.app" || fail "strict codesign verify failed after retry"
  fi
}

test_launcher_icon_settings() {
  local work="$(dirname "$repo")"
  local mach="$work/fake target/baremetal"
  local bundle="$(dirname "$mach")/baremetal.app"
  local icon="$bundle/Contents/Resources/AppIcon.icns"
  local saved="$HOME/Library/Application Support/BareMetalVI/AppIcon.icns"
  local generic="/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericApplicationIcon.icns"
  mkdir -p "$(dirname "$mach")"
  mkdir -p "$repo/apps/baremetal/src"
  cp "$scripts/../../apps/baremetal/src/launcher_settings.m" "$repo/apps/baremetal/src/"
  cp /usr/bin/true "$mach"

  xcrun clang -Wall -Wextra -Werror -fobjc-arc -framework AppKit -framework ImageIO \
    -framework GameController -framework UniformTypeIdentifiers \
    "$scripts/../../apps/baremetal/src/launcher_settings.m" \
    -o "$work/settings"
  /usr/bin/sips -s format png -z 40 80 "$generic" --out "$work/custom.png" > /dev/null
  "$work/settings" --convert-icon "$work/custom.png" "$work/converted.icns"
  "$work/settings" --convert-icon "$generic" "$work/imported.icns"
  "$work/settings" --convert-icon "$work/imported.icns" "$work/reimported.icns"
  cmp "$work/imported.icns" "$work/reimported.icns" || fail "reimport changed the rounded icon"
  [[ $(/usr/bin/xattr -p org.baremetalvi.rounded-icon "$work/imported.icns") == 1 ]] ||
    fail "ICNS import did not pass through the rounded icon converter"

  mkdir -p "$(dirname "$saved")"
  cp "$generic" "$saved"
  (source "$repo/tools/macos/native-binary.sh"; stage_native_bundle "$mach" >/dev/null)
  cmp "$work/imported.icns" "$icon" || fail "legacy icon was not rounded on launch"
  cmp "$generic" "$saved" || fail "masking replaced the legacy preference's original file"

  run_script launcher-settings.sh --apply-icon "$work/converted.icns" "$mach"
  [[ "$rc" == 0 ]] || fail "could not apply the PNG-derived icon"
  cmp "$saved" "$icon" || fail "saved icon differs from the staged copy"
  [[ $(/usr/bin/plutil -extract CFBundleIconFile raw -o - "$bundle/Contents/Info.plist") == AppIcon.icns ]] ||
    fail "the app does not declare its custom icon"
  /usr/bin/codesign --verify --deep --strict "$bundle"

  local before after
  before=$(stat -f '%i' "$bundle/Contents/MacOS/baremetal")
  run_script launcher-settings.sh --apply-icon "$work/imported.icns" "$mach"
  [[ "$rc" == 0 ]] || fail "could not replace the icon"
  after=$(stat -f '%i' "$bundle/Contents/MacOS/baremetal")
  [[ "$before" != "$after" ]] || fail "the icon change overwrote the executable vnode"
  cmp "$work/imported.icns" "$icon"
  /usr/bin/codesign --verify --deep --strict "$bundle"

  run_script launcher-settings.sh --apply-icon "$input" "$mach"
  [[ "$rc" != 0 ]] || fail "an invalid icon was accepted"
  cmp "$work/imported.icns" "$saved"
  cmp "$work/imported.icns" "$icon"

  (source "$repo/tools/macos/native-binary.sh"; BAREMETAL_APP_ICON= stage_native_bundle "$mach" >/dev/null)
  [[ ! -e "$icon" && -e "$saved" ]] || fail "script override altered the saved preference"
  (source "$repo/tools/macos/native-binary.sh"; stage_native_bundle "$mach" >/dev/null)
  cmp "$saved" "$icon" || fail "launcher did not restore the saved choice"

  touch "$bundle/Contents/unsealed"
  run_script launcher-settings.sh --apply-icon "$work/converted.icns" "$mach"
  [[ "$rc" != 0 ]] || fail "signing failure was treated as success"
  cmp "$work/imported.icns" "$saved" || fail "signing failure changed the saved preference"
  rm "$bundle/Contents/unsealed"
  (source "$repo/tools/macos/native-binary.sh"; stage_native_bundle "$mach" >/dev/null)
  cmp "$work/imported.icns" "$icon" || fail "recovery did not restore the saved preference"

  run_script launcher-settings.sh --apply-icon "" "$mach"
  [[ "$rc" == 0 && ! -e "$icon" && ! -e "$saved" ]] || fail "default icon was not restored"
  /usr/bin/codesign --verify --deep --strict "$bundle"

  run_script launcher-settings.sh --apply-icon "$work/converted.icns" "$work/not-built"
  [[ "$rc" == 0 ]] || fail "preference could not be saved before building the host"
  cmp "$work/converted.icns" "$saved"
}

test_app_name() {
  local settings="$HOME/Library/Application Support/BareMetalVI"
  local mach="$default/release/baremetal"
  local name='My Game & Friends'
  local bundle="$(dirname "$mach")/$name.app"
  fixture "$default"
  cp /usr/bin/true "$mach"

  run_script launcher-settings.sh --apply-name "$name" "$mach"
  [[ "$rc" == 0 && $(cat "$settings/AppName") == "$name" ]] || fail "custom name was not saved"
  local plist="$bundle/Contents/Info.plist"
  [[ $(/usr/bin/plutil -extract CFBundleDisplayName raw -o - "$plist") == "$name" ]] ||
    fail "custom display name was not staged"
  [[ $(/usr/bin/plutil -extract CFBundleIdentifier raw -o - "$plist") == dev.baremetal.native ]] ||
    fail "custom name changed the bundle identity"
  /usr/bin/codesign --verify --deep --strict "$bundle"
  local test_icon="$(dirname "$repo")/test.icns"
  cp /System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/GenericApplicationIcon.icns "$test_icon"
  /usr/bin/xattr -w org.baremetalvi.rounded-icon 1 "$test_icon"
  run_script launcher-settings.sh --apply-icon "$test_icon" "$mach"
  [[ "$rc" == 0 ]] && cmp -s "$test_icon" "$bundle/Contents/Resources/AppIcon.icns" ||
    fail "the icon update did not reach the renamed bundle"

  run_script launcher-settings.sh --apply-name "../escape" "$mach"
  [[ "$rc" != 0 && $(cat "$settings/AppName") == "$name" ]] || fail "invalid name changed the preference"
  mkdir "$(dirname "$mach")/Occupied.app"
  run_script launcher-settings.sh --apply-name Occupied "$mach"
  [[ "$rc" != 0 && $(cat "$settings/AppName") == "$name" &&
     ! -e "$(dirname "$mach")/Occupied.app/Contents" ]] || fail "an unrelated app was replaced"
  run_script launcher-settings.sh --apply-name baremetal "$mach"
  [[ "$rc" == 0 && $(cat "$settings/AppName") == baremetal ]] || fail "default name was not restored"
}

test_restart_with_app_name() {
  fixture "$default"
  cat > "$default/release/baremetal" <<'FIXTURE'
#!/bin/bash
printf '%s\n' "$0" "$@" "$BAREMETAL_DATA_DIR" >> "$RECORD"
if [[ "$0" == */baremetal.app/* ]]; then
  printf '%s' 'My Game' > "$HOME/Library/Application Support/BareMetalVI/AppName"
  touch "$BAREMETAL_SETTINGS_RESTART_PATH"
fi
FIXTURE
  cd "$(dirname "$input")"
  local profile="$(dirname "$input")/isolated profile"
  BAREMETAL_DATA_DIR="$profile" run_script run-native.sh --console series-s "$(basename "$input")"
  [[ "$rc" == 0 && $(grep -Fc '/baremetal.app/Contents/MacOS/baremetal' "$RECORD") == 1 &&
     $(grep -Fc '/My Game.app/Contents/MacOS/baremetal' "$RECORD") == 1 &&
     $(grep -Fxc -- series-s "$RECORD") == 2 &&
     $(grep -Fxc -- "$profile" "$RECORD") == 2 &&
     $(grep -Fxc -- "$input" "$RECORD") == 2 ]] || fail "restart did not preserve the game and arguments"
}

test_launch_preferences() {
  local settings="$HOME/Library/Application Support/BareMetalVI"
  local game="$repo/title with spaces"
  mkdir -p "$settings" "$game"
  fixture "$default"
  printf 'fixture\n' > "$game/game_TESTmaster.exe"
  finished_lift "$game/game_TESTmaster.exe" >/dev/null
  BAREMETAL_INTERFACE_PLANE=1 finished_lift "$game/game_TESTmaster.exe" >/dev/null

  run_script run-native.sh
  [[ "$rc" == 2 && ! -e "$RECORD" ]] || fail "launch without a path should stop"
  contains 'Choose a game folder with --settings'

  run_script run-native.sh "$game"
  [[ "$rc" == 0 ]] || fail "launch with the default console failed"
  grep -Fx -- automatic "$RECORD" >/dev/null || fail "the runtime did not receive Automatic"

  printf '%s' series-x > "$settings/Console"
  run_script run-native.sh "$game"
  [[ "$rc" == 0 ]] || fail "launch with a saved console failed"
  [[ $(cat "$settings/GamePath") == "$game" ]] || fail "the valid explicit folder was not remembered"
  grep -Fx -- series-x "$RECORD" >/dev/null || fail "saved console was not used"

  run_script run-native.sh --console series-s
  [[ "$rc" == 0 ]] || fail "launch with a saved game path failed"
  grep -Fx -- "$game/game_TESTmaster.exe" "$RECORD" >/dev/null || fail "saved folder was not used"
  grep -Fx -- series-s "$RECORD" >/dev/null || fail "CLI console did not override the preference"
  [[ $(cat "$settings/Console") == series-x ]] || fail "CLI override replaced the saved console"

  run_script run-native.sh --console automatic
  [[ "$rc" == 0 ]] || fail "launch with explicit Automatic failed"
  grep -Fx -- automatic "$RECORD" >/dev/null || fail "explicit Automatic did not override the preference"

  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$settings/GamePath") == "$input" ]] || fail "explicit executable path was not remembered"
  run_script run-native.sh "$game/missing.exe"
  [[ "$rc" == 2 && $(cat "$settings/GamePath") == "$input" ]] || fail "invalid path replaced the saved path"
}

test_window_mode_preference() {
  local settings="$HOME/Library/Application Support/BareMetalVI"
  mkdir -p "$settings"
  fixture "$default"
  cat > "$default/release/baremetal" <<'FIXTURE'
#!/bin/bash
printf '%s' "$BAREMETAL_SETTINGS_WINDOW_MODE" > "$RECORD"
FIXTURE

  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == windowed ]] || fail "default launch was not windowed"

  printf fullscreen > "$settings/WindowMode"
  run_script run-native.sh
  [[ "$rc" == 0 && $(cat "$RECORD") == fullscreen ]] || fail "saved full screen mode was not used"
  run_script run-native.sh --headless
  [[ "$rc" == 0 && $(cat "$RECORD") == windowed ]] || fail "headless launch requested full screen"
  [[ $(cat "$settings/WindowMode") == fullscreen ]] || fail "headless launch changed the saved mode"

  printf windowed > "$settings/WindowMode"
  run_script run-native.sh
  [[ "$rc" == 0 && $(cat "$RECORD") == windowed ]] || fail "could not switch back to windowed mode"
  printf invalid > "$settings/WindowMode"
  run_script run-native.sh
  [[ "$rc" == 0 && $(cat "$RECORD") == windowed ]] || fail "unrecognized mode did not fall back to windowed"
}

test_low_memory_console() {
  local settings="$HOME/Library/Application Support/BareMetalVI" log
  mkdir -p "$settings"
  printf '%s' series-x > "$settings/Console"
  fixture "$default"
  export LAUNCH_TEST_RAM_BYTES=17179869184

  run_script run-native.sh "$input"
  [[ "$rc" == 0 ]] || fail "low-memory launch with a saved profile failed"
  grep -Fx -- series-s "$RECORD" >/dev/null || fail "saved Series X was used on 16 GB"
  [[ $(cat "$settings/Console") == series-x ]] || fail "forced profile changed the preference"
  log=$(sed -n 's/^Log: //p' "$root/output" | head -n 1)
  grep -Fx '# console=series-s (forced: 16 GB)' "$repo/$log" >/dev/null ||
    fail "the log did not explain the fallback"

  BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=true run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "low-memory launch with explicit Series X failed"
  grep -Fx -- series-s "$RECORD" >/dev/null || fail "explicit Series X or a non-1 override bypassed the limit"

  BAREMETAL_ALLOW_SERIES_X_LOW_MEMORY=1 run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "developer override launch failed"
  grep -Fx -- series-x "$RECORD" >/dev/null || fail "developer override was ignored"

  LAUNCH_TEST_RAM_BYTES=25769803775 run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "launch just below 24 GiB failed"
  grep -Fx -- series-s "$RECORD" >/dev/null || fail "Series X was used below 24 GiB"

  LAUNCH_TEST_RAM_BYTES=25769803776 run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "launch at exactly 24 GiB failed"
  grep -Fx -- series-x "$RECORD" >/dev/null || fail "Series X was blocked at 24 GiB"
}

# The Mac line identifies the host even when the presets use a smaller memory size (#1272).
test_report_ram() {
  local mode log summary="$root/summary"
  fixture "$default"
  export LAUNCH_TEST_RAM_BYTES=25769803776
  for mode in normal simulated; do
    if [[ "$mode" == simulated ]]; then export BAREMETAL_PRETEND_MEMORY_GB=18; fi
    run_script run-native.sh --console series-s "$input"
    [[ "$rc" == 0 ]] || fail "fixture launch failed: $mode"
    log=$(sed -n 's/^Log: //p' "$root/output" | head -n 1)
    /bin/bash "$repo/tools/macos/run-summary.sh" "$repo/$log" > "$summary"
    grep -q '^  Mac:.*, 24 GB$' "$summary" || fail "expected 24 GB of host RAM: $mode"
  done
  grep -q '^  set by hand:.*BAREMETAL_PRETEND_MEMORY_GB=18' "$summary" || fail "missing simulated RAM"
  grep -q '^# below 24 GB:.*BAREMETAL_STREAM_POOL_MB=2000' "$repo/$log" || fail "missing low-memory preset"
}

test_hud_preference() {
  local settings="$HOME/Library/Application Support/BareMetalVI"
  mkdir -p "$settings"
  fixture "$default"
  cat > "$default/release/baremetal" <<'FIXTURE'
#!/bin/bash
printf '%s\n%s' "$BAREMETAL_SETTINGS_HUD_PATH" "${BAREMETAL_STATS_HUD-unset}" > "$RECORD"
FIXTURE

  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(head -n 1 "$RECORD") == "$settings/StatsHUD" ]] ||
    fail "HUD preference path was not forwarded"
  [[ $(tail -n 1 "$RECORD") == unset ]] || fail "an override was set by default"

  printf 1 > "$settings/StatsHUD"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(tail -n 1 "$RECORD") == unset ]] || fail "saved HUD became an override"

  BAREMETAL_STATS_HUD=0 run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(tail -n 1 "$RECORD") == 0 ]] || fail "explicit HUD override was ignored"
  [[ $(cat "$settings/StatsHUD") == 1 ]] || fail "override changed the saved HUD preference"

  printf 0 > "$settings/StatsHUD"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(tail -n 1 "$RECORD") == unset ]] || fail "saved off preference became an override"
  BAREMETAL_STATS_HUD=1 run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(tail -n 1 "$RECORD") == 1 ]] || fail "scripted HUD opt-in stopped working"
}

test_start_button_preference() {
  fixture "$default"
  cat > "$default/release/baremetal" <<'FIXTURE'
#!/bin/bash
printf '%s' "${BAREMETAL_KEYS-unset}" > "$RECORD"
FIXTURE
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == unset ]] || fail "a run with a person at the keys pressed Enter by itself"
  run_script run-native.sh --seconds 60 "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == 4:Enter,6:Enter,*,80:Enter ]] || fail "timed default keys changed"
  run_script run-native.sh --headless "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == 4:Enter,* ]] || fail "headless default keys changed"
  BAREMETAL_KEYS= run_script run-native.sh --headless "$input"
  [[ "$rc" == 0 && ! -s "$RECORD" ]] || fail "explicit empty keys did not disable headless input"
  BAREMETAL_KEYS= run_script run-native.sh "$input"
  [[ "$rc" == 0 && ! -s "$RECORD" ]] || fail "explicit empty keys did not disable windowed input"
  BAREMETAL_KEYS=2:Enter run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == 2:Enter ]] || fail "explicit windowed input was ignored"
}

# run-native.sh lifts the title when the lift is missing, then runs the arm64 build on it.
lift_stub() {
  cat > "$repo/tools/macos/lift-all.sh" <<'STUB'
#!/bin/bash
printf '%s\n' "$@" > "$RECORD.lift"
[[ -z "${LIFT_STATUS:-}" ]] || exit "$LIFT_STATUS"
source "$(dirname "$0")/native-binary.sh"
mkdir -p "$2" && lift_settings > "$2/.settings" && : > "$2/.inputs"
STUB
}
lift_env_fixture() {
  fixture "$default"
  printf '#!/bin/bash\nprintf "%%s\\n" "$BAREMETAL_LIFT_DIR" > "$RECORD"\n' > "$default/release/baremetal"
}
test_lift_when_missing() {
  lift_stub
  lift_env_fixture
  rm "$lift/.inputs"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 ]] || fail "run failed after the lift"
  contains 'about 40 minutes'
  printf '%s\n' "$(dirname "$input")" "$lift" > "$root/expected"
  cmp "$RECORD.lift" "$root/expected" || fail "wrong lift-all.sh arguments"
  [[ $(cat "$RECORD") == "$lift" ]] || fail "BAREMETAL_LIFT_DIR does not name the lift"
  rm "$RECORD.lift"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && ! -e "$RECORD.lift" ]] || fail "lifted again although the lift is ready"
  run_script run-native.sh --relift "$input"
  [[ "$rc" == 0 && -e "$RECORD.lift" ]] || fail "--relift did not run lift-all.sh"
}
# The launcher asks for the lift alone: nothing starts, and no game path is remembered.
test_lift_only() {
  lift_stub
  lift_env_fixture
  run_script run-native.sh --lift-state "$input"
  contains ready
  rm "${lift%-*}"-*/.inputs
  run_script run-native.sh --lift-state "$input"
  [[ "$rc" == 0 && ! -e "$RECORD.lift" ]] || fail "--lift-state changed something"
  contains whole
  run_script run-native.sh --lift-only "$input"
  [[ "$rc" == 0 && -e "$RECORD.lift" && -f "$lift/.inputs" && ! -e "$RECORD" ]] || fail "--lift-only did not only lift"
  [[ ! -e "$HOME/Library/Application Support/BareMetalVI/GamePath" ]] || fail "--lift-only remembered the game path"
  BAREMETAL_OUTPUT=3840x2160 run_script run-native.sh --lift-state "$input"
  contains size
}
test_lift_failure() {
  lift_stub
  lift_env_fixture
  rm "$lift/.inputs"
  LIFT_STATUS=3 run_script run-native.sh "$input"
  [[ "$rc" == 1 && ! -e "$RECORD" ]] || fail "launched after a failed lift (status $rc)"
  contains 'The lift failed'
}
test_lifted_option() {
  lift_stub
  lift_env_fixture
  run_script run-native.sh --lifted "$root/own lift" "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == "$root/own lift" ]] || fail "--lifted was not used"
  printf '%s\n' "$(dirname "$input")" "$root/own lift" > "$root/expected"
  cmp "$RECORD.lift" "$root/expected" || fail "--lifted did not lift into its folder"
}

# The lift records what it baked in (#7): a run asking for the same settings says nothing,
# one asking for others is warned, in the terminal and in its log.
test_lift_settings() {
  lift_env_fixture
  run_script run-native.sh --lifted "$lift" "$input"
  [[ "$rc" == 0 ]] && ! grep -q 'Warning' "$root/output" || fail "warned about a matching lift"
  BAREMETAL_OUTPUT=1920x1080 run_script run-native.sh --lifted "$lift" "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == "$lift" ]] || fail "a mismatched lift did not run"
  contains 'was made with BAREMETAL_OUTPUT=1280x720'
  contains 'asks for BAREMETAL_OUTPUT=1920x1080'
  grep -qF '# warning: the lift' "$repo"/runs/*/baremetal.log || fail "the run log does not carry the warning"
  rm "$lift/.settings"
  run_script run-native.sh --lifted "$lift" "$input"
  contains 'does not record its baked settings'
}
# The default folder is keyed by game build and baked settings: another checkout reuses
# the lift, other settings get their own folder.
test_lift_shared_between_checkouts() {
  lift_stub
  lift_env_fixture
  local other="$root/elsewhere/second checkout"
  mkdir -p "$other"
  cp -R "$repo/." "$other/"
  repo="$other"
  lift_env_fixture
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == "$lift" && ! -e "$RECORD.lift" ]] || fail "the second checkout did not reuse the lift"
  BAREMETAL_UPSCALER=7 run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") != "$lift" && -e "$RECORD.lift" ]] || fail "other settings reused the lift"
  printf 'another build\n' >> "$input"
  rm "$RECORD.lift"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") != "$lift" && -e "$RECORD.lift" ]] || fail "another game build reused the lift"
}
# A lift of the old layout (keyed by checkout path) seeds the new key as a clone, which is
# relifted; the original stays for the launcher.
test_lift_migration() {
  lift_stub
  lift_env_fixture
  rm -r "$lift"
  local legacy
  legacy="$HOME/Library/Application Support/BareMetalVI Launcher/lift/${repo//\//_}"
  mkdir -p "$legacy/sample"
  : > "$legacy/.inputs"
  printf 'forty minutes\n' > "$legacy/sample/libsample.dylib"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") == "$lift" ]] || fail "the run did not use the keyed folder"
  contains "earlier lift in $legacy"
  [[ -d "$lift" && ! -L "$lift" && $(cat "$lift/sample/libsample.dylib") == 'forty minutes' ]] || fail "the old lift was not cloned"
  [[ -e "$RECORD.lift" && -f "$lift/.settings" ]] || fail "the clone was not relifted"
  [[ -f "$legacy/.inputs" && -f "$legacy/sample/libsample.dylib" && ! -e "$legacy/.settings" ]] || fail "the old lift was changed"
}
# A migration stopped before lift-all.sh finishes (Ctrl-C, failed build) must not leave a folder
# that passes for a finished lift: the clone loses the old stamp, so the next run lifts again.
test_lift_migration_interrupted() {
  lift_stub
  lift_env_fixture
  rm -r "$lift"
  local legacy
  legacy="$HOME/Library/Application Support/BareMetalVI Launcher/lift/${repo//\//_}"
  mkdir -p "$legacy"
  : > "$legacy/.inputs"
  printf 'BAREMETAL_OUTPUT=3840x2160\n' > "$legacy/.settings"
  LIFT_STATUS=3 run_script run-native.sh "$input"
  [[ "$rc" == 1 && ! -e "$RECORD" ]] || fail "launched after an interrupted migration (status $rc)"
  [[ -d "$lift" && ! -e "$lift/.inputs" && ! -e "$lift/.settings" ]] || fail "the interrupted clone kept the old stamp"
  rm "$RECORD.lift"
  run_script run-native.sh "$input"
  [[ "$rc" == 0 && -e "$RECORD.lift" && $(cat "$RECORD") == "$lift" ]] || fail "the next run did not lift again"
}
# Another size starts from the finished lift of the same game build, never from an unfinished one or
# from another build's; the one it starts from stays as it is.
test_lift_other_size() {
  lift_stub
  lift_env_fixture
  printf 'forty minutes\n' > "$lift/part"
  local before other_build="${lift%/*}/000000000000-${lift##*-}" unfinished="${lift%-*}-ffffffff"
  mkdir -p "$other_build" "$unfinished"
  sleep 1
  : > "$other_build/.inputs"
  : > "$lift/.inputs"
  before=$(cat "$lift/.settings")
  BAREMETAL_OUTPUT=3840x2160 BAREMETAL_RENDER_SCALE=0.5 run_script run-native.sh "$input"
  [[ "$rc" == 0 && $(cat "$RECORD") != "$lift" && -e "$RECORD.lift" ]] || fail "another size did not get its own lift"
  contains "lift with other settings in $lift"
  [[ $(cat "$(cat "$RECORD")/part") == 'forty minutes' ]] || fail "the finished lift was not reused"
  grep -qx 'BAREMETAL_OUTPUT=3840x2160' "$(cat "$RECORD")/.settings" || fail "the clone was not relifted"
  [[ -f "$lift/.inputs" && $(cat "$lift/.settings") == "$before" ]] || fail "the finished lift was changed"
}
# Values that patch the same bytes share a lift (resolution.rs): 1 and 1.0, upscaler 9 and 7.
test_lift_settings_key() {
  local a b
  a=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_RENDER_SCALE=1 BAREMETAL_UPSCALER=9 default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_RENDER_SCALE=' 1.0' BAREMETAL_UPSCALER=7 default_lift_dir "$input")
  [[ "$a" == "$b" ]] || fail "equal patches got different lift folders"
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_RENDER_SCALE=0.75 BAREMETAL_UPSCALER=7 default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "another render scale reused the lift folder"
  # The loader trims each number, but never joins digits across a space.
  a=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_OUTPUT=1280x720 default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_OUTPUT='  +01280 X 0720 ' default_lift_dir "$input")
  [[ "$a" == "$b" ]] || fail "equivalent dimensions got different lift folders"
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_OUTPUT='12 80x720' default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "an invalid width reused the 720p lift"
  a=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_RENDER_SCALE=' 0.75 ' default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_RENDER_SCALE='0.7 5' default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "an invalid render scale reused a scaled lift"
  a=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA=0.125 default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA='0.1 25' default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "an invalid delta reused a patched lift"
  # The frame delta clamp: the title's own (or none) keeps the key, each patching value has its own.
  a=$(source "$repo/tools/macos/native-binary.sh" && default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA=0.0667 default_lift_dir "$input")
  [[ "$a" == "$b" ]] || fail "the title's own frame delta changed the lift folder"
  a=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA=' 0.2' default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "a frame delta of 0.2 reused the lift folder"
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA=0.13333 default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "two frame deltas shared a lift folder"
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_MAX_FRAME_DELTA=.2 default_lift_dir "$input")
  [[ "$a" == "$b" ]] || fail "0.2 and .2 got different lift folders"
  # The interface's own plane: only 1 patches.
  a=$(source "$repo/tools/macos/native-binary.sh" && default_lift_dir "$input")
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_INTERFACE_PLANE=0 default_lift_dir "$input")
  [[ "$a" == "$b" ]] || fail "an interface plane that is off changed the lift folder"
  b=$(source "$repo/tools/macos/native-binary.sh" && BAREMETAL_INTERFACE_PLANE=1 default_lift_dir "$input")
  [[ "$a" != "$b" ]] || fail "the interface plane reused the lift folder"
}

# --hardware-rays sets its settings but none that the person set. Without it nothing is set.
test_hardware_rays() {
  local log line setting small bytes
  lift_stub
  fixture "$default"
  printf '#!/bin/bash\n{ echo "$*"; env; } > "$RECORD"\n' > "$default/release/baremetal"

  # It starts neither the title nor a lift, and makes the shaders for the option's settings.
  run_script run-native.sh --hardware-rays --prepare "$input"
  [[ "$rc" == 0 && $(head -n 1 "$RECORD") == 'translate --cache --pipelines' ]] || fail "--prepare did not make the shaders"
  grep -Fxq BAREMETAL_SHADER_OPT=1201689600 "$RECORD" || fail "--prepare made them for other settings"
  [[ ! -e "$RECORD.lift" && ! -e "$repo/runs" ]] || fail "--prepare started a lift or a run"

  run_script run-native.sh "$input"
  [[ "$rc" == 0 ]] || fail "plain launch failed"
  mv "$RECORD" "$root/plain"
  BAREMETAL_METAL_RT_TOP_REFIT=0 BAREMETAL_SHADER_OPT_B= run_script run-native.sh --hardware-rays "$input"
  [[ "$rc" == 0 ]] || fail "launch with --hardware-rays failed"
  ! grep -q Warning "$root/output" || fail "warned on a Mac with 32 GB"
  log=$(sed -n 's/^Log: //p' "$root/output" | head -n 1)
  line=$(sed -n 's/^# --hardware-rays: //p' "$repo/$log")
  for setting in BAREMETAL_METAL_RT=1 BAREMETAL_METAL_RT_REFIT=1 BAREMETAL_FIRST_DRIVE=1 BAREMETAL_CREATIONS_FIRST=1 BAREMETAL_FILMS_EACH_SUBMISSION=1 BAREMETAL_LOADED_BATCH=1 BAREMETAL_ENCODE_PASSES=1 BAREMETAL_RESIDENCY_DEAD_LIST=1 BAREMETAL_PLACED_INDEX=1 BAREMETAL_FILMS_FAST_LOOK=1 BAREMETAL_SOUND_THREADS=2 BAREMETAL_PRESENT_BESIDE=2 BAREMETAL_BVH_SKIP=2 BAREMETAL_KEEP_COVER=1 BAREMETAL_BLANK_SHARE=1 BAREMETAL_METAL_TEXTURE_BUDGET_MB=8192 \
    BAREMETAL_METAL_RT_LET_GO=1 BAREMETAL_GROWN_RESIDENT=1 BAREMETAL_LOADED_RESIDENT=1 BAREMETAL_TEXTURE_AT_USE_FAST=2 \
    BAREMETAL_TABLE_PAGES=1 BAREMETAL_UPSCALE_TO_OUTPUT=1 BAREMETAL_WHOLE_WIRES=1 BAREMETAL_VERTEX_STRIDE=1 BAREMETAL_VIEWS_RECLAIM=1 BAREMETAL_METAL_RT_TOP_REFIT=0 BAREMETAL_SHADER_OPT_B=; do
    [[ " $line " == *" $setting "* ]] || fail "the log does not have $setting"
  done
  for setting in $line; do
    grep -Fxq -- "$setting" "$RECORD" || fail "the title did not get $setting"
    ! grep -q "^${setting%%=*}=" "$root/plain" || fail "a plain launch sets ${setting%%=*}"
  done
  grep -Fxq BAREMETAL_OUTPUT=1920x1080 "$(sed -n 's/^BAREMETAL_LIFT_DIR=//p' "$RECORD")/.settings" ||
    fail "the lift was not made for the option's size"

  BAREMETAL_PRESENT_INTERPOLATION=scene run_script run-native.sh "$input"
  grep -Fxq BAREMETAL_UPSCALE_TO_OUTPUT=1 "$RECORD" || fail "frame generation without the upscaler it reads"

  LAUNCH_TEST_CHIP='Apple M10 Max' LAUNCH_TEST_RAM_BYTES=25769803776 run_script run-native.sh --hardware-rays "$input"
  [[ "$rc" == 0 ]] || fail "refused an M10 with 24 GB"
  contains 'with 24 GB of memory the Mac may swap'
  grep -Fxq BAREMETAL_METAL_TEXTURE_BUDGET_MB=4096 "$RECORD" || fail "24 GB got the texture limit of 48 GB"

  # From 24 GB to one byte below 32 it gives back what nothing uses, with whole pools. Neither other sizes nor a plain start.
  small='BAREMETAL_LOST_WRAPS=1 BAREMETAL_TARGETS_LET_GO=60 BAREMETAL_MALLOC_FLUSH_S=2 BAREMETAL_TRACE_FRAME_TIME=3'
  for bytes in 25769803776 34359738367; do
    LAUNCH_TEST_RAM_BYTES=$bytes run_script run-native.sh --hardware-rays "$input"
    [[ "$rc" == 0 ]] || fail "launch with $bytes bytes failed"
    for setting in $small BAREMETAL_SLOT_RUNS=1; do
      grep -Fxq -- "$setting" "$RECORD" || fail "$bytes bytes did not get $setting"
    done
    ! grep -Eq '^BAREMETAL_(STREAM_POOL_MB|STREAM_POOL_GO_ON|POOL_CHUNKS|SLOT_PIECES|STREAM_SQUEEZE_FLOOR_MB)=' "$RECORD" || fail "$bytes bytes got the small pools"
  done
  LAUNCH_TEST_RAM_BYTES=25769803776 BAREMETAL_TARGETS_LET_GO=0 run_script run-native.sh --hardware-rays "$input"
  grep -Fxq BAREMETAL_TARGETS_LET_GO=0 "$RECORD" || fail "a value set by hand was lost with 24 GB"
  for bytes in 34359738368 51539607552; do
    LAUNCH_TEST_RAM_BYTES=$bytes run_script run-native.sh --hardware-rays "$input"
    [[ "$rc" == 0 ]] || fail "launch with $bytes bytes failed"
    for setting in $small BAREMETAL_SLOT_PIECES BAREMETAL_STREAM_SQUEEZE_FLOOR_MB BAREMETAL_FRESH_PAGES; do
      ! grep -q "^${setting%%=*}=" "$RECORD" || fail "$bytes bytes got ${setting%%=*}"
    done
  done

  rm "$RECORD"
  LAUNCH_TEST_CHIP='Apple M2 Ultra' run_script run-native.sh --hardware-rays "$input"
  [[ "$rc" == 2 && ! -e "$RECORD" ]] || fail "started on an M2"
  contains 'needs an M3 or newer with at least 16 GB of memory. This Mac: Apple M2 Ultra, 32 GB.'
  LAUNCH_TEST_RAM_BYTES=8589934592 run_script run-native.sh --hardware-rays "$input"
  [[ "$rc" == 2 && ! -e "$RECORD" ]] || fail "started with 8 GB"
}

# Series X below 3840x2160 gets the interface's plane, in the title and in the lift. An old lift is updated, not used as it is.
test_series_x_interface_plane() {
  local size line='BAREMETAL_INTERFACE_PLANE=1'
  lift_stub
  fixture "$default"
  printf '#!/bin/bash\nenv > "$RECORD"\n' > "$default/release/baremetal"
  settings_of_run() { cat "$(sed -n 's/^BAREMETAL_LIFT_DIR=//p' "$RECORD")/.settings"; }

  # The lift of a version before this one, for the same size.
  BAREMETAL_INTERFACE_PLANE=0 BAREMETAL_OUTPUT=1920x1080 run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "launch with the plane off failed"
  ! settings_of_run | grep -q "$line" || fail "a plane turned off by hand was made"
  grep -Fxq BAREMETAL_INTERFACE_PLANE=0 "$RECORD" || fail "a value set by hand was lost"
  lift=$(sed -n 's/^BAREMETAL_LIFT_DIR=//p' "$RECORD")
  BAREMETAL_OUTPUT=1920x1080 run_script run-native.sh --console series-x "$input"
  settings_of_run | grep -Fxq "$line" || fail "the lift was not made for the plane"
  contains "Starting from the lift with other settings in"
  ! grep -q Warning "$root/output" || fail "the lift does not fit the run"
  grep -Fxq "$line" "$RECORD" || fail "the title was not told of the plane"

  # The shape of a MacBook screen is a size like the others.
  BAREMETAL_OUTPUT=3456x2160 BAREMETAL_RENDER_SCALE=0.5 run_script run-native.sh --console series-x "$input"
  settings_of_run | grep -Fxq BAREMETAL_OUTPUT=3456x2160 || fail "the lift was not made for 3456x2160"
  settings_of_run | grep -Fxq "$line" || fail "3456x2160 has no plane"

  # Automatic from 32 GB on may be Series X. No size given: the lift is made for 1280x720.
  run_script run-native.sh --console automatic "$input"
  settings_of_run | grep -Fxq "$line" || fail "automatic with 32 GB has no plane"

  # 4K, and a size that is no size of the title's (it stays at 4K): as before.
  for size in 3840x2160 1000x1000; do
    BAREMETAL_OUTPUT=$size run_script run-native.sh --console series-x "$input"
    ! settings_of_run | grep -q "$line" || fail "$size asked for another lift"
    ! grep -q '^BAREMETAL_INTERFACE_PLANE=' "$RECORD" || fail "$size got the plane"
  done
  # Series S: only the program is told.
  BAREMETAL_OUTPUT=1920x1080 run_script run-native.sh --console series-s "$input"
  ! settings_of_run | grep -q "$line" || fail "Series S got a lift of its own"
  grep -Fxq "$line" "$RECORD" || fail "Series S lost its plane's colours"
}

# Below 24 GB every start gets the settings that save memory, and they win over the option's. From 24 GB on: none.
test_low_memory_settings() {
  local log line setting arguments
  lift_stub
  fixture "$default"
  printf '#!/bin/bash\nenv > "$RECORD"\n' > "$default/release/baremetal"
  for arguments in '' --hardware-rays; do
    rm -rf "$repo/runs"
    LAUNCH_TEST_CHIP='Apple M3' LAUNCH_TEST_RAM_BYTES=17179869184 BAREMETAL_MALLOC_FLUSH_S=7 run_script run-native.sh $arguments "$input"
    [[ "$rc" == 0 ]] || fail "start with 16 GB failed: $arguments"
    log=("$repo"/runs/*/baremetal.log)
    grep -Fxq '# set by hand: BAREMETAL_MALLOC_FLUSH_S=7' "${log[0]}" || fail "the log does not have what was set by hand"
    line=$(sed -n 's/^# below 24 GB: //p' "${log[0]}")
    for setting in BAREMETAL_STREAM_POOL_MB=2000 BAREMETAL_STREAM_POOL_GO_ON=1 BAREMETAL_POOL_CHUNKS=3 BAREMETAL_METAL_RESIDENCY_SETS=pool \
      BAREMETAL_METAL_TEXTURE_BUDGET_MB=$([[ -z "$arguments" ]] && echo 3584 || echo 2400) BAREMETAL_MALLOC_FLUSH_S=7 BAREMETAL_LOST_WRAPS=1 BAREMETAL_TARGETS_LET_GO=60 BAREMETAL_TRACE_FRAME_TIME=3; do
      [[ " $line " == *" $setting "* ]] || fail "the log does not have $setting"
    done
    for setting in $line BAREMETAL_INTERFACE_PLANE=1; do
      grep -Fxq -- "$setting" "$RECORD" || fail "the title did not get $setting: $arguments"
    done
    for setting in BAREMETAL_METAL_RT=1 BAREMETAL_SLOT_RUNS=1 BAREMETAL_SLOT_PIECES=1 BAREMETAL_SLOT_COPIES=1 BAREMETAL_STREAM_SQUEEZE_FLOOR_MB=256 BAREMETAL_STREAM_SQUEEZE_STEP_MB=64 BAREMETAL_COVER_HOLD=1 BAREMETAL_FRESH_PAGES=1; do
      [[ $(grep -c "^$setting\$" "$RECORD") == $([[ -z "$arguments" ]] && echo 0 || echo 1) ]] || fail "wrong $setting: $arguments"
    done
    # The interface's plane reaches the title only: a lift made for it would be a second one.
    ! grep -q INTERFACE_PLANE "$(sed -n 's/^BAREMETAL_LIFT_DIR=//p' "$RECORD")/.settings" || fail "the plane asked for a lift of its own"
  done
  LAUNCH_TEST_CHIP='Apple M3' LAUNCH_TEST_RAM_BYTES=17179869184 BAREMETAL_SLOT_PIECES=0 run_script run-native.sh --hardware-rays "$input"
  grep -Fxq BAREMETAL_SLOT_PIECES=0 "$RECORD" || fail "SLOT_PIECES set by hand was lost"
  LAUNCH_TEST_RAM_BYTES=25769803776 run_script run-native.sh --console series-x "$input"
  [[ "$rc" == 0 ]] || fail "start with 24 GB failed"
  ! grep -Eq '^BAREMETAL_(STREAM_POOL_MB|STREAM_POOL_GO_ON|POOL_CHUNKS|LOST_WRAPS|TARGETS_LET_GO|TRACE_MEMORY)=' "$RECORD" || fail "24 GB and Series X got the settings of a small Mac"
}

# Optional names allow the central regression to be checked against old scripts.
if [[ $# == 0 ]]; then
  set -- default invalid_run_options decimal_seconds same_second_logs global home_global global_without_default environment \
    build_environment relative_environment project missing not_executable invalid_config \
    bad_metadata setup setup_sysroot_failure setup_metadata_failure setup_build_failure \
    setup_rustup_in_cargo_home setup_rustup_in_homebrew setup_without_rustup \
    launch_rustup_in_cargo_home launch_without_cargo game_mode_bundle launcher_icon_settings app_name restart_with_app_name launch_preferences low_memory_console window_mode_preference hud_preference start_button_preference \
    lift_when_missing lift_only lift_failure lifted_option lift_settings lift_shared_between_checkouts lift_migration \
    lift_migration_interrupted lift_other_size lift_settings_key hardware_rays low_memory_settings report_ram series_x_interface_plane
fi
for test in "$@"; do
  (prepare "$test"; "test_$test")
  echo "PASS: $test"
done
