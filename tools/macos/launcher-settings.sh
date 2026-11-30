#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/macos/native-binary.sh
settings_script="$PWD/tools/macos/launcher-settings.sh"

apply_icon() {
  local candidate="$1" bin="$2"
  local settings_dir saved pending cleanup bundle icon desired previous
  settings_dir=$(launcher_settings_dir) || return 1
  saved="$settings_dir/AppIcon.icns"
  previous=""
  if [[ -f "$saved" ]]; then previous="$saved"; fi
  pending=$(mktemp "$settings_dir/.app-icon.XXXXXX") || return 1
  printf -v cleanup 'rm -f %q' "$pending"
  trap "$cleanup" EXIT
  if [[ -n "$candidate" ]]; then
    cp "$candidate" "$pending" || return 1
    if ! is_app_icon "$pending"; then
      echo "The selected file could not be read as an ICNS icon." >&2
      return 1
    fi
  fi

  if [[ -n "$bin" && -x "$bin" ]]; then
    desired=""
    if [[ -n "$candidate" ]]; then desired=$(launcher_resolve_icon "$pending" "$bin") || return 1; fi
    bundle="$(dirname "$bin")/baremetal.app"
    icon="$bundle/Contents/Resources/AppIcon.icns"
    if ! BAREMETAL_APP_ICON="$desired" stage_native_bundle_locked "$bin" >/dev/null ||
      ! /usr/bin/codesign --verify --strict "$bundle" ||
      { [[ -n "$desired" ]] && ! cmp -s "$desired" "$icon"; } ||
      { [[ -z "$desired" ]] && [[ -e "$icon" ]]; }; then
      BAREMETAL_APP_ICON="$previous" stage_native_bundle_locked "$bin" >/dev/null
      echo "The app bundle could not be updated. Your icon preference was kept." >&2
      return 1
    fi
  fi

  if [[ -n "$candidate" ]]; then
    mv -f "$pending" "$saved" && return 0
  else
    rm -f "$saved" && return 0
  fi
  if [[ -n "$bin" && -x "$bin" ]]; then
    BAREMETAL_APP_ICON="$previous" stage_native_bundle_locked "$bin" >/dev/null
  fi
  return 1
}

if [[ "${1:-}" == --apply-icon && $# -eq 3 ]]; then
  settings_dir=$(launcher_settings_dir)
  mkdir -p "$settings_dir"
  # Take the settings lock first and keep the bundle locked through the preference commit.
  exec /usr/bin/lockf -k "$settings_dir/.settings.lock" /bin/bash "$settings_script" --apply-locked "$2" "$3"
elif [[ "${1:-}" == --apply-locked && $# -eq 3 ]]; then
  if [[ -n "$3" && -x "$3" ]]; then
    exec /usr/bin/lockf -k "$(dirname "$3")/.baremetal-bundle.lock" /bin/bash "$settings_script" --apply-bundle-locked "$2" "$3"
  fi
  apply_icon "$2" ""
  exit
elif [[ "${1:-}" == --apply-bundle-locked && $# -eq 3 ]]; then
  apply_icon "$2" "$3"
  exit
fi
if [[ "${1:-}" != --convert-icon || $# -ne 3 ]]; then
  [[ $# -eq 0 ]] || exit 2
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/baremetal-settings.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
helper="$scratch/BareMetalVI Settings"
xcrun clang -fobjc-arc -Wall -Wextra -framework AppKit -framework GameController -framework ImageIO -framework UniformTypeIdentifiers \
  apps/baremetal/src/launcher_settings.m -o "$helper"
if [[ "${1:-}" == --convert-icon ]]; then
  "$helper" "$@"
  exit
fi

bin=$(native_binary)
version=""
if [[ -x "$bin" ]]; then
  version=$("$bin" --version 2>/dev/null) || version=""
  version="${version#baremetal }"
fi
revision=$(git rev-parse --short=8 HEAD 2>/dev/null) || revision=""
"$helper" "$(launcher_settings_dir)/AppIcon.icns" \
  "$settings_script" "$bin" "$version" "$revision"
