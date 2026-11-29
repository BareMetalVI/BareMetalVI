#!/bin/bash
# Check restaging a real Mach-O with two different icons while the executable stays the same.
set -eu
source "$(dirname "$0")/../native-binary.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'int main(void) { return 0; }\n' | xcrun clang -x c - -o "$tmp/baremetal"
export BAREMETAL_APP_ICON="$tmp/Custom Icon.icns"
bundle="$tmp/baremetal.app"
resource="$bundle/Contents/Resources/AppIcon.icns"
plist="$bundle/Contents/Info.plist"
icons=/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources
for name in AlertNoteIcon AlertStopIcon; do
  cp "$icons/$name.icns" "$BAREMETAL_APP_ICON"
  stage_native_bundle "$tmp/baremetal" >/dev/null
  [[ $(/usr/libexec/PlistBuddy -c 'Print :CFBundleIconFile' "$plist") == AppIcon.icns ]]
  cmp "$BAREMETAL_APP_ICON" "$resource"
  codesign --verify --strict "$bundle"
done
rm "$BAREMETAL_APP_ICON"
stage_native_bundle "$tmp/baremetal" >/dev/null
[[ ! -e "$resource" ]]
if /usr/libexec/PlistBuddy -c 'Print :CFBundleIconFile' "$plist" >/dev/null 2>&1; then exit 1; fi
codesign --verify --strict "$bundle"

unset BAREMETAL_APP_ICON
stage_native_bundle "$tmp/baremetal" >/dev/null
cmp "$(dirname "$0")/../../../apps/baremetal/resources/AppIcon.icns" "$resource"
codesign --verify --strict "$bundle"
