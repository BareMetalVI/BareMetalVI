#!/bin/bash
# Builds the tester launcher and wraps it in "BareMetalVI Launcher.app" beside this script
# (or in the folder given as the first argument). Needs the Xcode command line tools only.
# Usage: apps/macos-launcher/build-app.sh [output folder]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="${1:-$here/build}"
cd "$here"
swift build -c release --arch arm64
bin=$(swift build -c release --arch arm64 --show-bin-path)/BareMetalLauncher
app="$out/BareMetalVI Launcher.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$bin" "$app/Contents/MacOS/BareMetalLauncher"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>BareMetalVI Launcher</string>
  <key>CFBundleExecutable</key>
  <string>BareMetalLauncher</string>
  <key>CFBundleIdentifier</key>
  <string>dev.baremetal.launcher</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>BareMetalVI Launcher</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST
/usr/bin/codesign --force --sign - "$app" >/dev/null 2>&1
echo "Built $app"
