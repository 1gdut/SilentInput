#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export MACOSX_DEPLOYMENT_TARGET=14.0
root="$(cd .. && pwd -P)"
mkdir -p build
stage=$(mktemp -d "$PWD/build/stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/SilentInputLab.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources" "$stage/SilentInput.iconset"
plutil -lint Resources/Info.plist
cp Resources/Info.plist "$app/Contents/"
Tools/pinyin-dictionary.sh "$resources"
printf '%s\n' "$root" > "$resources/workspace.txt"
xcrun swift Resources/Icon.swift "$stage"
cp "$stage"/Menu*.png "$resources/"
iconutil --convert icns "$stage/SilentInput.iconset" --output "$resources/SilentInput.icns"
xcrun swiftc -swift-version 5 -O -parse-as-library -D PREPARED_INPUT Sources/*.swift \
    -o "$app/Contents/MacOS/SilentInputLab"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --strict "$app"
if [[ -e build/SilentInputLab.app || -L build/SilentInputLab.app ]]; then
    mv build/SilentInputLab.app "$stage/old.app"
fi
mv "$app" build/
echo "Built the research app. No input source was registered."
