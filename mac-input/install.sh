#!/bin/bash
# Only a fresh, per-user install of this research build. Never switch keyboards.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
app="$PWD/build/SilentInputLab.app"
target="$HOME/Library/Input Methods/SilentInputLab.app"
[[ "$#" == 0 && -d "$app" && ! -L "$app" ]] || { echo 'Run ./prepare.sh first' >&2; exit 1; }
codesign --verify --strict "$app"
[[ "$(plutil -extract CFBundleIdentifier raw -o - "$app/Contents/Info.plist")" == org.silentinput.inputmethod.Research ]]
[[ "$(cat "$app/Contents/Resources/workspace.txt")" == "$(cd .. && pwd -P)" ]]
[[ -x ../ml-engine/.venv/bin/python && -f ../ml-engine/ime_prepared.py ]]
mkdir -p "$HOME/Library/Input Methods"
if [[ -e "$target" || -L "$target" ]]; then
    [[ ! -L "$target" ]] && diff -qr "$app" "$target" >/dev/null || { echo "Different existing app. No changes." >&2; exit 2; }
else
    staging=$(mktemp -d "$HOME/Library/Input Methods/.SilentInputLab.XXXXXX")
    trap 'rm -rf "$staging"' EXIT
    ditto "$app" "$staging/copy.bundle"
    codesign --verify --strict "$staging/copy.bundle"
    mv -n "$staging/copy.bundle" "$target"
fi
diff -qr "$app" "$target" >/dev/null
codesign --verify --strict "$target"
xcrun swift Tools/Register.swift --register
