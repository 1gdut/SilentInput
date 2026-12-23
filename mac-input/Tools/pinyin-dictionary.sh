#!/bin/bash
# Pinned data only. No runtime downloads, query text or personal dictionary in requests.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root="$PWD/../data/ime/pinyin"
revision=615f87326eb3a03bc529c1e0c63b2f6bd30fa456
mkdir -p "$root"
verify_data() {
  [[ "$(shasum -a 256 "$1" | cut -d ' ' -f 1)" == "$2" ]]
}
prepare_data() {
  local name=$1 hash=$2 pending
  if [[ ! -e "$root/$name" ]]; then
    pending=$(mktemp "$root/.resource.XXXXXX")
    if curl --proto '=https' --proto-redir '=https' --fail --location --silent --show-error \
        --connect-timeout 10 --max-time 90 --retry 2 \
        "https://raw.githubusercontent.com/rime/rime-pinyin-simp/$revision/$name" -o "$pending" && verify_data "$pending" "$hash"; then
      mv -n "$pending" "$root/$name"
    else
      rm -f "$pending"
      echo "Cannot verify the pinned Rime resource: $name" >&2
      exit 1
    fi
  fi
  if ! verify_data "$root/$name" "$hash"; then
    echo "Existing $name has a different digest. Left it untouched." >&2
    exit 1
  fi
}
prepare_data pinyin_simp.dict.yaml e341598343a0f0f2035bb1aafc34a7f3bb7887deeecb3f60796262aaa2983e6b
prepare_data LICENSE cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
prepare_data AUTHORS f4cff0fcbca4668ac449c24a53be547e162bc60cce63fdc5d5906801a452edc4
if [[ "$#" == 1 && -d "$1" ]]; then
  mkdir -p "$1/Pinyin"
  cp "$root/pinyin_simp.dict.yaml" "$root/AUTHORS" "$root/LICENSE" "$1/Pinyin/"
fi
