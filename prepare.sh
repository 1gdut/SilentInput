#!/bin/bash
# Everything runs inside this checkout. No input-source changes.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "$#:$*:" in
  1:--test:|1:--check:|1:--visual:|1:--full:) ;;
  *) echo 'Usage: ./prepare.sh --test | --visual | --full | --check' >&2
     echo 'Read THIRD_PARTY.md before fetching external research assets.' >&2
     exit 2 ;;
esac
cd ml-engine
export QT_QPA_PLATFORM=offscreen HF_HUB_DISABLE_TELEMETRY=1
uv sync --locked --python 3.12
if [[ "$1" == --test ]]; then
  uv run --locked --offline python -m pytest -q
  ../ios-sensor/Tests/run.sh
  exit 0
fi
if [[ "$1" == --visual || "$1" == --full ]]; then
  uv run --locked --offline python setup_models.py "$1"
fi
uv run --locked --offline python check.py
cd ../mac-input
./build.sh
