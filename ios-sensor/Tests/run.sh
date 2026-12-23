#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
swiftc -O Sources/Capture/FaceSampling.swift Sources/Models/PacketEncoder.swift \
  Sources/Transport/PrivateEndpoint.swift Tests/main.swift -o "$work/sensor-checks"
"$work/sensor-checks"
