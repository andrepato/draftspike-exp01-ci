#!/bin/bash
# Compiles the platform-independent harness core (Exp01Core.swift)
# with the host Swift toolchain and runs the plain-assert suite.
set -euo pipefail
cd "$(dirname "$0")"
SWIFTC="${SWIFTC:-$HOME/workspace/swift/swift-6.4.1-RELEASE-ubuntu24.04/usr/bin/swiftc}"
OUT="${TMPDIR:-/tmp}/draftspike-harness-host-tests"
mkdir -p "$OUT"
"$SWIFTC" -O -o "$OUT/host-tests" \
  main.swift \
  ../app/Sources/Exp01Core.swift
"$OUT/host-tests"
