#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime
cd .runtime
build=blender-5.2.2-linux-x64
test ! -e "$build" || { echo "$build already exists" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl --fail --location --retry 2 "https://ftp.halifax.rwth-aachen.de/blender/release/Blender5.2/$build.tar.xz" -o "$tmp/build.tar.xz"
echo "84098912789dc450e95697c4184fb8a90acbe5111c2ba4aede3fecb57806a168  $tmp/build.tar.xz" | sha256sum -c -
tar -xJf "$tmp/build.tar.xz" -C "$tmp"
mv -T "$tmp/$build" "$build"
