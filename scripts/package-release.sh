#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
target=${1:-"$host"}
name="sevensix-public-agent"
target_dir=${CARGO_TARGET_DIR:-target}
binary="$name"
case "$target" in
  *-windows-*) binary="$binary.exe" ;;
esac

cargo build --locked --release --target "$target"
mkdir -p dist
staging=$(mktemp -d)
trap 'rm -rf "$staging"' EXIT
bundle="$name-$target"
mkdir "$staging/$bundle"
cp "$target_dir/$target/release/$binary" README.md "$staging/$bundle/"
tar -czf "dist/$bundle.tar.gz" -C "$staging" "$bundle"
printf '%s\n' "dist/$bundle.tar.gz"
