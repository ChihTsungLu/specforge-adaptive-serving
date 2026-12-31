#!/usr/bin/env bash
# Build a report for each experiment and pack everything, logs included.
# usage: scripts/collect_results.sh <results dir> <experiment>...
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:?usage: $0 <results dir> <experiment>...}"
shift
for name in "$@"; do
  # An experiment with no finished cell has no report, but its logs still matter.
  "${PYTHON:-python3}" -m adaptive_serving.cli report "$root/$name" || true
done
archive="$root.tar.gz"
tar -czf "$archive" -C "$(dirname "$root")" "$(basename "$root")"
sha256sum "$archive" 2>/dev/null || shasum -a 256 "$archive"
