#!/usr/bin/env bash
# Build the report for one experiment and pack it with the raw records.
# usage: scripts/collect_results.sh results/baseline-qwen3-8b
set -euo pipefail
cd "$(dirname "$0")/.."
results="${1:?usage: $0 results/<name>}"
"${PYTHON:-python3}" -m adaptive_serving.cli report "$results"
archive="$(basename "$results").tar.gz"
tar -czf "$archive" -C "$(dirname "$results")" "$(basename "$results")"
sha256sum "$archive" 2>/dev/null || shasum -a 256 "$archive"
