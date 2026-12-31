#!/usr/bin/env bash
# Assemble the ModelScope dataset repository in release/dataset. Uploads nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z "$(git status --porcelain)" ]] || { echo "commit your changes first" >&2; exit 1; }
out=release/dataset
rm -rf "$out"
mkdir -p "$out"/{manifests,fixtures,results,figures}
sed "s/<commit>/$(git rev-parse --short HEAD)/" modelscope/dataset_card.md > "$out/README.md"
cp modelscope/project.zh-CN.md "$out/PROJECT.md"
cp LICENSE "$out/"
cp datasets/manifests/*.json "$out/manifests/"
cp datasets/fixtures/*.jsonl "$out/fixtures/"
baseline=reports/baseline-2026-12-31 vocabulary=reports/vocabulary-coverage
cp "$baseline/summary.csv" "$out/results/baseline.csv"
cp "$vocabulary/coverage.csv" "$out/results/vocabulary_coverage.csv"
cp "$vocabulary/public_drafts.csv" "$out/results/"
cp "$baseline"/*.png "$vocabulary"/*.png "$out/figures/"
find "$out" -type f | sort
