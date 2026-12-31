#!/usr/bin/env bash
# One-time setup inside a pod that runs the lmsysorg/sglang:v1.0.1 image.
# Safe to rerun: downloads resume, and nothing is upgraded.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
MIN_GPU_MIB=45000
MIN_DISK_GB=25

memory="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
if [ "$memory" -lt "$MIN_GPU_MIB" ]; then
  echo "GPU has ${memory} MiB; the baseline needs a 48 GB card (docs/gpu-runbook.md)." >&2
  exit 1
fi
used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
if [ "$used" -gt 1000 ]; then
  echo "${used} MiB of GPU memory is already in use; the KV pool would not fit." >&2
  nvidia-smi >&2
  exit 1
fi
"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("torch cannot use the GPU: the host driver is too old for this image")
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
PY

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"
free="$(df -Pk "$HF_HOME" | awk 'NR==2 {print int($4 / 1048576)}')"
if [ "$free" -lt "$MIN_DISK_GB" ]; then
  echo "Only ${free} GB free at $HF_HOME; need ${MIN_DISK_GB} GB for the two models." >&2
  exit 1
fi

# Already installed on a rerun; skip the network.
"$PYTHON" -c "import adaptive_serving.runner" 2>/dev/null ||
  ON_SGLANG_IMAGE=1 PYTHON="$PYTHON" scripts/install.sh
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from adaptive_serving.config import REPO_ROOT, ExperimentConfig
config = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml")
for ref in (config.target, config.draft):
    print(ref.repo, "->", snapshot_download(ref.repo, revision=ref.revision))
PY
"$PYTHON" -m adaptive_serving.cli prepare
"$PYTHON" -m adaptive_serving.cli check --config configs/baseline.yaml
"$PYTHON" -m adaptive_serving.cli check --config configs/baseline.yaml --conservative-memory
