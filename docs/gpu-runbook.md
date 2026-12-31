# GPU runbook

**No GPU run has been made yet.** Every time and cost below is an estimate. The steps are for you to run; nothing in this repository creates a pod.

## What to rent

| | Requirement | Why |
|---|---|---|
| GPU | One 48 GB card: A40, RTX A6000, L40S or RTX 6000 Ada | See the memory budget |
| Image | `lmsysorg/sglang:v1.0.1` (about 18 GB compressed) | The pinned SGLang release |
| Host driver | CUDA 13.x (R580 or newer) | The image is built with CUDA 13.4 |
| Container disk | 100 GB | Image layers, 17.2 GB of models, logs |
| Start command | `sleep infinity` | The image has no long-running default |

RunPod list prices on 2026-12-31, community / secure cloud, per hour: A40 $0.35 / $0.59, RTX A6000 $0.33 / $0.69, L40S $0.79 / $1.09. Check the console before renting.

### Memory budget

| Item | Size | Source |
|---|---|---|
| Qwen3-8B weights, bf16 | 16.4 GB | Checkpoint file sizes |
| EAGLE-3 draft weights | 0.8 GB | Checkpoint file size |
| Target KV, 110,000 tokens | 16.2 GB | 36 layers x 2 x 8 heads x 128 x 2 bytes = 147 KB per token |
| Draft KV, 110,000 tokens | 0.5 GB | One layer |
| **Static total** | **33.9 GB** | Under `--mem-fraction-static 0.80` of 48 GB (38.4 GB) |
| CUDA graphs and activations | Unknown | About 9.6 GB is left. Adaptive mode captures graphs for each candidate step count, so it needs the most. |

110,000 tokens hold eight agent requests of 12,000 prompt tokens plus output, so no policy has to queue for memory. A 24 GB card leaves room for about 20,000 KV tokens, less than two such requests. A 32 GB card leaves about 57,000, which would queue at concurrency 8. Both would measure queueing instead of speculation.

### Time and cost

```bash
python scripts/estimate_cost.py --hourly-rate 0.59
```

With the defaults (30 tok/s vanilla for one request, 150 s per server start, 30 min setup) this gives 2.2 to 2.5 hours: about **$1.30 to $1.50** at $0.59/h, or $0.80 to $0.90 at $0.35/h. Image download may add time before the pod is usable. Rerun it with the smoke test's real numbers. A spending cap of about twice the estimate is sensible.

## Steps

Run inside the pod, in `tmux` or with `nohup` so that a dropped connection does not stop the run.

```bash
# 1. Setup: GPU and disk checks, install, models, datasets, preflight (15-30 min)
git clone https://github.com/ChihTsungLu/specforge-adaptive-serving
cd specforge-adaptive-serving
scripts/gpu_setup.sh

# 2. Smoke test: one short cell per policy (about 10 min)
adaptive-serving run --config configs/smoke.yaml
adaptive-serving report results/smoke-qwen3-8b
cat results/smoke-qwen3-8b/report.md

# 3. Full matrix: 18 cells
nohup adaptive-serving run --config configs/baseline.yaml > baseline.log 2>&1 &
tail -f baseline.log

# 4. Report and archive
scripts/collect_results.sh results/baseline-qwen3-8b
```

Copy `baseline-qwen3-8b.tar.gz` off the pod (`runpodctl send`, or the web console), compare its checksum, then **terminate** the pod. A stopped pod still costs storage.

### Go / no-go after the smoke test

Continue only if:

- all three cells finished with 0 failed requests and 0 missing spec metrics;
- static and adaptive show an acceptance length above 1;
- `identical outputs` against vanilla is high. Greedy outputs may differ on a few requests because batching changes floating-point results. If most differ, stop and investigate first.

## What fails fast

| Problem | Caught by |
|---|---|
| Too little GPU memory or disk, driver too old | `gpu_setup.sh` |
| Wrong SGLang version, unknown flag, model not downloaded, incompatible draft, dataset checksum | `adaptive-serving check`, also run before every `run` |
| Adaptive mode silently replaced by static | Server settings are read back after launch |
| No acceptance data, or more tokens per round than the draft allows | Checked after each cell; stops the run |

## Recovery

- **Run interrupted or a cell failed:** run the same command again. Finished cells are skipped; the failed one restarts from scratch. Changed settings are refused in the same output directory, so pass a new `--out`.
- **Server did not start:** read `results/<name>/<cell>/server.log`.
- **Out of memory during CUDA graph capture:** lower `--mem-fraction-static` to `0.75` in the YAML. The KV pool stays at 110,000 tokens as long as it fits. Use a new `--out` and rerun **all** policies.
- **`port 30000 is already in use`:** a server from a killed run is still alive. Find it with `pgrep -af sglang.launch_server`, then `pkill -f sglang.launch_server`. This is safe on a pod that runs nothing else.
- **Dataset checksum mismatch:** do not use `--update-manifest` on the pod. It means the prompts differ from the published ones.

The runner stops each server itself, including on Ctrl-C and SIGTERM. Confirm with `nvidia-smi`.
