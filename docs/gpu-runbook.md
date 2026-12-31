# GPU runbook

The [first run](../reports/gpu-baseline-20261231/report.md) on an A40 took 83 minutes and cost $0.83. The times and costs below are the estimates made before it, and were about three times too high. Nothing in this repository creates, stops or terminates a pod.

## What to rent

| | Requirement | Why |
|---|---|---|
| GPU | One 48 GB card: A40 or RTX A6000. L40S and RTX 6000 Ada also fit but cost more | See the memory budget |
| Image | `lmsysorg/sglang:v1.0.1` (about 18 GB compressed) | The pinned SGLang release |
| Host driver | CUDA 13.x (R580 or newer) | The image is built with CUDA 13.4 |
| Container disk | 100 GB | Image layers, 17.2 GB of models, logs |
| Start command | `sleep infinity` | The image has no long-running default |

RunPod list prices on 2026-12-31, community / secure cloud, per hour: A40 $0.35 / $0.59, RTX A6000 $0.33 / $0.69. Check the console before renting.

## Run

In the pod's web terminal or SSH, inside `tmux` so that a lost connection does not stop it:

```bash
tmux new -s bench
git clone https://github.com/ChihTsungLu/specforge-adaptive-serving
cd specforge-adaptive-serving
scripts/gpu_session.sh --hourly-rate 0.59 --budget 3 --billed-min 15 --with-reasoning
```

Set `--hourly-rate` to the real price and `--billed-min` to how long the pod has already been billing. The script then:

1. checks the GPU, driver, disk and free memory, downloads both models at their pinned revisions, builds the datasets and verifies checksums and server flags;
2. runs the smoke test: 6 cells, concurrency 1 and 8;
3. **validates it and stops on NO-GO**;
4. estimates the baseline from the smoke test's measured speed, plus 20%, and **stops if that exceeds the budget**;
5. runs the 18-cell baseline, then the reasoning supplement if the budget still allows it;
6. writes reports and `results/session.tar.gz`, and stops any server it left behind.

The budget clock keeps running between reruns, because billing does. Before each cell the script also checks that a cell as long as the longest so far would still fit. It controls when new work starts; it is not a hard limit on spending. **Terminate the pod yourself.**

Copy the archive off the pod (`runpodctl send results/session.tar.gz`), compare the printed SHA-256, then terminate. A stopped pod still costs storage.

## Go / no-go

`adaptive-serving validate` decides after the smoke test.

| NO-GO | Warning only |
|---|---|
| A cell is missing, or a request failed | Under 50% of greedy outputs equal vanilla |
| A request has no speculative metrics | Adaptive mode never switched while timed |
| No draft token was accepted by the static policy | |
| Fewer than 1 / 8 requests were really in flight | |
| The KV pool is smaller than configured | |
| Every timed request hit the prefix cache | |
| An adaptive step count was never prepared | |
| The median greedy reply leaves vanilla within its first 10% | |

The 10% and 50% bounds are our judgment. Greedy outputs differ because batch shape changes floating-point results, and one changed token changes the rest. The first GPU run showed the same share of differences between two vanilla runs, so whole-text equality is only a warning.

## Memory budget

An A40 reports 45.0 GiB and an RTX A6000 48.0 GiB.

| Item (GiB) | Default | `--conservative-memory` | Basis |
|---|---|---|---|
| Qwen3-8B weights, bf16 | 15.3 | 15.3 | Checkpoint size |
| EAGLE-3 draft weights | 0.7 | 0.7 | Checkpoint size |
| Target KV | 15.1 (110,000 tokens) | 13.7 (100,000 tokens) | 147,456 bytes per token |
| Draft KV | 0.4 | 0.4 | One layer |
| **Static total** | **31.5** | **30.1** | |
| Limit from `--mem-fraction-static`, A40 | 36.0 (0.80) | 33.7 (0.75) | |
| **Left on an A40** | **13.4** | **14.9** | |
| SGLang's own reserve for activations and graphs | about 6 | about 3 | 1.5 MB x prefill chunk + 2 MB x batch size |
| Extra graphs for 4 more adaptive step counts, CUDA context, fragmentation | Unknown | Unknown | Read from the smoke test's logs |

- The KV pool is capped by `--max-total-tokens`, so the memory fraction is only an upper limit.
- The largest case is eight agent requests of 11,994 prompt plus 256 output tokens: 98,000. Both settings hold it. `--context-length=16384` covers every request.
- The prefill chunk is 4,096, SGLang's default for cards under 60 GB. It was 8,192, whose reserve of about 12 GB would have taken nearly all the free memory.
- The conservative profile also uses a 2,048 chunk and turns prefill CUDA graphs off.
- 24 GB and 32 GB cards hold too few KV tokens for eight agent requests and would measure queueing.

### If it runs out of memory

1. The session stops by itself and keeps the finished cells. Read the failing cell's `server.log`.
2. Rerun the same command with `--conservative-memory`. It applies to **every** policy, writes to `results/session-conservative`, and starts again from the smoke test. Never mix cells from the two profiles. Its budget clock is new, so set `--billed-min` to all the time billed so far.
3. If that fails too, stop and terminate the pod. Do not tune one policy on its own.

## Time and cost

```bash
adaptive-serving estimate --hourly-rate 0.59 \
  --config configs/smoke.yaml --config configs/baseline.yaml --config configs/reasoning.yaml
```

| Phase | Estimate | At $0.35/h | At $0.59/h |
|---|---|---|---|
| Setup: install, datasets, checks | 5-10 min | $0.06 | $0.10 |
| Model download, 17.2 GB | 5-15 min | $0.09 | $0.15 |
| Smoke test | 36-37 min | $0.22 | $0.36 |
| Baseline, 18 cells | 134-150 min | $0.88 | $1.48 |
| Reasoning supplement | 26-31 min | $0.18 | $0.31 |
| **Total** | **3.4-4.1 h** | **$1.42** | **$2.39** |

Costs use the upper end. Of the time from the smoke test on, about 78 minutes are 27 server starts (assumed 2 min vanilla, 2.7 static, 4 adaptive, graph capture included). The rates assume an A40-class card; the smoke test replaces them with measured ones. Pulling the image may add billed time.

Each cell gets a fresh server on purpose: the adaptive policy keeps learned state that a cache flush does not clear, and sharing servers only for the other two policies would treat them differently.

## Recovery

- **Interrupted, or a cell failed:** run the same command again. Finished cells are skipped if settings, data and GPU model match, and refused otherwise. The unfinished cell starts over.
- **Stop it early:** press Ctrl-C in `tmux`. The running server is stopped too.
- **Server did not start:** read `results/session/<experiment>/<cell>/server.log`.
- **Port 30000 is in use:** something else runs there. The script stops only servers it started itself and leaves this one to you.
- **Dataset checksum mismatch:** do not use `--update-manifest` on the pod. It means the prompts differ from the published ones.
