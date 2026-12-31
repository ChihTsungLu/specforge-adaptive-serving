# SpecForge adaptive serving

Workload-aware draft distillation and adaptive speculative decoding with [SpecForge](https://github.com/sgl-project/SpecForge) and [SGLang](https://github.com/sgl-project/sglang).

[中文研究概述](docs/overview.zh-CN.md) · [Topic requirements](docs/requirements.md) · [Upstream analysis](docs/upstream-analysis.md) · [Metrics](docs/metrics.md) · [GPU runbook](docs/gpu-runbook.md) · [Model choice](docs/model-selection.md) · [Datasets](datasets/README.md) · [ModelScope plan](docs/modelscope.md)

> **Status: the first GPU baseline is done** ([report](reports/gpu-baseline-20261231/report.md), one A40, one run per cell). A general EAGLE-3 draft speeds up long reasoning by 1.5-1.7x and agent prompts by 1.2-1.5x, but slows Chinese chat slightly: its vocabulary holds almost no Chinese tokens. No specialized draft has been trained yet. The report in [`example-synthetic`](reports/example-synthetic/report.md) is made-up data.

An entry by team Decode Lab for the ModelScope AI Open Competition 2027, Topic 2.2. This is an independent project. It is not endorsed by the SGLang, SpecForge or ModelScope projects or their maintainers.

## Research questions

1. When does a draft model specialized for a workload improve **end-to-end** throughput and latency, and not only acceptance length?
2. How does the gain change with workload and concurrency?
3. Does an adaptive speculation policy tuned for a general draft need recalibration once the draft is specialized?

## Motivation

A draft model that agrees with its target more often should make decoding faster, but acceptance length is only part of the cost. Every round also pays for drafting and verification, and that price depends on batch size. SGLang's adaptive mode picks the draft length at runtime from observed acceptance, using fixed thresholds. A specialized draft shifts the acceptance those thresholds see, so a policy that suited the general draft may no longer be the right one.

## Status

| Part | State |
|---|---|
| Upstream analysis with pinned commits | Done |
| Three evaluation sets of 20 samples, rebuilt from pinned sources | Done |
| Benchmark runner, metrics, report | Done, tested against a mock server |
| GPU session script with smoke validation and budget check | Done, used for the first GPU run |
| Baseline with a general draft | [Done](reports/gpu-baseline-20261231/report.md), one run |
| Specialized draft training with SpecForge | Planned |
| Adaptive policy recalibration | Planned |

## Architecture

SpecForge does the scheduling, server flags and server lifecycle. This repository adds what it lacks.

```
configs/*.yaml ──> config.py ──> SpecForge BenchmarkConfig ──> build_server_args
                                                                     │
data/eval/*.jsonl ──> workload.py ──> SpecForge TaskRunner     ManagedServer (SGLang)
   (prepare.py)        task + tools         │                        │
                                        client.py <── streaming /generate
                                            │
                      results/<cell>/requests.jsonl ──> report.py ──> report.md, metrics.csv
```

| From SpecForge | Added here |
|---|---|
| Config schema, server flag builder | Experiment matrix, resumable cells |
| Managed server process | Check that SGLang really applied the requested policy |
| Request scheduling, warmup, cache flush | Streaming client: TTFT, TPOT, raw per-request records |
| Task registry | Task with tool schemas and bounded request points |

## Experiment matrix

[`configs/baseline.yaml`](configs/baseline.yaml): 3 workloads x concurrency 1 and 8 x 3 policies = 18 cells. Each has 20 samples, at most 256 output tokens, temperature 0 and seed 42.

| Policy | Setting |
|---|---|
| Vanilla | No draft model |
| Static | EAGLE-3, 3 steps, top-k 1, 4 draft tokens |
| Adaptive | The same start, then SGLang moves between [candidate steps](configs/adaptive_policy.json) |

Target: `Qwen/Qwen3-8B`. Draft: `AngelSlim/Qwen3-8B_eagle3`. Both are pinned; [why these](docs/model-selection.md). Static uses top-k 1 because adaptive mode supports nothing else.

### What is controlled

- **Server flags:** identical across policies except for the speculative ones. The attention backend and KV pool size are pinned, because SGLang's defaults can change when a draft is loaded.
- **State:** every cell gets a fresh server, so neither the prefix cache nor the adaptive policy's history carries over.
- **Prefix cache:** on, as in real serving, and flushed between warmup and timing. Later turns of one conversation can hit it, and cached tokens are reported.
- **Warmup:** the first samples of the workload, untimed. It also moves the adaptive policy off its starting point, as in a running service.
- **CUDA graphs:** on, captured up to the cell's concurrency. With 5 to 7 requests running, SGLang pads vanilla batches to 8 but captures every size for speculative ones.
- **Concurrency:** the report shows the requests really in flight, not only the setting.
- **Thinking mode:** off for all workloads. Thinking changes both the text and how well a draft predicts it, so mixing modes would confuse the comparison between workloads. [`configs/reasoning.yaml`](configs/reasoning.yaml) measures it separately: long reasoning, thinking on, 5 samples, up to 2,048 tokens, concurrency 1. Its results must not be compared with cells run with thinking off.
- **Output length:** requests may stop early. The report shows the output token ratio and the share of identical outputs against vanilla.

### Metrics

- **Failed** requests and requests with **missing speculative metrics** are counted separately. Neither counts as zero acceptance.
- **Macro** acceptance length averages requests; **micro** divides total tokens by total verify rounds.
- **Adaptive mode** is reported as enabled, prepared and really switching, each from server evidence. What SGLang v1.0.1 does not expose is marked unavailable. Definitions: [docs/metrics.md](docs/metrics.md).
- **TTFT** is the arrival time of the first streamed token. **TPOT** covers the tokens after it.
- Percentiles with fewer than 5 samples beyond them are marked `*`. With 20 to 60 requests per cell, that is every P95 and P99 of the baseline.

## Reproduce

Without a GPU (Python 3.11+, [uv](https://docs.astral.sh/uv/) recommended):

```bash
git clone https://github.com/ChihTsungLu/specforge-adaptive-serving
cd specforge-adaptive-serving
uv venv --python 3.12 && source .venv/bin/activate
scripts/install.sh
adaptive-serving prepare                                        # datasets, checksums verified
pytest
adaptive-serving run --config configs/baseline.yaml --mock      # fake server, no measurement
adaptive-serving report results/baseline-qwen3-8b-mock
```

With a GPU, follow the [runbook](docs/gpu-runbook.md). It needs one 48 GB card. The first run took 83 minutes.

## Data licensing

This repository contains no dataset samples, only [build code](src/adaptive_serving/prepare.py), [manifests](datasets/manifests) and hand-written [fixtures](datasets/fixtures).

| Workload | Source | License |
|---|---|---|
| Chinese chat | `OpenAssistant/oasst2` | Apache-2.0 |
| Coding agent | `nebius/SWE-rebench-openhands-trajectories` | CC-BY-4.0 |
| Long reasoning | `open-r1/OpenR1-Math-220k` | Apache-2.0 |

Details and caveats: [datasets/README.md](datasets/README.md). The code is under the [MIT license](LICENSE).

## Known limitations

- Results come from one run on one A40. Output text differs between policies, and accuracy has not been checked with sgl-eval.
- 20 samples and one repeat show large effects only. Set `repeats` higher before claiming small ones.
- "Long reasoning" means problems whose reference solutions are long. The 256-token baseline measures only the start of the answer, and even 2,048 tokens will cut many replies in the supplement.
- Agent requests replay recorded history. No tool is executed, so this is not agent execution.
- The topic asks for reproduction in "the same Spark environment". If that means DGX Spark, results from a rented x86 card do not carry over; see [requirements](docs/requirements.md).
- The Chinese set is small (32 eligible conversations) and mixes simplified and traditional text.
- The general draft's training data is not fully documented, so overlap with the evaluation sets cannot be ruled out.
- In SGLang v1.0.1, adaptive acceptance length also counts rounds that ran without drafting.
- Load is closed-loop. Arrival rates and bursts are not covered.

## Roadmap

1. ~~Run the smoke test, the baseline and the reasoning supplement on one GPU.~~ Done.
2. Sweep static step counts by workload and concurrency, to find what the best policy could gain.
3. Train workload-specialized drafts with SpecForge on the training split.
4. Repeat the matrix with the specialized drafts and the unchanged adaptive policy.
5. Recalibrate the policy, measure what that adds, and verify accuracy with sgl-eval.
6. Break rounds into draft, verify and extend time, if the results need explaining.

## Related upstream work

Pull requests to SGLang by this project's author. All are open and unmerged as of 2026-12-31, and nothing here depends on them.

- [#62662](https://github.com/sgl-project/sglang/pull/62662): adaptive speculative decoding with two-batch overlap
- [#62665](https://github.com/sgl-project/sglang/pull/62665): DFlash verify inputs with two-batch overlap (draft)
- [#62807](https://github.com/sgl-project/sglang/pull/62807): keep DP rank registration from blocking the prefill scheduler in PD disaggregation

By others: the [adaptive speculation roadmap](https://github.com/sgl-project/sglang/issues/23705) and the [throughput-aware policy](https://github.com/sgl-project/sglang/pull/28045), also open.
