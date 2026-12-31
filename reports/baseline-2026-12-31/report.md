# First GPU baseline: Qwen3-8B with a general EAGLE-3 draft

Measured on 2026-12-31. One run per cell, 20 samples per workload (5 in the supplement). Thinking mode is off, except in the supplement. Statements marked as hypotheses have not been tested. Read differences of a few percent as noise unless the paired interval excludes 1.

| Setting | Value |
|---|---|
| GPU | NVIDIA A40 (46,068 MiB), driver 595.112.13, RunPod Secure Cloud, $0.59/h |
| Software | `lmsysorg/sglang:v1.0.1`, torch 2.15.0+cu134, FlashInfer 0.7.7 |
| Target | `Qwen/Qwen3-8B@b968826d9c46` |
| Draft | `AngelSlim/Qwen3-8B_eagle3@9629dfce7a4a` |
| Code | [`07d94b7`](https://github.com/ChihTsungLu/specforge-adaptive-serving/commit/07d94b7), SpecForge `d11d64be` |
| Completed | 6 smoke + 18 baseline + 3 supplement cells; 0 failed requests, 0 missing metrics |
| Time and cost | 83 minutes, $0.83 |
| Peak GPU memory | vanilla 32.7 GiB, static 34.4, adaptive 38.5 |

![Throughput](throughput.png)
![Acceptance length](acceptance.png)
![Latency](latency.png)

## Answers

**1. Which workload gains most?** Long reasoning: 1.71x throughput at concurrency 1 and 1.54x at 8. Coding agent gains 1.46x and 1.16x. Chinese chat gains nothing: static is 5% to 7% *slower* than vanilla.

**2. Which has the lowest acceptance?** Chinese chat, 1.15 tokens per round against about 2.0 and 2.1. 89% of its rounds accept no draft token.

Vocabulary is one cause. The draft can only propose 32,000 of the target's tokens, and that list holds 8 of the 25,557 with Chinese characters, so 66% of the Chinese output could never be drafted. It is not the only cause: a perfect draft with this list would reach 1.47, not 1.15. See the [vocabulary report](../vocabulary-coverage/report.md).

**3. Does adaptive beat static?** Only on Chinese chat, by 5% to 8% per token, and there it merely gets back to about vanilla speed (1.00x and 0.99x throughput). Elsewhere the two are the same within noise. SGLang's default thresholds keep 3 steps while roughly 0.5 to 2.5 draft tokens per round are accepted, and these workloads sit near 1.

**4. Does concurrency reduce the gain?** Yes, everywhere: 1.71x to 1.54x, 1.46x to 1.16x, 0.95x to 0.93x. Acceptance stays the same, so the loss comes from costlier rounds. The break-even acceptance length rises from about 1.2 to between 1.3 and 1.5. The setting of 8 kept about 6.3 requests in flight on average.

**5. Does higher acceptance mean lower latency?** In direction yes, in size no. Agent and reasoning have nearly equal acceptance (2.0 and 2.1), but at concurrency 8 the agent gains 1.25x in latency and reasoning 1.56x. Long prompts add prefill time that speculation cannot shorten, and replies are short.

**6. What to specialize first?** Chinese chat has the clearest problem: it is the only workload the draft slows down, and its vocabulary caps the possible gain at about 1.2x. A fix needs a new vocabulary as well as Chinese training data. A public Chinese draft already exists, so measuring it comes before training another ([plan](../../docs/training-plan.md)). *Hypothesis:* at an acceptance length of about 2.0 and the same round cost, Chinese chat would gain about 1.65x at concurrency 1.

**7. Which experiment separates prediction limits from runtime overhead?**
- *Prediction:* train two drafts on the same data that differ only in vocabulary. The gap between them is the vocabulary's share; what remains below the bound is prediction.
- *Overhead:* sweep static steps 1, 2, 3 and 5 at concurrency 1 and 8. Round time against steps separates the fixed cost from the cost per drafted token. SGLang's `SGLANG_SIMULATE_ACC_LEN` may then show the speed at a chosen acceptance; not tried yet.

## Adaptive behavior

- **Chinese, concurrency 8:** 166 switches in 33 requests, mostly between 0 and 1. The policy probes a positive step count again after each zero-step interval, so it never settles.
- **Chinese, concurrency 1:** 26 switches between 1 and 3. The default list for small batches has no 0, so speculation cannot turn itself off.
- **Hypothesis for recalibration:** allow 0 for small batches and probe less often after repeated failures.
- The number of zero-step rounds is unavailable in SGLang v1.0.1.

## Thinking-mode supplement

Static 1.67x, adaptive 1.71x, acceptance 2.03 and 2.08: close to the 256-token result with thinking off. All 15 replies opened a think block and **none finished it within 2,048 tokens**, so this covers sustained reasoning text but no final answers. With 5 samples and random sampling, the difference between static and adaptive is not established.

## Do the policies produce the same text?

Not word for word, and this run does not show that accuracy is preserved. That needs sgl-eval.

| Same reply, greedy | Chinese | Agent | Reasoning |
|---|---|---|---|
| **Control:** vanilla at concurrency 1 vs 8 | 5/33 | 53/60 | 5/20 |
| Vanilla vs static, concurrency 1 | 5/33 | 45/60 | 5/20 |
| Vanilla vs static, concurrency 8 | 6/33 | 47/60 | 8/20 |

For Chinese and reasoning, two runs *without* speculation differ just as often, which fits floating-point differences between batch shapes. The agent differs somewhat more often with speculation than the control does; that is not explained.

The session script ended with NO-GO because its original limit on identical text ignored this effect. All cells had finished. The limit is now on how early replies part, and all 27 cells pass.

## Audit

Every published figure was recomputed from the raw request records with separate code: throughput, median latency, TTFT, TPOT, acceptance length, failures and truncation, over 27 cells and 837 requests. All match. Switch counts match the server logs, except for one switch (166 or 167) in the Chinese cell at concurrency 8, because log times are in whole seconds. The cost is the change in account balance.

## Limitations

- No specialized draft and no sgl-eval result exist yet.

- One run per cell, one GPU, one draft. Order effects are not controlled.
- 20 samples: every P95 and P99 is exploratory and left out here.
- The A40 sometimes reached its 300 W limit and lowered its clock, mostly in the agent cells.
- 79% of vanilla Chinese replies and all reasoning replies were cut at 256 tokens.
- Agent prompts are replayed; no tool runs.
- If the competition's "Spark environment" is a different machine, speedups have to be measured there again.

## Reproduce

Follow the [runbook](../../docs/gpu-runbook.md) at commit `07d94b7`, then:

```bash
pip install matplotlib
python scripts/analyze.py <out dir> results/session/baseline results/session/reasoning
```

Raw requests, replies and server logs are kept privately.

# Tables

### baseline-qwen3-8b

| workload | conc. | policy | tok/s | vs vanilla | p50 latency s | p50 TTFT ms | p50 TPOT ms | AL macro / micro | drafts/round | failed | truncated | switches (timed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chinese chat | 1 | vanilla | 34.5 | - | 7.40 | 47 | 28.8 | - | - | 0/33 | 26/33 | - |
| Chinese chat | 1 | static | 32.8 | 0.95x | 7.73 | 63 | 30.6 | 1.15 / 1.15 | 0.15 | 0/33 | 24/33 | - |
| Chinese chat | 1 | adaptive | 34.4 | 1.00x | 7.36 | 64 | 29.1 | 1.13 / 1.13 | 0.12 | 0/33 | 24/33 | 26 |
| Chinese chat | 8 | vanilla | 197.2 | - | 7.73 | 97 | 30.2 | - | - | 0/33 | 25/33 | - |
| Chinese chat | 8 | static | 184.1 | 0.93x | 8.48 | 111 | 34.2 | 1.15 / 1.15 | 0.15 | 0/33 | 25/33 | - |
| Chinese chat | 8 | adaptive | 196.1 | 0.99x | 8.01 | 104 | 31.6 | 1.08 / 1.08 | 0.07 | 0/33 | 24/33 | 166 |
| Coding agent | 1 | vanilla | 27.6 | - | 1.86 | 330 | 31.0 | - | - | 0/60 | 5/60 | - |
| Coding agent | 1 | static | 40.2 | 1.46x | 1.24 | 353 | 18.1 | 2.11 / 2.00 | 0.98 | 0/60 | 4/60 | - |
| Coding agent | 1 | adaptive | 40.1 | 1.45x | 1.25 | 346 | 18.4 | 2.09 / 1.98 | 0.96 | 0/60 | 4/60 | 12 |
| Coding agent | 8 | vanilla | 85.4 | - | 4.15 | 591 | 61.1 | - | - | 0/60 | 3/60 | - |
| Coding agent | 8 | static | 99.0 | 1.16x | 3.27 | 650 | 48.3 | 2.11 / 1.99 | 0.97 | 0/60 | 4/60 | - |
| Coding agent | 8 | adaptive | 98.4 | 1.15x | 3.63 | 623 | 48.2 | 2.10 / 1.99 | 0.96 | 0/60 | 2/60 | 2 |
| Long reasoning | 1 | vanilla | 34.5 | - | 7.41 | 49 | 28.9 | - | - | 0/20 | 20/20 | - |
| Long reasoning | 1 | static | 59.1 | 1.71x | 4.41 | 75 | 17.0 | 2.10 / 2.09 | 1.09 | 0/20 | 20/20 | - |
| Long reasoning | 1 | adaptive | 58.7 | 1.70x | 4.42 | 76 | 17.0 | 2.10 / 2.08 | 1.08 | 0/20 | 20/20 | 10 |
| Long reasoning | 8 | vanilla | 221.3 | - | 7.75 | 156 | 29.7 | - | - | 0/20 | 20/20 | - |
| Long reasoning | 8 | static | 340.2 | 1.54x | 5.09 | 132 | 19.3 | 2.09 / 2.08 | 1.07 | 0/20 | 20/20 | - |
| Long reasoning | 8 | adaptive | 341.4 | 1.54x | 5.07 | 129 | 19.2 | 2.09 / 2.08 | 1.07 | 0/20 | 20/20 | 0 |

Paired per-request speedups, geometric mean [95% bootstrap interval]; above 1 is faster:

| workload | conc. | policy | TPOT vs vanilla | latency vs vanilla | TPOT vs static | latency vs static |
|---|---|---|---|---|---|---|
| Chinese chat | 1 | static | 0.95 [0.93, 0.97] | 0.99 [0.94, 1.06] | - | - |
| Chinese chat | 1 | adaptive | 1.00 [0.98, 1.02] | 1.04 [0.99, 1.12] | 1.05 [1.04, 1.07] | 1.05 [1.04, 1.07] |
| Chinese chat | 8 | static | 0.89 [0.86, 0.91] | 0.90 [0.84, 0.96] | - | - |
| Chinese chat | 8 | adaptive | 0.96 [0.94, 0.97] | 0.95 [0.90, 1.00] | 1.08 [1.06, 1.10] | 1.06 [1.04, 1.09] |
| Coding agent | 1 | static | 1.70 [1.65, 1.76] | 1.53 [1.47, 1.59] | - | - |
| Coding agent | 1 | adaptive | 1.69 [1.64, 1.75] | 1.53 [1.47, 1.59] | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] |
| Coding agent | 8 | static | 1.38 [1.23, 1.56] | 1.25 [1.18, 1.32] | - | - |
| Coding agent | 8 | adaptive | 1.33 [1.20, 1.48] | 1.23 [1.19, 1.28] | 0.96 [0.90, 1.02] | 0.98 [0.95, 1.02] |
| Long reasoning | 1 | static | 1.73 [1.67, 1.80] | 1.72 [1.66, 1.78] | - | - |
| Long reasoning | 1 | adaptive | 1.72 [1.66, 1.78] | 1.71 [1.65, 1.77] | 0.99 [0.99, 1.00] | 0.99 [0.99, 1.00] |
| Long reasoning | 8 | static | 1.58 [1.52, 1.65] | 1.56 [1.51, 1.63] | - | - |
| Long reasoning | 8 | adaptive | 1.59 [1.53, 1.65] | 1.57 [1.51, 1.64] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

Cost of a verify round, and the acceptance length that pays for it:

| workload | conc. | policy | ms / round | vanilla ms / token | break-even AL | measured AL |
|---|---|---|---|---|---|---|
| Chinese chat | 1 | static | 34.9 | 28.9 | 1.21 | 1.15 |
| Chinese chat | 1 | adaptive | 32.4 | 28.9 | 1.12 | 1.13 |
| Chinese chat | 8 | static | 38.8 | 30.2 | 1.29 | 1.15 |
| Chinese chat | 8 | adaptive | 33.8 | 30.2 | 1.12 | 1.08 |
| Coding agent | 1 | static | 37.4 | 31.1 | 1.20 | 2.00 |
| Coding agent | 1 | adaptive | 37.4 | 31.1 | 1.20 | 1.98 |
| Coding agent | 8 | static | 94.2 | 61.9 | 1.52 | 1.99 |
| Coding agent | 8 | adaptive | 95.6 | 61.9 | 1.54 | 1.99 |
| Long reasoning | 1 | static | 34.8 | 28.9 | 1.21 | 2.09 |
| Long reasoning | 1 | adaptive | 34.9 | 28.9 | 1.21 | 2.08 |
| Long reasoning | 8 | static | 39.0 | 29.7 | 1.31 | 2.08 |
| Long reasoning | 8 | adaptive | 38.9 | 29.7 | 1.31 | 2.08 |

### reasoning-qwen3-8b

| workload | conc. | policy | tok/s | vs vanilla | p50 latency s | p50 TTFT ms | p50 TPOT ms | AL macro / micro | drafts/round | failed | truncated | switches (timed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Long reasoning | 1 | vanilla | 34.2 | - | 59.84 | 56 | 29.2 | - | - | 0/5 | 5/5 | - |
| Long reasoning | 1 | static | 57.1 | 1.67x | 35.83 | 63 | 17.5 | 2.04 / 2.03 | 1.03 | 0/5 | 5/5 | - |
| Long reasoning | 1 | adaptive | 58.5 | 1.71x | 35.17 | 61 | 17.2 | 2.09 / 2.08 | 1.08 | 0/5 | 5/5 | 24 |

Paired per-request speedups, geometric mean [95% bootstrap interval]; above 1 is faster:

| workload | conc. | policy | TPOT vs vanilla | latency vs vanilla | TPOT vs static | latency vs static |
|---|---|---|---|---|---|---|
| Long reasoning | 1 | static | 1.67 [1.56, 1.78] | 1.67 [1.56, 1.78] | - | - |
| Long reasoning | 1 | adaptive | 1.72 [1.57, 1.85] | 1.72 [1.57, 1.84] | 1.03 [1.00, 1.07] | 1.03 [1.00, 1.07] |

Cost of a verify round, and the acceptance length that pays for it:

| workload | conc. | policy | ms / round | vanilla ms / token | break-even AL | measured AL |
|---|---|---|---|---|---|---|
| Long reasoning | 1 | static | 35.5 | 29.2 | 1.21 | 2.03 |
| Long reasoning | 1 | adaptive | 35.4 | 29.2 | 1.21 | 2.08 |
