# baseline-qwen3-8b

> **SYNTHETIC DATA.** Produced by the bundled mock server to show the report
> format. No model or GPU was involved; no number below is a measurement.

| Setting | Value |
|---|---|
| Target | `Qwen/Qwen3-8B@b968826d9c46` |
| Draft | `AngelSlim/Qwen3-8B_eagle3@9629dfce7a4a` |
| SGLang | mock |
| GPU | none |
| Thinking mode | off |
| Sampling | {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": 256} |
| Seed | 42 |
| Repository commit | a8008947a30751cf830b5219c4699366b0b2608e |

## Throughput and acceptance

| workload | conc. | policy | repeat | tok/s | speedup | p50 latency speedup | AL macro | AL micro | drafts accepted | verifies | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 1215.3 | - | - | - | - | - | - | 0.2 |
| chinese_chat | 1 | static | 0 | 2654.8 | 2.18 | 2.07 | 2.490 | 2.458 | 1.396 | 96 | 0.1 |
| chinese_chat | 1 | adaptive | 0 | 2615.7 | 2.15 | 2.05 | 2.490 | 2.458 | 1.396 | 96 | 0.1 |
| chinese_chat | 8 | vanilla | 0 | 2737.4 | - | - | - | - | - | - | 0.1 |
| chinese_chat | 8 | static | 0 | 5254.2 | 1.92 | 2.05 | 2.490 | 2.458 | 1.396 | 96 | 0.0 |
| chinese_chat | 8 | adaptive | 0 | 5472.3 | 2.00 | 2.16 | 2.490 | 2.458 | 1.396 | 96 | 0.0 |
| coding_agent | 1 | vanilla | 0 | 1194.3 | - | - | - | - | - | - | 0.3 |
| coding_agent | 1 | static | 0 | 2467.9 | 2.07 | 2.07 | 2.496 | 2.475 | 1.410 | 122 | 0.1 |
| coding_agent | 1 | adaptive | 0 | 2539.4 | 2.13 | 2.08 | 2.496 | 2.475 | 1.410 | 122 | 0.1 |
| coding_agent | 8 | vanilla | 0 | 3071.3 | - | - | - | - | - | - | 0.1 |
| coding_agent | 8 | static | 0 | 6374.8 | 2.08 | 1.98 | 2.496 | 2.475 | 1.410 | 122 | 0.0 |
| coding_agent | 8 | adaptive | 0 | 6912.1 | 2.25 | 2.07 | 2.496 | 2.475 | 1.410 | 122 | 0.0 |
| long_reasoning | 1 | vanilla | 0 | 1114.9 | - | - | - | - | - | - | 0.1 |
| long_reasoning | 1 | static | 0 | 3147.7 | 2.82 | 2.72 | 3.071 | 3.029 | 1.943 | 35 | 0.0 |
| long_reasoning | 1 | adaptive | 0 | 3189.8 | 2.86 | 2.74 | 3.071 | 3.029 | 1.943 | 35 | 0.0 |
| long_reasoning | 8 | vanilla | 0 | 2901.8 | - | - | - | - | - | - | 0.0 |
| long_reasoning | 8 | static | 0 | 7615.0 | 2.62 | 2.38 | 3.071 | 3.029 | 1.943 | 35 | 0.0 |
| long_reasoning | 8 | adaptive | 0 | 7808.8 | 2.69 | 2.46 | 3.071 | 3.029 | 1.943 | 35 | 0.0 |

Speedups are relative to the vanilla cell of the same workload, concurrency and repeat.
AL is output tokens per verify round, including the target's own token and the first
token from prefill. `drafts accepted` is draft tokens per round, without either. For the
adaptive policy both also cover rounds run at zero draft steps. SGLang's own acceptance
rate is not reported: v1.0.1 divides by the configured draft length, not the active one.

## Latency

| workload | conc. | policy | repeat | E2E p50 s | E2E p95 s | E2E p99 s | TTFT p50 ms | TTFT p95 ms | TTFT p99 ms | TPOT p50 ms | TPOT p95 ms | TPOT p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.5* | 2.6* | 2.6* | 0.78* | 0.80* | 0.80* |
| chinese_chat | 1 | static | 0 | 0.02* | 0.02* | 0.02* | 1.9* | 2.5* | 2.5* | 0.33* | 0.39* | 0.40* |
| chinese_chat | 1 | adaptive | 0 | 0.02* | 0.02* | 0.02* | 2.3* | 2.6* | 2.6* | 0.33* | 0.38* | 0.40* |
| chinese_chat | 8 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.0* | 2.5* | 2.5* | 0.78* | 0.79* | 0.79* |
| chinese_chat | 8 | static | 0 | 0.02* | 0.02* | 0.02* | 2.5* | 3.1* | 3.2* | 0.34* | 0.39* | 0.41* |
| chinese_chat | 8 | adaptive | 0 | 0.02* | 0.02* | 0.02* | 2.1* | 3.1* | 3.1* | 0.33* | 0.39* | 0.40* |
| coding_agent | 1 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.6* | 2.7* | 2.7* | 0.78* | 0.79* | 0.79* |
| coding_agent | 1 | static | 0 | 0.01* | 0.02* | 0.02* | 2.6* | 3.6* | 3.9* | 0.33* | 0.38* | 0.39* |
| coding_agent | 1 | adaptive | 0 | 0.01* | 0.02* | 0.02* | 2.5* | 3.0* | 3.1* | 0.33* | 0.36* | 0.37* |
| coding_agent | 8 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.0* | 3.1* | 3.2* | 0.77* | 0.78* | 0.79* |
| coding_agent | 8 | static | 0 | 0.02* | 0.02* | 0.02* | 2.6* | 4.1* | 4.2* | 0.37* | 0.40* | 0.41* |
| coding_agent | 8 | adaptive | 0 | 0.01* | 0.02* | 0.02* | 1.9* | 2.7* | 2.8* | 0.33* | 0.37* | 0.38* |
| long_reasoning | 1 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.3* | 2.5* | 2.5* | 0.80* | 0.99* | 1.00* |
| long_reasoning | 1 | static | 0 | 0.01* | 0.01* | 0.01* | 1.8* | 1.9* | 2.0* | 0.24* | 0.35* | 0.36* |
| long_reasoning | 1 | adaptive | 0 | 0.01* | 0.01* | 0.01* | 1.7* | 1.8* | 1.8* | 0.24* | 0.35* | 0.36* |
| long_reasoning | 8 | vanilla | 0 | 0.03* | 0.03* | 0.04* | 2.6* | 2.9* | 3.0* | 0.79* | 0.80* | 0.80* |
| long_reasoning | 8 | static | 0 | 0.01* | 0.01* | 0.01* | 3.1* | 3.4* | 3.4* | 0.24* | 0.35* | 0.36* |
| long_reasoning | 8 | adaptive | 0 | 0.01* | 0.01* | 0.01* | 2.5* | 2.7* | 2.8* | 0.24* | 0.36* | 0.37* |

`*`: fewer than 5 samples lie beyond this percentile, so it is mostly
noise. It is exploratory; do not compare policies on it.

## Request accounting

| workload | conc. | policy | repeat | ok | failed | missing spec | input tok | cached tok | output tok | hit max tokens | output length p50 / max | think closed / opened | in flight peak / mean | output ratio | identical outputs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 6/6 | 0 | - | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 1 / 1.0 | - | - |
| chinese_chat | 1 | static | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| chinese_chat | 1 | adaptive | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| chinese_chat | 8 | vanilla | 0 | 6/6 | 0 | - | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 3 / 2.2 | - | - |
| chinese_chat | 8 | static | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 3 / 2.1 | 1.000 | 1.00 |
| chinese_chat | 8 | adaptive | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 (0%) | 40 / 52 | 0/0 | 3 / 2.1 | 1.000 | 1.00 |
| coding_agent | 1 | vanilla | 0 | 8/8 | 0 | - | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 1 / 1.0 | - | - |
| coding_agent | 1 | static | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| coding_agent | 1 | adaptive | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| coding_agent | 8 | vanilla | 0 | 8/8 | 0 | - | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 3 / 2.5 | - | - |
| coding_agent | 8 | static | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 3 / 2.7 | 1.000 | 1.00 |
| coding_agent | 8 | adaptive | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 (0%) | 36 / 49 | 0/0 | 3 / 2.6 | 1.000 | 1.00 |
| long_reasoning | 1 | vanilla | 0 | 3/3 | 0 | - | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 1 / 1.0 | - | - |
| long_reasoning | 1 | static | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| long_reasoning | 1 | adaptive | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 1 / 1.0 | 1.000 | 1.00 |
| long_reasoning | 8 | vanilla | 0 | 3/3 | 0 | - | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 3 / 2.5 | - | - |
| long_reasoning | 8 | static | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 3 / 2.7 | 1.000 | 1.00 |
| long_reasoning | 8 | adaptive | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 (0%) | 34 / 43 | 0/0 | 3 / 2.7 | 1.000 | 1.00 |

`output ratio` and `identical outputs` compare with vanilla. Speedups are like for
like only while the ratio stays near 1. With sampling (temperature above 0) different
outputs are expected. A reply that hit max tokens is an answer cut short.

## Adaptive behavior

| workload | conc. | policy | repeat | enabled | extra states built (steps) | switched while timed | runtime switches, warmup / timed | policy updates, warmup / timed | steps used while timed | target-only rounds |
|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |
| chinese_chat | 8 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |
| coding_agent | 1 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |
| coding_agent | 8 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |
| long_reasoning | 1 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |
| long_reasoning | 8 | adaptive | 0 | yes | 0, 1, 5, 7 | yes | 1 / 1 | 1 / 1 | 1, 3 | unavailable |

Read from the server log. A runtime switch is the server changing its step count; a
policy update is one batch-size slot changing its decision. SGLang v1.0.1 does not count
target-only (zero-step) rounds, so their number is unknown, not zero.
