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
| Sampling | {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256} |
| Seed | 42 |
| Repository commit | 5042209a19195e9db1461532ab8312e80dacf6df |

## Throughput and acceptance

| workload | conc. | policy | repeat | tok/s | speedup | p50 latency speedup | AL macro | AL micro | verifies | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 1127.3 | - | - | - | - | - | 0.2 |
| chinese_chat | 1 | static | 0 | 2564.4 | 2.27 | 2.20 | 2.490 | 2.458 | 96 | 0.1 |
| chinese_chat | 1 | adaptive | 0 | 2568.4 | 2.28 | 2.19 | 2.490 | 2.458 | 96 | 0.1 |
| chinese_chat | 8 | vanilla | 0 | 2686.2 | - | - | - | - | - | 0.1 |
| chinese_chat | 8 | static | 0 | 5396.8 | 2.01 | 2.19 | 2.490 | 2.458 | 96 | 0.0 |
| chinese_chat | 8 | adaptive | 0 | 5355.0 | 1.99 | 2.15 | 2.490 | 2.458 | 96 | 0.0 |
| coding_agent | 1 | vanilla | 0 | 1169.2 | - | - | - | - | - | 0.3 |
| coding_agent | 1 | static | 0 | 2609.0 | 2.23 | 2.21 | 2.496 | 2.475 | 122 | 0.1 |
| coding_agent | 1 | adaptive | 0 | 2579.6 | 2.21 | 2.18 | 2.496 | 2.475 | 122 | 0.1 |
| coding_agent | 8 | vanilla | 0 | 3104.8 | - | - | - | - | - | 0.1 |
| coding_agent | 8 | static | 0 | 6432.8 | 2.07 | 1.96 | 2.496 | 2.475 | 122 | 0.0 |
| coding_agent | 8 | adaptive | 0 | 6950.5 | 2.24 | 2.03 | 2.496 | 2.475 | 122 | 0.0 |
| long_reasoning | 1 | vanilla | 0 | 1207.8 | - | - | - | - | - | 0.1 |
| long_reasoning | 1 | static | 0 | 3160.4 | 2.62 | 2.42 | 3.071 | 3.029 | 35 | 0.0 |
| long_reasoning | 1 | adaptive | 0 | 3087.1 | 2.56 | 2.35 | 3.071 | 3.029 | 35 | 0.0 |
| long_reasoning | 8 | vanilla | 0 | 2980.4 | - | - | - | - | - | 0.0 |
| long_reasoning | 8 | static | 0 | 7753.1 | 2.60 | 2.34 | 3.071 | 3.029 | 35 | 0.0 |
| long_reasoning | 8 | adaptive | 0 | 7937.2 | 2.66 | 2.41 | 3.071 | 3.029 | 35 | 0.0 |

Speedups are relative to the vanilla cell of the same workload, concurrency and repeat.
AL is output tokens per verify round, including the target's own token. For the
adaptive policy it also covers rounds run at zero draft steps.

## Latency

| workload | conc. | policy | repeat | E2E p50 s | E2E p95 s | E2E p99 s | TTFT p50 ms | TTFT p95 ms | TTFT p99 ms | TPOT p50 ms | TPOT p95 ms | TPOT p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 3.1* | 3.4* | 3.4* | 0.82* | 0.89* | 0.90* |
| chinese_chat | 1 | static | 0 | 0.02* | 0.02* | 0.02* | 2.6* | 2.8* | 2.9* | 0.33* | 0.39* | 0.40* |
| chinese_chat | 1 | adaptive | 0 | 0.02* | 0.02* | 0.02* | 2.5* | 2.9* | 2.9* | 0.33* | 0.40* | 0.42* |
| chinese_chat | 8 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.0* | 2.6* | 2.7* | 0.79* | 0.80* | 0.80* |
| chinese_chat | 8 | static | 0 | 0.01* | 0.02* | 0.02* | 2.3* | 3.4* | 3.5* | 0.33* | 0.39* | 0.40* |
| chinese_chat | 8 | adaptive | 0 | 0.02* | 0.02* | 0.02* | 1.8* | 2.2* | 2.2* | 0.34* | 0.40* | 0.41* |
| coding_agent | 1 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 2.9* | 3.5* | 3.6* | 0.79* | 0.81* | 0.82* |
| coding_agent | 1 | static | 0 | 0.01* | 0.02* | 0.02* | 2.2* | 2.6* | 2.6* | 0.33* | 0.37* | 0.37* |
| coding_agent | 1 | adaptive | 0 | 0.01* | 0.02* | 0.02* | 2.2* | 3.5* | 3.8* | 0.33* | 0.37* | 0.37* |
| coding_agent | 8 | vanilla | 0 | 0.03* | 0.04* | 0.04* | 1.6* | 2.1* | 2.2* | 0.77* | 0.82* | 0.82* |
| coding_agent | 8 | static | 0 | 0.01* | 0.02* | 0.02* | 2.2* | 3.8* | 3.8* | 0.37* | 0.42* | 0.42* |
| coding_agent | 8 | adaptive | 0 | 0.01* | 0.02* | 0.02* | 2.0* | 2.8* | 3.0* | 0.33* | 0.38* | 0.39* |
| long_reasoning | 1 | vanilla | 0 | 0.03* | 0.03* | 0.04* | 2.5* | 2.7* | 2.7* | 0.76* | 0.78* | 0.78* |
| long_reasoning | 1 | static | 0 | 0.01* | 0.01* | 0.01* | 1.8* | 1.8* | 1.8* | 0.24* | 0.35* | 0.36* |
| long_reasoning | 1 | adaptive | 0 | 0.01* | 0.01* | 0.01* | 1.9* | 2.3* | 2.3* | 0.24* | 0.35* | 0.36* |
| long_reasoning | 8 | vanilla | 0 | 0.03* | 0.03* | 0.03* | 2.3* | 2.3* | 2.3* | 0.77* | 0.77* | 0.77* |
| long_reasoning | 8 | static | 0 | 0.01* | 0.01* | 0.01* | 2.3* | 2.3* | 2.3* | 0.24* | 0.37* | 0.38* |
| long_reasoning | 8 | adaptive | 0 | 0.01* | 0.01* | 0.01* | 2.4* | 2.5* | 2.5* | 0.25* | 0.36* | 0.37* |

`*`: fewer than 5 samples lie beyond this percentile, so it is mostly
noise. Do not compare policies on it.

## Request accounting

| workload | conc. | policy | repeat | ok | failed | missing spec | input tok | cached tok | output tok | hit max tokens | output ratio | identical outputs | final steps | tier switches |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chinese_chat | 1 | vanilla | 0 | 6/6 | 0 | - | 96 | 0 | 236 | 0 | - | - | - | - |
| chinese_chat | 1 | static | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 | 1.000 | 1.00 | 3 | - |
| chinese_chat | 1 | adaptive | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 | 1.000 | 1.00 | 3 | 1 |
| chinese_chat | 8 | vanilla | 0 | 6/6 | 0 | - | 96 | 0 | 236 | 0 | - | - | - | - |
| chinese_chat | 8 | static | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 | 1.000 | 1.00 | 3 | - |
| chinese_chat | 8 | adaptive | 0 | 6/6 | 0 | 0 | 96 | 0 | 236 | 0 | 1.000 | 1.00 | 3 | 1 |
| coding_agent | 1 | vanilla | 0 | 8/8 | 0 | - | 1003 | 0 | 302 | 0 | - | - | - | - |
| coding_agent | 1 | static | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 | 1.000 | 1.00 | 3 | - |
| coding_agent | 1 | adaptive | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 | 1.000 | 1.00 | 3 | 1 |
| coding_agent | 8 | vanilla | 0 | 8/8 | 0 | - | 1003 | 0 | 302 | 0 | - | - | - | - |
| coding_agent | 8 | static | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 | 1.000 | 1.00 | 3 | - |
| coding_agent | 8 | adaptive | 0 | 8/8 | 0 | 0 | 1003 | 0 | 302 | 0 | 1.000 | 1.00 | 3 | 1 |
| long_reasoning | 1 | vanilla | 0 | 3/3 | 0 | - | 73 | 0 | 106 | 0 | - | - | - | - |
| long_reasoning | 1 | static | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 | 1.000 | 1.00 | 3 | - |
| long_reasoning | 1 | adaptive | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 | 1.000 | 1.00 | 3 | 1 |
| long_reasoning | 8 | vanilla | 0 | 3/3 | 0 | - | 73 | 0 | 106 | 0 | - | - | - | - |
| long_reasoning | 8 | static | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 | 1.000 | 1.00 | 3 | - |
| long_reasoning | 8 | adaptive | 0 | 3/3 | 0 | 0 | 73 | 0 | 106 | 0 | 1.000 | 1.00 | 3 | 1 |

`output ratio` and `identical outputs` compare with vanilla. Speedups are like for
like only while the ratio stays near 1. `tier switches` includes warmup.
