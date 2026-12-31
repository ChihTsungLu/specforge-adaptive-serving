# Upstream analysis: SpecForge and SGLang benchmarking

Inspected on 2026-12-31, by reading source and pull requests. Nothing here was run on a GPU.

| Repository | Ref | Commit |
|---|---|---|
| SpecForge | `main` | [`d11d64be`](https://github.com/sgl-project/SpecForge/commit/d11d64becb30b821a40370a997ae00f0f980a477) |
| SGLang | `main` | [`b57aaa8a`](https://github.com/sgl-project/sglang/commit/b57aaa8a164e55cb1c982896d6b3d7ac356f7f20) |
| SGLang | `v1.0.1`, the release we pin | [`48602b70`](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a) |

## Status of the pull requests and issue we were asked to check

| Item | Status | Base | What it means here |
|---|---|---|---|
| [SpecForge #763](https://github.com/sgl-project/SpecForge/pull/763) online-live training from production traffic | Open, last updated 2026-08-11 | `main` | Not on main. It layers on `patches/sglang/v0.5.14`, and main no longer has `patches/sglang`; capture moved to `plugins/sglang-spec-capture`. It would need a rework, so we do not plan on it. |
| [SpecForge #798](https://github.com/sgl-project/SpecForge/pull/798) DeepSeek-V4-Flash DSpark training | Merged 2026-09-08 into `kan/pr1-infra` | `kan/pr1-infra` | Its merge commit `fcec8af1` **is** an ancestor of main, through [#797](https://github.com/sgl-project/SpecForge/pull/797). Unrelated to Qwen3-8B. |
| [SpecForge #801](https://github.com/sgl-project/SpecForge/pull/801) drafter eval tooling | Open **draft**, last updated 2026-09-02 | `kan/pr4-dspark-v4-official` | Not on main. Its base belongs to [#800](https://github.com/sgl-project/SpecForge/pull/800), which was closed without merging. GitHub's "mergeable" refers to that base, not to main. See section 7. |
| [SGLang #23705](https://github.com/sgl-project/sglang/issues/23705) adaptive speculation roadmap | Open, updated 2026-12-26 | - | EAGLE/EAGLE3, step 0 and batch-size-aware switching are done. TBO, attention DP, top-k > 1 and the throughput-aware policy are not. |
| [SGLang #28045](https://github.com/sgl-project/sglang/pull/28045) throughput-aware policy | Open, updated 2026-12-02 | `main` | Not in v1.0.1 or main. `--speculative-adaptive-strategy` does not exist yet, so we do not use it. |

## 1. Benchmark architecture

`specforge benchmark` ([`cli.py#L442`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/cli.py#L442)) builds one validated config and runs every matrix entry against every task:

```
BenchmarkConfig ─ matrix entry ─> build_server_args ─> ManagedServer (sglang.launch_server)
                └ TaskConfig ───> TASKS registry ───> Sample ─> TaskRunner ─> SGLangClient
                                                               TaskMetrics ─> BenchmarkReport (JSON)
```

- [`config.py`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/config.py): strict pydantic models. `server.args` and `matrix[].args` pass SGLang flags through unchanged.
- [`server.py`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/server.py#L78): `ManagedServer` owns the process group, checks that its own process holds the port, and cleans up on SIGTERM.
- [`tasks/base.py`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/tasks/base.py): task contract and registry. External tasks load through `plugins`.

This shape dates from [#873](https://github.com/sgl-project/SpecForge/pull/873) and [#1281](https://github.com/sgl-project/SpecForge/pull/1281), both merged on 2026-12-01.

## 2. Request execution and metric collection

[`TaskRunner.run`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/runner.py#L92) sends one concurrency-sized warmup batch (the first samples of the same task), flushes the prefix cache, then times all samples in a thread pool.

- The pool runs *samples*. Requests of one conversation stay sequential.
- [`SGLangClient.generate`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/client.py#L168) is a blocking, non-streaming `/generate` call. It keeps text, `completion_tokens`, `spec_verify_ct` and `spec_accept_length`, and drops the rest of `meta_info`.
- [`flush_cache`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/client.py#L154) prints a warning and continues when the flush fails, which leaves warmup prompts cached.
- A `requests` error fails the whole sample. All of its requests, including completed turns, are left out of the totals.

## 3. Macro and micro acceptance length

From [`_aggregate`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/runner.py#L200), with `L_i` output tokens and `R_i` verify rounds of request `i`:

- **macro** = mean of `L_i / R_i`: every request counts the same.
- **micro** = `sum(L_i) / sum(R_i)`: every verify round counts the same, so long or badly drafted requests weigh more. This is the one tied to throughput.

Requests with zero verify rounds are skipped, not counted as zero.

What SGLang puts in those numbers ([`populate_spec_info`, v1.0.1](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/speculative/spec_decoding_metrics.py#L24)):

- `spec_accept_length = completion_tokens / verify_ct`. It includes the target's own token per round, and the first token, which comes from prefill.
- A request without a verify round gets **no** `spec_*` keys at all.
- Under adaptive mode in v1.0.1, a round at step 0 still increments `verify_ct`. Acceptance length then mixes speculative and target-only rounds. SGLang main counts the latter separately (`spec_target_only_ct`).
- `spec_accept_rate` divides by `verify_ct * (num_draft_tokens - 1)`, using one global draft length. That is wrong when the adaptive policy changed tiers mid-request. We do not report it; the fix is open in [#60299](https://github.com/sgl-project/sglang/pull/60299).

## 4. JSONL and multi-turn support

[`tasks/jsonl.py`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/tasks/jsonl.py) reads `messages`, `conversations`, `turns`, `prompt`, `question` or `text` rows, in OpenAI or ShareGPT form.

- `recorded` history replays the dataset's own prefix before **every** assistant turn. `live` feeds the model's replies back through `/v1/chat/completions`. `auto` picks one per row.
- `tool_calls` are normalized (string arguments become objects) and tool messages are kept.
- Tool **schemas** are not supported: no `tools` field is read, and [`PromptRenderer`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/client.py#L32) never passes `tools` to the template.
- There is no way to limit how many turns of a long trajectory are sent.

## 5. Speculative configuration matrix

[`SpeculativeConfig`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/config.py#L197) covers a target-only baseline, EAGLE/EAGLE3 (`steps`, `topk`, `draft_tokens`) and DFlash/DSpark (`block_size` or `draft_tokens`), each with its own draft, batch size and extra flags.

Adaptive mode has no field of its own but works through `args: [--speculative-adaptive, ...]`. Nothing checks that SGLang accepted it, and SGLang [falls back to static with a log warning](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/arg_groups/speculative_hook.py) when the setup is unsupported.

`batch_size` sets client concurrency, `--max-running-requests` and `--cuda-graph-max-bs-decode` together.

## 6. Latency and throughput metrics

[`TaskMetrics`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/benchmarks/report.py#L21) has output tokens per second and `latency_seconds`. The latter is the **wall time of the whole timed phase**, not a request latency. There is no TTFT, TPOT, per-request latency or percentile, and no per-request data in the report.

## 7. Current main compared with PR #801

#801 was written before the December refactor. Two of the files it changes, `specforge/benchmarks/sglang.py` and `benchmarks/benchmarker/`, no longer exist on main, so it cannot be rebased mechanically.

| #801 adds | On main today |
|---|---|
| `AIME25Benchmarker` | Missing. `tasks/aime.py` loads AIME 2024 only. |
| `benchmark --chat-template <registry name>` | Missing. The renderer uses the tokenizer's template only. |
| `scripts/bench_accept_jsonl.py` | Mostly covered by the `jsonl` task, which also has macro and micro acceptance, multi-turn and warmup. |
| ... raw, already rendered prompts | Missing. `jsonl` treats `text` as a user turn and applies the chat template to it. |
| ... seeded shuffle, prompt length cap | Missing. `jsonl` takes the first `num_samples` rows. |
| `scripts/analyze_tune_run.py` | Missing. It concerns training logs, not serving. |

We depend on nothing from #801.

## 8. What is missing for our research

| Need | Where this repository adds it |
|---|---|
| Streaming TTFT, TPOT, request latency percentiles | `client.py`, `report.py` |
| Raw per-request records | `client.py` |
| Tool schemas and bounded request points for agent trajectories | `workload.py` |
| Missing telemetry reported apart from failures | `report.py` |
| Proof that adaptive mode is really on | `runner.check_server` |
| Speedup only between cells with the same successful requests | `report.compare` |
| Pinned datasets with checksums | `prepare.py`, `datasets/manifests/` |

## 9. SGLang tools worth reusing

- [`python/sglang/benchmark/`](https://github.com/sgl-project/sglang/tree/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/benchmark) (`bench_serving`): mature streaming client with TTFT, TPOT, ITL and request-rate control. It includes `custom`, `openai`, `agentic_trace` and `speed_bench` datasets. Best choice for later open-loop load tests. Not used for the baseline because its accept length comes from `/server_info`, which also counts warmup and earlier runs ([#46960](https://github.com/sgl-project/sglang/pull/46960), open).
- [`scripts/playground/bench_speculative.py`](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/scripts/playground/bench_speculative.py): sweeps static steps, top-k and draft tokens by batch size. Useful to derive per-batch-size `candidate_steps` when recalibrating the adaptive policy.
- `/server_info`: resolved arguments and KV capacity. Used here. Its `speculative_num_steps` is the **configured** value in v1.0.1, not the active one; see [metrics.md](metrics.md#adaptive-behavior).
- `sglang:spec_num_steps` Prometheus gauge: active tier over time, for a later phase.

## 10. Possible upstream contributions

Checked against open pull requests on 2026-12-31. Nothing has been opened.

| Idea | Overlap found |
|---|---|
| SpecForge: streaming TTFT, TPOT and percentiles in `specforge benchmark` | None found. Touches files that [#1391](https://github.com/sgl-project/SpecForge/pull/1391) (remove scoring) and [#1370](https://github.com/sgl-project/SpecForge/pull/1370) (plot matching) also change, so wait for those. |
| SpecForge: `tools` in `jsonl` rows, passed to the chat template | None found for benchmarks. [#1430](https://github.com/sgl-project/SpecForge/pull/1430) covers training data. |
| SpecForge: fail, or mark the run, when the post-warmup flush fails | None found. Small. |
| SpecForge: optional per-request records in the report | None found. |
| SpecForge: AIME 2025 task on the current registry | #801, stale draft. Ask its author first. |
| SGLang: correct accept rate under adaptive mode | **Already open:** #60299. |
| SGLang: per-run accept length in `bench_serving` | **Already open:** #46960. |
| SGLang: throughput-aware policy | **Already open:** #28045. Measurements from this project could help its review. |
