# What the metrics mean

Checked against SGLang v1.0.1 (`48602b70`) and SpecForge `d11d64be`. Paths are under `python/sglang/srt/` unless noted.

## Acceptance

| SGLang field | Meaning in v1.0.1 | Used here |
|---|---|---|
| `spec_verify_ct` | Verify rounds of the request, **including** rounds at zero draft steps (`batch_result_processor.py`, `_record_spec_verify`) | Yes |
| `spec_correct_drafts_histogram` | Rounds by number of accepted draft tokens | Yes |
| `spec_num_correct_drafts` | Accepted draft tokens, without the bonus token. Counted before the output is cut at EOS or the token limit | Through the histogram |
| `spec_accept_length` | `completion_tokens / spec_verify_ct` | Recomputed |
| `spec_accept_rate` | Accepted drafts / (`spec_verify_ct` x **configured** draft length) | **No.** Wrong once adaptive mode changes the length |
| `spec_target_only_ct` | Does not exist in v1.0.1; it is on SGLang main | Reported as unavailable |

[SGLang #60299](https://github.com/sgl-project/sglang/pull/60299) corrects the acceptance rate. It was still open on 2026-12-31 and is not in the pinned version.

- **Macro** acceptance length averages the requests; **micro** is all output tokens over all rounds. Both match SpecForge's own numbers, which a test checks. They include one token from prefill per request, a bias of about 1% at 100 rounds.
- **Drafts accepted** per round comes from the histogram and has no prefill or bonus token.
- **Zero-step rounds** look exactly like rounds whose drafts were all rejected. Adaptive acceptance is therefore a lower bound on how well the draft did when it was used. Judge adaptive mode by throughput and latency.
- **Missing metadata** (SGLang omits every field when no round ran) is counted apart from failures and never as zero. A one-token reply is neither.
- **Several turns:** each turn is one request with its own counters.

## Adaptive behavior

| Question | Evidence |
|---|---|
| Requested? | The cell's policy |
| Enabled? | `/server_info` reads `speculative_adaptive: true`, or the cell is rejected. SGLang falls back to static with only a warning |
| Which steps were prepared? | `Built adaptive runtime state steps=N` in the log, with time and memory. The starting step count gets no line |
| Did it switch? | `Switch adaptive runtime state` in the log, split into warmup and timed |
| Time spent at each step count, number of zero-step rounds | **Unavailable** without patching SGLang |

`/server_info` cannot answer the fourth question: its `speculative_num_steps` is the configured value (`scheduler_components/internal_state.py`). An earlier version of this report showed it as "final steps"; that column is gone.

Policy slots are chosen by the number of running requests. SGLang rounds that number up to a captured batch size only if `--cuda-graph-bs-decode` was passed, and we do not pass it. The `"8"` slot therefore applies only while all eight requests run; one to seven use the `"1"` slot. A finished request changes the slot, but the server only switches when the two slots hold different step counts. With SGLang's default thresholds both stay at 3 steps while 0.5 to 2.5 draft tokens per round are accepted; adaptive mode then equals static.

## Timing

- **TTFT:** first streamed event with at least one token. **TPOT:** (last token - first token) / (tokens - 1), undefined for one token. **Latency:** until the last token.
- **Throughput:** output tokens of successful requests over SpecForge's wall time for the timed phase. It includes the tail where fewer requests are left, so read it with the measured requests in flight.
- **Outside the timing:** server start, CUDA graph capture and SGLang's own warmup (`/health` answers 503 until they finish), and our warmup requests.
- **Prefix cache:** flushed between warmup and timing; a failed flush stops the cell. Agent samples share a system prompt and tools, so hits inside the timed phase are expected and reported.
- **Timeouts:** `request_timeout_seconds` limits the wait for the next streamed bytes, not the whole request. A timeout is a failed request, and a cell with failures gets no speedup.
- **Percentiles** with fewer than 5 samples beyond them are marked `*` and exploratory. That covers every P95 and P99 in the baseline.

## What kind of load this is

**Closed-loop replay of recorded prompts.** The client keeps up to N requests in flight and starts the next when one ends. Turns of one sample run in order, but each prompt is the *recorded* history, never the model's own earlier reply.

Agent prompts keep the tool schemas, tool calls, tool results and history. **No tool is executed**, so this measures serving speed on agent-shaped prompts, not agent ability.

The 256-token baseline measures the start of an answer. For long reasoning, use [`configs/reasoning.yaml`](../configs/reasoning.yaml): thinking on, 2,048 tokens, five samples, concurrency 1. Many replies will still be cut, so the report shows how many hit the limit and how many closed their thinking block. It uses Qwen's recommended sampling (0.6 / 0.95 / 20) because the model card warns against greedy decoding with thinking on. Policies then produce different texts: compare TPOT and acceptance, not total latency.
