# Model selection

Checked on 2026-12-31 from repository files and SGLang v1.0.1 source. The pair has since run in all three modes on an A40; see the [baseline report](../reports/baseline-2026-12-31/report.md).

| | Target | Draft |
|---|---|---|
| Repository | `Qwen/Qwen3-8B` | `AngelSlim/Qwen3-8B_eagle3` |
| Revision | `b968826d9c46dd6066d109eabc6255188de91218` | `9629dfce7a4a10564dd48d3e5485c3976095653c` |
| License | Apache-2.0 | Apache-2.0, stated in the repository's license file; the model card has no license tag |
| Size | 16.4 GB | 0.8 GB |

## Evidence of compatibility

- **Architecture:** the draft declares `LlamaForCausalLMEagle3`, which SGLang implements in `models/llama_eagle3.py`. Hidden size (4096) and vocabulary (151,936) match the target. The draft vocabulary is 32,000.
- **Weights:** all 13 tensors in the checkpoint map to parameters of that class. SGLang renames `midlayer.*` to `layers.0.*`, and `d2t` / `t2d` are the vocabulary maps. The draft has no embedding of its own and uses the target's. Tensor names and shapes were read from the file index without loading it.
- **File format:** the draft is a pickle-based `pytorch_model.bin`. SGLang loads it with `weights_only=True`.
- **Target support:** `models/qwen3.py` captures the three hidden states that EAGLE-3 needs.
- **Tokenizer and template:** the target's. The draft ships none.
- **Adaptive mode:** needs EAGLE or EAGLE3 with top-k 1, no attention DP and no two-batch overlap. This setup satisfies all of them.

## What is confirmed, and how

"Source" means read in the pinned SGLang v1.0.1 code or the model files. The GPU column is the first baseline run.

| Question | Finding | Source | GPU |
|---|---|---|---|
| Target and draft architectures | `Qwen3ForCausalLM` and `LlamaForCausalLMEagle3` have implementations | Yes | A40, 2026-12-31 |
| Vanilla, static and adaptive with this pair | No rule in v1.0.1 rejects any of them | Yes | A40, 2026-12-31 |
| Adaptive policy file | Parses. Its two slots equal SGLang's defaults for batch sizes 1 and 8 | Yes | A40, 2026-12-31 |
| Attention backend | `flashinfer` is pinned for all policies; adaptive mode requires no particular backend | Yes | A40, 2026-12-31 |
| CUDA graphs | Optional. Adaptive mode captures a set for each of 5 step counts (0, 1, 3, 5, 7), so it starts slower and uses more memory | Yes | A40, 2026-12-31 |
| Tokenizer | Only the target's is used; vocabulary sizes match | Yes | A40, 2026-12-31 |
| FlashInfer on A40 and RTX A6000 | Both are Ampere (SM 8.6), which FlashInfer 0.7.7 lists as supported | Package docs | A40 only |
| Container | `lmsysorg/sglang:v1.0.1`, CUDA 13.4, needs a CUDA 13 host driver (R580+) | Dockerfile | Yes, driver 595.112.13 |

The Dockerfile leaves FlashInfer's prebuilt kernels out by default, so the first server start may compile some and take longer. They are cached for later starts.

## Alternatives

| Draft | Why not the baseline |
|---|---|
| `Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh` | Trained on Chinese and English, Apache-2.0. Found after the baseline; [to be measured next](training-plan.md) |
| `RedHatAI/Qwen3-8B-speculator.eagle3` | Apache-2.0 and well documented, but stored in the Speculators EAGLE-3 format, for which v1.0.1 has no loader |
| `Tengyunw/qwen3_8b_eagle3` | Same tensors as the chosen draft, but its license header is misplaced in the card and Hugging Face shows none |
| `thoughtworks/Qwen3-8B-Eagle3` | Apache-2.0, but its config declares plain `LlamaForCausalLM` |
| `Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh` | Apache-2.0, trained on Chinese and English. Not general, but a good candidate for an early **specialized** comparison before we train our own |

## Open points

- The card does not say whether the draft was trained with thinking on or off.
- If the pair fails the smoke test, `AngelSlim/Qwen3-4B_eagle3` with `Qwen/Qwen3-4B` is the first fallback to verify. It has not been checked to the same depth.
