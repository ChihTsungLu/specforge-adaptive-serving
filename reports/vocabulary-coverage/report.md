# Draft vocabulary coverage

CPU analysis, 2026-12-31. An EAGLE-3 draft can only propose tokens from its reduced vocabulary. This report checks how much of Qwen3-8B's real output the [baseline](../baseline-2026-12-31/report.md) draft could express, and what other 32K vocabularies would cover.

**Coverage is not acceptance.** It says what can be drafted, not what will be accepted. No draft was trained here.

## Result

- **Confirmed:** the draft holds 8 of the 25,557 target tokens that contain Chinese characters. 65.9% of the Chinese output tokens cannot be drafted.
- **It limits Chinese speed, but does not explain all of it.** A draft with this vocabulary that never made a mistake would reach an acceptance length of 1.47 on Chinese. The measured value is 1.15, so prediction errors cost as well.
- **A vocabulary from Chinese data covers 96%**, at a price: 81% on the coding agent, down from 91%.
- **A public Chinese draft already exists** and covers 88%. It should be measured before anything new is trained.

![Coverage](coverage.png)

## How the mapping works

| Item | Value in the checkpoint |
|---|---|
| Target output size / tokenizer size | 151,936 / 151,669 (the rest are unused ids) |
| Draft output size (`lm_head`) | 32,000 x 4,096 |
| `d2t` | 32,000 **offsets**: target id = draft id + `d2t[draft id]` |
| `t2d` | 151,936 flags: is this target token in the draft vocabulary |

Reading `d2t` as absolute ids would be wrong. The decoded ids are unique, ascending, in range (0 to 148,442) and match `t2d` exactly.

- **SGLang v1.0.1** adds the index to `d2t` while loading, ignores `t2d` ([`llama_eagle3.py`](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/models/llama_eagle3.py)), and translates each drafted index to a target id ([`eagle_worker_v2.py`](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/speculative/eagle_worker_v2.py)). The draft *reads* any token, because it shares the target's embedding. Only its *output* is restricted.
- **SpecForge** counts the tokens under the loss mask, which are the assistant's, and keeps the most frequent 32,000 ([`preprocessing.py`](https://github.com/sgl-project/SpecForge/blob/d11d64becb30b821a40370a997ae00f0f980a477/specforge/data/preprocessing.py), `_build_mappings_from_counts`).

The existing vocabulary also lacks all 26 special tokens, among them `<|im_end|>` and `<tool_call>`. The end of every reply and the start of every tool call are therefore never drafted.

## Coverage of real output

Share of vanilla output tokens at concurrency 1. In brackets: lowest to highest request.

| Workload | Tokens | Existing | Chinese | Balanced | Coding |
|---|---|---|---|---|---|
| Chinese chat | 7,791 | 34.1% (9-57) | **96.3%** (79-100) | 90.3% (62-99) | 36.0% (13-63) |
| Coding agent | 4,391 | 91.2% (75-98) | 80.8% (65-88) | 96.7% (88-100) | **97.9%** (91-100) |
| Long reasoning | 5,120 | 97.7% (88-100) | 92.0% (84-98) | **98.7%** (97-100) | 96.7% (95-98) |
| Long reasoning, thinking on | 10,240 | 98.6% (97-100) | 89.7% (86-94) | **99.4%** (98-100) | 96.8% (93-99) |

Of the *distinct* tokens in the Chinese output, the existing vocabulary holds 9.7%, the Chinese one 92.4% and the balanced one 79.9%. The most frequent missing tokens are everyday ones: `（` `）` `我` `你` `对` `与` `！` `或` `等` `不`. All figures are in [`coverage.csv`](coverage.csv) and [`details.json`](details.json).

20 Chinese conversations are few. A larger check agrees: on 71,633 tokens of human-written Chinese replies from OASST2 that no vocabulary was built from, coverage is 36.0%, 95.4%, 88.7% and 34.7%.

## Vocabulary limit against prediction errors

The bound assumes the draft is right whenever the next token is in its vocabulary, with 3 steps, on the text the static run produced.

| Workload | Bound, existing vocabulary | Measured | Rounds that accept a draft token | Bound, Chinese / balanced |
|---|---|---|---|---|
| Chinese chat | **1.47** | 1.15 | 11% | 3.75 / 3.38 |
| Coding agent | 3.46 | 2.00 | 52% | 2.94 / 3.78 |
| Long reasoning | 3.86 | 2.09 | 59% | 3.52 / 3.91 |

- **Chinese chat:** the baseline's break-even acceptance length was 1.21 at concurrency 1 and 1.29 at 8. At the same round cost, even a perfect draft with this vocabulary could gain at most about 1.2x and 1.1x. Better training alone cannot fix that.
- **Other workloads:** the vocabulary leaves plenty of room. Prediction limits them.
- **Within Chinese chat,** requests with higher coverage also had higher acceptance (Spearman 0.87, 33 requests). This is a correlation: such replies also contain more English, digits and markup, which the draft may predict better anyway.

Separating the two causes needs two drafts trained on the same data with different vocabularies; see the [training plan](../../docs/training-plan.md).

## Public drafts for the same target

Only `d2t` was read from these checkpoints. None but the first has been run in this project. Exact numbers and revisions are in [`public_drafts.csv`](public_drafts.csv).

| Draft | Chinese tokens held | Chinese chat | Coding agent | Long reasoning | Chinese bound |
|---|---|---|---|---|---|
| AngelSlim (baseline) | 8 | 34% | 91% | 98% | 1.47 |
| RedHatAI speculator | 23 | 36% | 90% | 98% | 1.49 |
| Tengyunw | 1 | 22% | 83% | 97% | 1.25 |
| SII-LiMing | 226 | 50% | 92% | 99% | 1.81 |
| [Zjcxy-SmartAI, zh](https://huggingface.co/Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh) | 8,125 | **88%** | 89% | 98% | 3.24 |

The last one was trained on Chinese and English ShareGPT data with answers regenerated by Qwen3-8B. **Its authors report** 2.16x on MT-bench-zh, against 0.79x for the AngelSlim draft. That used an RTX 4090, concurrency 4 and a wider draft tree, so it is not comparable with our numbers, but the direction agrees with our baseline.

## Candidate vocabularies

Each uses 4 million assistant tokens and SpecForge's selection rule. On single-source counts, the output matches SpecForge's own function id for id.

| Candidate | Sources |
|---|---|
| Chinese | Chinese DeepSeek-R1 answers, math collections left out |
| Balanced | 25% each Chinese, coding and math; 12.5% each English and other languages |
| Coding | OpenHands agent trajectories |

| Source | License stated by publisher |
|---|---|
| [`Congliu/Chinese-DeepSeek-R1-Distill-data-110k`](https://huggingface.co/datasets/Congliu/Chinese-DeepSeek-R1-Distill-data-110k) | Apache-2.0 |
| [`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | CC-BY-4.0 (Nebius) |
| [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | Apache-2.0 |
| [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | MIT |
| [`CohereLabs/aya_dataset`](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Apache-2.0 |
| [`OpenAssistant/oasst2`](https://huggingface.co/datasets/OpenAssistant/oasst2), used only as a check | Apache-2.0 |

**Separation.** Evaluation outputs were never used to build a vocabulary. Agent repositories and math problems follow the evaluation split rule. Any document sharing a prompt with the evaluation sets would be dropped: none did, and the filter caught all 60 evaluation prompts in a planted test. A further 10% of each source is held out for validation. Revisions and counts are in [`sources.json`](sources.json).

`opencsg/smoltalk-chinese` was rejected. Its metadata says Apache-2.0, but its card asks for permission before commercial use.

## What a new vocabulary does to the weights

Tested on a CPU with SpecForge `d11d64be`, using the converted AngelSlim checkpoint and a placeholder target embedding. Nothing was trained.

| Part | Parameters | With a new vocabulary |
|---|---|---|
| Attention, MLP, norms, feature fusion | 268M (67%) | Can be copied |
| `lm_head` | 131M (33%) | New. Each row belongs to one old token |
| `d2t`, `t2d` | - | Replaced together |
| Embedding | shared with the target | Unchanged |

- **Works:** `weights_from` with `allow_new: [lm_head, vocabulary]` copies the first group and leaves the mapping empty, so SpecForge builds one from the training data.
- **Does not work:** loading the full checkpoint keeps the old mapping, and a different `vocab_mapping_path` is then rejected with an error.
- **Rows of shared tokens could be moved** instead of retrained (11,383 for the Chinese vocabulary), but SpecForge has no option for it.
- **Rows cannot be copied from the target's `lm_head`.** For 1,442 shared tokens, the cosine similarity between draft and target rows is about 0: the two use different feature spaces.

Whether the copied part helps a draft with a new output layer is an open question.

## Limitations

- The GPU run did not save token ids, so replies were tokenized again. The count matched the server's in 234 of 236 replies and differed by one in the other two. Matching counts do not prove identical ids.
- The evaluation sets are small, and most Chinese replies were cut at 256 tokens.
- The Chinese and math sources are DeepSeek-R1 output, not Qwen3-8B output. Training should count the target's own answers.
- The bound depends on the reply text and on 3 steps. It is not a forecast.

## Reproduce

```bash
pip install torch matplotlib
python scripts/build_vocab.py                                      # about 4 minutes, streams public data
python scripts/vocab_coverage.py <pytorch_model.bin> <session dir>  # needs the raw GPU results
python scripts/public_drafts.py <session dir>
```

The raw replies are private, so the last two steps need a GPU session of your own. The checkpoint's SHA-256 is `048b9c4ada5f...`.
