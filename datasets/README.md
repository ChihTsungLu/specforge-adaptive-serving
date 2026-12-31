# Datasets

Samples are built on your machine from pinned revisions and stay in `data/`, which git ignores. A manifest in [`manifests/`](manifests) records the source, revision, license, seed, sample ids, token statistics and a SHA-256 that every rebuild has to match.

```bash
adaptive-serving prepare                                     # evaluation, 20 per workload
adaptive-serving prepare --split train --num-samples 50      # training pool, disjoint groups
```

| | Chinese chat | Coding agent | Long reasoning |
|---|---|---|---|
| Source | [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | [SWE-rebench OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) |
| License | Apache-2.0 | CC-BY-4.0, attribution required | Apache-2.0 |
| Samples / requests | 20 / 33 | 20 / 60 | 20 / 20 |
| Prompt tokens, median (max) | 26 (736) | 8,959 (11,994) | 97 (211) |
| History | 1-3 user turns, recorded replies | 8-24 messages with tool calls and tool results | Single turn |
| Eval / train split | Official validation / train | By repository | By problem text |
| Eligible for eval | 32 conversations | 80 repositories in the first 512 rows | 137 problems in the first 2,000 rows |

Token counts use the Qwen3-8B tokenizer and chat template with thinking off.

## Selection

- **Truncation:** none. A request over the workload's prompt limit (4,096 / 12,000 / 2,048 tokens) is not eligible.
- **Chinese chat:** any reviewer flag for personal data, hate speech or sexual content drops the conversation. Milder labels must average at most one third. User ids are not kept.
- **Coding agent:** three points per trajectory where the agent must act next, after at least one tool result. The prompt holds everything before that point, plus the tool schemas. The recorded next action is not in it. Rows containing strings that look like credentials are dropped.
- **Long reasoning:** word problems with a verified reference solution of at least 12,000 characters. Only the problem text is kept; answers and solutions are not.

## Caveats

- Rows come from the start of each file, not from a random sample of the full dataset.
- The licenses above are those stated by the publishers. OASST users pasted some third-party text such as news excerpts, OpenR1 problems were collected from competitions and forums, and trajectories quote source code from public repositories. Review the selected samples before republishing them.
- A public evaluation set may be part of any model's training data.

## Fixtures

[`fixtures/`](fixtures) holds nine conversations written for this repository by [`scripts/make_fixtures.py`](../scripts/make_fixtures.py). They are marked `"origin": "synthetic"`, are used only by tests and `--mock`, and are never mixed with real samples.
