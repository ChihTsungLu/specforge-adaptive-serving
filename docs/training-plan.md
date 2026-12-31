# Next experiments

**Nothing here has been run.** Costs use the A40 price seen on 2026-12-31, $0.59 per hour.

## Step 1: measure the public Chinese draft

[`Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh`](https://huggingface.co/Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh) (Apache-2.0) has the same architecture and target as our baseline draft, and its vocabulary covers 88% of our Chinese output instead of 34%. It answers most of "does specialization help Chinese chat?" without training.

- Run: the 18-cell baseline with this draft, plus static steps 1, 2 and 5 on Chinese chat for both drafts.
- Estimate: 1.5 to 2 hours, about **$0.90 to $1.20**, scaled from the first session (27 cells in 83 minutes).
- Its training prompts come from ShareGPT collections, so overlap with our evaluation data cannot be ruled out.

**Decision:**

| Result on Chinese chat | Next |
|---|---|
| Acceptance clearly above break-even (1.21 at concurrency 1, 1.29 at 8) and faster than vanilla | Specialization works. Use it as the reference to beat, and test whether the adaptive policy needs new thresholds |
| Little or no gain | Look at round cost before training anything |

## Step 2: separate vocabulary from training data

Two drafts, the same in everything but the vocabulary.

| | Arm A | Arm B |
|---|---|---|
| Vocabulary | Existing AngelSlim mapping | Rebuilt from the training answers |
| Start | Copied body, **new** output layer | Copied body, new output layer |
| Data, steps, seed | Same | Same |

Both arms start with a new output layer; otherwise A would keep a trained one and B would not. The recipe is `weights_from` plus `allow_new: [lm_head, vocabulary]`, with a different `vocab_mapping_path` per arm. The loading step was [checked on a CPU](../reports/vocabulary-coverage/report.md#what-a-new-vocabulary-does-to-the-weights).

- **Data:** 10,000 Chinese prompts, answered by Qwen3-8B with thinking off, about 5 million answer tokens. Prompts must have a license that allows redistribution. OASST2 qualifies but is too small alone; the origins of the prompts in `Chinese-DeepSeek-R1-Distill-data-110k` still need checking.
- **Success:** B beats A on Chinese acceptance *and* throughput, repeated with a second seed.
- **Guardrail:** report the other two workloads as well. The Chinese vocabulary lowered agent coverage from 91% to 81%.

| Part | Hours on one A40 | Basis |
|---|---|---|
| Setup | 0.5 | Measured |
| Answers, 5M tokens | 1.4 to 7 | 7 h at the measured 197 tok/s (concurrency 8); 1.4 h **assumes** 1,000 tok/s at higher concurrency |
| Feature capture | 0.5 to 1 | Assumed. Needs about 165 GB: 32 KiB per token |
| Training, 2 arms x 30,000 steps | 3 to 6 | **Assumes** 3 to 6 steps per second; not measured |
| Evaluation | 1 to 2 | Scaled from the first session |
| **Total** | **6 to 17** | **about $4 to $10** plus disk |

Measure generation and training speed for 30 minutes (about $0.30) before committing to the rest.

This is a pilot that compares two arms. It is probably too small for a competitive draft: the public Chinese draft used 135,000 samples and about 3 days on four RTX 4090s, roughly 290 GPU hours. At the A40 price that would be about $170, although the two cards differ in speed.

## Step 3: deliverables of the topic

1. Recalibrate the adaptive policy for the chosen draft, starting with a 0-step option for small batches.
2. Compare accuracy with speculation on and off using sgl-eval.
3. Repeat the final matrix on the Spark machine the judges will use.
