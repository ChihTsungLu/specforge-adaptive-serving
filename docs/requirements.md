# Topic 2.2 requirements

Checked against the [official topic page](https://yinchao-ms-aiht2027.ms.show/2.2.html) on 2026-12-31. Registration closes on 2027-01-10 at 18:00 Beijing time; the topic page still said registration was not open. Final submissions are due in early March 2027.

| Requirement | Where it is met | State |
|---|---|---|
| Fixed target model | `Qwen/Qwen3-8B`, pinned commit in every config | Done |
| Three workloads: Chinese conversation, coding / agent, long reasoning | [`datasets/`](../datasets/README.md), rebuilt with checksums | Done |
| Evaluation data can be redistributed | Publisher licenses recorded; samples not published | Licenses done, manual content review **open** |
| Existing draft: acceptance length and end-to-end latency | [`configs/baseline.yaml`](../configs/baseline.yaml), [`configs/reasoning.yaml`](../configs/reasoning.yaml) | [Measured](../reports/baseline-2026-12-31/report.md) on an A40, one run |
| At least one specialized draft trained with SpecForge, weights on ModelScope | [Plan](training-plan.md); disjoint training split can be built | Not started |
| Adaptive recommendation per workload | Step switches are recorded per cell | First hypothesis in the baseline report; not tested |
| sgl-eval accuracy unchanged with speculation on and off | - | Not started |
| Report states concurrency and sampling settings for every conclusion | Baseline report | Done for the baseline |
| Code license same as SpecForge | Both MIT | Done |
| Public on GitHub and ModelScope, linked to each other | [Publication plan](modelscope.md) | GitHub only |
| Judges can reproduce acceptance length and speedup on the same Spark machine | Pinned models, data, SGLang, SpecForge | **Not tested**, see below |

**Which Spark is it?** The page says "on the same Spark" without a model name. If it is NVIDIA DGX Spark, the acceptance machine is arm64 with unified memory, and results from an x86 A40 or RTX A6000 say nothing about its absolute speed. SGLang v1.0.1 has an arm64 image, but this project has not checked it. Treat the first baseline as a method check and a policy comparison, not as acceptance numbers.
