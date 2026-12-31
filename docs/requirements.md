# Topic 2.2 requirements

The requirements below were read from the [official topic page](https://msdo-aiht2027-desk.ms.show/2.2.html) by the repository owner. The page needs a browser; an automated check on 2026-12-31 got only an API error, so recheck the wording before submitting.

| Requirement | Where it is met | State |
|---|---|---|
| Fixed target model | `Qwen/Qwen3-8B`, pinned commit in every config | Done |
| Three workloads: Chinese conversation, coding / agent, long reasoning | [`datasets/`](../datasets/README.md), rebuilt with checksums | Done |
| Evaluation data can be redistributed | Publisher licenses recorded; samples not published | Licenses done, manual content review **open** |
| Existing draft: acceptance length and end-to-end latency | [`configs/baseline.yaml`](../configs/baseline.yaml), [`configs/reasoning.yaml`](../configs/reasoning.yaml) | [Measured](../reports/gpu-baseline-20261231/report.md) on an A40, one run |
| At least one specialized draft trained with SpecForge | Disjoint training split can be built | Not started |
| Adaptive recommendation per workload | Step switches are recorded per cell | First hypothesis in the baseline report; not tested |
| Accuracy verified with sgl-eval | - | Not started |
| Reproducible in the same Spark environment | Pinned models, data, SGLang, SpecForge | **Open question**, see below |

**"Spark environment" needs an answer from the organizers.** If it means NVIDIA DGX Spark, the acceptance machine is arm64 with unified memory, and results from an x86 A40 or RTX A6000 say nothing about its absolute speed. SGLang v1.0.1 has an arm64 image, but this project has not checked it. Treat the first baseline as a method check and a policy comparison, not as acceptance numbers.
