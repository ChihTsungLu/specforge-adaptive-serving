---
license: mit
language:
- zh
- en
tags:
- speculative-decoding
- benchmark
- eagle3
- sglang
---

# SpecForge Adaptive Workloads：评测清单与实测结果

课题 2.2 的评测集清单、合成样例和汇总结果，**不含**真实对话样本，也**不含**模型权重。

- 代码与复现：https://github.com/ChihTsungLu/specforge-adaptive-serving （提交 `<commit>`）
- 项目说明：`PROJECT.md`

## 文件

| 路径 | 内容 |
|---|---|
| `manifests/*.json` | 三类评测集的来源、版本、许可证、样本编号、统计和校验和。用 GitHub 代码可重建完全相同的样本 |
| `fixtures/*.jsonl` | 9 段自编的合成对话，仅用于测试，不是评测数据 |
| `results/baseline.csv` | 21 组 GPU 实测的汇总指标 |
| `results/vocabulary_coverage.csv` | 不同词表在四组输出上的覆盖率 |
| `results/public_drafts.csv` | 五个公开草稿模型的词表对比 |
| `figures/*.png` | 吞吐、接受长度、延迟、词表覆盖率图表 |

`fixtures` 的字段：`id`、`workload`、`messages`（OpenAI 格式）、`tools`、`request_ends`（每个请求的提示词为 `messages[:n]`）、`meta`。

## 许可证

本仓库的文件由本项目生成，采用 MIT 许可证。重建出的样本沿用各自来源的许可证：

| 工作负载 | 来源与版本 | 许可证 |
|---|---|---|
| 中文对话 | OpenAssistant/oasst2 @ `179dd21fc551` | Apache-2.0 |
| 编程智能体 | nebius/SWE-rebench-openhands-trajectories @ `35455389ab51` | CC-BY-4.0，需署名 Nebius |
| 长推理 | open-r1/OpenR1-Math-220k @ `e4e141ec9dea` | Apache-2.0 |

真实样本中可能含有第三方文字，例如新闻片段和竞赛题目，因此在逐条人工检查之前不会发布。

## 局限

- 每组只运行一次，每类 20 个样本，来自单张 A40。
- 评测推理速度，不衡量智能体能力或回答质量。
