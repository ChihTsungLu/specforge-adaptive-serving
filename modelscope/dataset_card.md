---
license: other
language:
- zh
- en
tags:
- speculative-decoding
- benchmark
- agent
---

<!-- 模板，尚未发布。填写所有 <...> 后作为 README.md 上传。 -->

# SpecForge Adaptive Workloads

用于评测投机解码的三类工作负载：中文对话、编程智能体、长推理。

- 代码与清单：https://github.com/ChihTsungLu/specforge-adaptive-serving （提交 `<commit>`）
- 本次发布内容：`<仅清单与合成样例 / 真实样本>`

## 来源与许可证

| 工作负载 | 来源与版本 | 许可证 |
|---|---|---|
| 中文对话 | OpenAssistant/oasst2 @ `179dd21fc551` | Apache-2.0 |
| 编程智能体 | nebius/SWE-rebench-openhands-trajectories @ `35455389ab51` | CC-BY-4.0，署名 Nebius |
| 长推理 | open-r1/OpenR1-Math-220k @ `e4e141ec9dea` | Apache-2.0 |

修改说明：筛选、抽样、截取对话前缀、统一为 OpenAI 消息格式；去除参考答案与用户标识。

## 字段

`id`、`workload`、`messages`、`tools`、`request_ends`（每个请求的提示词为 `messages[:n]`）、`meta`。

## 局限

每类仅 20 个样本，只适合初步评测，不代表总体分布。
