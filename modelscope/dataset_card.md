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

## 来源、许可证与署名

三个工作负载各自沿用来源数据集的许可证，不能合并为单一许可证。

| 工作负载 | 来源与版本 | 许可证 | 样本 / 请求 | 发布时必须保留 |
|---|---|---|---|---|
| 中文对话 | [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) @ `179dd21fc551` | Apache-2.0 | 20 / 33 | 许可证文本、修改说明 |
| 编程智能体 | [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) @ `35455389ab51` | CC-BY-4.0 | 20 / 60 | 署名 Nebius、来源与许可证链接、修改说明 |
| 长推理 | [open-r1/OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) @ `e4e141ec9dea` | Apache-2.0 | 20 / 20 | 许可证文本、修改说明 |

**修改说明：** 筛选、抽样、截取对话前缀、统一为 OpenAI 消息格式；去除参考答案与用户标识。

**仍需人工确认：** 以上是发布者声明的许可证。部分内容引用第三方文字：用户粘贴的新闻片段、竞赛与论坛题目、公开仓库的源代码。智能体轨迹中的代码另受原仓库许可证约束。

## 字段

| 字段 | 含义 |
|---|---|
| `id`、`workload` | 样本编号、工作负载名称 |
| `messages` | OpenAI 格式的对话，含工具调用与工具返回 |
| `tools` | 工具定义；没有工具时为空 |
| `request_ends` | 每个请求的提示词为 `messages[:n]` |
| `meta` | 来源信息 |

## 用途与局限

- 用于评测推理速度。智能体样本是历史回放，不执行工具，不能衡量智能体能力。
- 每类仅 20 个样本，取自源文件开头部分，不代表总体分布。
- 样本来自公开数据，可能已出现在模型的训练数据中。
