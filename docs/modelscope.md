# ModelScope 发布说明

> **尚未在 ModelScope 发布任何内容。** 首次 GPU 基线结果见[报告](../reports/gpu-baseline-20261231/report.md)。 赛题要求的逐项对照见 [requirements.md](requirements.md)（英文）。

## 项目简介

投机解码先用小的草稿模型猜出后续若干个 token，再由目标模型一次验证。猜得越准，推理越快。本项目研究两个问题：针对特定场景训练的草稿模型，能否真正缩短端到端时间；草稿模型变化之后，自适应策略是否需要重新校准。训练使用 SpecForge，推理使用 SGLang，目标模型固定为 Qwen3-8B。

## 研究动机

只看接受长度容易得出错误结论。每一轮投机都要付出草稿生成和验证的代价，并发越高，代价越明显。因此本项目以同一服务器配置下的吞吐和延迟为准，接受长度只用来解释原因。

## 实验矩阵

| 实验 | 工作负载 | 并发 | 样本 | 最多输出 | 思考模式 | 组数 |
|---|---|---|---|---|---|---|
| 主实验 | 中文对话、编程智能体、长推理 | 1、8 | 每类 20 | 256 | 关闭 | 18 |
| 长推理补充 | 长推理 | 1 | 5 | 2048 | 开启 | 3 |

每项实验都对比三种策略：普通解码、静态投机（固定 3 步）、自适应投机。

- 主实验只测量回答的开头部分，不代表完整的长推理。
- 智能体负载回放已记录的历史，不执行工具，衡量的是推理速度而非智能体能力。
- 样本量较小，P95 和 P99 仅供探索。

## 当前进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 实现 | 数据构建、评测程序、指标、报告、GPU 运行脚本 | 已完成 |
| CPU / 模拟验证 | 自动测试；用模拟服务器跑通全部 27 组（含冒烟测试） | 已完成，**不产生性能数据** |
| GPU 验证 | 模型加载、显存占用、基线性能 | 已在单张 A40 上完成一次 |
| 草稿模型训练 | 使用 SpecForge 训练至少一个专门化草稿模型 | 未开始 |
| 策略建议与精度验证 | 各工作负载的自适应配置建议；用 sgl-eval 验证精度 | 未开始 |

## 数据集发布计划

**建议名称：** `specforge-adaptive-workloads`；**卡片模板：** [`modelscope/dataset_card.md`](../modelscope/dataset_card.md)

1. 首次发布只包含清单文件、构建脚本链接和自编的合成样例。
2. 发布真实样本之前，需逐条人工检查，确认不含个人信息和无权再分发的第三方内容。
3. 发布真实样本时，三个工作负载保持独立，并各自注明来源、版本和许可证。编程智能体数据为 CC-BY-4.0，必须署名 Nebius 并说明修改内容。
4. 训练集与评测集分开发布。

## 草稿模型发布计划

**建议名称：** `Qwen3-8B-EAGLE3-<工作负载>`；**卡片模板：** [`modelscope/model_card.md`](../modelscope/model_card.md)

草稿模型**尚未训练**。发布前应满足：

- 记录 SpecForge 提交版本、训练配置和训练数据；
- 能在固定版本的 SGLang 上加载，并通过冒烟测试；
- 附有与通用草稿模型在相同条件下的实测对比，包括效果没有提升的场景；
- 许可证与目标模型（Apache-2.0）及训练数据兼容。

## 与 GitHub 互相链接

- ModelScope 卡片链接到 GitHub 仓库，并写明对应的提交版本。
- 发布之后，再在 GitHub README 中加入 ModelScope 链接。
- GitHub 存放代码、清单和报告；ModelScope 存放数据集和模型权重。

## 上传步骤

以下命令需由仓库所有者登录后执行。不同版本的参数可能不同，请先运行 `modelscope upload --help` 确认。

```bash
pip install modelscope
modelscope login                       # 令牌来自 ModelScope 个人中心，切勿提交到 git

# 先在网页上创建仓库，把模板复制为 README.md 并填写全部 <...> 占位符，再上传目录
modelscope upload <用户名>/specforge-adaptive-workloads ./release/dataset --repo-type dataset
modelscope upload <用户名>/<模型名> ./release/model
```

卡片开头的元数据沿用 Hugging Face 风格。我们确认 ModelScope 上的 Qwen3-8B 使用相同格式，但没有找到数据集卡片字段的官方说明，上传后请在页面上检查许可证和任务是否正确显示。

## 复现步骤

```bash
git clone https://github.com/ChihTsungLu/specforge-adaptive-serving
cd specforge-adaptive-serving
uv venv --python 3.12 && source .venv/bin/activate
scripts/install.sh
adaptive-serving prepare      # 构建数据集并核对校验和
pytest
```

在一张 48 GB 显卡上运行全部实验（[运行手册](gpu-runbook.md)）：

```bash
scripts/gpu_session.sh --hourly-rate <每小时美元单价> --budget 3 --with-reasoning
```

目标模型和草稿模型在 ModelScope 上也有同名仓库，但本项目固定的是 Hugging Face 的提交版本，两边的文件是否一致尚未核对。

## 参赛交付清单

- [x] 开源代码仓库与许可证
- [x] 研究概述（中文）
- [x] 上游分析
- [x] 可复现的评测数据构建流程
- [x] CPU 测试与合成示例报告
- [x] 赛题要求对照表
- [ ] 向主办方确认“同一 Spark 环境”的具体含义
- [ ] 人工检查评测样本能否再分发
- [x] GPU 基线实测报告（单次运行）
- [ ] 专门化草稿模型
- [ ] 专门化前后与策略校准前后的对比报告
- [ ] sgl-eval 精度验证
- [ ] ModelScope 数据集发布
- [ ] ModelScope 模型发布
- [ ] 最终技术报告或演示材料
