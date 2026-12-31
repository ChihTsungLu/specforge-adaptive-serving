# ModelScope 发布计划

> **尚未在 ModelScope 发布任何内容。** 本文是计划和操作说明。
>
> 我们没有找到赛事官方规则的公开页面。下方清单根据项目目标整理，**提交前请对照官方要求核对**。

## 项目简介

本项目研究面向特定工作负载训练的草稿模型何时能真正提升大模型推理的端到端性能，以及草稿模型专门化之后，自适应投机解码策略是否需要重新校准。训练使用 SpecForge，推理使用 SGLang。实验覆盖中文对话、编程智能体和长推理三类场景。详见[研究概述](overview.zh-CN.md)。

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

GPU 实验见 [GPU 运行手册](gpu-runbook.md)。目标模型和草稿模型在 ModelScope 上也有同名仓库，但本项目固定的是 Hugging Face 的提交版本，两边的文件是否一致尚未核对。

## 参赛交付清单

- [x] 开源代码仓库与许可证
- [x] 研究概述（中文）
- [x] 上游分析
- [x] 可复现的评测数据构建流程
- [x] CPU 测试与合成示例报告
- [ ] 核对赛事官方提交要求
- [ ] GPU 基线实测报告
- [ ] 专门化草稿模型
- [ ] 专门化前后与策略校准前后的对比报告
- [ ] ModelScope 数据集发布
- [ ] ModelScope 模型发布
- [ ] 最终技术报告或演示材料
