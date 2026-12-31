# ModelScope 发布说明

> **尚未在 ModelScope 发布任何内容。** 中文项目说明见 [`modelscope/project.zh-CN.md`](../modelscope/project.zh-CN.md)，赛题要求对照见 [requirements.md](requirements.md)（英文）。

## 发布形式

依据官方[参赛指南](https://modelscope.cn/posts/440104)，成果需同时发布到 ModelScope 和 GitHub，并互相链接。

| 形式 | 内容 | 时机 |
|---|---|---|
| **数据集仓库**（建议先发） | 评测清单、合成样例、汇总结果、图表 | 文件已备好，等待确认 |
| 研习社文章 | 中文项目说明 | 可与数据集同时发布 |
| 模型仓库 | 专门化草稿模型的权重与配方 | 训练并实测之后 |
| Notebook 或创空间 | 结果分析或演示 | 可选 |

目前没有训练好的模型，因此**不创建模型仓库**，以免误导。[`model_card.md`](../modelscope/model_card.md) 只是模板。

## 发布数据集仓库

**建议名称：** `specforge-adaptive-workloads`

```bash
scripts/build_release.sh              # 生成 release/dataset，不会上传
pip install modelscope
modelscope login                      # 令牌来自个人中心，切勿提交到 git
# 先在网页上创建数据集仓库，再执行：
modelscope upload <用户名>/specforge-adaptive-workloads ./release/dataset --repo-type dataset
```

不同版本的参数可能不同，请先运行 `modelscope upload --help`。我们没有找到数据集卡片字段的完整官方说明，上传后请检查页面上的许可证和标签。发布后，在 GitHub README 中加入 ModelScope 链接和徽章。

**真实样本暂不发布。** 需先逐条检查，确认不含个人信息和无权再分发的内容。编程智能体数据为 CC-BY-4.0，发布时必须署名 Nebius 并说明修改内容。

## 发布草稿模型的条件

- 记录 SpecForge 提交版本、训练配置、数据来源和词表；
- 能在固定版本的 SGLang 上加载，并通过冒烟测试；
- 附有与通用草稿模型相同条件下的对比，包括没有提升的场景；
- 许可证与目标模型（Apache-2.0）及训练数据兼容。

## 参赛交付清单

- [x] 开源代码仓库与许可证
- [x] 研究概述（中文）
- [x] 上游分析
- [x] 可复现的评测数据构建流程
- [x] CPU 测试与合成示例报告
- [x] 赛题要求对照表
- [x] 中文项目说明与词表覆盖率分析
- [ ] 向主办方确认评审所用 Spark 的型号
- [ ] 人工检查评测样本能否再分发
- [x] GPU 基线实测报告（单次运行）
- [ ] 专门化草稿模型
- [ ] 专门化前后与策略校准前后的对比报告
- [ ] sgl-eval 精度验证
- [ ] ModelScope 数据集发布
- [ ] ModelScope 模型发布
- [ ] 最终技术报告或演示材料
