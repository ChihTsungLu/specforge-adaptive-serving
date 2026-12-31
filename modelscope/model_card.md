---
license: apache-2.0
base_model:
- Qwen/Qwen3-8B
tags:
- eagle3
- speculative-decoding
- sglang
- specforge
---

<!-- 模板，模型尚未训练。填写所有 <...> 后作为 README.md 上传；数字只能来自实测。 -->

# Qwen3-8B-EAGLE3-<工作负载>

面向 `<工作负载>` 训练的 EAGLE-3 草稿模型，需与 Qwen/Qwen3-8B 配合使用，不能单独生成文本。

- 代码：https://github.com/ChihTsungLu/specforge-adaptive-serving （提交 `<commit>`）
- 训练：SpecForge `<commit>`，配置 `<链接>`，数据 `<来源、版本、样本数>`，思考模式 `<开 / 关>`

## 使用

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B \
  --speculative-algorithm EAGLE3 --speculative-draft-model-path <本仓库> \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

## 实测结果

环境：`<GPU、SGLang 版本>`。原始数据：`<链接>`

| 工作负载 | 并发 | 通用草稿加速比 | 本模型加速比 | 接受长度（micro） |
|---|---|---|---|---|
| `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

## 局限

`<效果没有提升的场景>`
