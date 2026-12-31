"""Check a draft's vocabulary map, then measure how much real output it can express.

    python scripts/vocab_coverage.py <draft pytorch_model.bin> <session results dir>

Needs torch and matplotlib, and the candidates of ``scripts/build_vocab.py``. Writes
aggregates to ``reports/vocabulary-coverage/``; no prompt or reply text.

Token ids were not saved during the GPU run, so replies are tokenized again. The script
reports how often the token count then differs from the one the server returned.
"""

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

from adaptive_serving.config import REPO_ROOT, ExperimentConfig

OUT = REPO_ROOT / "reports" / "vocabulary-coverage"
WORKLOADS = {
    "Chinese chat": "baseline/chinese_chat", "Coding agent": "baseline/coding_agent",
    "Long reasoning": "baseline/long_reasoning",
    "Long reasoning, thinking": "reasoning/long_reasoning",
}  # fmt: skip
LABELS = {"existing": "Existing draft", "chinese": "Chinese", "balanced": "Balanced",
          "coding": "Coding"}  # fmt: skip
COLORS = {"existing": "#666666", "chinese": "#257de0", "balanced": "#00b894", "coding": "#f47230"}
STEPS = 3


def is_cjk(text):
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def load_map(path):
    """Target ids of the draft's output columns, with every structural check."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    d2t, t2d = state["d2t"].numpy(), state["t2d"].numpy().astype(bool)
    ids = d2t + np.arange(len(d2t))  # d2t stores offsets, not ids
    assert state["lm_head.weight"].shape[0] == len(ids)
    assert 0 <= ids.min() and ids.max() < len(t2d), "id outside the target vocabulary"
    assert (np.diff(ids) > 0).all(), "duplicate or unordered ids"
    assert np.array_equal(ids, np.flatnonzero(t2d)), "t2d and d2t disagree"
    return ids, len(t2d)


def describe(mask, tokenizer):
    """What kinds of tokens a vocabulary holds. Bytes are decoded, not display strings."""
    to_byte = {c: b for b, c in _byte_alphabet().items()}
    base = tokenizer.convert_ids_to_tokens(range(tokenizer.vocab_size))
    raw = [bytes(to_byte[c] for c in token) for token in base]
    cjk = np.array([is_cjk(b.decode("utf-8", "ignore")) for b in raw])
    broken = np.array([not _is_utf8(b) for b in raw])
    special = sorted(i for i in tokenizer.added_tokens_decoder if i < len(mask))
    n = tokenizer.vocab_size
    return {
        "size": int(mask.sum()),
        "chinese_tokens": [int(mask[:n][cjk].sum()), int(cjk.sum())],
        "partial_character_tokens": [int(mask[:n][broken].sum()), int(broken.sum())],
        "special_tokens": [int(mask[special].sum()), len(special)],
        "end_of_turn": bool(mask[tokenizer.convert_tokens_to_ids("<|im_end|>")]),
        "tool_call": bool(mask[tokenizer.convert_tokens_to_ids("<tool_call>")]),
        "ids_without_a_token": int(mask[len(tokenizer) :].sum()),
    }


def _byte_alphabet():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {b: chr(b) for b in keep} | {b: chr(256 + i) for i, b in enumerate(rest)}


def _is_utf8(raw):
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def replies(path, tokenizer):
    """(token ids, record) of each timed reply, and the token-count differences."""
    out, off = [], Counter()
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["phase"] != "timed" or not record["ok"]:
            continue
        ids = tokenizer.encode(record["output_text"], add_special_tokens=False)
        if record["finish_reason"] == "stop":
            ids.append(end)
        off[record["completion_tokens"] - len(ids)] += 1
        out.append((np.array(ids), record))
    return out, off


def ceiling(ids, mask, steps=STEPS):
    """Acceptance length if the draft were always right whenever it could be.

    Each round accepts the covered tokens that come next, up to ``steps``, and the
    target adds one more. This is a bound for this text, not a prediction.
    """
    covered, at, rounds = mask[ids], 1, 0  # the first token comes from prefill
    while at < len(ids):
        run = 0
        while run < steps and at + run < len(ids) and covered[at + run]:
            run += 1
        at, rounds = at + run + 1, rounds + 1
    return rounds


def spearman(x, y):
    def ranks(v):
        v = np.asarray(v, dtype=float)
        return np.array([(v < a).sum() + (v == a).sum() / 2 for a in v])

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def main():
    session = Path(sys.argv[2])
    target = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml").target
    tokenizer = AutoTokenizer.from_pretrained(target.repo, revision=target.revision)
    ids, width = load_map(sys.argv[1])
    vocabularies = {"existing": ids}
    for name in ("chinese", "balanced", "coding"):
        vocabularies[name] = np.load(REPO_ROOT / "data" / "vocab" / f"{name}.npy")
    masks = {name: np.isin(np.arange(width), v) for name, v in vocabularies.items()}

    result = {"vocabularies": {n: describe(m, tokenizer) for n, m in masks.items()},
              "overlap_with_existing": {n: int((m & masks["existing"]).sum()) for n, m in masks.items()},
              "outputs": {}, "in_domain_validation": {}}  # fmt: skip
    rows, per_request, missing = [], {}, {}
    for label, prefix in WORKLOADS.items():
        plain, off = replies(session / f"{prefix}-c1-vanilla-r0" / "requests.jsonl", tokenizer)
        static, off_static = replies(session / f"{prefix}-c1-static-r0" / "requests.jsonl", tokenizer)
        tokens = np.concatenate([i for i, _ in plain])
        rounds = sum(r["spec"]["spec_verify_ct"] for _, r in static)
        # Entry k counts rounds that accepted k drafts; trailing zeros are left out.
        histograms = [r["spec"]["spec_correct_drafts_histogram"] for _, r in static]
        assert sum(map(sum, histograms)) == rounds
        measured = sum(r["completion_tokens"] for _, r in static) / rounds
        first = 1 - sum(h[0] for h in histograms) / rounds
        result["outputs"][label] = {
            "requests": len(plain), "tokens": len(tokens), "distinct_tokens": len(np.unique(tokens)),
            "token_count_differences": {str(k): v for k, v in sorted((off + off_static).items())},
            "static_acceptance_length": measured,
            "static_rounds_accepting_a_draft": float(first),
        }  # fmt: skip
        for name, mask in masks.items():
            shares = [mask[i].mean() for i, _ in plain]
            simulated = sum(ceiling(i, mask) for i, _ in static)
            rows.append({
                "workload": label, "vocabulary": name,
                "output_coverage": mask[tokens].mean(),
                "distinct_coverage": mask[np.unique(tokens)].mean(),
                "request_min": min(shares), "request_median": statistics.median(shares),
                "request_max": max(shares),
                "acceptance_ceiling_3_steps": sum(len(i) for i, _ in static) / simulated,
            })  # fmt: skip
        covered = [masks["existing"][i].mean() for i, _ in static]
        lengths = [r["completion_tokens"] / r["spec"]["spec_verify_ct"] for _, r in static]
        per_request[label] = spearman(covered, lengths)
        if label == "Chinese chat":
            seen, where = Counter(tokens.tolist()), Counter()
            for i, _ in plain:
                where.update(set(i.tolist()))
            missing = [
                {"token": tokenizer.decode([i]), "count": c, "requests": where[i]}
                for i, c in seen.most_common()
                if not masks["existing"][i] and where[i] >= 10  # common words only
            ][:15]
    result["request_coverage_vs_acceptance_spearman"] = per_request
    result["frequent_missing_tokens_chinese_chat"] = missing
    for path in sorted((REPO_ROOT / "data" / "vocab").glob("counts-*.npz")):
        held_out = np.load(path)["validation"]
        result["in_domain_validation"][path.stem.removeprefix("counts-")] = {
            n: float(held_out[m].sum() / held_out.sum()) for n, m in masks.items()
        }

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "coverage.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    (OUT / "details.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    chart(rows, OUT / "coverage.png")
    print(json.dumps(result, indent=1, ensure_ascii=False))
    for r in rows:
        print(*(f"{v:.3f}" if isinstance(v, float) else v for v in r.values()), sep=" | ")


def chart(rows, path):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, name in enumerate(LABELS):
        for x, workload in enumerate(WORKLOADS):
            value = 100 * next(r["output_coverage"] for r in rows
                               if r["workload"] == workload and r["vocabulary"] == name)  # fmt: skip
            at = x + (i - 1.5) * 0.2
            ax.bar(at, value, 0.18, color=COLORS[name], label=LABELS[name] if x == 0 else None)
            ax.annotate(f"{value:.1f}", (at, value), xytext=(0, 3), ha="center",
                        textcoords="offset points", fontsize=8.5, color="#1a1a1a")  # fmt: skip
    ax.set_xticks(range(len(WORKLOADS)), WORKLOADS)
    ax.set_ylabel("% of output tokens", color="#666666")
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor="#666666")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    fig.suptitle("Output tokens each 32K draft vocabulary can express", x=0.01, ha="left", fontsize=13)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncols=4, frameon=False,
               bbox_to_anchor=(0.995, 0.925), fontsize=9)  # fmt: skip
    fig.text(0.01, 0.01, "Vanilla Qwen3-8B output, concurrency 1, tokenized again. "
             "Coverage says what can be drafted, not what will be accepted.", fontsize=8, color="#666666")  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
