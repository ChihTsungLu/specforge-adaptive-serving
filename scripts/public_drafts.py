"""Vocabulary coverage of public Qwen3-8B EAGLE-3 drafts, without downloading weights.

    python scripts/public_drafts.py <session results dir>

Reads only each checkpoint's ``d2t`` tensor through HTTP range requests, then scores it on
the replies used by ``scripts/vocab_coverage.py``. Writes ``public_drafts.csv``.
"""

import csv
import json
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
from transformers import AutoTokenizer
from vocab_coverage import OUT, WORKLOADS, ceiling, describe, replies

from adaptive_serving.config import REPO_ROOT, ExperimentConfig

TARGET_VOCAB = 151936
DRAFTS = {
    "AngelSlim/Qwen3-8B_eagle3": ("9629dfce7a4a10564dd48d3e5485c3976095653c", "pytorch_model.bin"),
    "RedHatAI/Qwen3-8B-speculator.eagle3": ("1bd6def50bb39f63760358017b4ce070929a5fb7", "model.safetensors"),
    "Tengyunw/qwen3_8b_eagle3": ("2a1059d51f622b8cad7d7d72840153ffea5488a0", "pytorch_model.bin"),
    "SII-LiMing/Qwen3-8B-eagle3-sgl": ("ed739e40d18e9131500e5f8837e693ffa7720054", "model.safetensors"),
    "Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh": ("8a22ef407556c79e4ff5684d3001c1f9bd189e05", "pytorch_model.bin"),
}  # fmt: skip


def target_ids(repo):
    revision, name = DRAFTS[repo]
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    with fsspec.open(url, "rb", block_size=1 << 20) as handle:
        if name.endswith(".safetensors"):
            size = struct.unpack("<Q", handle.read(8))[0]
            info = json.loads(handle.read(size))["d2t"]
            assert info["dtype"] == "I64"
            start, end = info["data_offsets"]
            handle.seek(8 + size + start)
            raw = handle.read(end - start)
        else:
            # A torch archive is a zip. Only d2t holds 32,000 int64 values; nothing is unpickled.
            archive = zipfile.ZipFile(handle)
            (entry,) = [e for e in archive.infolist() if e.file_size == 32000 * 8]
            raw = archive.read(entry)
    offsets = np.frombuffer(raw, dtype="<i8")
    ids = offsets + np.arange(len(offsets))
    assert (np.diff(ids) > 0).all() and 0 <= ids[0] and ids[-1] < TARGET_VOCAB
    return ids


def main():
    session = Path(sys.argv[1])
    target = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml").target
    tokenizer = AutoTokenizer.from_pretrained(target.repo, revision=target.revision)

    def load(prefix, policy):
        path = session / f"{prefix}-c1-{policy}-r0" / "requests.jsonl"
        return [ids for ids, _ in replies(path, tokenizer)[0]]

    outputs = {label: np.concatenate(load(p, "vanilla")) for label, p in WORKLOADS.items()}
    chinese = load(WORKLOADS["Chinese chat"], "static")
    rows = []
    with ThreadPoolExecutor(len(DRAFTS)) as pool:
        for repo, ids in zip(DRAFTS, pool.map(target_ids, DRAFTS), strict=True):
            mask = np.isin(np.arange(TARGET_VOCAB), ids)
            kinds = describe(mask, tokenizer)
            rows.append(
                {"draft": repo, "revision": DRAFTS[repo][0][:12],
                 "chinese_tokens": kinds["chinese_tokens"][0], "end_of_turn": kinds["end_of_turn"]}
                | {label: f"{mask[tokens].mean():.4f}" for label, tokens in outputs.items()}
                | {"chinese_ceiling_3_steps":
                   f"{sum(map(len, chinese)) / sum(ceiling(i, mask) for i in chinese):.3f}"}
            )  # fmt: skip
            print(*rows[-1].values(), sep=" | ")
    with open(OUT / "public_drafts.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
