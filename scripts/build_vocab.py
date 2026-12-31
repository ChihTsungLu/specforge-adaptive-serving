"""Count tokens in public training data and build candidate 32K draft vocabularies.

    python scripts/build_vocab.py

Writes ``data/vocab/<candidate>.npy`` (sorted target token ids), token counts per source,
and the manifest ``reports/vocabulary-coverage/sources.json``. Text is streamed from
pinned revisions and never stored.

Only assistant turns are counted, as SpecForge does through its loss mask. Groups are
split by hash into training (90%) and validation (10%), and anything that shares a prompt
with the evaluation workloads is dropped.
"""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from adaptive_serving.config import REPO_ROOT
from adaptive_serving.prepare import SOURCES as WORKLOADS
from adaptive_serving.prepare import TOKENIZER, agent_messages, is_eval

TARGET_VOCAB, DRAFT_VOCAB = 151936, 32000
TRAIN_TOKENS, VALIDATION_TOKENS = 4_000_000, 200_000
END = "<|im_end|>"

AGENT, MATH, CHAT = (WORKLOADS[k] for k in ("coding_agent", "long_reasoning", "chinese_chat"))
SOURCES = {
    "chinese_r1": ("Congliu/Chinese-DeepSeek-R1-Distill-data-110k",
                   "8520b649430617c2be4490f424d251d09d835ed3", "Apache-2.0"),
    "chinese_oasst": (CHAT["dataset"], CHAT["revision"], CHAT["license"]),
    "coding": (AGENT["dataset"], AGENT["revision"], AGENT["license"]),
    "math": (MATH["dataset"], MATH["revision"], MATH["license"]),
    "english": ("HuggingFaceH4/ultrachat_200k",
                "8049631c405ae6576f93f445c6b8166f76f5505a", "MIT"),
    "other_languages": ("CohereLabs/aya_dataset",
                        "f9ea04583f02a8f86404ff6c58bf75fe637df8a2", "Apache-2.0"),
}  # fmt: skip
#: Tokens each candidate takes from each source, in millions. Every total is 4.
CANDIDATES = {
    "chinese": {"chinese_r1": 4},
    "balanced": {"chinese_r1": 1, "coding": 1, "math": 1, "english": 0.5, "other_languages": 0.5},
    "coding": {"coding": 4},
}


def normalize(text):
    return "".join(text.lower().split())


def share(key):
    """Stable position of a key in [0, 1)."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / 16**12


def open_file(source, path):
    repo, revision, _ = SOURCES[source]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    return fsspec.open(url, "rb", block_size=8 << 20)


def rows(source, path, columns, groups=None, limit=None):
    with open_file(source, path) as handle:
        parquet = pq.ParquetFile(handle, buffer_size=4 << 20)
        for group in range(parquet.num_row_groups) if groups is None else groups:
            count = 0
            for batch in parquet.iter_batches(64, row_groups=[group], columns=columns):
                yield from batch.to_pylist()
                count += len(batch)
                if limit and count >= limit:
                    break


# Every reader yields (group, prompt, assistant text). A group is never split.


def read_chinese_r1():
    with open_file("chinese_r1", "distill_r1_110k.jsonl") as handle:
        for line in handle:
            row = json.loads(line)
            if not any(k in row["repo_name"].lower() for k in ("math", "gsm8k")):
                yield normalize(row["input"]), row["input"], row["content"] + END


def read_chinese_oasst():
    columns = ["message_id", "parent_id", "message_tree_id", "text", "role", "lang", "deleted"]
    table = list(rows("chinese_oasst", CHAT["files"]["train"], columns))
    texts = {r["message_id"]: r["text"] for r in table}
    for r in table:
        if r["lang"] == "zh" and r["role"] == "assistant" and not r["deleted"]:
            yield r["message_tree_id"], texts[r["parent_id"]], r["text"] + END


def read_coding():
    def part(group):
        per_repo, out = Counter(), []
        for r in rows("coding", AGENT["files"]["train"], ["repo", "trajectory"], [group], 320):
            if is_eval(r["repo"]) or per_repo[r["repo"]] >= 5:
                continue
            try:
                messages = agent_messages(r["trajectory"])
            except json.JSONDecodeError:
                continue
            per_repo[r["repo"]] += 1
            text = ""
            for m in messages:
                if m["role"] == "assistant":
                    calls = [c["function"] for c in m.get("tool_calls", [])]
                    text += "\n".join(
                        [m["content"]] * bool(m["content"])
                        + [f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in calls]
                    ) + END  # fmt: skip
            out.append((r["repo"], next(m["content"] for m in messages if m["role"] == "user"), text))
        return out

    with ThreadPoolExecutor(4) as pool:
        for out in pool.map(part, (1, 5, 9, 13)):
            yield from out


def read_math():
    # File 0 holds the evaluation problems; the hash rule applies to the others as well.
    for r in rows("math", "data/train-00003-of-00010.parquet", ["problem", "generations"]):
        group = " ".join(r["problem"].strip().lower().split())
        if not is_eval(group) and r["generations"]:
            yield group, r["problem"], r["generations"][0] + END


def read_english():
    path = "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
    for r in rows("english", path, ["prompt", "messages"], range(0, 70, 8)):
        text = "".join(m["content"] + END for m in r["messages"] if m["role"] == "assistant")
        yield normalize(r["prompt"]), r["prompt"], text


def read_other_languages():
    path = "data/train-00000-of-00001.parquet"
    for r in rows("other_languages", path, ["inputs", "targets", "language_code"]):
        if r["language_code"] not in ("eng", "zho", "yue"):
            yield normalize(r["inputs"]), r["inputs"], r["targets"] + END


def evaluation_prompts():
    seen = set()
    for name in WORKLOADS:
        for line in (REPO_ROOT / "data/eval" / f"{name}.jsonl").read_text().splitlines():
            for m in json.loads(line)["messages"]:
                if m["role"] == "user":
                    # The math samples end with an instruction that the source lacks.
                    seen.add(normalize(m["content"].split("\n\nPlease reason step by step")[0]))
    return seen


def count(source):
    """Token counts of one source: training and validation, plus how they were chosen."""
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    blocked = evaluation_prompts()
    documents, seen, dropped = [], set(), Counter()
    for group, prompt, text in globals()[f"read_{source}"]():
        key, digest = normalize(prompt), hashlib.sha256(text.encode()).digest()
        if key in blocked or any(len(b) >= 40 and b in key for b in blocked):
            dropped["shares a prompt with evaluation"] += 1
        elif digest in seen:
            dropped["duplicate answer"] += 1
        else:
            seen.add(digest)
            documents.append((share(f"split/{group}"), share(f"order/{digest.hex()}"), text))
    documents.sort(key=lambda d: d[1])
    counts, info = {}, {"documents_read": len(documents), "dropped": dict(dropped)}
    for split, budget in (("train", TRAIN_TOKENS), ("validation", VALIDATION_TOKENS)):
        texts = [d[2] for d in documents if (d[0] < 0.1) == (split == "validation")]
        total, used, start = np.zeros(TARGET_VOCAB, dtype=np.int64), 0, 0
        while start < len(texts) and total.sum() < budget:
            for encoding in tokenizer._tokenizer.encode_batch(
                texts[start : start + 256], add_special_tokens=False
            ):
                if (left := budget - total.sum()) <= 0:
                    break
                total += np.bincount(encoding.ids[:left], minlength=TARGET_VOCAB)
                used += 1
            start += 256
        counts[split] = total
        info[split] = {"documents": used, "tokens": int(total.sum()),
                       "distinct_tokens": int((total > 0).sum())}  # fmt: skip
    return source, counts, info


def top_tokens(counts, size=DRAFT_VOCAB):
    """SpecForge's rule: the most frequent tokens; free places go to the lowest ids."""
    return np.sort(np.argsort(-counts, kind="stable")[:size])


def main():
    out = REPO_ROOT / "data" / "vocab"
    out.mkdir(parents=True, exist_ok=True)
    counts, manifest = {}, {"tokenizer": "@".join(TOKENIZER), "sources": {}, "candidates": {}}
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        for source, by_split, info in pool.map(count, SOURCES):
            counts[source] = by_split
            np.savez_compressed(out / f"counts-{source}.npz", **by_split)
            repo, revision, license_name = SOURCES[source]
            manifest["sources"][source] = {
                "dataset": repo, "revision": revision, "license": license_name} | info  # fmt: skip
            print(source, info, flush=True)
    for name, recipe in CANDIDATES.items():
        # Sources are scaled to their share, so one that ran short still weighs as intended.
        mixed = sum(m * counts[s]["train"] / counts[s]["train"].sum() for s, m in recipe.items())
        ids = top_tokens(mixed)
        np.save(out / f"{name}.npy", ids)
        manifest["candidates"][name] = {
            "million_tokens": recipe,
            "tokens_seen_in_training": int((mixed[ids] > 0).sum()),
            "ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        }
    path = REPO_ROOT / "reports" / "vocabulary-coverage" / "sources.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["candidates"], indent=1))


if __name__ == "__main__":
    main()
