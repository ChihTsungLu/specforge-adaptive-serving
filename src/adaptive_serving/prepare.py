"""Build workload files from pinned public datasets.

Raw samples go to ``data/`` and are never committed. What is committed is a
manifest per evaluation file: source, revision, license, sample ids, statistics
and a checksum that a rebuild has to reproduce.

Training and evaluation never share a group (a conversation tree, a code
repository or a problem). OASST uses its official splits; the others hash the
group into buckets.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
from collections import Counter
from collections.abc import Iterator
from typing import Any

from adaptive_serving.config import REPO_ROOT

TOKENIZER = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
EVAL_BUCKETS = 20  # percent of groups held out for evaluation

SOURCES: dict[str, dict[str, Any]] = {
    "chinese_chat": {
        "dataset": "OpenAssistant/oasst2",
        "revision": "179dd21fc55192153d94adb0e0ce8f69e222bf75",
        "license": "Apache-2.0",
        "attribution": "OpenAssistant contributors, OASST2",
        "files": {
            "eval": "data/validation-00000-of-00001-1deeef95c3248fe0.parquet",
            "train": "data/train-00000-of-00001-88ba0162028a73fc.parquet",
        },
        "max_prompt_tokens": 4096,
        "split_rule": "official validation / train split; at most one path per tree",
    },
    "coding_agent": {
        "dataset": "nebius/SWE-rebench-openhands-trajectories",
        "revision": "35455389ab51bf5e2306bfd436ef72d0f98bf882",
        "license": "CC-BY-4.0",
        "attribution": "Nebius, SWE-rebench-OpenHands-Trajectories (Trofimova et al., 2025)",
        "files": {"eval": "trajectories.parquet", "train": "trajectories.parquet"},
        "max_prompt_tokens": 12000,
        "split_rule": f"sha256(repo) % 100 < {EVAL_BUCKETS} is eval; at most one per repo",
        "scanned_rows": 512,
    },
    "long_reasoning": {
        "dataset": "open-r1/OpenR1-Math-220k",
        "revision": "e4e141ec9dea9f8326f4d347be56105859b2bd68",
        "license": "Apache-2.0",
        "attribution": "Open R1, OpenR1-Math-220k (problems from NuminaMath 1.5)",
        "files": {
            "eval": "data/train-00000-of-00010.parquet",
            "train": "data/train-00000-of-00010.parquet",
        },
        "max_prompt_tokens": 2048,
        "split_rule": f"sha256(normalized problem) % 100 < {EVAL_BUCKETS} is eval",
        "scanned_rows": 2000,
    },
}

#: Requests taken from one agent trajectory.
AGENT_REQUESTS = 3
#: Shortest verified reference reasoning, in characters, for a "long" problem.
MIN_REASONING_CHARS = 12000

_SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36}\b"
    r"|\bhf_[A-Za-z]{30,}\b|\bsk-[A-Za-z0-9_-]{32,}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}"
)
#: OASST reviewer labels are averages in [0, 1]. Any flag of the first group drops
#: a conversation; the second group is graded, so it only has to stay low.
_FORBIDDEN_LABELS = ("pii", "hate_speech", "sexual_content")
_LIMITED_LABELS = ("spam", "lang_mismatch", "not_appropriate", "toxicity", "violence")
MAX_LIMITED_LABEL = 1 / 3


def is_eval(group: str) -> bool:
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100 < EVAL_BUCKETS


def read_rows(source: dict[str, Any], split: str, columns: list[str]) -> Iterator[dict]:
    """Stream the first ``scanned_rows`` rows without downloading the whole file."""
    import fsspec
    import pyarrow.parquet as pq

    url = (
        f"https://huggingface.co/datasets/{source['dataset']}/resolve/"
        f"{source['revision']}/{source['files'][split]}"
    )
    limit = source.get("scanned_rows")
    with fsspec.open(url, "rb", block_size=8 << 20) as handle:
        parquet = pq.ParquetFile(handle, buffer_size=4 << 20)
        count = 0
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if limit is not None and count >= limit:
                    return
                count += 1
                yield row


def chat_candidates(rows: list[dict], fits: Any, rng: random.Random) -> list[dict]:
    """One root-to-prompt path per Chinese conversation tree."""
    by_id = {row["message_id"]: row for row in rows}

    def clean(row: dict) -> bool:
        labels = row["labels"] or {"name": [], "value": []}
        scores = dict(zip(labels["name"], labels["value"], strict=True))
        return (
            not row["deleted"]
            and all(scores.get(name, 0) == 0 for name in _FORBIDDEN_LABELS)
            and all(scores.get(name, 0) <= MAX_LIMITED_LABEL for name in _LIMITED_LABELS)
        )

    trees: dict[str, list[list[dict]]] = {}
    for row in rows:
        if row["lang"] != "zh" or row["role"] != "prompter":
            continue
        path = [row]
        while path[0]["parent_id"]:
            path.insert(0, by_id[path[0]["parent_id"]])
        if all(message["lang"] == "zh" and clean(message) for message in path):
            trees.setdefault(row["message_tree_id"], []).append(path)

    samples = []
    for tree_id in sorted(trees):
        path = rng.choice(sorted(trees[tree_id], key=lambda p: p[-1]["message_id"]))
        roles = {"prompter": "user", "assistant": "assistant"}
        messages = [{"role": roles[m["role"]], "content": m["text"]} for m in path]
        ends = [i + 1 for i, m in enumerate(messages) if m["role"] == "user"]
        sample = _sample("chinese_chat", path[-1]["message_id"], tree_id, messages, ends)
        if fits(sample):
            samples.append(sample)
    return samples


def _drop_none(value: Any) -> Any:
    """Parquet structs fill absent JSON keys with null; remove them again."""
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    return [_drop_none(v) for v in value] if isinstance(value, list) else value


def agent_messages(trajectory: list[dict]) -> list[dict]:
    """OpenHands messages in the form chat templates expect."""
    messages = []
    for raw in trajectory:
        message = {"role": raw["role"], "content": raw["content"] or ""}
        if raw["role"] == "assistant" and raw["tool_calls"]:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": json.loads(call["function"]["arguments"]),
                    },
                }
                for call in raw["tool_calls"]
            ]
        if raw["role"] == "tool":
            message |= {"name": raw["name"], "tool_call_id": raw["tool_call_id"]}
        messages.append(message)
    return messages


def agent_candidates(rows: list[dict], fits: Any, rng: random.Random, split: str) -> list[dict]:
    """Trajectories cut at a few points where the agent has to act next."""
    samples, repos = [], set()
    for row in rows:
        if is_eval(row["repo"]) != (split == "eval") or row["repo"] in repos:
            continue
        if _SECRET.search(json.dumps(row["trajectory"])):
            continue
        try:
            messages = agent_messages(row["trajectory"])
        except json.JSONDecodeError:
            continue  # the recorded agent emitted malformed arguments
        tools = _drop_none(row["tools"])
        ends = []
        for end in range(1, len(messages)):
            if messages[end]["role"] != "assistant" or messages[end - 1]["role"] == "assistant":
                continue
            probe = _sample(
                "coding_agent", row["trajectory_id"], row["repo"], messages, [end], tools
            )
            if not fits(probe):
                break
            ends.append(end)
        # The first point has no tool output in its history yet.
        if len(ends) <= AGENT_REQUESTS:
            continue
        chosen = sorted(rng.sample(ends[1:], AGENT_REQUESTS))
        repos.add(row["repo"])
        samples.append(
            _sample("coding_agent", row["trajectory_id"], row["repo"], messages, chosen, tools)
        )
    return samples


def reasoning_candidates(rows: list[dict], fits: Any, split: str) -> list[dict]:
    """Problems whose verified reference reasoning is long. Only the problem is kept."""
    samples, seen = [], set()
    for row in rows:
        problem = row["problem"].strip()
        group = " ".join(problem.lower().split())
        if is_eval(group) != (split == "eval") or group in seen:
            continue
        verified = [
            len(text)
            for text, ok in zip(
                row["generations"] or [], row["correctness_math_verify"] or [], strict=False
            )
            if ok
        ]
        if row["question_type"] != "math-word-problem" or not verified:
            continue
        if min(verified) < MIN_REASONING_CHARS or "![" in problem:  # needs an image
            continue
        content = f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        sample = _sample(
            "long_reasoning", row["uuid"], group, [{"role": "user", "content": content}], [1]
        )
        if fits(sample):
            seen.add(group)
            samples.append(sample)
    return samples


def _sample(
    workload: str,
    source_id: str,
    group: str,
    messages: list[dict],
    ends: list[int],
    tools: list[dict] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"{workload}/{source_id}",
        "workload": workload,
        "messages": messages[: ends[-1]],
        "tools": tools,
        "request_ends": ends,
        "meta": {"origin": "public-dataset", "source_id": source_id},
        "_group": group,
    }


class PromptCounter:
    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])

    def counts(self, sample: dict[str, Any]) -> list[int]:
        return [
            len(
                self._tokenizer.apply_chat_template(
                    sample["messages"][:end],
                    tools=sample["tools"],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
            )
            for end in sample["request_ends"]
        ]


def statistics_of(samples: list[dict], counts: list[list[int]]) -> dict[str, Any]:
    flat = sorted(n for per_sample in counts for n in per_sample)
    messages = [m for s in samples for m in s["messages"]]
    calls = Counter(
        call["function"]["name"] for m in messages for call in m.get("tool_calls") or []
    )
    return {
        "num_requests": len(flat),
        "input_tokens": {
            "min": flat[0],
            "median": statistics.median(flat),
            "mean": round(statistics.fmean(flat), 1),
            "max": flat[-1],
            "total": sum(flat),
        },
        "user_turns_per_sample": dict(
            sorted(
                Counter(sum(m["role"] == "user" for m in s["messages"]) for s in samples).items()
            )
        ),
        "messages_per_sample": {
            "min": min(len(s["messages"]) for s in samples),
            "max": max(len(s["messages"]) for s in samples),
        },
        "tools_offered": max(len(s["tools"] or []) for s in samples),
        "tool_responses_in_history": sum(m["role"] == "tool" for m in messages),
        "tool_calls_in_history": dict(calls.most_common()),
    }


def prepare(name: str, split: str, num_samples: int, seed: int, update_manifest: bool) -> None:
    source = SOURCES[name]
    counter = PromptCounter()
    rng = random.Random(f"{seed}/{name}/{split}")

    def fits(sample: dict) -> bool:
        return max(counter.counts(sample)) <= source["max_prompt_tokens"]

    if name == "chinese_chat":
        columns = ["message_id", "parent_id", "text", "role", "lang", "deleted",
                   "message_tree_id", "labels"]  # fmt: skip
        candidates = chat_candidates(list(read_rows(source, split, columns)), fits, rng)
    elif name == "coding_agent":
        columns = ["trajectory_id", "repo", "trajectory", "tools"]
        candidates = agent_candidates(list(read_rows(source, split, columns)), fits, rng, split)
    else:
        columns = ["problem", "uuid", "question_type", "generations", "correctness_math_verify"]
        candidates = reasoning_candidates(list(read_rows(source, split, columns)), fits, split)

    if len(candidates) < num_samples:
        raise SystemExit(f"{name}/{split}: only {len(candidates)} candidates for {num_samples}")
    samples = rng.sample(candidates, num_samples)
    for sample in samples:
        del sample["_group"]
    body = "".join(
        json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n" for sample in samples
    ).encode()
    digest = hashlib.sha256(body).hexdigest()

    manifest_path = REPO_ROOT / "datasets" / "manifests" / f"{name}.eval.json"
    if split == "eval" and not update_manifest:
        expected = json.loads(manifest_path.read_text())["sha256"]
        if digest != expected:
            raise SystemExit(f"{name}: rebuilt checksum {digest} != committed {expected}")
    path = REPO_ROOT / "data" / split / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    if split == "eval" and update_manifest:
        manifest = {
            "workload": name,
            "split": split,
            "sha256": digest,
            "source": {k: source[k] for k in ("dataset", "revision", "license", "attribution")}
            | {"file": source["files"][split], "scanned_rows": source.get("scanned_rows", "all")},
            "split_rule": source["split_rule"],
            "seed": seed,
            "num_candidates": len(candidates),
            "num_samples": len(samples),
            "tokenizer": "@".join(TOKENIZER),
            "thinking_mode": "off (token counts); set per experiment by enable_thinking",
            "truncation": (
                f"no text is cut; a request over {source['max_prompt_tokens']} prompt tokens is "
                "not eligible"
            ),
            "statistics": statistics_of(samples, [counter.counts(s) for s in samples]),
            "sample_ids": [s["meta"]["source_id"] for s in samples],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{path}: {len(samples)} of {len(candidates)} candidates, sha256 {digest[:12]}")
