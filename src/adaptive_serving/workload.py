"""The ``workload`` SpecForge task, and a renderer that supports tool schemas.

SpecForge's own ``jsonl`` task replays every assistant turn and has no way to
pass tool schemas to the chat template. Agent trajectories need both a bounded
number of requests and their tools, so rows here name their request points:

    {"id": ..., "workload": ..., "messages": [...], "tools": [...] | null,
     "request_ends": [n, ...], "meta": {...}}

Each ``n`` in ``request_ends`` is one request whose prompt is ``messages[:n]``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from specforge.benchmarks.client import PromptRenderer
from specforge.benchmarks.tasks import TASKS, BenchmarkTask, Sample

#: Key on a prompt's first message that carries the request's identity and tools
#: through SpecForge's runner, which only forwards message lists.
REQUEST_KEY = "_request"


def load_rows(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    seen = set()
    for index, row in enumerate(rows, start=1):
        where = f"{path}:{index}"
        missing = {"id", "workload", "messages", "request_ends"} - row.keys()
        if missing:
            raise ValueError(f"{where}: missing {sorted(missing)}")
        if row["id"] in seen:
            raise ValueError(f"{where}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        messages, ends = row["messages"], row["request_ends"]
        if not ends or ends != sorted(set(ends)) or ends[0] < 1 or ends[-1] > len(messages):
            raise ValueError(f"{where}: invalid request_ends {ends}")
        for end in ends:
            if messages[end - 1]["role"] not in ("user", "tool"):
                raise ValueError(f"{where}: request {end} does not end on a user or tool message")
    return rows


@TASKS.register
class WorkloadTask(BenchmarkTask):
    name = "workload"
    description = "Prepared workload file with explicit request points and tools"
    supports_path = True

    def load(self) -> Iterable[Sample]:
        rows = load_rows(self.path)
        if self.num_samples and len(rows) < self.num_samples:
            raise ValueError(f"{self.path} has {len(rows)} samples, need {self.num_samples}")
        for row in self.limit(rows):
            prefixes = []
            for turn, end in enumerate(row["request_ends"]):
                first, *rest = row["messages"][:end]
                request = {"sample_id": row["id"], "turn": turn, "tools": row.get("tools")}
                prefixes.append([{**first, REQUEST_KEY: request}, *rest])
            yield Sample(request_messages=prefixes)


class RequestIndex:
    """Remembers which sample and turn produced each rendered prompt."""

    def __init__(self) -> None:
        self._requests: dict[str, tuple[str, int]] = {}

    def add(self, prompt: str, request: dict[str, Any]) -> None:
        key = (request["sample_id"], request["turn"])
        if self._requests.setdefault(prompt, key) != key:
            raise ValueError(f"{key} and {self._requests[prompt]} render to the same prompt")

    def lookup(self, prompt: str) -> tuple[str, int]:
        return self._requests[prompt]


class WorkloadRenderer(PromptRenderer):
    """SpecForge's renderer, plus tool schemas and request bookkeeping."""

    def __init__(self, model: str, index: RequestIndex, enable_thinking: bool = False):
        super().__init__(model, enable_thinking=enable_thinking)
        self._index = index

    def render(self, messages: list[dict[str, Any]]) -> str:
        first = dict(messages[0])
        request = first.pop(REQUEST_KEY)
        prompt = self._tokenizer.apply_chat_template(
            [first, *messages[1:]],
            tools=request["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._enable_thinking,
        )
        if self._server_bos is not None:
            prompt = prompt.removeprefix(self._server_bos)
        self._index.add(prompt, request)
        return prompt


class PlainRenderer:
    """Tokenizer-free stand-in for mock runs, so they work offline."""

    def __init__(self, index: RequestIndex):
        self._index = index

    def render(self, messages: list[dict[str, Any]]) -> str:
        first = dict(messages[0])
        request = first.pop(REQUEST_KEY)
        parts = [json.dumps(request["tools"])] if request["tools"] else []
        parts += [
            f"{m['role']}: {m.get('content') or ''}{json.dumps(m.get('tool_calls') or '')}"
            for m in (first, *messages[1:])
        ]
        prompt = "\n".join(parts) + "\nassistant:"
        self._index.add(prompt, request)
        return prompt
