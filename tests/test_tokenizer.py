"""Renders the prepared evaluation data with the real tokenizer.

Needs `adaptive-serving prepare` and a cached Qwen3 tokenizer, so it is skipped
on a fresh clone.
"""

import json

import pytest

from adaptive_serving.config import REPO_ROOT, WORKLOADS
from adaptive_serving.prepare import TOKENIZER
from adaptive_serving.workload import RequestIndex, WorkloadRenderer, WorkloadTask


@pytest.mark.parametrize("name", WORKLOADS)
def test_prompts_match_the_token_counts_in_the_manifest(name):
    path = REPO_ROOT / "data" / "eval" / f"{name}.jsonl"
    if not path.exists():
        pytest.skip("run `adaptive-serving prepare` first")
    from huggingface_hub import snapshot_download

    try:
        model = snapshot_download(TOKENIZER[0], revision=TOKENIZER[1], local_files_only=True)
    except OSError:
        pytest.skip("tokenizer is not cached")
    renderer = WorkloadRenderer(model, RequestIndex())
    samples = WorkloadTask(path=str(path), num_samples=20).samples()
    prompts = [renderer.render(m) for s in samples for m in s.request_messages]
    # Counted the way the server does it: from text, not from messages.
    counts = [len(renderer._tokenizer.encode(p)) for p in prompts]
    manifest = json.loads((REPO_ROOT / "datasets" / "manifests" / f"{name}.eval.json").read_text())
    assert sum(counts) == manifest["statistics"]["input_tokens"]["total"]
    assert max(counts) == manifest["statistics"]["input_tokens"]["max"]
    assert all(p.endswith("<think>\n\n</think>\n\n") for p in prompts)
    if name == "coding_agent":
        assert all('"name": "execute_bash"' in p and "<tool_response>" in p for p in prompts)
