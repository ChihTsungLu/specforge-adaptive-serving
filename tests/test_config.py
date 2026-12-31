import json

import pytest
from pydantic import ValidationError
from specforge.benchmarks.server import build_server_args

from adaptive_serving.config import REPO_ROOT, ExperimentConfig, to_specforge
from adaptive_serving.preflight import check_pair, missing_flags


def load(name="baseline"):
    return ExperimentConfig.load(REPO_ROOT / "configs" / f"{name}.yaml")


@pytest.mark.parametrize("name, cells", [("baseline", 18), ("smoke", 6), ("reasoning", 3)])
def test_shipped_configs_have_the_documented_size(name, cells):
    assert len(load(name).cells()) == cells


def test_policies_differ_only_in_speculative_flags():
    config = load()
    args = {
        cell.policy: build_server_args(*to_specforge(config, cell, "data.jsonl"))
        for cell in config.cells()
        if cell.workload == "chinese_chat" and cell.concurrency == 8
    }
    static, adaptive = args["static"], args["adaptive"]
    assert [a for a in args["vanilla"] if a.startswith("--speculative")] == []
    assert adaptive[: len(static)] == static
    assert adaptive[len(static)] == "--speculative-adaptive"
    assert len(adaptive) == len(static) + 3

    start = static.index("--speculative-algorithm")
    speculative = static[start : start + 10]
    assert speculative[0::2] == [
        "--speculative-algorithm",
        "--speculative-draft-model-path",
        "--speculative-num-steps",
        "--speculative-eagle-topk",
        "--speculative-num-draft-tokens",
    ]
    assert static[:start] + static[start + 10 :] == args["vanilla"]


@pytest.mark.parametrize(
    "change",
    [
        {"policies": []},
        {"concurrency": [0]},
        {"concurrency": [8, 8]},
        {"server_args": ["--speculative-algorithm=EAGLE3"]},
        {"draft": {"repo": "a/b", "revision": "main"}},
        {"unknown_field": 1},
    ],
)
def test_bad_configs_are_rejected(change):
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**load().model_dump(), **change})


def test_conservative_memory_changes_every_policy_alike():
    normal = load()
    small = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml", True)
    assert small.name != normal.name  # so results land in another directory
    assert "--max-total-tokens=100000" in small.server_args
    changed = {"name", "server_args"}
    assert small.model_dump(exclude=changed) == normal.model_dump(exclude=changed)


def test_reasoning_supplement_reaches_specforge_as_configured():
    config = load("reasoning")
    benchmark, _ = to_specforge(config, config.cells()[0], "data.jsonl")
    assert benchmark.enable_thinking
    assert benchmark.sampling.top_k == 20
    assert benchmark.sampling.max_new_tokens == 2048


def test_too_few_samples_for_the_concurrency_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps({**load().model_dump(), "num_samples": 4}))
    with pytest.raises(ValueError, match="cannot reach concurrency 8"):
        ExperimentConfig.load(path)


def test_draft_tokens_must_match_steps():
    raw = load().model_dump()
    raw["speculation"]["draft_tokens"] = 8
    with pytest.raises(ValidationError, match="steps \\+ 1"):
        ExperimentConfig.model_validate(raw)


def test_missing_flags_understands_both_flag_forms():
    help_text = "[--dtype {auto,bfloat16}] [--port PORT], --random-seed"
    args = ["--dtype=bfloat16", "--port", "30000", "--random-seed", "42"]
    assert missing_flags(help_text, args) == []
    assert missing_flags(help_text, [*args, "--made-up=1"]) == ["--made-up"]


def test_incompatible_drafts_are_named():
    target = {"hidden_size": 4096, "vocab_size": 151936}
    good = {**target, "architectures": ["LlamaForCausalLMEagle3"], "draft_vocab_size": 32000}
    assert check_pair(target, good) == []
    # The layout of RedHatAI/Qwen3-8B-speculator.eagle3, which v1.0.1 cannot load.
    problems = check_pair(target, {"architectures": ["Eagle3Speculator"]})
    assert "not SGLang EAGLE-3" in problems[0]
    assert len(check_pair(target, {**good, "hidden_size": 2560})) == 1
