import json
import random

import pytest

from adaptive_serving import prepare
from adaptive_serving.config import REPO_ROOT, WORKLOADS
from adaptive_serving.workload import (
    REQUEST_KEY,
    PlainRenderer,
    RequestIndex,
    WorkloadTask,
    load_rows,
)

FIXTURES = REPO_ROOT / "datasets" / "fixtures"


def fits(_sample):
    return True


@pytest.mark.parametrize("name", WORKLOADS)
def test_fixtures_are_labelled_synthetic_and_load(name):
    path = FIXTURES / f"{name}.jsonl"
    assert all(row["meta"]["origin"] == "synthetic" for row in load_rows(str(path)))
    assert len(WorkloadTask(path=str(path)).samples()) == 3


def test_multi_turn_requests_keep_history_and_identity():
    index = RequestIndex()
    renderer = PlainRenderer(index)
    sample = WorkloadTask(path=str(FIXTURES / "coding_agent.jsonl")).samples()[0]
    assert len(sample.request_messages) == 3  # the task, then two tool results
    prompts = [renderer.render(messages) for messages in sample.request_messages]
    assert [index.lookup(p)[1] for p in prompts] == [0, 1, 2]
    assert "run_shell" in prompts[0]
    assert "return a - b" not in prompts[0]
    assert "return a - b" in prompts[1]


def test_two_requests_with_one_prompt_are_rejected():
    renderer = PlainRenderer(RequestIndex())
    message = {"role": "user", "content": "same"}
    request = {"sample_id": "a", "turn": 0, "tools": None}
    renderer.render([{**message, REQUEST_KEY: request}])
    renderer.render([{**message, REQUEST_KEY: request}])  # warmup, then timed
    with pytest.raises(ValueError, match="same prompt"):
        renderer.render([{**message, REQUEST_KEY: {**request, "sample_id": "b"}}])


@pytest.mark.parametrize("ends", [[], [0], [3], [2, 1], [2]])
def test_invalid_request_points_are_rejected(tmp_path, ends):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    path = tmp_path / "bad.jsonl"
    row = {"id": "x", "workload": "w", "messages": messages, "request_ends": ends}
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        load_rows(str(path))


def oasst(message_id, parent, role, text, **labels):
    return {
        "message_id": message_id, "parent_id": parent, "role": role, "text": text, "lang": "zh",
        "deleted": False, "message_tree_id": message_id[0],
        "labels": {"name": list(labels), "value": list(labels.values())},
    }  # fmt: skip


def test_chat_conversion_takes_one_clean_path_per_tree():
    rows = [
        oasst("a1", None, "prompter", "问题一"),
        oasst("a2", "a1", "assistant", "回答一"),
        oasst("a3", "a2", "prompter", "追问"),
        oasst("b1", None, "prompter", "我的电话是……", pii=1.0),
    ]
    samples = prepare.chat_candidates(rows, fits, random.Random(0))
    assert [s["_group"] for s in samples] == ["a"]
    assert samples[0]["messages"][-1]["role"] == "user"


def trajectory(steps=6, arguments='{"command": "ls"}'):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(steps):
        function = {"name": "bash", "arguments": arguments}
        calls = [{"id": str(i), "type": "function", "function": function}]
        messages.append({"role": "assistant", "content": f"step {i}", "tool_calls": calls})
        messages.append({"role": "tool", "content": "o", "name": "bash", "tool_call_id": str(i)})
    return messages


def eval_repo(prefix="r"):
    return next(f"{prefix}{i}" for i in range(1000) if prepare.is_eval(f"{prefix}{i}"))


def agent(rows, split="eval"):
    return prepare.agent_candidates(rows, fits, random.Random(0), split)


def test_agent_conversion_keeps_tool_calls_and_never_shows_the_next_action():
    row = {"trajectory_id": "t", "repo": eval_repo(), "trajectory": trajectory(),
           "tools": [{"type": "function", "function": {"name": "bash", "description": None}}]}  # fmt: skip
    (sample,) = agent([row])
    assert len(sample["request_ends"]) == prepare.AGENT_REQUESTS
    assert len(sample["messages"]) == sample["request_ends"][-1]
    assert all(sample["messages"][end - 1]["role"] == "tool" for end in sample["request_ends"])
    call = next(m for m in sample["messages"] if m["role"] == "assistant")["tool_calls"][0]
    assert call["function"]["arguments"] == {"command": "ls"}
    assert sample["tools"][0]["function"] == {"name": "bash"}
    assert agent([row], split="train") == []


def test_agent_rows_with_secrets_or_broken_arguments_are_dropped():
    base = {"trajectory_id": "t", "repo": eval_repo(), "tools": []}
    leaky = trajectory()
    leaky[3]["content"] = "token ghp_" + "a" * 36
    assert agent([{**base, "trajectory": leaky}]) == []
    assert agent([{**base, "trajectory": trajectory(arguments="{oops")}]) == []


def test_reasoning_samples_hold_no_reference_answer():
    row = {
        "problem": eval_repo("what is "), "uuid": "u", "question_type": "math-word-problem",
        "generations": ["REFERENCE " * 2000, "WRONG"], "correctness_math_verify": [True, False],
    }  # fmt: skip
    (sample,) = prepare.reasoning_candidates([row], fits, "eval")
    assert "REFERENCE" not in json.dumps(sample)
    assert [m["role"] for m in sample["messages"]] == ["user"]
    row["generations"] = ["short", "WRONG " * 9999]
    assert prepare.reasoning_candidates([row], fits, "eval") == []
