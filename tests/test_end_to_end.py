"""The real runner, SpecForge's scheduler and server management, and a mock server."""

import json
import socket

import pytest
from specforge.benchmarks.runner import TaskRunner

from adaptive_serving import runner
from adaptive_serving.client import RecordingClient
from adaptive_serving.config import REPO_ROOT, Cell, ExperimentConfig
from adaptive_serving.report import aggregate, load_results, render_markdown, write_report
from adaptive_serving.runner import MOCK_COMMAND, InvalidRun, LoggedServer
from adaptive_serving.workload import PlainRenderer, RequestIndex, WorkloadTask

EAGLE = ["--speculative-algorithm", "EAGLE3", "--speculative-num-steps", "3"]


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def config():
    raw = ExperimentConfig.load(REPO_ROOT / "configs" / "baseline.yaml").model_dump()
    raw |= {"num_samples": 3, "workloads": ["coding_agent"], "concurrency": [2],
            "base_url": f"http://127.0.0.1:{free_port()}"}  # fmt: skip
    return ExperimentConfig.model_validate(raw)


def run_prompts(tmp_path, texts, args=EAGLE):
    """Send single-turn prompts through SpecForge's TaskRunner to a mock server."""
    rows = [
        {"id": f"s{i}", "workload": "w", "messages": [{"role": "user", "content": text}],
         "request_ends": [1]}
        for i, text in enumerate(texts)
    ]  # fmt: skip
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    port = free_port()
    index = RequestIndex()
    client = RecordingClient(f"http://127.0.0.1:{port}", 30, index)
    server = LoggedServer(
        client, ["--port", str(port), *args], poll_seconds=0.1, launch_timeout_seconds=30,
        launcher=MOCK_COMMAND, log_path=tmp_path / "server.log",
    )  # fmt: skip
    with server:
        metrics = TaskRunner(
            task=WorkloadTask(path=str(path)), client=client, renderer=PlainRenderer(index),
            sampling_params={"max_new_tokens": 256}, concurrency=2, warmup=False, progress=False,
        ).run()  # fmt: skip
        client.flush_cache()
    for record in client.records:  # no warmup here, so the phase never advanced
        record["phase"] = "timed"
    return client.records, metrics


def test_matrix_runs_resumes_and_reports(config, tmp_path, monkeypatch):
    out = tmp_path / "out"
    runner.run_experiment(config, out, mock=True)
    cells = load_results(out)
    assert [c["cell"]["policy"] for c in cells] == ["vanilla", "static", "adaptive"]
    vanilla, static, adaptive = cells
    assert vanilla["metrics"]["accept_length_micro"] is None
    assert static["metrics"]["num_requests"] == 8  # fixture turns, without warmup
    assert static["comparison"]["throughput_speedup"] > 0
    assert adaptive["adaptive_switches"] == [[3, 1]]
    assert all(r["ttft_s"] <= r["latency_s"] for c in cells for r in c["records"])

    # Our numbers, rebuilt from raw records, agree with SpecForge's.
    theirs = static["specforge_metrics"]
    for name in ("accept_length_macro", "accept_length_micro", "output_tokens"):
        assert static["metrics"][name] == pytest.approx(theirs[name])

    def fail(*_args, **_kwargs):
        raise AssertionError("a finished cell was run again")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "LoggedServer", fail)
        runner.run_experiment(config, out, mock=True)
        config.seed = 7
        with pytest.raises(InvalidRun, match="other settings"):
            runner.run_experiment(config, out, mock=True)

    write_report(out, tmp_path / "report")
    first = (tmp_path / "report" / "report.md").read_text()
    assert "SYNTHETIC DATA" in first
    assert first == render_markdown(load_results(out))


def test_request_level_failures_are_recorded_not_fatal(tmp_path):
    texts = ["fine", "[[http500]]", "[[abort]]", "[[streamerror]]", "[[nospec]]", "[[onetoken]]"]
    records, metrics = run_prompts(tmp_path, texts)
    failed = {r["sample_id"]: r["error"] for r in records if not r["ok"]}
    assert failed.keys() == {"s1", "s2", "s3"}
    assert "500" in failed["s1"] and "abort" in failed["s2"] and "stream error" in failed["s3"]
    assert metrics.num_failed == 3
    ours = aggregate(records, 1.0, True)
    assert (ours["num_ok"], ours["num_failed"], ours["num_missing_spec"]) == (3, 3, 1)


def cell(policy):
    return Cell(workload="coding_agent", concurrency=2, policy=policy)


def test_silent_fallback_to_static_is_caught(config):
    info = {
        "version": "1.0.1", "speculative_algorithm": "EAGLE3", "speculative_eagle_topk": 1,
        "speculative_num_steps": 3, "speculative_num_draft_tokens": 4,
        "speculative_adaptive": False,
    }  # fmt: skip
    runner.check_server(info, cell("static"), config, mock=False)
    with pytest.raises(InvalidRun, match="speculative_adaptive"):
        runner.check_server(info, cell("adaptive"), config, mock=False)
    with pytest.raises(InvalidRun, match="1.0.0"):
        runner.check_server({**info, "version": "1.0.0"}, cell("static"), config, mock=False)


def test_impossible_acceptance_metadata_is_rejected(config):
    def row(tokens, verify):
        spec = {"spec_verify_ct": verify} if verify else {}
        return {"ok": True, "sample_id": "s", "completion_tokens": tokens, "spec": spec}

    runner.check_acceptance([row(41, 10)], cell("static"), config)
    runner.check_acceptance([row(81, 10)], cell("adaptive"), config)  # up to 7 steps
    runner.check_acceptance([row(1, 0)], cell("static"), config)
    runner.check_acceptance([row(40, 0)], cell("vanilla"), config)
    for records, policy in [
        ([row(42, 10)], "static"),
        ([row(40, 0)], "static"),
        ([row(40, 10)], "vanilla"),
        ([{"ok": False, "error": "x"}], "static"),
    ]:
        with pytest.raises(InvalidRun):
            runner.check_acceptance(records, cell(policy), config)
