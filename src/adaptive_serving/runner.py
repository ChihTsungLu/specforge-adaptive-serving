"""Run the experiment matrix: one fresh server per cell, raw records on disk.

A fresh server per cell keeps the adaptive policy's learned state, the prefix
cache and allocator state from leaking between cells.

    <out>/<cell label>/requests.jsonl   one raw record per request
    <out>/<cell label>/cell.json        settings, server state, SpecForge metrics
    <out>/<cell label>/server.log
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from specforge.benchmarks.runner import TaskRunner, build_task, sampling_params_for
from specforge.benchmarks.server import ManagedServer, build_server_args

from adaptive_serving.client import RecordingClient
from adaptive_serving.config import REPO_ROOT, Cell, ExperimentConfig, to_specforge
from adaptive_serving.workload import PlainRenderer, RequestIndex, WorkloadRenderer

SGLANG_COMMAND = [sys.executable, "-m", "sglang.launch_server"]
MOCK_COMMAND = [sys.executable, "-m", "adaptive_serving.mock_server"]

#: Three INFO lines of SGLang v1.0.1. The policy line reports a changed decision
#: in one batch-size slot. The switch line reports the runtime really changing,
#: which also happens when the batch size moves to another slot.
_STATE_BUILT = re.compile(
    r"Built adaptive runtime state steps=(\d+): elapsed=([\d.]+)s, mem=(-?[\d.]+)GB"
)
_POLICY_UPDATE = re.compile(r"Adaptive spec params updated: steps (\d+) -> (\d+)")
_RUNTIME_SWITCH = re.compile(r"Switch adaptive runtime state: steps (\d+) -> (\d+)")
_SERVER_INFO_KEYS = (
    "version", "launch_command", "attention_backend", "dtype", "context_length",
    "chunked_prefill_size", "max_running_requests", "max_total_tokens", "mem_fraction_static",
    "disable_radix_cache", "disable_overlap_schedule", "schedule_policy", "stream_interval",
    "random_seed", "cuda_graph_config", "speculative_algorithm", "speculative_num_steps",
    "speculative_eagle_topk", "speculative_num_draft_tokens", "speculative_adaptive",
    "speculative_adaptive_config",
)  # fmt: skip
# Not speculative_num_steps: v1.0.1 fills it from the configuration, so it never
# shows the step count the adaptive policy is using.
_INTERNAL_STATE_KEYS = (
    "avg_spec_accept_length", "memory_usage", "effective_max_running_requests_per_dp",
    "decode_cuda_graph_bs",
)  # fmt: skip


class InvalidRun(RuntimeError):
    """The server is not measuring what the cell says; its data must not be used."""


class BudgetReached(RuntimeError):
    """Starting another cell would pass the deadline; finished cells are kept."""


class LoggedServer(ManagedServer):
    """SpecForge's managed server, with output in a file and a swappable command.

    While it runs, ``server.pid`` next to the log names its process group, so a
    session can clean up exactly this server if the runner itself is killed.
    """

    def __init__(self, *args: Any, launcher: list[str], log_path: Path, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._launcher = launcher
        self._log_path = log_path

    @property
    def command(self) -> list[str]:
        # exec keeps the PID, so upstream's process tracking still applies.
        script = 'log="$1"; shift; exec "$@" >"$log" 2>&1'
        return ["sh", "-c", script, "sh", str(self._log_path), *self._launcher, *self._args]

    def _wait_until_ready(self) -> None:
        self._log_path.with_name("server.pid").write_text(str(self._process.pid))
        super()._wait_until_ready()

    def stop(self) -> None:
        super().stop()
        self._log_path.with_name("server.pid").unlink(missing_ok=True)


def workload_path(name: str, mock: bool) -> Path:
    if mock:
        return REPO_ROOT / "datasets" / "fixtures" / f"{name}.jsonl"
    return REPO_ROOT / "data" / "eval" / f"{name}.jsonl"


def summarize_server(info: dict[str, Any]) -> dict[str, Any]:
    state = (info.get("internal_states") or [{}])[0]
    return {
        **{key: info.get(key) for key in _SERVER_INFO_KEYS},
        "internal_state": {key: state.get(key) for key in _INTERNAL_STATE_KEYS},
    }


def check_server(info: dict[str, Any], cell: Cell, config: ExperimentConfig, mock: bool) -> None:
    """SGLang falls back to static speculation with only a warning; catch that here."""
    if not mock and not str(info.get("version", "")).startswith(config.sglang_version):
        raise InvalidRun(f"server is SGLang {info.get('version')}, not {config.sglang_version}")
    if cell.policy == "vanilla":
        expected: dict[str, Any] = {"speculative_algorithm": None}
    else:
        spec = config.speculation
        expected = {
            "speculative_algorithm": spec.algorithm,
            "speculative_adaptive": cell.policy == "adaptive",
            "speculative_eagle_topk": spec.topk,
            "speculative_num_steps": spec.steps,
            "speculative_num_draft_tokens": spec.draft_tokens,
        }
    wrong = {k: (v, info.get(k)) for k, v in expected.items() if info.get(k) != v}
    if wrong:
        raise InvalidRun(f"{cell.label}: server settings (expected, actual): {wrong}")


def max_steps(cell: Cell, config: ExperimentConfig) -> int:
    if cell.policy != "adaptive":
        return config.speculation.steps
    raw = json.loads((REPO_ROOT / config.speculation.adaptive_config).read_text())
    return max(max(v["candidate_steps"]) for k, v in raw.items() if k.isdigit())


def check_acceptance(records: list[dict[str, Any]], cell: Cell, config: ExperimentConfig) -> None:
    """Reject telemetry that contradicts the cell, before spending more GPU time."""
    done = [r for r in records if r["ok"]]
    if not done:
        raise InvalidRun(f"{cell.label}: every request failed; first: {records[0]['error']}")
    verified = [r for r in done if r["spec"].get("spec_verify_ct")]
    if cell.policy == "vanilla":
        if verified:
            raise InvalidRun(f"{cell.label}: vanilla server reported speculative metrics")
        return
    # A one-token reply ends at prefill, so it never verifies.
    if not verified and any(r["completion_tokens"] > 1 for r in done):
        raise InvalidRun(f"{cell.label}: no request carries speculative metrics")
    limit = max_steps(cell, config) + 1
    for r in verified:
        verify, tokens = r["spec"]["spec_verify_ct"], r["completion_tokens"]
        # The first token comes from prefill, the rest from verify rounds.
        if tokens > 1 + verify * limit:
            raise InvalidRun(
                f"{cell.label}: {tokens} tokens from {verify} verify rounds exceeds "
                f"{limit} per round ({r['sample_id']})"
            )


def adaptive_evidence(log: bytes, timed_from: int, config: ExperimentConfig) -> dict[str, Any]:
    """What the server log proves about adaptive mode, split at the start of timing.

    Rounds run at zero draft steps are not counted anywhere in v1.0.1: they raise
    ``spec_verify_ct`` like a round whose drafts were all rejected.
    """

    def pairs(pattern: re.Pattern, text: str) -> list[list[int]]:
        return [[int(a), int(b)] for a, b in pattern.findall(text)]

    whole = log.decode(errors="replace")
    warmup, timed = (part.decode(errors="replace") for part in (log[:timed_from], log[timed_from:]))
    before, during = pairs(_RUNTIME_SWITCH, warmup), pairs(_RUNTIME_SWITCH, timed)
    start = before[-1][1] if before else config.speculation.steps
    return {
        "states_built": [
            {"steps": int(steps), "elapsed_s": float(elapsed), "mem_gb": float(mem)}
            for steps, elapsed, mem in _STATE_BUILT.findall(whole)
        ],
        "policy_updates_warmup": pairs(_POLICY_UPDATE, warmup),
        "policy_updates_timed": pairs(_POLICY_UPDATE, timed),
        "runtime_switches_warmup": before,
        "runtime_switches_timed": during,
        "steps_used_timed": sorted({start, *(new for _, new in during)}),
        "target_only_rounds": None,
    }


def check_thinking(records: list[dict[str, Any]], cell: Cell, config: ExperimentConfig) -> None:
    """Qwen3 writes ``<think>`` itself when thinking is on. A majority decides, because
    one odd sampled reply is not a configuration error; the report shows the count."""
    done = [r for r in records if r["ok"]]
    opened = sum(r["output_text"].lstrip().startswith("<think>") for r in done)
    if (opened * 2 > len(done)) != config.enable_thinking:
        raise InvalidRun(
            f"{cell.label}: enable_thinking is {config.enable_thinking}, but {opened} of "
            f"{len(done)} replies open a think block"
        )


def _command_output(*command: str) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    return result.stdout.strip() or None


def environment() -> dict[str, Any]:
    git = ("git", "-C", str(REPO_ROOT))
    return {
        "gpu": _command_output(
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"
        ),
        "python": sys.version.split()[0],
        "repo_commit": _command_output(*git, "rev-parse", "HEAD"),
        "repo_dirty": bool(_command_output(*git, "status", "--porcelain")),
    }


def fingerprint(config: ExperimentConfig, cell: Cell, dataset: Path, mock: bool) -> str:
    """Identifies everything that must match for a finished cell to be reused."""
    shared = config.model_dump(exclude={"policies", "workloads", "concurrency", "repeats"})
    shared["gpu"] = environment()["gpu"]
    shared["adaptive"] = (REPO_ROOT / config.speculation.adaptive_config).read_text()
    blob = json.dumps([shared, cell.model_dump(), mock], sort_keys=True).encode()
    return hashlib.sha256(blob + dataset.read_bytes()).hexdigest()


def run_cell(
    config: ExperimentConfig,
    cell: Cell,
    out: Path,
    *,
    mock: bool,
    target_path: str | None,
    draft_path: str | None,
) -> None:
    dataset = workload_path(cell.workload, mock)
    directory = out / cell.label
    done, mark = directory / "cell.json", fingerprint(config, cell, dataset, mock)
    if done.exists():
        if json.loads(done.read_text())["fingerprint"] != mark:
            raise InvalidRun(
                f"{directory} holds a run with other settings or another GPU; use a new --out"
            )
        print(f"[skip] {cell.label} is already complete")
        return
    directory.mkdir(parents=True, exist_ok=True)

    benchmark, entry = to_specforge(config, cell, str(dataset), target_path, draft_path)
    index = RequestIndex()
    renderer = (
        PlainRenderer(index)
        if mock
        else WorkloadRenderer(benchmark.model, index, config.enable_thinking)
    )
    client = RecordingClient(config.base_url, config.request_timeout_seconds, index)
    log_path = directory / "server.log"
    server = LoggedServer(
        client,
        build_server_args(benchmark, entry),
        launch_timeout_seconds=config.launch_timeout_seconds,
        poll_seconds=0.2 if mock else 2.0,
        launcher=MOCK_COMMAND if mock else SGLANG_COMMAND,
        log_path=log_path,
    )
    timed_from: list[int] = []
    client.on_timed = lambda: timed_from.append(log_path.stat().st_size)
    launched = time.time()
    try:
        with server:
            startup = time.time() - launched
            before = client.server_info()
            check_server(before, cell, config, mock)
            task_config = benchmark.tasks[0]
            with build_task(task_config, config.seed) as task:
                metrics = TaskRunner(
                    task=task,
                    client=client,
                    renderer=renderer,
                    sampling_params=sampling_params_for(benchmark, task_config, task),
                    concurrency=cell.concurrency,
                    progress=False,
                ).run()
            after = client.server_info()
    finally:
        # Written even when the cell fails, for diagnosis. Without cell.json the
        # cell still counts as incomplete and is rerun.
        with open(directory / "requests.jsonl", "w", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(record, ensure_ascii=False) + "\n" for record in client.records
            )

    timed = [r for r in client.records if r["phase"] == "timed"]
    check_acceptance(timed, cell, config)
    if not mock:
        check_thinking(timed, cell, config)
    adaptive = cell.policy == "adaptive"
    result = {
        "fingerprint": mark,
        "synthetic": mock,
        "experiment": config.model_dump(),
        "cell": cell.model_dump(),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "environment": environment(),
        "server_startup_s": startup,
        "server_before": summarize_server(before),
        "server_after": summarize_server(after),
        "adaptive": (
            adaptive_evidence(log_path.read_bytes(), timed_from[0], config) if adaptive else None
        ),
        # Wall time of the timed phase, measured by SpecForge around all requests.
        "wall_time_s": metrics.latency_seconds,
        "specforge_metrics": asdict(metrics),
    }
    partial = directory / "cell.json.tmp"
    partial.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    partial.rename(done)
    print(f"[done] {cell.label}: {len(timed)} requests in {metrics.latency_seconds:.1f}s")


def run_experiment(
    config: ExperimentConfig, out: Path, mock: bool = False, deadline: float | None = None
) -> None:
    """Run every unfinished cell. ``deadline`` is a Unix time no cell should run past."""
    target_path = draft_path = None
    if not mock:
        from adaptive_serving.preflight import local_snapshot

        target_path, draft_path = local_snapshot(config.target), local_snapshot(config.draft)
    cells, longest = config.cells(), 0.0
    for number, cell in enumerate(cells, start=1):
        print(f"[{number}/{len(cells)}] {cell.label}", flush=True)
        if deadline is not None and time.time() + longest > deadline:
            raise BudgetReached(f"not starting {cell.label}: the budget is nearly used up")
        started = time.time()
        run_cell(config, cell, out, mock=mock, target_path=target_path, draft_path=draft_path)
        longest = max(longest, time.time() - started)
