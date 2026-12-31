"""Checks that run before any server starts, so a bad setup costs seconds, not GPU hours."""

from __future__ import annotations

import hashlib
import json
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from specforge.benchmarks.server import build_server_args

from adaptive_serving.config import REPO_ROOT, ExperimentConfig, ModelRef, to_specforge
from adaptive_serving.runner import SGLANG_COMMAND, workload_path
from adaptive_serving.workload import load_rows


def local_snapshot(ref: ModelRef) -> str:
    """Path of the already downloaded pinned revision; never downloads."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(ref.repo, revision=ref.revision, local_files_only=True)
    except LocalEntryNotFoundError:
        raise SystemExit(
            f"{ref.repo}@{ref.revision} is not downloaded; run scripts/gpu_setup.sh"
        ) from None


def check_pair(target: dict, draft: dict) -> list[str]:
    """Shape compatibility of a target and an EAGLE-3 draft, from their config.json."""
    problems = []
    if draft.get("architectures") != ["LlamaForCausalLMEagle3"]:
        problems.append(f"draft architecture {draft.get('architectures')} is not SGLang EAGLE-3")
    for key in ("hidden_size", "vocab_size"):
        if draft.get(key) != target.get(key):
            problems.append(f"{key}: draft {draft.get(key)} != target {target.get(key)}")
    if (draft.get("draft_vocab_size") or 0) > target.get("vocab_size", 0):
        problems.append("draft_vocab_size is larger than the target vocabulary")
    return problems


def missing_flags(help_text: str, args: list[str]) -> list[str]:
    known = set(help_text.replace(",", " ").replace("[", " ").replace("]", " ").split())
    return sorted({a.split("=")[0] for a in args if a.startswith("--")} - known)


def check_datasets(config: ExperimentConfig) -> list[str]:
    problems = []
    for name in config.workloads:
        path = workload_path(name, mock=False)
        manifest = REPO_ROOT / "datasets" / "manifests" / f"{name}.eval.json"
        if not path.is_file():
            problems.append(f"{path} is missing; run `adaptive-serving prepare`")
            continue
        expected = json.loads(manifest.read_text())["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"{path} does not match the checksum in {manifest.name}")
        if len(load_rows(str(path))) < config.num_samples:
            problems.append(f"{path} has fewer than {config.num_samples} samples")
    return problems


def preflight(config: ExperimentConfig) -> list[str]:
    problems = check_datasets(config)
    try:
        installed = version("sglang")
        if not installed.startswith(config.sglang_version):
            problems.append(f"sglang {installed} is installed, need {config.sglang_version}")
    except PackageNotFoundError:
        return [*problems, "sglang is not installed"]

    target, draft = local_snapshot(config.target), local_snapshot(config.draft)
    problems += check_pair(
        *(json.loads((Path(path) / "config.json").read_text()) for path in (target, draft))
    )
    result = subprocess.run(
        [*SGLANG_COMMAND, "--help"], capture_output=True, text=True, timeout=300, check=False
    )
    if result.returncode != 0:
        return [*problems, f"`launch_server --help` failed: {result.stderr[-500:]}"]
    for cell in config.cells():
        args = build_server_args(*to_specforge(config, cell, "unused", target, draft))
        for flag in missing_flags(result.stdout, args):
            problem = f"SGLang does not know {flag}"
            if problem not in problems:
                problems.append(problem)
    return problems
