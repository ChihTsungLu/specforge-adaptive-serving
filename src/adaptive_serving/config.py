"""Experiment configuration, and its translation to SpecForge's benchmark schema.

One YAML file describes a matrix of workload x concurrency x policy x repeat.
Every cell becomes one validated ``specforge.benchmarks`` config, so server
flags are built by SpecForge and not duplicated here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from specforge.benchmarks.config import BenchmarkConfig, SpeculativeConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Replaces ``server_args`` for every policy when the default runs out of memory.
CONSERVATIVE_ARGS = REPO_ROOT / "configs" / "server_args_conservative.yaml"
WORKLOADS = ("chinese_chat", "coding_agent", "long_reasoning")
Mode = Literal["vanilla", "static", "adaptive"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(Strict):
    """A Hugging Face repository pinned to a commit."""

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class Speculation(Strict):
    algorithm: Literal["EAGLE", "EAGLE3"] = "EAGLE3"
    steps: int = Field(gt=0)
    #: SGLang's adaptive mode supports only top-k 1, and the static baseline has
    #: to match it for the comparison to isolate the policy.
    topk: Literal[1] = 1
    draft_tokens: int = Field(gt=1)
    #: Path relative to the repository root.
    adaptive_config: str

    @model_validator(mode="after")
    def _chain_shape(self) -> Speculation:
        if self.draft_tokens != self.steps + 1:
            raise ValueError("with topk 1, draft_tokens must be steps + 1")
        return self


class Sampling(Strict):
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = Field(default=256, gt=0)


class ExperimentConfig(Strict):
    name: str
    sglang_version: str
    target: ModelRef
    draft: ModelRef
    policies: list[Mode] = ["vanilla", "static", "adaptive"]
    workloads: list[Literal["chinese_chat", "coding_agent", "long_reasoning"]]
    concurrency: list[int] = Field(min_length=1)
    num_samples: int = Field(gt=0)
    repeats: int = Field(default=1, gt=0)
    seed: int = 42
    enable_thinking: bool = False
    speculation: Speculation
    sampling: Sampling = Sampling()
    #: Flags every server gets, so policies differ only in speculation.
    server_args: list[str] = []
    base_url: str = "http://127.0.0.1:30000"
    launch_timeout_seconds: int = 900
    request_timeout_seconds: int = 900

    @model_validator(mode="after")
    def _check_matrix(self) -> ExperimentConfig:
        for name in ("policies", "workloads", "concurrency"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be non-empty and unique, got {values}")
        if min(self.concurrency) < 1:
            raise ValueError("concurrency values must be positive")
        if any(arg.startswith("--speculative") for arg in self.server_args):
            raise ValueError("speculative flags belong in 'speculation', not in server_args")
        if not (REPO_ROOT / self.speculation.adaptive_config).is_file():
            raise ValueError(f"adaptive_config not found: {self.speculation.adaptive_config}")
        return self

    @classmethod
    def load(cls, path: str | Path, conservative_memory: bool = False) -> ExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if conservative_memory:
            raw["server_args"] = yaml.safe_load(CONSERVATIVE_ARGS.read_text(encoding="utf-8"))
            raw["name"] += "-conservative"
        config = cls.model_validate(raw)
        # Turns of one sample are sequential, so fewer samples than this can
        # never keep the requested number of requests in flight.
        if config.num_samples < max(config.concurrency):
            raise ValueError(
                f"{config.num_samples} samples cannot reach concurrency {max(config.concurrency)}"
            )
        return config

    def cells(self) -> list[Cell]:
        """Policies run back to back within a group, to limit drift between them."""
        return [
            Cell(workload=w, concurrency=c, policy=p, repeat=r)
            for r in range(self.repeats)
            for w in self.workloads
            for c in self.concurrency
            for p in self.policies
        ]


class Cell(Strict):
    workload: str
    concurrency: int
    policy: Mode
    repeat: int = 0

    @property
    def label(self) -> str:
        return f"{self.workload}-c{self.concurrency}-{self.policy}-r{self.repeat}"


def to_specforge(
    config: ExperimentConfig,
    cell: Cell,
    dataset: str,
    target_path: str | None = None,
    draft_path: str | None = None,
) -> tuple[BenchmarkConfig, SpeculativeConfig]:
    """The SpecForge config and matrix entry that measure one cell."""
    spec = config.speculation
    entry: dict = {"label": cell.policy, "batch_size": cell.concurrency}
    if cell.policy != "vanilla":
        entry |= {
            "algorithm": spec.algorithm,
            "steps": spec.steps,
            "topk": spec.topk,
            "draft_tokens": spec.draft_tokens,
        }
    if cell.policy == "adaptive":
        entry["args"] = [
            "--speculative-adaptive",
            "--speculative-adaptive-config",
            str(REPO_ROOT / spec.adaptive_config),
        ]
    benchmark = BenchmarkConfig.model_validate(
        {
            "model": target_path or config.target.repo,
            "draft_model": draft_path or config.draft.repo,
            "tasks": [{"name": "workload", "path": dataset, "num_samples": config.num_samples}],
            "matrix": [entry],
            "server": {
                "launch": True,
                "base_url": config.base_url,
                "launch_timeout_seconds": config.launch_timeout_seconds,
                "request_timeout_seconds": config.request_timeout_seconds,
                "args": [*config.server_args, "--random-seed", str(config.seed)],
            },
            "sampling": config.sampling.model_dump(),
            "concurrency": cell.concurrency,
            "enable_thinking": config.enable_thinking,
            "seed": config.seed,
        }
    )
    return benchmark, benchmark.matrix[0]
