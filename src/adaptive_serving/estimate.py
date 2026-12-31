"""GPU time and cost of an experiment, before it runs.

Without smoke results the rates are assumptions for an A40-class card. With them
they are measured, which is what the session's budget check uses. Both count every
request at the full output limit and ignore prefix cache hits, so they lean high.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from typing import Any

from adaptive_serving.config import REPO_ROOT, ExperimentConfig
from adaptive_serving.report import tpot

#: Stopping a server, flushing, and checks, per cell.
CELL_OVERHEAD_S = 15
#: Applied to estimates that decide whether to spend more.
MARGIN = 1.2


@dataclass
class Rates:
    startup_s: dict[str, float]
    prefill_tps: float
    #: Output tokens per second by (policy, concurrency).
    decode_tps: dict[tuple[str, int], float]


def assumed(speedup: float = 1.0) -> Rates:
    vanilla = {1: 28.0, 8: 170.0}
    return Rates(
        startup_s={"vanilla": 120, "static": 160, "adaptive": 240},
        prefill_tps=2500,
        decode_tps={
            (policy, c): tps * (1 if policy == "vanilla" else speedup)
            for policy in ("vanilla", "static", "adaptive")
            for c, tps in vanilla.items()
        },
    )


def measured(cells: list[dict[str, Any]]) -> Rates:
    """Rates from finished smoke cells, as loaded by ``report.load_results``."""
    startup: dict[str, list[float]] = {}
    decode: dict[tuple[str, int], float] = {}
    prefill = None
    for cell in cells:
        policy, concurrency = cell["cell"]["policy"], cell["cell"]["concurrency"]
        startup.setdefault(policy, []).append(cell["server_startup_s"])
        done = [r for r in cell["records"] if r["phase"] == "timed" and r["ok"]]
        per_token = [t for t in map(tpot, done) if t]
        decode[policy, concurrency] = concurrency / statistics.fmean(per_token)
        if (policy, concurrency) == ("vanilla", 1):
            computed = sum(r["prompt_tokens"] - (r["cached_tokens"] or 0) for r in done)
            prefill = computed / sum(r["ttft_s"] for r in done)
    if prefill is None:
        raise SystemExit("the smoke results have no vanilla cell at concurrency 1")
    return Rates({p: statistics.fmean(v) for p, v in startup.items()}, prefill, decode)


def experiment_seconds(config: ExperimentConfig, rates: Rates) -> float:
    total = 0.0
    for cell in config.cells():
        manifest = REPO_ROOT / "datasets" / "manifests" / f"{cell.workload}.eval.json"
        described = json.loads(manifest.read_text())
        stats, share = described["statistics"], config.num_samples / described["num_samples"]
        prefill = stats["input_tokens"]["total"] * share / rates.prefill_tps
        output = stats["num_requests"] * share * config.sampling.max_new_tokens
        decode = output / rates.decode_tps[cell.policy, cell.concurrency]
        # The warmup repeats the first ``concurrency`` samples, untimed.
        passes = 1 + min(cell.concurrency, config.num_samples) / config.num_samples
        total += rates.startup_s[cell.policy] + CELL_OVERHEAD_S + (prefill + decode) * passes
    return total
