"""Decide whether finished cells are good enough to spend more GPU time on."""

from __future__ import annotations

import json
from typing import Any

from adaptive_serving.config import REPO_ROOT, Cell, ExperimentConfig

#: Greedy speculative output should follow vanilla until floating-point differences
#: between batch shapes tip one token; after that the texts part. Whole-text equality
#: therefore drops with length even without speculation: in the first GPU baseline,
#: vanilla at concurrency 1 and 8 agreed on only 5 of 33 Chinese replies. A broken
#: decoder parts at once, so the failure bound is on the shared prefix (median share).
PREFIX_FAIL, IDENTICAL_WARN = 0.1, 0.5


def candidate_steps(config: ExperimentConfig) -> list[int]:
    raw = json.loads((REPO_ROOT / config.speculation.adaptive_config).read_text())
    return sorted({s for k, v in raw.items() if k.isdigit() for s in v["candidate_steps"]})


def validate(cells: list[dict[str, Any]], config: ExperimentConfig) -> tuple[list[str], list[str]]:
    """Problems that should stop the session, and warnings that should be read."""
    problems, warnings = [], []
    finished = {Cell(**c["cell"]).label for c in cells}
    for cell in config.cells():
        if cell.label not in finished:
            problems.append(f"{cell.label}: not finished")
    prefix = "--max-total-tokens="
    wanted = next(int(a[len(prefix) :]) for a in config.server_args if a.startswith(prefix))
    for cell in cells:
        c, m, versus = cell["cell"], cell["metrics"], cell.get("comparison", {})
        name = Cell(**c).label
        if m["num_failed"]:
            problems.append(f"{name}: {m['num_failed']} of {m['num_requests']} requests failed")
        if m["num_missing_spec"]:
            problems.append(f"{name}: {m['num_missing_spec']} requests lack speculative metrics")
        if c["policy"] == "static" and (m["accepted_drafts_per_round"] or 0) <= 0:
            problems.append(f"{name}: no draft token was ever accepted")
        memory = cell["server_before"]["internal_state"]["memory_usage"] or {}
        # SGLang shrinks the pool silently when it does not fit; requests would queue.
        if (memory.get("token_capacity") or 0) < 0.99 * wanted:
            problems.append(f"{name}: KV pool is {memory.get('token_capacity')}, not {wanted}")
        timed = [r for r in cell["records"] if r["phase"] == "timed" and r["ok"]]
        if timed and min(r["cached_tokens"] or 0 for r in timed) > 0:
            problems.append(f"{name}: every timed request hit the cache; was it flushed?")
        # Mock replies are too short for requests to overlap dependably.
        if not cell["synthetic"] and (m["concurrency"]["peak"] or 0) < c["concurrency"]:
            problems.append(f"{name}: only {m['concurrency']['peak']} requests were in flight")
        same = versus.get("identical_outputs")
        if same is not None and config.sampling.temperature == 0 and same < IDENTICAL_WARN:
            prefix = versus["matched_prefix"]
            target = problems if prefix < PREFIX_FAIL else warnings
            target.append(
                f"{name}: {same:.0%} of greedy outputs equal vanilla; "
                f"the median reply shares its first {prefix:.0%}"
            )
        seen = cell["adaptive"]
        if seen is not None:
            built = sorted(state["steps"] for state in seen["states_built"])
            # The server registers its starting step count without a log line.
            absent = set(candidate_steps(config)) - {*built, config.speculation.steps}
            if absent:
                problems.append(f"{name}: no runtime state was built for steps {sorted(absent)}")
            if not seen["runtime_switches_timed"]:
                warnings.append(f"{name}: adaptive mode was on but never switched while timed")
    return problems, warnings
