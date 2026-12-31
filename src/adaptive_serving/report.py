"""Turn raw request records into metrics and a Markdown report.

Everything here is recomputed from ``requests.jsonl``, so a new metric never
needs a new GPU run.
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

#: A percentile is flagged unless this many samples are expected beyond it.
MIN_TAIL_SAMPLES = 5


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation, as in ``numpy.percentile``."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def percentile_is_reliable(n: int, q: float) -> bool:
    return n * (100 - q) >= MIN_TAIL_SAMPLES * 100


def _distribution(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        **{f"p{q}": percentile(values, q) for q in (50, 95, 99)},
    }


def tpot(record: dict[str, Any]) -> float | None:
    """Mean time per output token after the first; undefined for one token."""
    tokens = record["completion_tokens"]
    if tokens < 2:
        return None
    return (record["latency_s"] - record["ttft_s"]) / (tokens - 1)


def achieved_concurrency(timed: list[dict[str, Any]]) -> dict[str, float | None]:
    """Requests in flight, seen by the client: the peak, and the mean over time."""
    if not timed:
        return {"peak": None, "mean": None}
    # At equal times the end (-1) sorts first, so back-to-back turns do not overlap.
    events = sorted(e for r in timed for e in ((r["start_unix"], 1), (r["end_unix"], -1)))
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    span = events[-1][0] - events[0][0]
    busy = sum(r["end_unix"] - r["start_unix"] for r in timed)
    return {"peak": peak, "mean": busy / span if span > 0 else None}


def aggregate(records: list[dict[str, Any]], wall_time_s: float, speculative: bool) -> dict:
    """Metrics of one cell's timed requests.

    Failed requests count only in ``num_failed``. ``num_missing_spec`` is a
    different thing: requests that succeeded on a speculative server without
    acceptance telemetry. They keep their timing but are left out of acceptance
    length, never counted as zero.
    """
    timed = [r for r in records if r["phase"] == "timed"]
    done = [r for r in timed if r["ok"]]
    output_tokens = sum(r["completion_tokens"] for r in done)

    verified = [r for r in done if r["spec"].get("spec_verify_ct")]
    # A one-token reply ends at prefill and has nothing to verify.
    missing = [
        r for r in done if not r["spec"].get("spec_verify_ct") and r["completion_tokens"] > 1
    ]
    verify_ct = sum(r["spec"]["spec_verify_ct"] for r in verified)
    verified_tokens = sum(r["completion_tokens"] for r in verified)
    histogram: list[int] = []
    for r in verified:
        for k, count in enumerate(r["spec"].get("spec_correct_drafts_histogram") or []):
            histogram.extend([0] * (k + 1 - len(histogram)))
            histogram[k] += count

    rounds = sum(histogram)
    lengths = [r["completion_tokens"] for r in done]
    opened = [r for r in done if r["output_text"].lstrip().startswith("<think>")]

    return {
        "num_requests": len(timed),
        "num_ok": len(done),
        "num_failed": len(timed) - len(done),
        "num_missing_spec": len(missing) if speculative else None,
        "input_tokens": sum(r["prompt_tokens"] for r in done),
        "cached_tokens": sum(r["cached_tokens"] or 0 for r in done),
        "output_tokens": output_tokens,
        "output_length": {"p50": percentile(lengths, 50), "max": max(lengths, default=None)},
        "num_truncated": sum(r["finish_reason"] == "length" for r in done),
        "num_thinking": len(opened),
        "num_thinking_closed": sum("</think>" in r["output_text"] for r in opened),
        "concurrency": achieved_concurrency(timed),
        "verify_ct": verify_ct if verified else None,
        "accept_length_macro": (
            statistics.fmean(r["completion_tokens"] / r["spec"]["spec_verify_ct"] for r in verified)
            if verified
            else None
        ),
        "accept_length_micro": verified_tokens / verify_ct if verified else None,
        # Straight from the verify rounds: no prefill token, no bonus token, and
        # not cut at the output limit. Zero-step rounds still count, as zero.
        "accepted_drafts_per_round": (
            sum(k * n for k, n in enumerate(histogram)) / rounds if rounds else None
        ),
        "correct_drafts_histogram": histogram or None,
        "latency_s": _distribution([r["latency_s"] for r in done]),
        "ttft_s": _distribution([r["ttft_s"] for r in done]),
        "tpot_s": _distribution([t for t in map(tpot, done) if t is not None]),
        "wall_time_s": wall_time_s,
        "output_tokens_per_s": output_tokens / wall_time_s if done else None,
    }


def compare(records: list[dict], metrics: dict, base_records: list[dict], base: dict) -> dict:
    """A cell against the vanilla cell of the same workload, concurrency and repeat."""
    if metrics["num_failed"] or base["num_failed"]:
        return {"speedup_note": "not computed: a cell has failed requests"}

    def outputs(rows: list[dict]) -> dict[tuple, str]:
        return {
            (r["sample_id"], r["turn"]): r["output_sha256"] for r in rows if r["phase"] == "timed"
        }

    def texts(rows: list[dict]) -> dict[tuple, str]:
        return {
            (r["sample_id"], r["turn"]): r["output_text"] for r in rows if r["phase"] == "timed"
        }

    ours, theirs = outputs(records), outputs(base_records)
    if ours.keys() != theirs.keys():
        return {"speedup_note": "not computed: cells ran different requests"}
    ours_text, theirs_text = texts(records), texts(base_records)
    return {
        "throughput_speedup": metrics["output_tokens_per_s"] / base["output_tokens_per_s"],
        "latency_p50_speedup": base["latency_s"]["p50"] / metrics["latency_s"]["p50"],
        # Greedy speculative output can still diverge, from batch-dependent
        # numerics. Speedups are only like for like while these stay near 1.
        "output_token_ratio": metrics["output_tokens"] / base["output_tokens"],
        "identical_outputs": sum(ours[k] == theirs[k] for k in ours) / len(ours),
        "matched_prefix": statistics.median(
            len(os.path.commonprefix([ours_text[k], theirs_text[k]])) / max(len(theirs_text[k]), 1)
            for k in ours
        ),
    }


def load_results(out: Path) -> list[dict[str, Any]]:
    cells = []
    for path in sorted(out.glob("*/cell.json")):
        cell = json.loads(path.read_text())
        lines = (path.parent / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        cell["records"] = [json.loads(line) for line in lines]
        speculative = cell["cell"]["policy"] != "vanilla"
        cell["metrics"] = aggregate(cell["records"], cell["wall_time_s"], speculative)
        cells.append(cell)
    if not cells:
        raise SystemExit(f"no finished cells in {out}")

    def key(cell: dict) -> tuple:
        c = cell["cell"]
        return c["workload"], c["concurrency"], c["repeat"]

    vanilla = {key(c): c for c in cells if c["cell"]["policy"] == "vanilla"}
    for cell in cells:
        base = vanilla.get(key(cell))
        if base is not None and base is not cell:
            cell["comparison"] = compare(
                cell["records"], cell["metrics"], base["records"], base["metrics"]
            )
    order = {"vanilla": 0, "static": 1, "adaptive": 2}
    cells.sort(key=lambda c: (*key(c), order[c["cell"]["policy"]]))
    return cells


def _num(value: float | None, digits: int = 2, scale: float = 1.0) -> str:
    return "-" if value is None else f"{value * scale:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def _adaptive_section(cells: list[dict[str, Any]], key: list[str]) -> list[str]:
    rows = []
    for cell in cells:
        c, seen = cell["cell"], cell["adaptive"]
        if seen is None:
            continue
        built = [state["steps"] for state in seen["states_built"]]
        switches = len(seen["runtime_switches_timed"])
        rows.append(
            [c["workload"], str(c["concurrency"]), c["policy"], str(c["repeat"])]
            + [
                "yes" if cell["server_before"]["speculative_adaptive"] else "no",
                ", ".join(map(str, built)) or "not seen",
                "yes" if switches else "no",
                f"{len(seen['runtime_switches_warmup'])} / {switches}",
                f"{len(seen['policy_updates_warmup'])} / {len(seen['policy_updates_timed'])}",
                ", ".join(map(str, seen["steps_used_timed"])),
                "unavailable",
            ]
        )
    if not rows:
        return []
    return [
        "## Adaptive behavior",
        "",
        *_table(
            key
            + ["enabled", "extra states built (steps)", "switched while timed",
               "runtime switches, warmup / timed", "policy updates, warmup / timed",
               "steps used while timed", "target-only rounds"],
            rows,
        ),
        "Read from the server log. A runtime switch is the server changing its step count; a",
        "policy update is one batch-size slot changing its decision. SGLang v1.0.1 does not count",
        "target-only (zero-step) rounds, so their number is unknown, not zero.",
        "",
    ]  # fmt: skip


def render_markdown(cells: list[dict[str, Any]]) -> str:
    synthetic = any(c["synthetic"] for c in cells)
    first = cells[0]
    config = first["experiment"]
    lines = [f"# {config['name']}", ""]
    if synthetic:
        lines += [
            "> **SYNTHETIC DATA.** Produced by the bundled mock server to show the report",
            "> format. No model or GPU was involved; no number below is a measurement.",
            "",
        ]
    server = first["server_before"]
    settings = {
        "Target": f"`{config['target']['repo']}@{config['target']['revision'][:12]}`",
        "Draft": f"`{config['draft']['repo']}@{config['draft']['revision'][:12]}`",
        "SGLang": server["version"],
        "GPU": first["environment"]["gpu"] or "none",
        "Thinking mode": "on" if config["enable_thinking"] else "off",
        "Sampling": json.dumps(config["sampling"]),
        "Seed": str(config["seed"]),
        "Repository commit": str(first["environment"]["repo_commit"]),
    }
    lines += _table(["Setting", "Value"], [[k, v] for k, v in settings.items()])

    names, throughput, latency, health = [], [], [], []
    for cell in cells:
        c, m, versus = cell["cell"], cell["metrics"], cell.get("comparison", {})
        name = [c["workload"], str(c["concurrency"]), c["policy"], str(c["repeat"])]
        names.append(name)
        throughput.append(
            name
            + [
                _num(m["output_tokens_per_s"], 1),
                _num(versus.get("throughput_speedup")),
                _num(versus.get("latency_p50_speedup")),
                _num(m["accept_length_macro"], 3),
                _num(m["accept_length_micro"], 3),
                _num(m["accepted_drafts_per_round"], 3),
                "-" if m["verify_ct"] is None else str(m["verify_ct"]),
                _num(m["wall_time_s"], 1),
            ]
        )
        row = list(name)
        for metric, scale, digits in (("latency_s", 1, 2), ("ttft_s", 1e3, 1), ("tpot_s", 1e3, 2)):
            for q in (50, 95, 99):
                text = _num(m[metric][f"p{q}"], digits, scale)
                flag = "" if text == "-" or percentile_is_reliable(m["num_ok"], q) else "*"
                row.append(text + flag)
        latency.append(row)
        health.append(
            name
            + [
                f"{m['num_ok']}/{m['num_requests']}",
                str(m["num_failed"]),
                "-" if m["num_missing_spec"] is None else str(m["num_missing_spec"]),
                str(m["input_tokens"]),
                str(m["cached_tokens"]),
                str(m["output_tokens"]),
                f"{m['num_truncated']} ({_num(m['num_truncated'] / max(m['num_ok'], 1), 0, 100)}%)",
                f"{_num(m['output_length']['p50'], 0)} / {_num(m['output_length']['max'], 0)}",
                f"{m['num_thinking_closed']}/{m['num_thinking']}",
                f"{_num(m['concurrency']['peak'], 0)} / {_num(m['concurrency']['mean'], 1)}",
                _num(versus.get("output_token_ratio"), 3),
                _num(versus.get("identical_outputs")),
            ]
        )
    key = ["workload", "conc.", "policy", "repeat"]
    lines += ["## Throughput and acceptance", ""]
    lines += _table(
        key + ["tok/s", "speedup", "p50 latency speedup", "AL macro", "AL micro",
               "drafts accepted", "verifies", "wall s"],
        throughput,
    )  # fmt: skip
    lines += [
        "Speedups are relative to the vanilla cell of the same workload, concurrency and repeat.",
        "AL is output tokens per verify round, including the target's own token and the first",
        "token from prefill. `drafts accepted` is draft tokens per round, without either. For the",
        "adaptive policy both also cover rounds run at zero draft steps. SGLang's own acceptance",
        "rate is not reported: v1.0.1 divides by the configured draft length, not the active one.",
        "",
        "## Latency",
        "",
    ]
    units = [f"{n} p{q} {u}" for n, u in (("E2E", "s"), ("TTFT", "ms"), ("TPOT", "ms"))
             for q in (50, 95, 99)]  # fmt: skip
    lines += _table(key + units, latency)
    lines += [
        f"`*`: fewer than {MIN_TAIL_SAMPLES} samples lie beyond this percentile, so it is mostly",
        "noise. It is exploratory; do not compare policies on it.",
        "",
        "## Request accounting",
        "",
    ]
    lines += _table(
        key + ["ok", "failed", "missing spec", "input tok", "cached tok", "output tok",
               "hit max tokens", "output length p50 / max", "think closed / opened",
               "in flight peak / mean", "output ratio", "identical outputs"],
        health,
    )  # fmt: skip
    lines += [
        "`output ratio` and `identical outputs` compare with vanilla. Speedups are like for",
        "like only while the ratio stays near 1. With sampling (temperature above 0) different",
        "outputs are expected. A reply that hit max tokens is an answer cut short.",
        "",
    ]
    lines += _adaptive_section(cells, key)
    return "\n".join(lines)


def write_report(out: Path, destination: Path) -> None:
    cells = load_results(out)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.md").write_text(render_markdown(cells), encoding="utf-8")
    rows = []
    for cell in cells:
        row: dict[str, Any] = {"synthetic": cell["synthetic"], **cell["cell"]}
        for name, value in {**cell["metrics"], **cell.get("comparison", {})}.items():
            if isinstance(value, dict):
                row |= {f"{name}_{k}": v for k, v in value.items()}
            else:
                row[name] = json.dumps(value) if isinstance(value, list) else value
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(destination / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {destination / 'report.md'} and metrics.csv ({len(cells)} cells)")
