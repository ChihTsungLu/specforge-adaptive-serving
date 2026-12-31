"""Compare policies across finished experiments: summary.csv, tables.md and charts.

    python scripts/analyze.py <out dir> <results dir>...

Needs matplotlib. Reads only finished cells; writes no prompt or reply text.
"""

import csv
import math
import random
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adaptive_serving.report import load_results, tpot

NAMES = {"chinese_chat": "Chinese chat", "coding_agent": "Coding agent",
         "long_reasoning": "Long reasoning"}  # fmt: skip
COLORS = {"vanilla": "#257de0", "static": "#f47230", "adaptive": "#00b894"}
LABELS = {"vanilla": "Vanilla", "static": "Static EAGLE-3", "adaptive": "Adaptive EAGLE-3"}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"


def paired(cell, base, value):
    """Geometric mean of base/cell over the same requests, with a 95% bootstrap interval.

    Whole samples are resampled, because turns of one sample are not independent.
    """
    def rows(c):
        done = [r for r in c["records"] if r["phase"] == "timed" and r["ok"]]
        return {(r["sample_id"], r["turn"]): value(r) for r in done}

    ours, theirs = rows(cell), rows(base)
    groups = {}
    for key in ours.keys() & theirs.keys():
        if ours[key] and theirs[key]:
            groups.setdefault(key[0], []).append(math.log(theirs[key] / ours[key]))
    samples = [groups[k] for k in sorted(groups)]
    rng = random.Random(0)
    means = sorted(
        statistics.fmean(x for g in rng.choices(samples, k=len(samples)) for x in g)
        for _ in range(2000)
    )
    center = statistics.fmean(x for g in samples for x in g)
    return tuple(math.exp(x) for x in (center, means[49], means[1949]))


def decode_ms(cell):
    """Client-side decode time per output token, and per verify round."""
    done = [r for r in cell["records"] if r["phase"] == "timed" and r["ok"]]
    total = 1e3 * sum(r["latency_s"] - r["ttft_s"] for r in done)
    rounds = sum(r["spec"].get("spec_verify_ct", 0) for r in done)
    return total / sum(r["completion_tokens"] - 1 for r in done), total / rounds if rounds else None


def summarize(cells):
    index = {(c["experiment"]["name"], *[c["cell"][k] for k in ("workload", "concurrency", "policy")]): c
             for c in cells}  # fmt: skip
    rows = []
    for (name, workload, concurrency, policy), c in index.items():
        m = c["metrics"]
        row = {
            "experiment": name, "workload": workload, "concurrency": concurrency,
            "policy": policy, "requests": m["num_requests"], "failed": m["num_failed"],
            "missing_spec": m["num_missing_spec"], "input_tokens": m["input_tokens"],
            "cached_tokens": m["cached_tokens"], "output_tokens": m["output_tokens"],
            "truncated": m["num_truncated"], "wall_s": m["wall_time_s"],
            "tok_per_s": m["output_tokens_per_s"], "latency_p50_s": m["latency_s"]["p50"],
            "ttft_p50_ms": m["ttft_s"]["p50"] * 1e3, "tpot_p50_ms": m["tpot_s"]["p50"] * 1e3,
            "accept_len_macro": m["accept_length_macro"],
            "accept_len_micro": m["accept_length_micro"],
            "drafts_per_round": m["accepted_drafts_per_round"], "verify_ct": m["verify_ct"],
            "in_flight_mean": m["concurrency"]["mean"], "startup_s": c["server_startup_s"],
            "thinking_opened": m["num_thinking"], "thinking_closed": m["num_thinking_closed"],
        }  # fmt: skip
        row["ms_per_token"], row["ms_per_round"] = decode_ms(c)
        plain = index.get((name, workload, concurrency, "vanilla"))
        if plain and row["ms_per_round"]:
            # Tokens a round has to yield before it beats decoding them one by one.
            row["break_even_al"] = row["ms_per_round"] / decode_ms(plain)[0]
        for other in ("vanilla", "static"):
            base = index.get((name, workload, concurrency, other))
            if policy == "vanilla" or base is None or base is c:
                continue
            row[f"throughput_vs_{other}"] = (
                m["output_tokens_per_s"] / base["metrics"]["output_tokens_per_s"]
            )
            for label, value in (("latency", lambda r: r["latency_s"]), ("tpot", tpot)):
                mid, low, high = paired(c, base, value)
                row |= {f"{label}_vs_{other}": mid, f"{label}_vs_{other}_low": low,
                        f"{label}_vs_{other}_high": high}  # fmt: skip
        comparison = c.get("comparison", {})
        row["output_ratio"] = comparison.get("output_token_ratio")
        row["identical_outputs"] = comparison.get("identical_outputs")
        if c["adaptive"]:
            row["switches_warmup"] = len(c["adaptive"]["runtime_switches_warmup"])
            row["switches_timed"] = len(c["adaptive"]["runtime_switches_timed"])
            row["steps_used"] = " ".join(map(str, c["adaptive"]["steps_used_timed"]))
        rows.append(row)
    return rows


def grouped_bars(rows, key, policies, title, ylabel, path, digits, note=None):
    levels = sorted({r["concurrency"] for r in rows})
    fig, axes = plt.subplots(1, len(levels), figsize=(10, 4.4), sharey=True, squeeze=False)
    names = [w for w in NAMES if any(r["workload"] == w for r in rows)]
    width = 0.8 / len(policies)
    for ax, level in zip(axes[0], levels, strict=True):
        for i, policy in enumerate(policies):
            for x, workload in enumerate(names):
                value = next((r[key] for r in rows if r["workload"] == workload
                              and r["concurrency"] == level and r["policy"] == policy), None)  # fmt: skip
                if value is None:
                    continue
                at = x + (i - (len(policies) - 1) / 2) * width
                ax.bar(at, value, width * 0.9, color=COLORS[policy],
                       label=LABELS[policy] if x == 0 else None)  # fmt: skip
                ax.annotate(f"{value:.{digits}f}", (at, value), xytext=(0, 3), ha="center",
                            textcoords="offset points", fontsize=8.5, color=INK)  # fmt: skip
        ax.set_xticks(range(len(names)), [NAMES[w] for w in names], color=INK)
        ax.set_title(f"Concurrency {level}", fontsize=10,
                     color=MUTED, loc="left")  # fmt: skip
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=MUTED)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.margins(y=0.12)
    axes[0][0].set_ylabel(ylabel, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=len(policies), frameon=False,
               bbox_to_anchor=(0.995, 0.925), fontsize=9)  # fmt: skip
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def interval(row, key):
    if row.get(key) is None:
        return "-"
    return f"{row[key]:.2f} [{row[key + '_low']:.2f}, {row[key + '_high']:.2f}]"


def tables(rows):
    lines = []
    for name in dict.fromkeys(r["experiment"] for r in rows):
        lines += [f"### {name}", "",
                  ("| workload | conc. | policy | tok/s | vs vanilla | p50 latency s | p50 TTFT ms | p50 TPOT ms"
                  " | AL macro / micro | drafts/round | failed | truncated | switches (timed) |"),
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        mine = [r for r in rows if r["experiment"] == name]
        for r in mine:
            al = "-" if r["accept_len_macro"] is None else (
                f"{r['accept_len_macro']:.2f} / {r['accept_len_micro']:.2f}")  # fmt: skip
            versus = f"{r['throughput_vs_vanilla']:.2f}x" if "throughput_vs_vanilla" in r else "-"
            drafts = "-" if r["drafts_per_round"] is None else f"{r['drafts_per_round']:.2f}"
            lines.append(
                f"| {NAMES[r['workload']]} | {r['concurrency']} | {r['policy']} | {r['tok_per_s']:.1f} | {versus}"
                f" | {r['latency_p50_s']:.2f} | {r['ttft_p50_ms']:.0f} | {r['tpot_p50_ms']:.1f} | {al} | {drafts}"
                f" | {r['failed']}/{r['requests']} | {r['truncated']}/{r['requests']} | {r.get('switches_timed', '-')} |"
            )
        lines += ["", "Paired per-request speedups, geometric mean [95% bootstrap interval]; above 1 is faster:", "",
                  "| workload | conc. | policy | TPOT vs vanilla | latency vs vanilla | TPOT vs static | latency vs static |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in mine:
            if r["policy"] != "vanilla":
                keys = ("tpot_vs_vanilla", "latency_vs_vanilla", "tpot_vs_static", "latency_vs_static")
                lines.append(f"| {NAMES[r['workload']]} | {r['concurrency']} | {r['policy']} | "
                             + " | ".join(interval(r, k) for k in keys) + " |")  # fmt: skip
        lines += ["", "Cost of a verify round, and the acceptance length that pays for it:", "",
                  "| workload | conc. | policy | ms / round | vanilla ms / token | break-even AL | measured AL |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in mine:
            if "break_even_al" in r:
                lines.append(f"| {NAMES[r['workload']]} | {r['concurrency']} | {r['policy']} | {r['ms_per_round']:.1f}"
                             f" | {r['ms_per_round'] / r['break_even_al']:.1f} | {r['break_even_al']:.2f}"
                             f" | {r['accept_len_micro']:.2f} |")  # fmt: skip
        lines.append("")
    return "\n".join(lines)


def main():
    out, *sources = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    cells = [cell for source in sources for cell in load_results(source)]
    rows = summarize(cells)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "tables.md").write_text(tables(rows))
    first = [r for r in rows if r["experiment"] == rows[0]["experiment"]]
    count = "Synthetic data" if cells[0]["synthetic"] else cells[0]["environment"]["gpu"].split(",")[0]
    note = f"{count}, SGLang v1.0.1, Qwen3-8B, one run per bar. {rows[0]['experiment']}."
    speculative = ("static", "adaptive")
    grouped_bars(first, "tok_per_s", tuple(LABELS), "Output throughput", "tokens / s",
                 out / "throughput.png", 1, note)  # fmt: skip
    grouped_bars(first, "accept_len_micro", speculative, "Acceptance length (micro)",
                 "output tokens / verify round", out / "acceptance.png", 2, note)  # fmt: skip
    grouped_bars(first, "latency_p50_s", tuple(LABELS), "Median end-to-end request latency",
                 "seconds", out / "latency.png", 2, note)  # fmt: skip


if __name__ == "__main__":
    main()
