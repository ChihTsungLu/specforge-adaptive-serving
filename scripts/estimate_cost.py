"""Rough GPU time and cost of the baseline, from the committed manifests.

A planning aid built on assumptions, not measurements. Replace --decode-tps and
--startup-s with the values seen in the smoke test before trusting it.

    python scripts/estimate_cost.py --hourly-rate 0.59
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--hourly-rate", type=float, required=True, help="USD per GPU hour")
    parser.add_argument("--decode-tps", type=float, default=30, help="vanilla tok/s, 1 request")
    parser.add_argument("--batch-gain", type=float, default=6, help="throughput gain at 8 requests")
    parser.add_argument("--prefill-tps", type=float, default=3000)
    parser.add_argument("--startup-s", type=float, default=150, help="server start per cell")
    parser.add_argument("--setup-min", type=float, default=30, help="image, models, smoke test")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    stats = [
        json.loads(path.read_text())["statistics"]
        for path in (ROOT / "datasets" / "manifests").glob("*.eval.json")
    ]
    output = sum(s["num_requests"] for s in stats) * args.max_new_tokens
    prefill = sum(s["input_tokens"]["total"] for s in stats) / args.prefill_tps
    decode = output / args.decode_tps * (1 + 1 / args.batch_gain)
    cells = len(stats) * 2 * 3
    print(f"{output} output tokens at most per policy and concurrency; {cells} cells")
    for name, speedup in (("speculation gives 2x", 2.0), ("speculation gives nothing", 1.0)):
        seconds = 6 * prefill + decode * (1 + 2 / speedup) + cells * args.startup_s
        hours = seconds / 3600 + args.setup_min / 60
        print(f"{name}: {hours:.1f} h, ${hours * args.hourly_rate:.2f}")


if __name__ == "__main__":
    main()
