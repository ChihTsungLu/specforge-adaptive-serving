"""Command line entry point: prepare, check, run, report."""

from __future__ import annotations

import argparse
from pathlib import Path

from adaptive_serving.config import REPO_ROOT, WORKLOADS, ExperimentConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adaptive-serving", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="build workload files from pinned sources")
    prepare.add_argument("--workload", choices=WORKLOADS, action="append")
    prepare.add_argument("--split", choices=("eval", "train"), default="eval")
    prepare.add_argument("--num-samples", type=int, default=20)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument(
        "--update-manifest", action="store_true", help="accept a new checksum for the eval split"
    )

    check = commands.add_parser("check", help="verify the GPU environment without a server")
    check.add_argument("--config", required=True)

    run = commands.add_parser("run", help="run or resume an experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--out", help="default: results/<config name>")
    run.add_argument("--mock", action="store_true", help="fixtures and a fake server; no GPU")

    report = commands.add_parser("report", help="aggregate finished cells")
    report.add_argument("results")
    report.add_argument("--out", help="default: the results directory")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        from adaptive_serving.prepare import prepare as prepare_workload

        for name in args.workload or WORKLOADS:
            prepare_workload(name, args.split, args.num_samples, args.seed, args.update_manifest)
        return 0
    if args.command == "report":
        from adaptive_serving.report import write_report

        results = Path(args.results)
        write_report(results, Path(args.out) if args.out else results)
        return 0

    config = ExperimentConfig.load(args.config)
    if args.command == "run" and args.mock:
        config.num_samples = 3  # the size of each fixture file
    if args.command == "check" or not args.mock:
        from adaptive_serving.preflight import preflight

        problems = preflight(config)
        for problem in problems:
            print(f"[fail] {problem}")
        if problems:
            return 1
        print("[ok] preflight passed")
    if args.command == "run":
        from adaptive_serving.runner import run_experiment

        name = config.name + ("-mock" if args.mock else "")
        out = Path(args.out) if args.out else REPO_ROOT / "results" / name
        run_experiment(config, out, mock=args.mock)
        print(f"finished; next: adaptive-serving report {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
