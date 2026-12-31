"""Command line entry point: prepare, check, run, validate, estimate, report."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from adaptive_serving.config import REPO_ROOT, WORKLOADS, ExperimentConfig

OVER_BUDGET = 3


def _validate(args: argparse.Namespace) -> int:
    from adaptive_serving.report import load_results
    from adaptive_serving.validate import validate

    cells = load_results(Path(args.results))
    problems, warnings = validate(cells, ExperimentConfig.model_validate(cells[0]["experiment"]))
    for warning in warnings:
        print(f"[warn] {warning}")
    for problem in problems:
        print(f"[fail] {problem}")
    print(f"{'NO-GO' if problems else 'GO'}: {len(cells)} cells checked")
    return 1 if problems else 0


def _estimate(args: argparse.Namespace) -> int:
    from adaptive_serving.estimate import MARGIN, assumed, experiment_seconds, measured

    if args.smoke:
        from adaptive_serving.report import load_results

        cases = {"measured rates": measured(load_results(Path(args.smoke)))}
    else:
        cases = {"no speedup": assumed(), "speculation 1.6x": assumed(1.6)}
    worst = 0.0
    for path in args.config:
        config = ExperimentConfig.load(path)
        for label, rates in cases.items():
            seconds = experiment_seconds(config, rates)
            cost = seconds / 3600 * args.hourly_rate
            print(f"{config.name} ({label}): {seconds / 60:.0f} min, ${cost:.2f}")
        worst += max(experiment_seconds(config, rates) for rates in cases.values())
    if args.deadline is not None:
        left = args.deadline - time.time()
        print(
            f"needed with margin: {worst * MARGIN / 60:.0f} min; budget left: {left / 60:.0f} min"
        )
        if worst * MARGIN > left:
            return OVER_BUDGET
    return 0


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
    check.add_argument("--conservative-memory", action="store_true")

    run = commands.add_parser("run", help="run or resume an experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--out", help="default: results/<config name>")
    run.add_argument("--mock", action="store_true", help="fixtures and a fake server; no GPU")
    run.add_argument(
        "--conservative-memory", action="store_true", help="smaller pools, for every policy"
    )
    run.add_argument(
        "--deadline", type=float, help="Unix time; start no cell that would run past it"
    )

    validate = commands.add_parser("validate", help="go / no-go checks on finished cells")
    validate.add_argument("results")

    estimate = commands.add_parser("estimate", help="GPU time and cost of experiments")
    estimate.add_argument("--config", action="append", required=True)
    estimate.add_argument("--hourly-rate", type=float, required=True, help="USD per GPU hour")
    estimate.add_argument("--smoke", help="smoke results; use measured rates")
    estimate.add_argument("--deadline", type=float, help="exit 3 if the work would end after it")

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

    if args.command == "validate":
        return _validate(args)
    if args.command == "estimate":
        return _estimate(args)

    config = ExperimentConfig.load(args.config, args.conservative_memory)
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
        from adaptive_serving.runner import BudgetReached, run_experiment

        name = config.name + ("-mock" if args.mock else "")
        out = Path(args.out) if args.out else REPO_ROOT / "results" / name
        try:
            run_experiment(config, out, mock=args.mock, deadline=args.deadline)
        except BudgetReached as stop:
            print(f"[stop] {stop}")
            return OVER_BUDGET
        print(f"finished; next: adaptive-serving report {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
