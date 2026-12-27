"""Command-line interface for tumbleweed (`python -m tumbleweed` or `tumbleweed`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from .build import build_engines
from .config import OptimizerConfig, default_threads
from .pipeline import Optimizer
from .verify import verify_submission


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--puzzles-csv", required=True, help="Path to puzzles CSV file")
    parser.add_argument("--warm", required=True, help="Path to warm-start submission CSV")
    parser.add_argument("--out", default="best_submission.csv", help="Output submission CSV path")
    parser.add_argument("--work-dir", default=None, help="Optional persistent directory for intermediate files")
    parser.add_argument("--mode", choices=["hybrid", "warm", "cold"], default="hybrid")
    parser.add_argument("--min-ops", type=int, default=120)
    parser.add_argument("--max-ops", type=int, default=175)
    parser.add_argument("--waves", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--warm-secs", type=float, default=25.0)
    parser.add_argument("--halving-cut1-secs", "--sh1-secs", dest="halving_cut1_secs", type=float, default=8.0)
    parser.add_argument("--halving-cut2-secs", "--sh2-secs", dest="halving_cut2_secs", type=float, default=25.0)
    parser.add_argument("--deep-secs", type=float, default=50.0)
    parser.add_argument("--tunnel-repair-secs", "--tunnel-secs", dest="tunnel_repair_secs", type=float, default=30.0)
    parser.add_argument("--survival-gap", type=int, default=20)
    parser.add_argument("--cold-candidates", type=int, default=8)
    parser.add_argument("--threads", type=int, default=default_threads())
    parser.add_argument("--base-seed", type=int, default=32001)
    parser.add_argument("--no-auto-build", action="store_true", help="Fail instead of compiling missing binaries")
    parser.add_argument("--stream-logs", action="store_true", help="Stream raw C++ engine stdout lines")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] == "build":
        parser = argparse.ArgumentParser(prog="tumbleweed build", description="Compile pure-CPU C++ engines")
        parser.add_argument("--clean", action="store_true")
        parser.add_argument("--threads", type=int, default=default_threads())
        parsed = parser.parse_args(args_list[1:])
        paths = build_engines(clean=parsed.clean, threads=parsed.threads, on_line=lambda line: print(line, flush=True))
        print(f"[tumbleweed build] Ready: {paths.root / 'build' / 'bin'}")
        return 0

    if args_list and args_list[0] == "verify":
        parser = argparse.ArgumentParser(prog="tumbleweed verify", description="Verify a submission CSV")
        parser.add_argument("--puzzles-csv", required=True)
        parser.add_argument("--submission", required=True)
        parsed = parser.parse_args(args_list[1:])
        report = verify_submission(parsed.puzzles_csv, parsed.submission)
        print(json.dumps(report, indent=2))
        return 0 if (not report["invalid_ids"] and not report["missing_ids"]) else 1

    if args_list and args_list[0] == "run":
        args_list = args_list[1:]

    parser = argparse.ArgumentParser(
        prog="tumbleweed",
        description="Pure-CPU Arithmetic-DAG Optimizer (Hybrid Warm + Cold Successive Halving + Raw-Tunnel)",
    )
    _add_run_arguments(parser)
    parsed = parser.parse_args(args_list)

    config = OptimizerConfig(
        mode=parsed.mode,
        min_ops=parsed.min_ops,
        max_ops=parsed.max_ops,
        waves=parsed.waves,
        batch_size=parsed.batch_size,
        warm_secs=parsed.warm_secs,
        halving_cut1_secs=parsed.halving_cut1_secs,
        halving_cut2_secs=parsed.halving_cut2_secs,
        deep_secs=parsed.deep_secs,
        tunnel_repair_secs=parsed.tunnel_repair_secs,
        survival_gap=parsed.survival_gap,
        cold_candidates_per_puzzle=parsed.cold_candidates,
        threads=parsed.threads,
        base_seed=parsed.base_seed,
        auto_build=not parsed.no_auto_build,
        work_dir=parsed.work_dir,
        stream_engine_logs=parsed.stream_logs,
    )
    optimizer = Optimizer(
        puzzles_csv=parsed.puzzles_csv,
        warm_csv=parsed.warm,
        output_csv=parsed.out,
        config=config,
    )
    optimizer.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
