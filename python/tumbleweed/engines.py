"""Typed Python adapters for the pure-CPU C++ engine binaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

from .build import EnginePaths
from .config import SEARCH_PROFILES
from .io import (
    Puzzle,
    export_compactor_puzzles,
    load_submission,
    parse_search_output,
    save_submission_atomic,
)
from .runner import run_engine_command
from .verify import verify_and_measure_program


def write_search_profile_file(path: str | Path, profile_name: str) -> Path:
    """Serialize a named SearchProfile to the engine config file format."""
    if profile_name not in SEARCH_PROFILES:
        raise ValueError(f"Unknown search profile: {profile_name!r}")
    output_path = Path(path)
    output_path.write_text(SEARCH_PROFILES[profile_name].to_engine_line(), encoding="utf-8")
    return output_path


def generate_initial_candidates(
    engines: EnginePaths,
    work_dir: Path,
    csv_header: Sequence[str],
    puzzles: Dict[str, Puzzle],
    puzzle_ids: Sequence[str],
    seed: int,
    threads: int,
    candidates_per_puzzle: int = 8,
    rounds: int = 32,
) -> Dict[str, List]:
    """Generate tight orthogonal cold-start basins using `generate_initial_solutions`."""
    subset_csv = work_dir / f"cold_puzzles_{seed}.csv"
    seeds_path = work_dir / f"cold_seeds_{seed}.txt"

    with open(subset_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(csv_header)
        for puzzle_id in puzzle_ids:
            writer.writerow(puzzles[puzzle_id].raw_row)
    with open(seeds_path, "w", encoding="utf-8") as seeds_file:
        for _ in puzzle_ids:
            seeds_file.write("0\n")

    stdout = run_engine_command(
        [
            str(engines.initial_solver),
            str(subset_csv),
            str(seeds_path),
            str(threads),
            str(candidates_per_puzzle),
            str(rounds),
            str(seed),
            "4",
            "6",
            "1",
            "8",
        ],
        capture_stdout=True,
    )

    generated: Dict[str, List] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        generated[record["id"]] = record["program"]
    return generated


def optimize_dag_batch(
    engines: EnginePaths,
    puzzles_csv: Path,
    jobs_path: Path,
    profile_path: Path,
    output_path: Path,
    search_seconds: float,
    repair_seconds: float,
    threads: int,
    on_line: Callable[[str], None] | None = None,
) -> Tuple[Dict[str, List], Dict[str, Tuple[int, float, List[int]]]]:
    """Run `optimize_dag_search` (Funnel-Radar + PT + Graver + IDDFS + Raw-Tunnel) on a batch."""
    run_engine_command(
        [
            str(engines.dag_optimizer),
            "--jobs",
            str(jobs_path),
            "--puzzles",
            str(puzzles_csv),
            "--cpu-oracle",
            "balanced",
            "--secs",
            f"{search_seconds:.2f}",
            "--repair",
            f"{repair_seconds:.2f}",
            "--threads",
            str(threads),
            "--cfg",
            str(profile_path),
            "--out",
            str(output_path),
            "--tunnel",
            "--emit-raw-best",
        ],
        on_line=on_line,
    )
    return parse_search_output(output_path)


def compact_register_pressure(
    engines: EnginePaths,
    work_dir: Path,
    puzzles: Dict[str, Puzzle],
    improved_puzzle_ids: Sequence[str],
    output_csv: Path,
    puzzle_order: Sequence[str],
    best_solutions: Dict[str, List],
    metrics_by_puzzle: Dict[str, Dict[str, Any]],
    threads: int,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Run register-pressure post-compaction (`compact_registers`) on improved puzzles."""
    if not improved_puzzle_ids or not engines.register_compactor.is_file():
        return 0
    compactor_input = work_dir / "compactor_puzzles.txt"
    compactor_output = work_dir / "compactor_out.csv"
    export_compactor_puzzles(compactor_input, puzzles, improved_puzzle_ids)

    run_engine_command(
        [
            str(engines.register_compactor),
            "--puzzles",
            str(compactor_input),
            "--warm",
            str(output_csv),
            "--out",
            str(compactor_output),
            "--threads",
            str(threads),
        ],
        on_line=on_line,
    )

    compacted_count = 0
    for puzzle_id, program in load_submission(compactor_output).items():
        metrics = verify_and_measure_program(puzzles[puzzle_id], program)
        current = metrics_by_puzzle[puzzle_id]
        if metrics and (
            metrics["ops"] < current["ops"]
            or (metrics["ops"] == current["ops"] and metrics["peak_live"] < current["peak_live"])
        ):
            best_solutions[puzzle_id] = program
            metrics_by_puzzle[puzzle_id] = metrics
            compacted_count += 1
    if compacted_count:
        save_submission_atomic(output_csv, puzzle_order, best_solutions)
    return compacted_count
