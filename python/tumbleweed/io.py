"""Puzzle/Submission CSV I/O, atomic checkpointing, and native engine file adapters."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Puzzle:
    """Single arithmetic-DAG puzzle specification."""

    id: str
    starts: List[int]
    targets: List[int]
    value_limit: int
    registers: int
    raw_row: List[str]


def load_puzzles(path: str | Path) -> Tuple[Dict[str, Puzzle], List[str], List[str]]:
    """Load puzzle specifications from a CSV file."""
    puzzles: Dict[str, Puzzle] = {}
    puzzle_order: List[str] = []
    with open(path, encoding="utf-8-sig") as csv_file:
        reader = csv.reader(csv_file)
        header = next(reader)
        column_index = {name.strip(): idx for idx, name in enumerate(header)}
        for row in reader:
            if not row:
                continue
            puzzle_id = row[column_index["id"]].strip()
            puzzles[puzzle_id] = Puzzle(
                id=puzzle_id,
                starts=json.loads(row[column_index["starting_values"]]),
                targets=json.loads(row[column_index["targets"]]),
                value_limit=int(row[column_index["value_limit"]]),
                registers=int(row[column_index["registers"]]) if "registers" in column_index else 48,
                raw_row=row,
            )
            puzzle_order.append(puzzle_id)
    return puzzles, puzzle_order, header


def load_submission(path: str | Path) -> Dict[str, List]:
    """Load solutions mapping puzzle_id -> list of [op, a, b, dst] instructions."""
    solutions: Dict[str, List] = {}
    with open(path, encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            raw_program = row.get("program") or row.get("instructions") or row.get("solution")
            if raw_program:
                solutions[row["id"].strip()] = json.loads(raw_program)
    return solutions


def save_submission_atomic(
    path: str | Path,
    puzzle_order: Sequence[str],
    solutions: Dict[str, List],
) -> Path:
    """Atomically write submission CSV via a sibling temp file + os.replace()."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}"
    try:
        with open(temp_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["id", "program"])
            for puzzle_id in puzzle_order:
                if puzzle_id in solutions:
                    writer.writerow([puzzle_id, json.dumps(solutions[puzzle_id], separators=(",", ":"))])
            csv_file.flush()
            os.fsync(csv_file.fileno())
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
    return output_path


def export_compactor_puzzles(
    path: str | Path,
    puzzles: Dict[str, Puzzle],
    puzzle_ids: Iterable[str],
) -> None:
    """Export puzzle specifications in the text format consumed by `compact_registers`."""
    with open(path, "w", encoding="utf-8") as output_file:
        for puzzle_id in puzzle_ids:
            puzzle = puzzles[puzzle_id]
            output_file.write(
                f"{puzzle_id}\nstarts: {puzzle.starts}\nlimit: {puzzle.value_limit}\ntargets: {puzzle.targets}\n\n"
            )


def parse_search_output(
    path: str | Path,
) -> Tuple[Dict[str, List], Dict[str, Tuple[int, float, List[int]]]]:
    """Parse `R` solutions and `RAW`/`RAWLO` near-miss value sets emitted by `optimize_dag_search`."""
    programs: Dict[str, List] = {}
    raw_near_misses: Dict[str, Tuple[int, float, List[int]]] = {}
    output_path = Path(path)
    if not output_path.is_file():
        return programs, raw_near_misses
    with open(output_path, encoding="utf-8") as text_file:
        lines = [line.strip() for line in text_file if line.strip()]
    idx = 0
    while idx < len(lines):
        tokens = lines[idx].split()
        record_tag = tokens[0]
        if record_tag == "R" and len(tokens) >= 4:
            puzzle_id = tokens[1]
            op_count = int(tokens[3])
            program = []
            for offset in range(1, op_count + 1):
                if idx + offset < len(lines):
                    inst_tokens = lines[idx + offset].split()
                    if len(inst_tokens) == 4:
                        program.append(
                            [inst_tokens[0], int(inst_tokens[1]), int(inst_tokens[2]), int(inst_tokens[3])]
                        )
            if len(program) == op_count:
                programs[puzzle_id] = program
            idx += 1 + op_count
        elif record_tag in ("RAW", "RAWLO") and len(tokens) >= 5:
            puzzle_id = tokens[1]
            value_set_size = int(tokens[2])
            energy = float(tokens[3])
            num_values = int(tokens[4])
            values = [int(val) for val in tokens[5 : 5 + num_values]]
            if len(values) == num_values:
                previous = raw_near_misses.get(puzzle_id)
                if previous is None or (value_set_size < previous[0]) or (
                    value_set_size == previous[0] and energy < previous[1]
                ):
                    raw_near_misses[puzzle_id] = (value_set_size, energy, values)
            idx += 1
        else:
            idx += 1
    return programs, raw_near_misses
