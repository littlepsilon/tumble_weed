"""Exact 48-register SLP simulator, Peak-Live analyzer, and submission verifier."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from .io import Puzzle, load_puzzles, load_submission


def verify_and_measure_program(
    puzzle: Puzzle,
    program: Sequence[Sequence[Any]],
) -> Optional[Dict[str, Any]]:
    """Verify a 48-register straight-line program and compute structural metrics.

    Returns None if any instruction violates positivity, exact division, value_limit,
    register bounds, or target coverage.
    """
    num_registers = puzzle.registers
    value_limit = puzzle.value_limit
    starting_values = puzzle.starts
    target_set = set(puzzle.targets)

    register_values = [0] * num_registers
    for reg_idx, start_value in enumerate(starting_values):
        register_values[reg_idx] = start_value
    produced_values: Set[int] = set(starting_values)
    instruction_refs = []
    small_count = 0
    medium_count = 0
    large_count = 0
    multiply_count = 0

    for instruction in program:
        if len(instruction) != 4:
            return None
        operator, operand_a, operand_b, dest_reg = instruction
        if not (0 <= operand_a < num_registers and 0 <= operand_b < num_registers and 0 <= dest_reg < num_registers):
            return None
        value_a, value_b = register_values[operand_a], register_values[operand_b]
        if value_a <= 0 or value_b <= 0:
            return None
        if operator == "+":
            result_value = value_a + value_b
        elif operator == "-":
            if value_a <= value_b:
                return None
            result_value = value_a - value_b
        elif operator == "*":
            result_value = value_a * value_b
            multiply_count += 1
        elif operator == "/":
            if value_b == 0 or value_a % value_b != 0:
                return None
            result_value = value_a // value_b
        else:
            return None
        if result_value <= 0 or result_value > value_limit:
            return None
        register_values[dest_reg] = result_value
        produced_values.add(result_value)
        instruction_refs.append((operand_a, operand_b, dest_reg))
        if result_value <= 10_000:
            small_count += 1
        elif result_value < (1 << 32):
            medium_count += 1
        else:
            large_count += 1

    if not target_set.issubset(produced_values):
        return None

    op_count = len(program)
    live_registers: Set[int] = set()
    peak_live = len(starting_values)
    for step_idx in range(op_count - 1, -1, -1):
        operand_a, operand_b, dest_reg = instruction_refs[step_idx]
        live_registers.discard(dest_reg)
        live_registers.add(operand_a)
        live_registers.add(operand_b)
        if len(live_registers) > peak_live:
            peak_live = len(live_registers)

    return {
        "ops": op_count,
        "peak_live": peak_live,
        "small": small_count,
        "med": medium_count,
        "big": large_count,
        "mul": multiply_count,
        "values": produced_values - set(starting_values),
    }


def jaccard_similarity(values_a: Set[int], values_b: Set[int]) -> float:
    """Compute intermediate-value Jaccard overlap between two basins."""
    union_values = values_a | values_b
    if not union_values:
        return 1.0
    return len(values_a & values_b) / len(union_values)


def verify_submission(
    puzzles_csv: str | Path,
    submission_csv: str | Path,
) -> Dict[str, Any]:
    """Validate every puzzle in a submission CSV and return aggregate metrics."""
    puzzles, puzzle_order, _ = load_puzzles(puzzles_csv)
    solutions = load_submission(submission_csv)

    valid_count = 0
    invalid_ids: List[str] = []
    missing_ids: List[str] = []
    total_ops = 0
    peak_live_list: List[int] = []
    bucket_counts: Counter[str] = Counter()

    for puzzle_id in puzzle_order:
        if puzzle_id not in solutions:
            missing_ids.append(puzzle_id)
            continue
        metrics = verify_and_measure_program(puzzles[puzzle_id], solutions[puzzle_id])
        if metrics is None:
            invalid_ids.append(puzzle_id)
            continue
        valid_count += 1
        total_ops += metrics["ops"]
        peak_live_list.append(metrics["peak_live"])
        op_count = metrics["ops"]
        if op_count < 90:
            bucket_counts["<90"] += 1
        elif op_count < 120:
            bucket_counts["90-119"] += 1
        elif op_count <= 175:
            bucket_counts["120-175"] += 1
        else:
            bucket_counts[">175"] += 1

    return {
        "total_puzzles": len(puzzle_order),
        "valid": valid_count,
        "invalid_ids": invalid_ids,
        "missing_ids": missing_ids,
        "total_ops": total_ops,
        "avg_ops": round(total_ops / valid_count, 2) if valid_count else 0.0,
        "avg_peak_live": round(sum(peak_live_list) / len(peak_live_list), 2) if peak_live_list else 0.0,
        "max_peak_live": max(peak_live_list) if peak_live_list else 0,
        "buckets": dict(bucket_counts),
    }
