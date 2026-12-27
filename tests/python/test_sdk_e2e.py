"""Unit and end-to-end smoke tests for the tumbleweed Python SDK and native C++ engines."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import tumbleweed
from tumbleweed.io import Puzzle, save_submission_atomic
from tumbleweed.notebook import ProgressReporter


class TestTumbleweedSDK(unittest.TestCase):
    def test_verify_valid_and_invalid_programs(self) -> None:
        puzzle = Puzzle(
            id="p0",
            starts=[2, 3],
            targets=[12, 14],
            value_limit=1000,
            registers=8,
            raw_row=["p0", "[2,3]", "[12,14]", "1000", "8"],
        )
        # r0=2, r1=3 -> r2=r0+r1=5, r3=r0*r1=6, r4=r3+r3=12, r5=r4+r0=14
        program = [
            ["+", 0, 1, 2],
            ["*", 0, 1, 3],
            ["+", 3, 3, 4],
            ["+", 4, 0, 5],
        ]
        metrics = tumbleweed.verify_and_measure_program(puzzle, program)
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertEqual(metrics["ops"], 4)
        self.assertLessEqual(metrics["peak_live"], 8)

        # Invalid exact division should return None
        invalid_program = [["/", 1, 0, 2]]
        self.assertIsNone(tumbleweed.verify_and_measure_program(puzzle, invalid_program))

    def test_atomic_checkpoint_and_notebook_html(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_csv = Path(temp_dir) / "sub.csv"
            save_submission_atomic(output_csv, ["p0"], {"p0": [["+", 0, 1, 2]]})
            loaded = tumbleweed.load_submission(output_csv)
            self.assertEqual(loaded["p0"], [["+", 0, 1, 2]])
            leftovers = [p.name for p in Path(temp_dir).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

        reporter = ProgressReporter(use_notebook=False, quiet=True)
        reporter.on_run_started("hybrid", 2, 100, "[10,200]", 2)
        reporter.on_improvement("TRACK A WIN", "p0", 50, 48)
        html_output = reporter._build_html()
        self.assertIn("tumbleweed Pure-CPU Optimizer", html_output)
        self.assertIn("TRACK A WIN", html_output)

    def test_end_to_end_hybrid_smoke(self) -> None:
        engines = tumbleweed.resolve_engines(auto_build=True)
        self.assertTrue(engines.dag_optimizer.is_file())
        self.assertTrue(engines.initial_solver.is_file())
        self.assertTrue(engines.register_compactor.is_file())

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            puzzles_csv = temp_path / "puzzles.csv"
            warm_csv = temp_path / "warm.csv"
            output_csv = temp_path / "out.csv"

            with open(puzzles_csv, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                writer.writerow(["smoke_01", "[2,3,5]", "[30,45,75]", "1000000", "48"])

            warm_program = [
                ["*", 0, 1, 3],   # 6
                ["*", 3, 2, 4],   # 30
                ["+", 4, 2, 5],   # 35
                ["+", 5, 2, 6],   # 40
                ["+", 6, 2, 7],   # 45
                ["+", 4, 7, 8],   # 75
            ]
            with open(warm_csv, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["id", "program"])
                writer.writerow(["smoke_01", json.dumps(warm_program, separators=(",", ":"))])

            config = tumbleweed.OptimizerConfig(
                mode="hybrid",
                min_ops=1,
                max_ops=50,
                waves=1,
                batch_size=1,
                warm_secs=1.0,
                halving_cut1_secs=1.0,
                halving_cut2_secs=1.0,
                deep_secs=1.0,
                tunnel_repair_secs=1.0,
                cold_candidates_per_puzzle=2,
                cold_rounds=4,
                threads=2,
            )
            optimizer = tumbleweed.Optimizer(
                puzzles_csv=puzzles_csv,
                warm_csv=warm_csv,
                output_csv=output_csv,
                config=config,
                engines=engines,
                reporter=ProgressReporter(use_notebook=False, quiet=True),
            )
            result = optimizer.run()
            self.assertFalse(result.is_interrupted)
            self.assertEqual(len(result.waves), 1)
            self.assertLessEqual(result.total_ops, 6)
            self.assertTrue(output_csv.is_file())

            audit = tumbleweed.verify_submission(puzzles_csv, output_csv)
            self.assertEqual(audit["valid"], 1)
            self.assertEqual(audit["invalid_ids"], [])


if __name__ == "__main__":
    unittest.main()
