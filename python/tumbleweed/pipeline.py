"""High-level Hybrid Optimizer orchestrating Warm, Cold Successive Halving, Raw-Tunnel, and Compaction."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .build import EnginePaths, resolve_engines
from .config import OptimizerConfig, RunResult, WaveSummary
from .engines import (
    compact_register_pressure,
    generate_initial_candidates,
    optimize_dag_batch,
    write_search_profile_file,
)
from .io import Puzzle, load_puzzles, load_submission, save_submission_atomic
from .notebook import ProgressReporter
from .verify import verify_and_measure_program

RawNearMiss = Tuple[int, float, List[int]]


class Optimizer:
    """Pure-CPU Arithmetic-DAG Optimizer usable from Python, Jupyter Notebooks, or CLI."""

    def __init__(
        self,
        puzzles_csv: str | Path,
        warm_csv: str | Path,
        output_csv: str | Path = "best_submission.csv",
        config: Optional[OptimizerConfig] = None,
        engines: Optional[EnginePaths] = None,
        reporter: Optional[ProgressReporter] = None,
    ) -> None:
        self.puzzles_csv = Path(puzzles_csv).expanduser().resolve()
        self.warm_csv = Path(warm_csv).expanduser().resolve()
        self.output_csv = Path(output_csv).expanduser().resolve()
        self.config = config or OptimizerConfig()
        self.config.validate()
        self.reporter = reporter or ProgressReporter()
        self.engines = engines or resolve_engines(
            auto_build=self.config.auto_build,
            threads=self.config.threads,
            on_line=(self.reporter.on_stage_changed if self.config.stream_engine_logs else None),
        )

    def _select_target_bucket(
        self,
        puzzle_order: Sequence[str],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        bucket = [
            pid
            for pid in puzzle_order
            if self.config.min_ops <= metrics_by_puzzle[pid]["ops"] <= self.config.max_ops
        ]
        if not bucket:
            bucket = [pid for pid in puzzle_order if metrics_by_puzzle[pid]["ops"] >= self.config.min_ops]
        if not bucket:
            bucket = list(puzzle_order)
        bucket.sort(key=lambda pid: (metrics_by_puzzle[pid]["ops"], -metrics_by_puzzle[pid]["peak_live"]))
        return bucket

    @staticmethod
    def _write_search_jobs(jobs_path: Path, jobs: Sequence[Tuple[str, float, int, List]]) -> None:
        with open(jobs_path, "w", encoding="utf-8") as jobs_file:
            for puzzle_id, search_seconds, seed, program in jobs:
                jobs_file.write(f"J {puzzle_id} {search_seconds:.2f} {seed} {len(program)}\n")
                for op, operand_a, operand_b, dest_reg in program:
                    jobs_file.write(f"{op} {operand_a} {operand_b} {dest_reg}\n")

    def _record_if_improved(
        self,
        stage_tag: str,
        puzzles: Dict[str, Puzzle],
        candidates: Dict[str, List],
        best_solutions: Dict[str, List],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
        wave_wins: Set[str],
    ) -> None:
        for puzzle_id, program in candidates.items():
            metrics = verify_and_measure_program(puzzles[puzzle_id], program)
            if metrics and metrics["ops"] < metrics_by_puzzle[puzzle_id]["ops"]:
                previous_ops = metrics_by_puzzle[puzzle_id]["ops"]
                best_solutions[puzzle_id] = program
                metrics_by_puzzle[puzzle_id] = metrics
                wave_wins.add(puzzle_id)
                self.reporter.on_improvement(stage_tag, puzzle_id, previous_ops, metrics["ops"])

    @staticmethod
    def _collect_tunnel_candidates(
        raw_near_misses: Dict[str, RawNearMiss],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
        near_miss_repair_pool: Dict[str, RawNearMiss],
        max_energy: float = 40.0,
    ) -> None:
        for puzzle_id, near_miss in raw_near_misses.items():
            value_set_size, energy, _ = near_miss
            if value_set_size < metrics_by_puzzle[puzzle_id]["ops"] and energy <= max_energy:
                near_miss_repair_pool[puzzle_id] = near_miss

    def _run_warm_track(
        self,
        wave_idx: int,
        total_waves: int,
        seed: int,
        work_path: Path,
        batch_ids: Sequence[str],
        puzzles: Dict[str, Puzzle],
        best_solutions: Dict[str, List],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
        near_miss_repair_pool: Dict[str, RawNearMiss],
        wave_wins: Set[str],
        line_callback: Optional[Callable[[str], None]],
    ) -> None:
        cfg = self.config
        jobs_path = work_path / f"wave{wave_idx}_warm_jobs.txt"
        profile_path = write_search_profile_file(work_path / f"wave{wave_idx}_warm.cfg", "warm_funnel")
        output_path = work_path / f"wave{wave_idx}_warm_out.txt"
        self._write_search_jobs(
            jobs_path,
            [
                (puzzle_id, cfg.warm_secs, seed + idx * 1009, best_solutions[puzzle_id])
                for idx, puzzle_id in enumerate(batch_ids)
            ],
        )
        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Track A: Warm Funnel-Radar ({cfg.warm_secs}s/puz)"
        )
        warm_programs, warm_raw = optimize_dag_batch(
            self.engines,
            self.puzzles_csv,
            jobs_path,
            profile_path,
            output_path,
            cfg.warm_secs,
            max(4.0, cfg.warm_secs * 0.35),
            cfg.threads,
            on_line=line_callback,
        )
        self._record_if_improved("TRACK A WIN", puzzles, warm_programs, best_solutions, metrics_by_puzzle, wave_wins)
        self._collect_tunnel_candidates(warm_raw, metrics_by_puzzle, near_miss_repair_pool)

    def _run_cold_halving_track(
        self,
        wave_idx: int,
        total_waves: int,
        seed: int,
        work_path: Path,
        csv_header: Sequence[str],
        batch_ids: Sequence[str],
        puzzles: Dict[str, Puzzle],
        best_solutions: Dict[str, List],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
        near_miss_repair_pool: Dict[str, RawNearMiss],
        wave_wins: Set[str],
        line_callback: Optional[Callable[[str], None]],
    ) -> None:
        cfg = self.config
        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Track B Stage 1: Cold-basin generation ({len(batch_ids)} puzzles)"
        )
        cold_solutions = generate_initial_candidates(
            self.engines,
            work_path,
            csv_header,
            puzzles,
            batch_ids,
            seed,
            cfg.threads,
            candidates_per_puzzle=cfg.cold_candidates_per_puzzle,
            rounds=cfg.cold_rounds,
        )

        # Stage 2: Successive Halving Cut 1
        cut1_jobs = [
            (puzzle_id, cfg.halving_cut1_secs, seed + 10007 + idx * 1009, cold_solutions[puzzle_id])
            for idx, puzzle_id in enumerate(batch_ids)
            if puzzle_id in cold_solutions
        ]
        if not cut1_jobs:
            return
        cut1_jobs_path = work_path / f"wave{wave_idx}_cut1_jobs.txt"
        halving_profile = write_search_profile_file(work_path / f"wave{wave_idx}_halving.cfg", "cold_halving")
        cut1_out_path = work_path / f"wave{wave_idx}_cut1_out.txt"
        self._write_search_jobs(cut1_jobs_path, cut1_jobs)
        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Track B Stage 2: Halving Cut 1 ({cfg.halving_cut1_secs}s/puz)"
        )
        cut1_programs, cut1_raw = optimize_dag_batch(
            self.engines,
            self.puzzles_csv,
            cut1_jobs_path,
            halving_profile,
            cut1_out_path,
            cfg.halving_cut1_secs,
            min(2.5, max(0.5, cfg.halving_cut1_secs * 0.35)),
            cfg.threads,
            on_line=line_callback,
        )
        self._collect_tunnel_candidates(cut1_raw, metrics_by_puzzle, near_miss_repair_pool)

        scored_cut1 = []
        for puzzle_id, program in cut1_programs.items():
            metrics = verify_and_measure_program(puzzles[puzzle_id], program)
            if not metrics:
                continue
            current_best_ops = metrics_by_puzzle[puzzle_id]["ops"]
            early_drop = len(cold_solutions[puzzle_id]) - metrics["ops"]
            if metrics["ops"] < current_best_ops:
                best_solutions[puzzle_id] = program
                metrics_by_puzzle[puzzle_id] = metrics
                wave_wins.add(puzzle_id)
                self.reporter.on_improvement("CUT1 DIRECT WIN", puzzle_id, current_best_ops, metrics["ops"])
            gap_to_best = metrics["ops"] - current_best_ops
            survival_score = gap_to_best - 0.35 * early_drop
            scored_cut1.append((survival_score, gap_to_best, puzzle_id, program))

        scored_cut1.sort(key=lambda item: item[0])
        keep_cut2 = max(1, min(10, int(len(scored_cut1) * 0.40))) if scored_cut1 else 0
        cut2_survivors = scored_cut1[:keep_cut2]
        if not cut2_survivors:
            return

        # Stage 3: Successive Halving Cut 2
        cut2_jobs_path = work_path / f"wave{wave_idx}_cut2_jobs.txt"
        cut2_out_path = work_path / f"wave{wave_idx}_cut2_out.txt"
        self._write_search_jobs(
            cut2_jobs_path,
            [
                (puzzle_id, cfg.halving_cut2_secs, seed + 30011 + idx * 1009, program)
                for idx, (_, _, puzzle_id, program) in enumerate(cut2_survivors)
            ],
        )
        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Track B Stage 3: Halving Cut 2 ({cfg.halving_cut2_secs}s/puz, n={len(cut2_survivors)})"
        )
        cut2_programs, cut2_raw = optimize_dag_batch(
            self.engines,
            self.puzzles_csv,
            cut2_jobs_path,
            halving_profile,
            cut2_out_path,
            cfg.halving_cut2_secs,
            min(5.0, max(1.0, cfg.halving_cut2_secs * 0.25)),
            cfg.threads,
            on_line=line_callback,
        )
        self._collect_tunnel_candidates(cut2_raw, metrics_by_puzzle, near_miss_repair_pool)

        deep_candidates = []
        for puzzle_id, program in cut2_programs.items():
            metrics = verify_and_measure_program(puzzles[puzzle_id], program)
            if not metrics:
                continue
            current_best_ops = metrics_by_puzzle[puzzle_id]["ops"]
            if metrics["ops"] < current_best_ops:
                best_solutions[puzzle_id] = program
                metrics_by_puzzle[puzzle_id] = metrics
                wave_wins.add(puzzle_id)
                deep_candidates.append((metrics["ops"] - current_best_ops, puzzle_id, program))
                self.reporter.on_improvement("CUT2 WIN", puzzle_id, current_best_ops, metrics["ops"])
            elif metrics["ops"] <= current_best_ops + cfg.survival_gap:
                deep_candidates.append((metrics["ops"] - current_best_ops, puzzle_id, program))

        deep_candidates.sort(key=lambda item: item[0])
        deep_survivors = deep_candidates[:4]
        if not deep_survivors:
            return

        # Stage 4: Deep Push
        deep_jobs_path = work_path / f"wave{wave_idx}_deep_jobs.txt"
        deep_profile = write_search_profile_file(work_path / f"wave{wave_idx}_deep.cfg", "cold_deep")
        deep_out_path = work_path / f"wave{wave_idx}_deep_out.txt"
        self._write_search_jobs(
            deep_jobs_path,
            [
                (puzzle_id, cfg.deep_secs, seed + 70001 + idx * 1009, program)
                for idx, (_, puzzle_id, program) in enumerate(deep_survivors)
            ],
        )
        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Track B Stage 4: Deep Push ({cfg.deep_secs}s/puz, n={len(deep_survivors)})"
        )
        deep_programs, deep_raw = optimize_dag_batch(
            self.engines,
            self.puzzles_csv,
            deep_jobs_path,
            deep_profile,
            deep_out_path,
            cfg.deep_secs,
            max(2.0, min(15.0, cfg.deep_secs * 0.30)),
            cfg.threads,
            on_line=line_callback,
        )
        self._record_if_improved("DEEP WIN", puzzles, deep_programs, best_solutions, metrics_by_puzzle, wave_wins)
        self._collect_tunnel_candidates(deep_raw, metrics_by_puzzle, near_miss_repair_pool)

    def _run_raw_tunnel_repair(
        self,
        wave_idx: int,
        total_waves: int,
        seed: int,
        work_path: Path,
        puzzles: Dict[str, Puzzle],
        best_solutions: Dict[str, List],
        metrics_by_puzzle: Dict[str, Dict[str, Any]],
        near_miss_repair_pool: Dict[str, RawNearMiss],
        wave_wins: Set[str],
        line_callback: Optional[Callable[[str], None]],
    ) -> Dict[str, RawNearMiss]:
        active_tunnels = {
            puzzle_id: near_miss
            for puzzle_id, near_miss in near_miss_repair_pool.items()
            if near_miss[0] < metrics_by_puzzle[puzzle_id]["ops"] and near_miss[1] <= 40.0
        }
        if not active_tunnels:
            return {}

        cfg = self.config
        tunnel_jobs_path = work_path / f"wave{wave_idx}_tunnel_jobs.txt"
        tunnel_profile = write_search_profile_file(work_path / f"wave{wave_idx}_tunnel.cfg", "raw_tunnel")
        tunnel_out_path = work_path / f"wave{wave_idx}_tunnel_out.txt"
        with open(tunnel_jobs_path, "w", encoding="utf-8") as jobs_file:
            for idx, (puzzle_id, (_, _, values)) in enumerate(active_tunnels.items()):
                jobs_file.write(
                    f"T {puzzle_id} {cfg.tunnel_repair_seconds:.2f} {seed + 90001 + idx * 1009} "
                    f"{metrics_by_puzzle[puzzle_id]['ops']} {len(values)}\n"
                )
                jobs_file.write(" ".join(str(val) for val in values) + "\n")

        self.reporter.on_stage_changed(
            f"Wave {wave_idx}/{total_waves} | Raw-Tunnel Repair ({len(active_tunnels)} near-misses)"
        )
        repaired_programs, remaining_raw = optimize_dag_batch(
            self.engines,
            self.puzzles_csv,
            tunnel_jobs_path,
            tunnel_profile,
            tunnel_out_path,
            cfg.tunnel_repair_seconds,
            max(2.0, cfg.tunnel_repair_seconds * 0.50),
            cfg.threads,
            on_line=line_callback,
        )
        self._record_if_improved(
            "TUNNEL WIN", puzzles, repaired_programs, best_solutions, metrics_by_puzzle, wave_wins
        )
        return {
            puzzle_id: near_miss
            for puzzle_id, near_miss in remaining_raw.items()
            if near_miss[0] < metrics_by_puzzle[puzzle_id]["ops"] and near_miss[1] <= 30.0
        }

    def run(
        self,
        waves: Optional[int] = None,
        on_wave: Optional[Callable[[WaveSummary], None]] = None,
    ) -> RunResult:
        """Execute optimization waves with atomic checkpointing and clean interrupt handling."""
        cfg = self.config
        total_waves = waves if waves is not None else cfg.waves
        line_callback = (lambda line: print(line, flush=True)) if cfg.stream_engine_logs else None

        puzzles, all_puzzle_ids, csv_header = load_puzzles(self.puzzles_csv)
        best_solutions = load_submission(self.warm_csv)
        puzzle_order = [pid for pid in all_puzzle_ids if pid in best_solutions]
        if not puzzle_order:
            raise ValueError(f"No matching puzzle IDs found between {self.puzzles_csv} and {self.warm_csv}.")

        metrics_by_puzzle: Dict[str, Dict[str, Any]] = {}
        for puzzle_id in puzzle_order:
            metrics = verify_and_measure_program(puzzles[puzzle_id], best_solutions[puzzle_id])
            if metrics is None:
                raise ValueError(f"Warm-start solution for {puzzle_id!r} failed 48-register verification.")
            metrics_by_puzzle[puzzle_id] = metrics

        save_submission_atomic(self.output_csv, puzzle_order, best_solutions)
        initial_ops = sum(m["ops"] for m in metrics_by_puzzle.values())
        total_ops = initial_ops
        target_bucket = self._select_target_bucket(puzzle_order, metrics_by_puzzle)

        self.reporter.on_run_started(
            mode=cfg.mode,
            puzzle_count=len(puzzle_order),
            total_ops=total_ops,
            bucket_range=f"[{cfg.min_ops},{cfg.max_ops}]",
            bucket_size=len(target_bucket),
        )

        near_miss_repair_pool: Dict[str, RawNearMiss] = {}
        wave_history: List[WaveSummary] = []
        bucket_cursor = 0
        is_interrupted = False

        temp_dir_ctx = None
        if cfg.work_dir:
            work_path = Path(cfg.work_dir).expanduser().resolve()
            work_path.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir_ctx = tempfile.TemporaryDirectory(prefix="tumbleweed_run_")
            work_path = Path(temp_dir_ctx.name)

        try:
            for wave_idx in range(1, total_waves + 1):
                wave_start_time = time.time()
                seed = cfg.base_seed + wave_idx * 4099
                batch_count = min(cfg.batch_size, len(target_bucket))
                batch_ids = [target_bucket[(bucket_cursor + i) % len(target_bucket)] for i in range(batch_count)]
                bucket_cursor += len(batch_ids)
                wave_wins: Set[str] = set()

                self.reporter.on_stage_changed(
                    f"Wave {wave_idx}/{total_waves} ({cfg.mode}) | batch={len(batch_ids)} | seed={seed}"
                )

                if cfg.mode in ("hybrid", "warm"):
                    self._run_warm_track(
                        wave_idx, total_waves, seed, work_path, batch_ids, puzzles,
                        best_solutions, metrics_by_puzzle, near_miss_repair_pool, wave_wins, line_callback,
                    )

                if cfg.mode in ("hybrid", "cold"):
                    self._run_cold_halving_track(
                        wave_idx, total_waves, seed, work_path, csv_header, batch_ids, puzzles,
                        best_solutions, metrics_by_puzzle, near_miss_repair_pool, wave_wins, line_callback,
                    )

                near_miss_repair_pool = self._run_raw_tunnel_repair(
                    wave_idx, total_waves, seed, work_path, puzzles,
                    best_solutions, metrics_by_puzzle, near_miss_repair_pool, wave_wins, line_callback,
                )

                save_submission_atomic(self.output_csv, puzzle_order, best_solutions)
                if wave_wins:
                    compact_register_pressure(
                        self.engines, work_path, puzzles, sorted(wave_wins), self.output_csv,
                        puzzle_order, best_solutions, metrics_by_puzzle, cfg.threads, on_line=line_callback,
                    )

                updated_total_ops = sum(m["ops"] for m in metrics_by_puzzle.values())
                summary = WaveSummary(
                    wave=wave_idx,
                    mode=cfg.mode,
                    seed=seed,
                    batch_size=len(batch_ids),
                    total_ops=updated_total_ops,
                    delta_ops=updated_total_ops - total_ops,
                    wins=len(wave_wins),
                    improved_puzzle_ids=sorted(wave_wins),
                    tunnels_queued=len(near_miss_repair_pool),
                    elapsed_secs=time.time() - wave_start_time,
                )
                total_ops = updated_total_ops
                wave_history.append(summary)
                self.reporter.on_wave_completed(summary)
                if on_wave is not None:
                    on_wave(summary)

        except KeyboardInterrupt:
            is_interrupted = True
            save_submission_atomic(self.output_csv, puzzle_order, best_solutions)
            if not cfg.catch_interrupt:
                raise
        finally:
            if temp_dir_ctx is not None and not cfg.keep_workdir:
                temp_dir_ctx.cleanup()

        self.reporter.on_run_finished(str(self.output_csv), total_ops, is_interrupted=is_interrupted)
        return RunResult(
            output_csv=self.output_csv,
            initial_ops=initial_ops,
            total_ops=total_ops,
            delta_ops=total_ops - initial_ops,
            waves=wave_history,
            metrics_by_puzzle={
                pid: {k: v for k, v in metrics.items() if k != "values"}
                for pid, metrics in metrics_by_puzzle.items()
            },
            best_solutions=best_solutions,
            is_interrupted=is_interrupted,
        )
