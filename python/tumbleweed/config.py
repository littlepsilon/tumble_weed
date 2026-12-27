"""Configuration dataclasses, typed search profiles, and structured run results."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class SearchProfile:
    """Typed parameter bundle serialized to the native `optimize_dag_search` engine."""

    name: str
    plan: int
    tempering_chains: int
    tempering_slope: float
    tempering_quantile: float
    tempering_union_stride: int
    deep_enabled: int
    hub_enabled: int
    max_candidates: int
    prefer_existing: int
    bridge_prob: float
    top_k: int
    shifts: int
    max_temperature: float
    relative_max_temperature: float
    min_temperature: float
    deep_search_temp_gate: float
    iddfs_temp_gate: float
    graver_temp_gate: float
    gamma: float
    shrink_prob: float
    rebuild_prob: float
    destroy_prob: float
    halfwidth_jump: int
    beam_width: int
    iddfs_prob: float
    joint_prob: float
    graver_prob: float
    potential_weight: float
    iddfs_min_fanin: int
    iddfs_max_depth: int
    iddfs_node_cap: int

    def to_engine_line(self) -> str:
        """Serialize to the exact key=value line expected by `optimize_dag_search`."""
        return (
            f"{self.name} plan={self.plan} ptn={self.tempering_chains} ptsl={self.tempering_slope:.2f} "
            f"ptq={self.tempering_quantile:.2f} ptunion={self.tempering_union_stride} deep={self.deep_enabled} "
            f"h={self.hub_enabled} M={self.max_candidates} pref={self.prefer_existing} "
            f"bridge={self.bridge_prob:.2f} top={self.top_k} shifts={self.shifts} "
            f"shi={self.max_temperature:.1f} shirel={self.relative_max_temperature:.2f} slo={self.min_temperature:.3f} "
            f"sd={self.deep_search_temp_gate:.1f} siddfs={self.iddfs_temp_gate:.1f} sgrav={self.graver_temp_gate:.1f} "
            f"g={self.gamma:.1f} shr={self.shrink_prob:.2f} rb={self.rebuild_prob:.2f} "
            f"de={self.destroy_prob:.3f} hj={self.halfwidth_jump} bm={self.beam_width} "
            f"iddfs={self.iddfs_prob:.2f} joint={self.joint_prob:.2f} grav={self.graver_prob:.2f} "
            f"phi={self.potential_weight:.2f} iminf={self.iddfs_min_fanin} imaxd={self.iddfs_max_depth} "
            f"incap={self.iddfs_node_cap}\n"
        )


SEARCH_PROFILES: Dict[str, SearchProfile] = {
    "warm_funnel": SearchProfile(
        name="warm_p5", plan=5, tempering_chains=8, tempering_slope=0.35, tempering_quantile=0.20, tempering_union_stride=6,
        deep_enabled=1, hub_enabled=1, max_candidates=220, prefer_existing=1, bridge_prob=0.05,
        top_k=14, shifts=2, max_temperature=26.0, relative_max_temperature=0.22, min_temperature=0.012,
        deep_search_temp_gate=3.5, iddfs_temp_gate=2.5, graver_temp_gate=3.5, gamma=1.0,
        shrink_prob=0.0, rebuild_prob=0.82, destroy_prob=0.025, halfwidth_jump=1, beam_width=12,
        iddfs_prob=0.08, joint_prob=0.03, graver_prob=0.06, potential_weight=0.50,
        iddfs_min_fanin=4, iddfs_max_depth=7, iddfs_node_cap=240,
    ),
    "cold_halving": SearchProfile(
        name="cold_sh", plan=3, tempering_chains=12, tempering_slope=0.35, tempering_quantile=0.20, tempering_union_stride=6,
        deep_enabled=1, hub_enabled=1, max_candidates=220, prefer_existing=1, bridge_prob=0.05,
        top_k=14, shifts=2, max_temperature=22.0, relative_max_temperature=0.20, min_temperature=0.012,
        deep_search_temp_gate=3.5, iddfs_temp_gate=2.5, graver_temp_gate=3.5, gamma=1.0,
        shrink_prob=0.15, rebuild_prob=0.80, destroy_prob=0.025, halfwidth_jump=1, beam_width=12,
        iddfs_prob=0.10, joint_prob=0.04, graver_prob=0.08, potential_weight=0.50,
        iddfs_min_fanin=4, iddfs_max_depth=7, iddfs_node_cap=240,
    ),
    "cold_deep": SearchProfile(
        name="cold_dp", plan=3, tempering_chains=12, tempering_slope=0.40, tempering_quantile=0.22, tempering_union_stride=8,
        deep_enabled=1, hub_enabled=1, max_candidates=240, prefer_existing=1, bridge_prob=0.06,
        top_k=16, shifts=3, max_temperature=24.0, relative_max_temperature=0.22, min_temperature=0.010,
        deep_search_temp_gate=4.0, iddfs_temp_gate=3.0, graver_temp_gate=4.0, gamma=1.0,
        shrink_prob=0.15, rebuild_prob=0.85, destroy_prob=0.030, halfwidth_jump=1, beam_width=14,
        iddfs_prob=0.12, joint_prob=0.05, graver_prob=0.10, potential_weight=0.55,
        iddfs_min_fanin=4, iddfs_max_depth=7, iddfs_node_cap=260,
    ),
    "raw_tunnel": SearchProfile(
        name="raw_tun", plan=3, tempering_chains=8, tempering_slope=0.30, tempering_quantile=0.18, tempering_union_stride=6,
        deep_enabled=1, hub_enabled=1, max_candidates=220, prefer_existing=1, bridge_prob=0.05,
        top_k=14, shifts=2, max_temperature=16.0, relative_max_temperature=0.14, min_temperature=0.010,
        deep_search_temp_gate=3.2, iddfs_temp_gate=2.5, graver_temp_gate=3.5, gamma=1.0,
        shrink_prob=0.05, rebuild_prob=0.85, destroy_prob=0.020, halfwidth_jump=1, beam_width=12,
        iddfs_prob=0.08, joint_prob=0.03, graver_prob=0.08, potential_weight=0.40,
        iddfs_min_fanin=4, iddfs_max_depth=7, iddfs_node_cap=240,
    ),
}


def default_threads() -> int:
    return max(1, os.cpu_count() or 2)


@dataclass
class OptimizerConfig:
    """Configuration for the hybrid pure-CPU arithmetic-DAG optimizer."""

    mode: str = "hybrid"  # "hybrid" | "warm" | "cold"
    min_ops: int = 120
    max_ops: int = 175
    waves: int = 5
    batch_size: int = 24
    warm_secs: float = 25.0
    halving_cut1_secs: float = 8.0
    halving_cut2_secs: float = 25.0
    deep_secs: float = 50.0
    tunnel_repair_secs: float = 30.0
    survival_gap: int = 20
    cold_candidates_per_puzzle: int = 8
    cold_rounds: int = 32
    threads: int = field(default_factory=default_threads)
    base_seed: int = 32001
    auto_build: bool = True
    work_dir: Optional[str] = None
    keep_workdir: bool = False
    stream_engine_logs: bool = False
    catch_interrupt: bool = True

    def validate(self) -> None:
        if self.mode not in ("hybrid", "warm", "cold"):
            raise ValueError(f"Unsupported mode: {self.mode!r}. Expected 'hybrid', 'warm', or 'cold'.")
        if self.min_ops < 0 or self.max_ops < self.min_ops:
            raise ValueError(f"Invalid ops bucket: [{self.min_ops}, {self.max_ops}]")
        if self.waves < 1:
            raise ValueError("waves must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.threads < 1:
            raise ValueError("threads must be >= 1")


@dataclass
class WaveSummary:
    """Structured telemetry recorded at the end of each optimization wave."""

    wave: int
    mode: str
    seed: int
    batch_size: int
    total_ops: int
    delta_ops: int
    wins: int
    improved_puzzle_ids: List[str]
    tunnels_queued: int
    elapsed_secs: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "wave": self.wave,
            "mode": self.mode,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "total_ops": self.total_ops,
            "delta_ops": self.delta_ops,
            "wins": self.wins,
            "tunnels_queued": self.tunnels_queued,
            "elapsed_secs": round(self.elapsed_secs, 2),
        }


@dataclass
class RunResult:
    """Final result returned by Optimizer.run()."""

    output_csv: Path
    initial_ops: int
    total_ops: int
    delta_ops: int
    waves: List[WaveSummary]
    metrics_by_puzzle: Dict[str, Dict[str, Any]]
    best_solutions: Dict[str, List[Any]]
    is_interrupted: bool = False

    def to_dataframe(self) -> Any:
        """Return wave history as a pandas DataFrame (or list of dicts if pandas is absent)."""
        rows = [wave.to_dict() for wave in self.waves]
        try:
            import pandas as pd  # type: ignore

            return pd.DataFrame(rows)
        except ImportError:
            return rows

    def summary_dict(self) -> Dict[str, Any]:
        peaks = [metrics["peak_live"] for metrics in self.metrics_by_puzzle.values()]
        return {
            "output_csv": str(self.output_csv),
            "puzzles": len(self.metrics_by_puzzle),
            "initial_ops": self.initial_ops,
            "total_ops": self.total_ops,
            "delta_ops": self.delta_ops,
            "waves_completed": len(self.waves),
            "max_peak_live": max(peaks) if peaks else 0,
            "is_interrupted": self.is_interrupted,
        }
