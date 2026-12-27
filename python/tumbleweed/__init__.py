"""tumbleweed: Pure-CPU Arithmetic-DAG Shortest Straight-Line Program (SLP) Optimizer."""

from .build import EnginePaths, build_engines, find_project_root, resolve_engines
from .config import OptimizerConfig, RunResult, SearchProfile, WaveSummary
from .io import Puzzle, load_puzzles, load_submission, save_submission_atomic
from .notebook import ProgressReporter, is_notebook
from .pipeline import Optimizer
from .runner import EngineError
from .verify import jaccard_similarity, verify_and_measure_program, verify_submission

__all__ = [
    "EngineError",
    "EnginePaths",
    "Optimizer",
    "OptimizerConfig",
    "ProgressReporter",
    "Puzzle",
    "RunResult",
    "SearchProfile",
    "WaveSummary",
    "build_engines",
    "find_project_root",
    "is_notebook",
    "jaccard_similarity",
    "load_puzzles",
    "load_submission",
    "resolve_engines",
    "save_submission_atomic",
    "verify_and_measure_program",
    "verify_submission",
]
