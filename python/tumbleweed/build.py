"""Automatic discovery and compilation of the pure-CPU C++ engines."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .runner import EngineError, run_engine_command


@dataclass(frozen=True)
class EnginePaths:
    """Resolved absolute paths to compiled C++ engine binaries."""

    root: Path
    dag_optimizer: Path
    initial_solver: Path
    register_compactor: Path
    ablation_benchmark: Path

    def missing_binaries(self) -> list[Path]:
        required = [self.dag_optimizer, self.initial_solver, self.register_compactor]
        return [binary for binary in required if not binary.is_file() or not os.access(binary, os.X_OK)]


def find_project_root(explicit_root: Optional[str | Path] = None) -> Path:
    """Locate the tumbleweed repository root regardless of current working directory."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root).expanduser().resolve())
    env_root = os.environ.get("TUMBLEWEED_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())

    current_file = Path(__file__).resolve()
    candidates.extend([current_file.parents[2], current_file.parents[1], Path.cwd().resolve()])

    for candidate in candidates:
        if (candidate / "Makefile").is_file() and (candidate / "cpp" / "cli" / "optimize_dag_search.cpp").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate the tumbleweed project root (expected Makefile and cpp/cli/optimize_dag_search.cpp). "
        "Set TUMBLEWEED_ROOT or pass root=... explicitly."
    )


def build_engines(
    root: Optional[str | Path] = None,
    clean: bool = False,
    threads: Optional[int] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> EnginePaths:
    """Compile all pure-CPU C++ engines via the single root Makefile."""
    project_root = find_project_root(root)
    if shutil.which("make") is None or shutil.which("g++") is None:
        raise EngineError(
            "Both 'make' and 'g++' (C++20 with OpenMP) are required to build the C++ engines."
        )
    parallel_jobs = max(1, threads or (os.cpu_count() or 2))
    if clean:
        run_engine_command(["make", "clean"], cwd=project_root, on_line=on_line)
    run_engine_command(["make", "all", f"-j{parallel_jobs}"], cwd=project_root, on_line=on_line)
    return resolve_engines(root=project_root, auto_build=False)


def resolve_engines(
    root: Optional[str | Path] = None,
    auto_build: bool = True,
    threads: Optional[int] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> EnginePaths:
    """Return verified paths to compiled C++ binaries, auto-building if missing."""
    project_root = find_project_root(root)
    bin_dir = project_root / "build" / "bin"
    paths = EnginePaths(
        root=project_root,
        dag_optimizer=bin_dir / "optimize_dag_search",
        initial_solver=bin_dir / "generate_initial_solutions",
        register_compactor=bin_dir / "compact_registers",
        ablation_benchmark=bin_dir / "run_ablation_benchmark",
    )
    if paths.missing_binaries():
        if not auto_build:
            missing_names = ", ".join(binary.name for binary in paths.missing_binaries())
            raise FileNotFoundError(
                f"Missing compiled engine binaries ({missing_names}) in {bin_dir}. "
                "Run `make all` or call `tumbleweed.build_engines()`."
            )
        paths = build_engines(root=project_root, clean=False, threads=threads, on_line=on_line)
        if paths.missing_binaries():
            raise EngineError(f"Build completed but binaries are still missing: {paths.missing_binaries()}")
    return paths
