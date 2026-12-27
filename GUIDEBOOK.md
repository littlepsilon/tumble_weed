# Tumbleweed Software Architecture Guidebook

This guidebook is the single source of truth for the architecture of `tumbleweed`, structured around the C4 model (Context, Containers, Components) and pipeline-stage boundaries.

## 1. Architectural Drivers

- **Functional**: Minimize total arithmetic operations across 48-register straight-line program (SLP) puzzles over `{+, -, *, /}` while maintaining 100% exact validity and low register pressure.
- **Quality Attributes**: Reproducibility (explicit seeds), crash/interrupt safety (atomic checkpoints + process-group termination), stdlib-only portability (standard Linux/POSIX `g++` + Python stdlib), and observability in both terminals and notebooks.
- **Constraints**: Pure CPU execution only (standard C++17/C++20 + OpenMP); must work identically whether invoked from CLI or an interactive Jupyter / Colab / Kaggle cell.
- **Principles**:
  1. **Pipeline Stage over Version**: Directories, headers, and binaries are named by execution stage (`common`, `initial_solver`, `dag_optimizer`, `register_compactor`, `cli`), never by historical version tags or hardware labels.
  2. **Single Source of Truth**: One `Makefile`, one unique `.hpp` filename per C++ module, one Python SDK shared by CLI and Notebooks.
  3. **Verify Before Commit**: Every candidate program emitted by any native engine passes exact 48-register verification (`tumbleweed.verify.verify_and_measure_program`) before updating `best_solutions` or writing a checkpoint.

## 2. System Context & Containers (C4 Level 1–2)

```
+-----------------------------------------------------------------------+
|                     User (Researcher / Engineer)                      |
+----------------------------------+------------------------------------+
                                   |
               +-------------------+-------------------+
               v                                       v
+---------------------------+           +-------------------------------+
|  Jupyter / Colab /        |           |         Terminal CLI          |
|  Kaggle Notebook          |           |   (python -m tumbleweed)      |
+-------------+-------------+           +---------------+---------------+
              |  Python API                             |  argparse wrapper
              +--------------------+--------------------+
                                   v
+-----------------------------------------------------------------------+
|                    Python SDK Container (tumbleweed/)                 |
|  - Auto-discovery & auto-build (build.py)                             |
|  - Hybrid Wave Orchestrator & Successive Halving (pipeline.py)        |
|  - Signal-safe Process-Group Runner (runner.py)                       |
|  - Exact 48-Register Verifier & Atomic I/O (verify.py, io.py)         |
|  - Rich Notebook HTML / Terminal Reporter (notebook.py)               |
+----------+-------------------------+-------------------------+--------+
           | POSIX subprocess        | POSIX subprocess        | POSIX subprocess
           v                         v                         v
+--------------------+    +--------------------+    +--------------------+
| generate_initial_  |    | optimize_dag_      |    | compact_registers  |
| solutions          |    | search             |    |                    |
| (C++20 / OpenMP)   |    | (C++20 / OpenMP)   |    | (C++17 / OpenMP)   |
| Multi-Seed Initial |    | PT + Funnel-Radar  |    | Graver / SA        |
| Solver             |    | + Graver + IDDFS   |    | Register Compactor |
+----------+---------+    +----------+---------+    +----------+---------+
           |                         |                         |
           +-------------------------+-------------------------+
                                     v
                     +-------------------------------+
                     |  Isolated Temp Workdir +      |
                     |  Atomic Checkpoint CSV        |
                     +-------------------------------+
```

## 3. Component Structure (C4 Level 3)

```
tumbleweed/
├── Makefile                        # Single build & test entrypoint
├── pyproject.toml                  # Python package metadata (stdlib only)
├── README.md                       # Project landing page + live demo GIF
├── GUIDEBOOK.md                    # This architecture guidebook
├── docs/
│   ├── adr/                        # Architecture Decision Records (0001–0005)
│   ├── assets/                     # Brand banner, logo, and live simulator GIF
│   └── demo/index.html             # Self-contained interactive browser simulator
├── cpp/
│   ├── common/                     # Shared DAG IR, SIMD helpers, timers, scheduler
│   ├── initial_solver/             # Multi-seed initial solution synthesizer
│   ├── dag_optimizer/              # CPU candidate oracle, ALNS/MCTS/ILS, motif surgery
│   ├── register_compactor/         # Topological SA scheduler & peak-live compactor
│   └── cli/                        # 4 thin CLI entrypoints -> build/bin/*
├── python/tumbleweed/
│   ├── config.py                   # OptimizerConfig, SearchProfile, WaveSummary, RunResult
│   ├── build.py                    # Repo root discovery & auto-compilation
│   ├── io.py                       # CSV/text adapters & atomic checkpointing
│   ├── verify.py                   # verify_and_measure_program() & submission audit
│   ├── runner.py                   # Process-group runner (clean SIGINT/SIGTERM)
│   ├── engines.py                  # Typed wrappers for C++ binaries
│   ├── pipeline.py                 # Modular Optimizer orchestrator (per-track methods)
│   ├── notebook.py                 # Live HTML ProgressReporter for Jupyter/Colab/Kaggle
│   └── cli.py                      # Thin CLI over Optimizer / verify / build
├── notebooks/
│   └── 01_quickstart.ipynb         # Ready-to-run interactive notebook
└── tests/
    ├── cpp/test_cpu_oracle.cpp     # Native CpuCandidateOracle & packer unit test
    └── python/test_sdk_e2e.py      # SDK unit + end-to-end smoke test
```

## 4. Verification & Safety Invariants

1. **Exactness Gate**: Every instruction `[op, a, b, d]` must satisfy `0 <= a, b, d < registers`, positive operands, `value_a > value_b` for subtraction, `value_a % value_b == 0` for division, `1 <= result <= value_limit`, and complete coverage of `targets`.
2. **Atomic Checkpointing**: `save_submission_atomic()` writes to a sibling `.tmp.<pid>` file, flushes with `os.fsync()`, and swaps via `os.replace()`.
3. **Interrupt Cleanliness**: Every C++ subprocess runs in its own POSIX session (`start_new_session=True`). On `KeyboardInterrupt`, `tumbleweed.runner` signals the entire process group (`SIGTERM` -> `SIGKILL`), and `Optimizer.run()` saves the latest verified checkpoint before returning.
