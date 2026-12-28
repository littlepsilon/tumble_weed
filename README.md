# Tumbleweed

<!-- GitHub README에서만 보임 (GitHub Pages에서는 숨김 처리) -->
<p align="center" style="display: none;">
  <a href="https://www.youtube.com/watch?v=wATg4CO98EI" target="_blank">
    <img src="https://img.youtube.com/vi/wATg4CO98EI/maxresdefault.jpg" alt="where the snow recedes mv" width="100%" />
  </a>
</p>

<!-- GitHub Pages에서만 보임 (GitHub README에서는 자동 제거됨) -->
<div align="center">
  <iframe
    width="100%"
    style="aspect-ratio: 16 / 9; border: 0;"
    src="https://www.youtube.com/embed/wATg4CO98EI"
    title="where the snow recedes mv"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
</div>

**Pure-CPU Arithmetic-DAG Optimizer for Shortest Straight-Line Programs (SLPs)**

*Roll across multiple basins in parallel, prune dead ends, and converge to a compact 48-register arithmetic DAG — built with standard C++20, OpenMP, and the Python standard library.*

[![Live Demo](https://img.shields.io/badge/demo-Interactive%20Simulator%20▶-0284c7)](docs/demo/)
[![CI](https://img.shields.io/badge/build-pure%20CPU%20C%2B%2B20-2563eb)](#quick-start)
[![Python](https://img.shields.io/badge/python-3.9%2B%20stdlib%20only-16a34a)](#notebook-sdk)
[![License](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

## Live Simulator Preview

Click the preview below to launch the **[Interactive Browser Simulator (`docs/demo/`)](docs/demo/)** and press **Play** to watch all 4 stages (`Seed Gen → Halving → Local Search → Compact`) run live directly in your browser.

<p align="center">
  <a href="docs/demo/">
    <img src="docs/assets/tumbleweed_demo.gif" alt="Tumbleweed Live Interactive Dashboard Demo" width="100%" />
  </a>
</p>

## Explore

- **[Interactive Live Simulator (`docs/demo/`)](docs/demo/)** — Parallel 4-basin arena, animated Arithmetic DAG, live formulas, and register liveness dashboard.
- **[Architecture Guidebook (`GUIDEBOOK.md`)](GUIDEBOOK.md)** — C4 diagrams, component layout, runtime data flow, and verification invariants.
- **[Quickstart Notebook (`notebooks/01_quickstart.ipynb`)](notebooks/01_quickstart.ipynb)** — Ready-to-run Jupyter / Colab / Kaggle workflow.

## Why Tumbleweed?

- **Pure CPU, Portable Everywhere**: Compiles with standard `g++` + OpenMP on any Linux / POSIX machine.
- **Breaks Basin Walls**: Combines **Warm Funnel-Radar** (Parallel Tempering + Graver + IDDFS + Φ(V)) with **Successive Halving** (`generate_initial_solutions` → `Cut 1` → `Cut 2` → `Deep Push`) and **Near-Miss Repair** to escape local minima.
- **Verified by Construction**: Every candidate passes an exact 48-register simulator before checkpointing, followed by **Register Compaction** (`compact_registers`) to keep live register pressure low.
- **Notebook-First SDK**: Auto-builds engines regardless of working directory, cleans up OpenMP worker groups on Stop (`KeyboardInterrupt`), writes atomic CSV checkpoints, and renders live HTML progress tables.

## Architecture at a Glance

```
  CLI / Jupyter Notebook  ──►  tumbleweed Python SDK  ──►  C++20 / OpenMP Engines
                                 • Auto-build                • generate_initial_solutions (initial seeds)
                                 • Signal-safe runner        • optimize_dag_search (PT + IDDFS + Graver)
                                 • Exact 48-reg verifier     • compact_registers (SA / Peak-Live)
                                 • Atomic checkpoints
```

## Quick Start

```bash
# 1. Compile all pure-CPU engines and run the full test suite
make test

# 2. Run hybrid optimization
PYTHONPATH=python python3 -m tumbleweed run \
  --puzzles-csv puzzles.txt \
  --warm warm_start.csv \
  --out best_submission.csv \
  --mode hybrid --min-ops 120 --max-ops 175 \
  --waves 5 --batch-size 24 --threads $(nproc)
```

## Notebook SDK

```python
import tumbleweed

config = tumbleweed.OptimizerConfig(mode="hybrid", min_ops=120, max_ops=175, waves=2, batch_size=12)
result = tumbleweed.Optimizer("puzzles.txt", "warm_start.csv", "best_submission.csv", config=config).run()
result.to_dataframe()
```

## Architecture Decision Records

- [ADR 0001 — Pure-CPU Native Engines](docs/adr/0001-pure-cpu-engines.md)
- [ADR 0002 — Hybrid Warm + Cold Successive Halving](docs/adr/0002-successive-halving-funnel.md)
- [ADR 0003 — Role-Based Layout & Notebook SDK](docs/adr/0003-role-based-package-and-notebook-sdk.md)
- [ADR 0004 — Clean Code Naming Conventions](docs/adr/0004-clean-code-naming-conventions.md)
- [ADR 0005 — Pipeline-Stage Architecture](docs/adr/0005-pipeline-stage-architecture.md)
