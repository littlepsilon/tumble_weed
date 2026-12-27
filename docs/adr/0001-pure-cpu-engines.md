# ADR 0001: Pure-CPU Native Engines

## Status
Accepted

## Context
Earlier iterations coupled search heuristics with GPU kernels and external shared-library packers, making reproduction fragile across standard Linux, cloud notebooks (Colab/Kaggle), and CPU-only workstations.

## Decision
All native engines (`optimize_dag_search`, `generate_initial_solutions`, `compact_registers`, `run_ablation_benchmark`) compile strictly from standard C++17/C++20 + OpenMP via a single root `Makefile` with `-DNO_EXT_PACKER` and no CUDA or third-party library dependencies.

## Consequences
- Any standard Linux/POSIX environment with `g++` and `make` builds all engines in under one minute.
- Benchmarks and public releases remain portable and hardware-agnostic.
