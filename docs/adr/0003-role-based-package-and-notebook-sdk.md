# ADR 0003: Role-Based Package Layout and First-Class Notebook SDK

## Status
Accepted

## Context
Accumulated version-numbered directories (`v3_cpu/`, `v2_headers/`, `elf_v29_hybrid/`, `run_v32_hybrid.py`) created shadowed duplicate headers, multiple Makefiles, hardcoded relative binary paths, and CLI-only execution that behaved poorly in Jupyter/Colab/Kaggle (buffered stdout, orphan OpenMP processes on interrupt, temp-file collisions).

## Decision
Consolidate the codebase into a single role-based `tumbleweed/` package:
- Deduplicate C++ headers into `cpp/{common,initial_solver,dag_optimizer,register_compactor,cli}` built by one `Makefile`.
- Provide a stdlib-only Python SDK (`python/tumbleweed/`) with automatic root discovery/compilation, process-group signal cleanup, isolated temporary workdirs, atomic CSV checkpointing, and native HTML progress rendering in notebooks.
- Treat the CLI (`python -m tumbleweed`) as a thin wrapper over the SDK.

## Consequences
- Eliminates shadowed header bugs and version sprawl.
- Enables identical, safe execution in terminals and interactive notebook environments.
