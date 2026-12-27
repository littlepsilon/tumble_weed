# ADR 0005: Pipeline-Stage Directory & Clean Filename Architecture

## Context
Even after initial role-based consolidation, first-time readers struggled to navigate the C++ codebase:
- Optimization algorithms (`alns_core`, `macro_mcts`, `ils_tabu_kick`, `oracle_rewriter`) lived under `cpp/packer/elf/` instead of an optimizer directory.
- Identical filenames (`bridge.hpp`, `walk.hpp`) existed across multiple directories alongside vague names (`base.hpp`, `multi.hpp`, `shared.hpp`).
- Magic-number filenames and competition submission labels obscured module intent.

## Decision
Reorganize C++ modules strictly around the execution pipeline:
1. `cpp/common/` — shared DAG IR, SIMD helpers, timers, and base utilities.
2. `cpp/initial_solver/` — multi-seed initial solution generation.
3. `cpp/dag_optimizer/` — local surgery, motif rewriting, ALNS/MCTS/ILS, and CPU candidate oracle.
4. `cpp/register_compactor/` — topological register scheduling and peak-live compaction.
5. `cpp/cli/` — self-explanatory CLI entrypoints (`generate_initial_solutions`, `optimize_dag_search`, `compact_registers`, `run_ablation_benchmark`).

Remove dated baseline CSV data and align Python SDK engine wrappers (`generate_initial_candidates`, `optimize_dag_batch`, `compact_register_pressure`).

## Consequences
- Every top-level C++ directory and executable name directly reflects its pipeline stage.
- Every header filename is unique across the repository.
- All C++ unit tests and Python E2E tests continue to pass without algorithmic behavior changes.
