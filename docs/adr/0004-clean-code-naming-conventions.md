# ADR 0004: Clean Code Naming Conventions and Domain Vocabulary

## Status
Accepted

## Context
Even after consolidating directories by role, legacy naming artifacts remained across the C++ and Python layers: misleading hardware/version identifiers (`GpuIface`, `CpuOracleV3`, `gpuSurgCalls`, `hw_fit`, `v3_oracle_rewrite.hpp`, `sched2.h`), mixed header extensions (`.h` vs `.hpp`), inconsistent domain nouns (`Ins` vs `Instr`), cryptic abbreviations (`PF`, `IE`, `HY`, `HC_`, `NC`, `sh1_secs`), and a 230-line `Optimizer.run()` method.

## Decision
Standardize naming across all layers:
1. **Unify C++ headers to `.hpp`** and replace version/fragment suffixes (`sched2.h` -> `register_scheduler.hpp`, `avx2.h` -> `simd_fallback_256.hpp`, `v3_oracle_rewrite.hpp` -> `oracle_rewriter.hpp`, compactor CLI renamed to `compact_registers.cpp`).
2. **Eliminate obsolete hardware/version names**: `GpuIface` -> `CandidateOracle`, `CpuOracleV3` -> `CpuCandidateOracle`, `gpu*` -> `oracle_*`, `hw_fit` -> `halfwidth_fit`, `Sched2` -> `RegisterScheduler`, `Ins`/`Instr` -> `Instruction`, `PF` -> `ScopedCycleProfiler`, `IE` -> `IncidenceEdge`, `HY`/`HC_`/`NC` -> `HornerSeed`/`HornerCandidate`/`NearCandidate`, `BState` -> `BeamState`.
3. **Structure Python SDK abstractions**: Replace raw profile strings with typed `SearchProfile` dataclasses, decompose `Optimizer.run()` into single-responsibility track methods, and standardize `ProgressReporter` event callbacks as verb phrases (`on_run_started`, `on_stage_changed`, `on_improvement`, `on_wave_completed`, `on_run_finished`).

## Consequences
- Improves readability and searchability across both C++ and Python layers while preserving runtime performance.
- Preserves exact numerical and algorithmic behavior verified by `make test`.
