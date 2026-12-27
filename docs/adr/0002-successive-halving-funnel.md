# ADR 0002: Hybrid Warm Funnel-Radar + Cold Successive Halving

## Status
Accepted

## Context
Warm-start local search preserves high intermediate overlap (Jaccard 0.51–0.76) and frequently hits basin walls, while naive cold-start wastes CPU budget compressing false-positive basins that stall above the incumbent.

## Decision
Combine two complementary tracks per wave:
1. **Track A (Warm)**: Funnel-Radar + Parallel Tempering + structural potential $\Phi(V)$ with `RAW` near-miss capture and persistent Raw-Tunnel repair.
2. **Track B (Cold)**: Fast orthogonal basin generation (`generate_initial_solutions`) screened via multi-stage Successive Halving (`SH1 -> SH2 -> Deep Push`) ranked by `gap - 0.35 * early_drop`, followed by low-peak register compaction (`compact_registers`) on winners.

## Consequences
- Breaks past local-minimum walls without wasting deep-search time on poor cold basins.
- All gains are gated by exact 48-register verification before checkpointing.
