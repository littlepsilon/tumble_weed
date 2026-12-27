#pragma once

#include "optimizer_core.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tumbleweed {

inline constexpr const char* ELF_ENGINE_VERSION = "28.0";

// Deterministic SplitMix64 stream splitter so toggling one search stage
// never perturbs the RNG trajectory of independent stages.
inline uint64_t split_rng_seed(uint64_t base_seed, uint64_t stage_id) {
    uint64_t z = base_seed + 0x9e3779b97f4a7c15ULL * (stage_id + 1ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Externalized scaling knobs previously hardcoded inside frontier/backbone kernels.
struct ScalingParams {
    int f1_core_cap = 135;
    int f2_small_core_cap = 28;
    int f2_f1_vals_cap = 260;
    std::vector<u64> backbone_thresholds = {200000ULL, 2000000ULL, 20000000ULL};
};

// Runtime strategy profile for reproducible A/B ablations without recompiling.
struct SolverProfile {
    int alns_iters = 1600;
    int mcts_iters = 48;
    int mcts_batch = 8;
    int mcts_window = 6;
    int micro_depth = 5;
    int topk = 1;
    int ils_kicks = 2;
    bool use_ils_kick = true;
    bool use_backbone_compaction = true;
    double time_budget_sec = 0.0; // 0.0 = unlimited
    int threads = 1;
    std::vector<uint64_t> seeds = {42};
    ScalingParams scaling;
};

// Architectural invariant value object:
// Pairs a Value-DAG with its verified 48-register physical program so
// post-processors can never overwrite a packable elite with an unverified DAG.
struct PackableCandidate {
    std::vector<DagNode> dag;
    std::vector<PhysicalInst> prog;
    int ops = 0;
    int peak_live = 0;
    int covered_targets = 0;
    int total_targets = 0;
    bool valid = false;
};

// Per-stage observability telemetry for notebook analysis and bottleneck tracking.
struct SolveTelemetry {
    int factor_synth_best_dag = 0;
    int memetic_best_dag = 0;
    int post_harvest_init_ops = 0;
    int post_mcts_ops = 0;
    int post_squeeze_ops = 0;
    int pack_attempts = 0;
    int pack_failures = 0;
    double factor_sec = 0.0;
    double memetic_sec = 0.0;
    double mcts_sec = 0.0;
};

struct SolveResult {
    std::string puzzle_id;
    int init_ops = 0;
    int best_ops = 0;
    int peak_live = 0;
    int covered_targets = 0;
    int total_targets = 0;
    bool valid = false;
    uint64_t best_seed = 42;
    double elapsed_sec = 0.0;
    SolveTelemetry telemetry;
    std::vector<PhysicalInst> best_prog;
    std::vector<std::vector<PhysicalInst>> topk_progs;
};

} // namespace tumbleweed
