// cpp/cli/run_ablation_benchmark.cpp
// Controlled Ablation Benchmark Runner for Hybrid DAG Structural Optimizers:
//   --mode exp1 : Pillar (a)+(b) Fast Setup-Suppressed Shared-Anchor Cold-Start
//   --mode exp2 : Exp1 + Pillar (b) v3 L2-Resident CPU Deep-Oracle Structural Cone Rewriter
//   --mode exp3 : Exp2 + Pillar (c) Peak-Live <= 35 Serial-Chain Scheduler & 7-Window Exact DP
//   --mode exp4 : Full Continuous Closed-Loop Structural Co-Evolution
//                 (Anchor Synth + v3 CPU Oracle + Peak-35 Serial-Chain + ALNS/ILS + Cross-Basin Union)

#include "optimizer_pipeline.hpp"
#include "anchor_synth.hpp"
#include "optimizer_io.hpp"
#include "memetic_union.hpp"
#include "register_peak_compactor.hpp"
#include "oracle_rewriter.hpp"
#include <functional>

#include <chrono>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tumbleweed;

static PackableCandidate run_continuous_v29(
    const Puzzle& puz,
    const std::string& mode,
    double time_budget,
    uint64_t seed,
    const std::optional<std::vector<PhysicalInst>>& warm_start) {

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);

    const bool use_exp2 = (mode == "exp2" || mode == "exp3" || mode == "exp4");
    const bool use_exp3 = (mode == "exp3" || mode == "exp4");
    const bool use_exp4 = (mode == "exp4");

    auto pack_best = [&](const std::vector<DagNode>& dag, int trials) -> std::optional<PackableCandidate> {
        if (use_exp3) return compact_serial_register_chain(puz, dag, rng, trials, 2500);
        return pack_to_48_registers(puz, dag, rng, 2500, true);
    };

    auto better_cand = [&](const PackableCandidate& a, const PackableCandidate& b) -> bool {
        if (!a.valid) return false;
        if (!b.valid) return true;
        if (a.ops != b.ops) return a.ops < b.ops;
        return use_exp3 && (a.peak_live < b.peak_live);
    };

    PackableCandidate best;
    std::vector<std::vector<DagNode>> basin_pool;

    // Stage 1: Cold-start (Exp 1: Setup-Suppressed Shared-Anchor Portfolio) OR Warm-Start ingestion
    if (warm_start.has_value() && validate_program(puz, *warm_start).ok) {
        auto v = validate_program(puz, *warm_start);
        best.prog = *warm_start;
        best.dag = program_to_val_insts(puz, *warm_start);
        best.ops = v.ops;
        best.peak_live = v.peak_live;
        best.covered_targets = v.covered_targets;
        best.total_targets = v.total_targets;
        best.valid = true;
        basin_pool.push_back(best.dag);
        // If Exp3 is enabled, immediately compact warm-start with Peak-35 Serial-Chain + 7-Window DP!
        if (use_exp3) {
            auto c = pack_best(best.dag, 16);
            if (c.has_value() && better_cand(*c, best)) best = std::move(*c);
        }
    } else {
        // Pillar (a)+(b): Fast Anchor Portfolio (<0.1s) + 1 quick v28 factor_synth seed for diversity
        auto anchor_dags = synthesize_anchor_portfolio(puz, 16, seed);
        for (size_t i = 0; i < std::min<size_t>(anchor_dags.size(), 6); ++i) {
            basin_pool.push_back(anchor_dags[i]);
            auto c = pack_best(anchor_dags[i], 8);
            if (c.has_value() && better_cand(*c, best)) best = std::move(*c);
        }
        // Also sample a fast 4-restart v28 factor portfolio if time allows (< 1.5s)
        if (elapsed() < time_budget * 0.20) {
            auto v28_port = synthesize_factor_portfolio(puz, 4, seed, 4);
            for (const auto& d : v28_port) {
                basin_pool.push_back(d);
                auto c = pack_best(d, 6);
                if (c.has_value() && better_cand(*c, best)) best = std::move(*c);
            }
        }
        if (!best.valid) {
            auto g = build_greedy_baseline_program(puz);
            auto v = validate_program(puz, g);
            best.prog = g; best.dag = program_to_val_insts(puz, g);
            best.ops = v.ops; best.peak_live = v.peak_live;
            best.covered_targets = v.covered_targets; best.total_targets = v.total_targets;
            best.valid = v.ok;
        }
    }

    // Stage 2 (Exp 2): v3 CPU Deep-Oracle Structural Cone Rewriter
    if (use_exp2 && elapsed() < time_budget * 0.90) {
        double ob = std::min(2.5, (time_budget - elapsed()) * 0.45);
        auto odag = run_v3_oracle_cone_rewrite(puz, best.dag, 12, ob, true);
        basin_pool.push_back(odag);
        auto c = pack_best(odag, 12);
        if (c.has_value() && better_cand(*c, best)) best = std::move(*c);
    }

    // Stage 3 (Exp 4): Continuous Closed-Loop Structural Co-Evolution Waves
    if (use_exp4) {
        int wave = 0;
        while (elapsed() < time_budget * 0.92 && wave < 6) {
            ++wave;
            double rem = time_budget - elapsed();
            if (rem < 0.35) break;

            // Wave A: Time-budgeted 7-Op Value-DAG ALNS on current best DAG
            AlnsConfig acfg;
            acfg.iterations = 350;
            acfg.seed = seed + uint64_t(wave) * 10007ULL;
            acfg.time_budget_sec = std::min(1.6, rem * 0.42);
            auto alns_dag = run_value_dag_alns(puz, best.dag, acfg);

            // Wave B1: Multi-Target Cluster Tunneling (v3 CPU Tunneling: destroy k=2..5 targets + joint repair)
            double rem_t = time_budget - elapsed();
            if (rem_t > 0.35) {
                alns_dag = run_v3_cluster_tunnel(puz, alns_dag, 28, std::min(1.4, rem_t * 0.35), seed + uint64_t(wave) * 1009ULL, true);
            }
            // Wave B2: v3 CPU Deep-Oracle All-Node Cone Rewrite (with neutral structural hops!)
            double rem2 = time_budget - elapsed();
            if (rem2 > 0.25) {
                alns_dag = run_v3_oracle_cone_rewrite(puz, alns_dag, 8, std::min(1.0, rem2 * 0.35), true);
                alns_dag = run_joint_anchor_fusion(puz, alns_dag, 4, std::min(0.8, rem2 * 0.25), true);
            }
            basin_pool.push_back(alns_dag);

            // Wave C: Peak-35 Serial-Chain + 7-Window Exact DP Packing
            auto c = pack_best(alns_dag, 12);
            if (c.has_value() && better_cand(*c, best)) best = std::move(*c);

            // Wave D: Cross-Basin Union-Crossover (v3 U-job + v28 Memetic Set-Cover)
            if (basin_pool.size() >= 2 && elapsed() < time_budget * 0.88) {
                const auto& partner = basin_pool[rng() % (basin_pool.size() - 1)];
                auto merged = extract_union_hypergraph_dag(puz, {best.dag, partner}, 8, rng());
                if (!merged.empty() && merged.size() <= best.dag.size()) {
                    merged = run_v3_oracle_cone_rewrite(puz, merged, 4, 0.35, true);
                    auto cm = pack_best(merged, 12);
                    if (cm.has_value() && better_cand(*cm, best)) best = std::move(*cm);
                }
            }

            // Wave E: Fresh orthogonal anchor basin injection on even waves to prevent local trap
            if ((wave % 2 == 0) && elapsed() < time_budget * 0.80) {
                auto fresh = synthesize_anchor_portfolio(puz, 4, seed + uint64_t(wave) * 7919ULL);
                if (!fresh.empty()) {
                    auto fd = run_v3_oracle_cone_rewrite(puz, fresh[0], 4, 0.35, true);
                    basin_pool.push_back(fd);
                    auto cf = pack_best(fd, 8);
                    if (cf.has_value() && better_cand(*cf, best)) best = std::move(*cf);
                }
            }
        }
    }

    return best;
}

int main(int argc, char** argv) {
    std::string puzzles_path, warm_path, out_path = "out.csv", mode = "exp4";
    double time_budget = 8.0;
    uint64_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puzzles_path = argv[++i];
        else if (a == "--warm" && i + 1 < argc) warm_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time-budget" && i + 1 < argc) time_budget = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    auto puzzles = parse_puzzles_formatted(puzzles_path);
    auto warm_map = warm_path.empty()
        ? std::unordered_map<std::string, std::vector<PhysicalInst>>{}
        : load_warm_start_csv(warm_path);

    std::ofstream ofs(out_path);
    ofs << "id,program\n";

    auto t_all = std::chrono::steady_clock::now();
    long long tot = 0;
    for (const auto& puz : puzzles) {
        auto tp = std::chrono::steady_clock::now();
        std::optional<std::vector<PhysicalInst>> w;
        if (warm_map.count(puz.id)) w = warm_map[puz.id];
        auto res = run_continuous_v29(puz, mode, time_budget, seed, w);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        tot += res.ops;
        ofs << puz.id << "," << csv_escape(program_to_json(res.prog)) << "\n";
        std::cout << "[" << mode << " " << puz.id << "] ops=" << res.ops
                  << " peak=" << res.peak_live << "/48 valid=" << (res.valid ? "YES" : "NO")
                  << " t=" << dt << "s\n";
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::cout << "Done [" << mode << "] in " << wall << "s | total_ops=" << tot << "\n";
    return 0;
}
