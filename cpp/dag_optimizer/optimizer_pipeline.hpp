#pragma once

#include "alns_core.hpp"
#include "backbone_compactor.hpp"
#include "optimizer_core.hpp"
#include "factor_synth.hpp"
#include "register_subcube_harvester.hpp"
#include "ils_tabu_kick.hpp"
#include "macro_mcts.hpp"
#include "micro_iddfs_oracle.hpp"
#include "optimizer_profile.hpp"
#include "register_packer.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <random>
#include <thread>
#include <vector>

namespace tumbleweed {

// Stateless single-seed solver pipeline with per-stage observability telemetry.
// Safe to run concurrently across independent threads/seeds with isolated per-thread state.
inline SolveResult solve_puzzle_single_seed(
    const Puzzle& puz,
    const SolverProfile& profile,
    uint64_t seed,
    const std::optional<std::vector<PhysicalInst>>& warm_start = std::nullopt) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed_since = [](std::chrono::steady_clock::time_point start) -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    auto within_budget = [&]() -> bool {
        if (profile.time_budget_sec <= 0.0) return true;
        return elapsed_since(t0) < profile.time_budget_sec;
    };

    SolveTelemetry tel;

    MctsConfig mcts_cfg;
    mcts_cfg.iterations = profile.mcts_iters;
    mcts_cfg.batch_size = profile.mcts_batch;
    mcts_cfg.max_window_len = profile.mcts_window;
    mcts_cfg.seed = seed;

    MicroConfig micro_cfg;
    micro_cfg.max_depth = profile.micro_depth;

    CpuPatternDatabaseOracle oracle;
    MacroMctsEngine engine(&oracle, mcts_cfg, micro_cfg);

    auto pack_tracked = [&](const std::vector<DagNode>& dag, std::mt19937_64& rng,
                            int sa_steps, bool apply_dse) -> std::optional<PackableCandidate> {
        ++tel.pack_attempts;
        auto cand = pack_to_48_registers(puz, dag, rng, sa_steps, apply_dse);
        if (!cand.has_value()) ++tel.pack_failures;
        return cand;
    };

    std::vector<PhysicalInst> init;
    if (warm_start.has_value() && validate_program(puz, *warm_start).ok) {
        init = *warm_start;
        if (profile.alns_iters > 0 && within_budget()) {
            const auto tm0 = std::chrono::steady_clock::now();
            std::mt19937_64 wrng(seed ^ 0x517cc1b727220a95ULL);
            auto wdag = program_to_val_insts(puz, init);
            auto wdag2 = run_ils_tabu_alns(
                puz, wdag, profile.alns_iters, seed,
                std::max(1, profile.ils_kicks + 1),
                profile.use_ils_kick,
                profile.use_backbone_compaction,
                profile.time_budget_sec > 0.0 ? profile.time_budget_sec * 0.5 : 0.0,
                profile.scaling);
            tel.memetic_best_dag = static_cast<int>(wdag2.size());
            tel.memetic_sec = elapsed_since(tm0);
            auto cand = pack_tracked(wdag2, wrng, 4000, true);
            if (cand.has_value() && cand->ops < static_cast<int>(init.size())) {
                init = std::move(cand->prog);
            }
        }
    } else {
        std::mt19937_64 seed_rng(seed ^ 0x9e3779b97f4a7c15ULL);
        const int n_restarts = std::max(24, profile.topk * 4);
        const auto tf0 = std::chrono::steady_clock::now();
        auto portfolio = synthesize_factor_portfolio(
            puz, n_restarts, seed, std::max<size_t>(12, static_cast<size_t>(profile.topk * 2)));
        tel.factor_sec = elapsed_since(tf0);
        if (!portfolio.empty()) {
            size_t min_d = portfolio[0].size();
            for (const auto& d : portfolio) min_d = std::min(min_d, d.size());
            tel.factor_synth_best_dag = static_cast<int>(min_d);
        }

        DiverseSolutionPool seed_pool(std::max<size_t>(16, static_cast<size_t>(profile.topk * 2)), 0.82);
        auto try_add = [&](const std::vector<DagNode>& vp) {
            auto cand = pack_tracked(vp, seed_rng, 4000, false);
            if (cand.has_value()) seed_pool.try_insert(puz, cand->prog);
        };

        try_add(build_greedy_baseline_dag(puz));
        if (profile.alns_iters > 0 && !portfolio.empty() && within_budget()) {
            const auto tm0 = std::chrono::steady_clock::now();
            auto memetic_elites = run_memetic_value_dag_alns(
                puz, portfolio, profile.alns_iters, seed,
                std::max<size_t>(5, static_cast<size_t>(profile.topk)),
                profile.use_ils_kick,
                profile.use_backbone_compaction,
                profile.ils_kicks,
                profile.time_budget_sec > 0.0 ? profile.time_budget_sec * 0.65 : 0.0,
                profile.scaling);
            tel.memetic_sec = elapsed_since(tm0);
            if (!memetic_elites.empty()) {
                size_t min_e = memetic_elites[0].size();
                for (const auto& ed : memetic_elites) min_e = std::min(min_e, ed.size());
                tel.memetic_best_dag = static_cast<int>(min_e);
            }
            for (const auto& edag : memetic_elites) try_add(edag);
        }
        for (const auto& vp : portfolio) try_add(vp);
        seed_pool.run_harvest(puz, seed_rng, 16);
        if (!seed_pool.leaves().empty()) {
            init = seed_pool.leaves().front().prog;
        } else {
            init = build_greedy_baseline_program(puz);
        }
    }

    auto v_init = validate_program(puz, init);
    tel.post_harvest_init_ops = v_init.ops;

    const auto tmc0 = std::chrono::steady_clock::now();
    std::vector<PhysicalInst> best = within_budget() ? engine.optimize(puz, init) : init;
    auto v_best = validate_program(puz, best);
    tel.post_mcts_ops = v_best.ops;

    // Fixed-point iterative squeeze: peephole -> 48-reg pack -> widening MCTS (strictly non-regressing)
    if (v_best.ok && within_budget()) {
        const uint64_t salts[4] = {
            0x517cc1b727220a95ULL,
            0x9e3779b97f4a7c15ULL,
            0xbf58476d1ce4e5b9ULL,
            0x94d049bb133111ebULL
        };
        for (int round = 0; round < 4 && within_budget(); ++round) {
            int start_ops = v_best.ops;
            auto dsed = eliminate_dead_physical_stores(puz, best);
            if (dsed.size() < best.size()) {
                auto vd = validate_program(puz, dsed);
                if (vd.ok) {
                    best = std::move(dsed);
                    v_best = vd;
                }
            }
            std::mt19937_64 prng(seed ^ salts[round]);
            auto vp = global_peephole_collapse(puz, program_to_val_insts(puz, best));
            auto cand = pack_tracked(vp, prng, 3000, false);
            if (cand.has_value() && cand->ops < v_best.ops) {
                best = std::move(cand->prog);
                v_best = validate_program(puz, best);
            }
            if (!within_budget()) break;
            MctsConfig mcr = mcts_cfg;
            mcr.seed = seed ^ salts[round];
            mcr.iterations = std::max(32, mcts_cfg.iterations / 2);
            mcr.max_window_len = mcts_cfg.max_window_len + 2 * (round + 1);
            MacroMctsEngine eng_r(&oracle, mcr, micro_cfg);
            auto best_r = eng_r.optimize(puz, best);
            auto v_best_r = validate_program(puz, best_r);
            if (v_best_r.ok && v_best_r.ops < v_best.ops) {
                best = std::move(best_r);
                v_best = v_best_r;
            }
            if (v_best.ops >= start_ops) break;
        }
    }
    tel.mcts_sec = elapsed_since(tmc0);
    tel.post_squeeze_ops = v_best.ops;

    if (!v_best.ok) {
        best = init;
        v_best = v_init;
    }

    std::vector<std::vector<PhysicalInst>> topk_progs;
    if (profile.topk > 1 && within_budget()) {
        DiverseSolutionPool out_pool(static_cast<size_t>(profile.topk), 0.82);
        out_pool.try_insert(puz, best);
        auto extra_port = synthesize_factor_portfolio(
            puz, std::max(32, profile.topk * 5),
            seed ^ 0xa5a5a5a5ULL,
            static_cast<size_t>(profile.topk * 3));
        std::mt19937_64 krng(seed ^ 0x123456789ULL);
        for (size_t ei = 0; ei < extra_port.size() && within_budget(); ++ei) {
            std::vector<DagNode> vp_opt = extra_port[ei];
            if (profile.alns_iters > 0 && ei < static_cast<size_t>(profile.topk * 2)) {
                AlnsConfig acfg;
                acfg.iterations = std::max(250, profile.alns_iters / 3);
                acfg.seed = krng();
                acfg.scaling = profile.scaling;
                vp_opt = run_value_dag_alns(puz, vp_opt, acfg);
            }
            auto cand = pack_tracked(vp_opt, krng, 2500, true);
            if (!cand.has_value()) continue;
            MctsConfig mck = mcts_cfg;
            mck.iterations = std::max(24, mcts_cfg.iterations / 4);
            mck.seed = krng();
            MacroMctsEngine engk(&oracle, mck, micro_cfg);
            auto pol = eliminate_dead_physical_stores(puz, engk.optimize(puz, cand->prog));
            if (validate_program(puz, pol).ok) out_pool.try_insert(puz, pol);
        }
        out_pool.run_harvest(puz, krng, profile.topk * 2);
        if (!out_pool.leaves().empty() && out_pool.leaves().front().ops < v_best.ops) {
            auto vtop = validate_program(puz, out_pool.leaves().front().prog);
            if (vtop.ok) {
                best = out_pool.leaves().front().prog;
                v_best = vtop;
            }
        }
        for (const auto& lf : out_pool.leaves()) {
            topk_progs.push_back(lf.prog);
        }
    } else if (v_best.ok) {
        topk_progs.push_back(best);
    }

    SolveResult res;
    res.puzzle_id = puz.id;
    res.init_ops = v_init.ops;
    res.best_ops = v_best.ops;
    res.peak_live = v_best.peak_live;
    res.covered_targets = v_best.covered_targets;
    res.total_targets = v_best.total_targets;
    res.valid = v_best.ok;
    res.best_seed = seed;
    res.elapsed_sec = elapsed_since(t0);
    res.telemetry = tel;
    res.best_prog = std::move(best);
    res.topk_progs = std::move(topk_progs);
    return res;
}

// Multi-seed parallel portfolio runner across profile.seeds.
inline SolveResult solve_puzzle_portfolio(
    const Puzzle& puz,
    const SolverProfile& profile,
    const std::optional<std::vector<PhysicalInst>>& warm_start = std::nullopt) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> seeds = profile.seeds.empty() ? std::vector<uint64_t>{42ULL} : profile.seeds;
    if (seeds.size() == 1) {
        return solve_puzzle_single_seed(puz, profile, seeds[0], warm_start);
    }

    std::vector<SolveResult> results(seeds.size());
    int n_threads = std::max(1, std::min<int>(
        profile.threads > 0 ? profile.threads : static_cast<int>(seeds.size()),
        static_cast<int>(seeds.size())));

    if (n_threads == 1) {
        for (size_t i = 0; i < seeds.size(); ++i) {
            results[i] = solve_puzzle_single_seed(puz, profile, seeds[i], warm_start);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t i = static_cast<size_t>(t); i < seeds.size(); i += static_cast<size_t>(n_threads)) {
                    results[i] = solve_puzzle_single_seed(puz, profile, seeds[i], warm_start);
                }
            });
        }
        for (auto& th : workers) th.join();
    }

    size_t best_idx = 0;
    for (size_t i = 1; i < results.size(); ++i) {
        if (results[i].valid && (!results[best_idx].valid || results[i].best_ops < results[best_idx].best_ops)) {
            best_idx = i;
        }
    }
    SolveResult best = std::move(results[best_idx]);
    best.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return best;
}

} // namespace tumbleweed
