#pragma once

#include "alns_core.hpp"
#include "backbone_compactor.hpp"
#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"
#include "register_subcube_harvester.hpp"
#include "memetic_union.hpp"

namespace tumbleweed {

// ============================================================================
// v26: Macro Top-Hub Eviction + Tabu-Banned Recreate (30-60% Large Destruction)
// + Stagnation-Triggered ILS Kick + Local v22 Descent + Union Hypergraph Merge
// ============================================================================
inline std::vector<DagNode> macro_tabu_eviction_kick(
    const Puzzle& puz,
    const std::vector<DagNode>& cur_dag,
    std::mt19937_64& rng,
    int kick_idx = 0) {
    if (cur_dag.size() < 12) return cur_dag;
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::vector<u64> targets;
    for (u64 t : puz.targets) if (!start_set.count(t)) targets.push_back(t);
    std::unordered_set<u64> tset(targets.begin(), targets.end());
    if (targets.size() < 4) return cur_dag;

    // Score every non-target intermediate hub by how many targets depend on it
    struct HubInfo { u64 val; std::vector<u64> dep_targets; };
    std::vector<HubInfo> hubs;
    for (const auto& vi : cur_dag) {
        if (tset.count(vi.out)) continue;
        std::unordered_set<u64> tainted;
        tainted.insert(vi.out);
        for (const auto& x : cur_dag) {
            if (tainted.count(x.va) || tainted.count(x.vb)) tainted.insert(x.out);
        }
        std::vector<u64> dt;
        for (u64 tv : targets) if (tainted.count(tv)) dt.push_back(tv);
        if (dt.size() >= 2) hubs.push_back({vi.out, std::move(dt)});
    }
    if (hubs.empty()) return cur_dag;

    // Prefer hubs controlling 25%..65% of targets (sweet spot for 30-60% macro ruin!)
    size_t lo_t = std::max<size_t>(2, (targets.size() * 25) / 100);
    size_t hi_t = std::max<size_t>(lo_t + 1, (targets.size() * 65) / 100);
    std::vector<size_t> ideal, fallback;
    for (size_t i = 0; i < hubs.size(); ++i) {
        size_t sz = hubs[i].dep_targets.size();
        if (sz >= lo_t && sz <= hi_t) ideal.push_back(i);
        else if (sz >= 2 && sz < targets.size()) fallback.push_back(i);
    }

    std::unordered_set<u64> tabu_set;
    std::unordered_set<u64> removed_set;
    auto pick_pool = !ideal.empty() ? ideal : fallback;
    if (pick_pool.empty()) return cur_dag;

    // Rotate across distinct top hubs by kick_idx + randomness so consecutive kicks explore new basins!
    std::sort(pick_pool.begin(), pick_pool.end(), [&](size_t a, size_t b) {
        return hubs[a].dep_targets.size() > hubs[b].dep_targets.size();
    });
    size_t top_span = std::min<size_t>(pick_pool.size(), 6);
    size_t chosen = pick_pool[(static_cast<size_t>(kick_idx) + (rng() % top_span)) % top_span];
    tabu_set.insert(hubs[chosen].val);
    for (u64 tv : hubs[chosen].dep_targets) removed_set.insert(tv);

    // If footprint is still < 30% of targets, evict a second high-fanout hub too!
    if (removed_set.size() < lo_t && pick_pool.size() >= 2) {
        size_t chosen2 = pick_pool[rng() % std::min<size_t>(pick_pool.size(), 8)];
        tabu_set.insert(hubs[chosen2].val);
        for (u64 tv : hubs[chosen2].dep_targets) removed_set.insert(tv);
    }
    // Cap maximum ruin at 70% so we retain a meaningful surviving core
    std::vector<u64> removed(removed_set.begin(), removed_set.end());
    size_t max_ruin = std::max<size_t>(2, (targets.size() * 70) / 100);
    if (removed.size() > max_ruin) {
        std::shuffle(removed.begin(), removed.end(), rng);
        removed.resize(max_ruin);
        removed_set.clear();
        for (u64 tv : removed) removed_set.insert(tv);
    }

    // Destroy: keep surviving core targets via DCE
    std::unordered_set<u64> keep_targets;
    for (u64 tv : targets) if (!removed_set.count(tv)) keep_targets.insert(tv);
    std::vector<DagNode> cand = alns_detail::prune_dag_to_subset(puz, cur_dag, keep_targets);

    // Build surviving avail pool + F1/F2
    std::vector<u64> avail = puz.starts;
    std::unordered_set<u64> avail_set(puz.starts.begin(), puz.starts.end());
    for (const auto& vi : cand) {
        if (avail_set.insert(vi.out).second) avail.push_back(vi.out);
    }
    // Never tabu-ban a value already surviving in avail_core (only ban evicted hubs!)
    for (auto it = tabu_set.begin(); it != tabu_set.end(); ) {
        if (avail_set.count(*it)) it = tabu_set.erase(it);
        else ++it;
    }

    auto& pad = thread_scratchpad();
    auto& f1 = pad.f1;
    auto& f2 = pad.f2;
    alns_detail::build_one_op_frontier(puz, avail, avail_set, f1, rng);
    alns_detail::build_two_op_frontier(puz, avail, avail_set, f1, f2, rng);

    std::shuffle(removed.begin(), removed.end(), rng);

    // Recreate under tabu ban (forces alternative algebraic basis!)
    bool ok = true;
    for (u64 tv : removed) {
        if (avail_set.count(tv)) continue;
        if (!alns_detail::synthesize_single_target_randomized(puz, tv, cand, avail, avail_set, f1, rng, &f2, &tabu_set)) {
            // If strict tabu fails on a rare target, relax tabu just for that target
            if (!alns_detail::synthesize_single_target_randomized(puz, tv, cand, avail, avail_set, f1, rng, &f2, nullptr)) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) return cur_dag;
    cand = global_peephole_collapse(puz, std::move(cand));
    std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
    for (const auto& vi : cand) cov.insert(vi.out);
    for (u64 tv : targets) if (!cov.count(tv)) return cur_dag;
    return cand;
}

// Stagnation-Triggered ILS Wrapper:
// Runs pure fast v22 7-Op ALNS -> on stagnation fires Macro Tabu-Eviction Kick ->
// runs local v22 ALNS descent (tabu lifted!) -> merges all distinct-basis optima via Union Hypergraph Set-Cover!
inline std::vector<DagNode> run_ils_tabu_alns(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int alns_iters,
    uint64_t seed = 42,
    int num_kicks = 3,
    bool use_ils_kick = true,
    bool use_backbone_compaction = true,
    double time_budget_sec = 0.0,
    const ScalingParams& scaling = ScalingParams{}) {
    AlnsConfig base_cfg;
    base_cfg.scaling = scaling;
    base_cfg.iterations = alns_iters;
    base_cfg.seed = seed;
    base_cfg.time_budget_sec = time_budget_sec;
    std::vector<DagNode> best = run_value_dag_alns(puz, init_dag, base_cfg);

    std::vector<std::vector<DagNode>> basin_optima;
    basin_optima.push_back(best);
    std::mt19937_64 rng(seed ^ 0x94d049bb133111ebULL);

    const int eff_kicks = use_ils_kick ? num_kicks : 0;
    for (int k = 0; k < eff_kicks; ++k) {
        // 1. Unconditional Macro Top-Hub Eviction + Tabu-Banned Recreate (30-60% ruin)
        auto kicked = macro_tabu_eviction_kick(puz, best, rng, k);
        // 2. Local v22 7-Op ALNS descent from the kicked DAG (tabu ban lifted!)
        AlnsConfig kcfg;
        kcfg.iterations = std::max(600, alns_iters / 2);
        kcfg.seed = rng();
        auto descended = run_value_dag_alns(puz, kicked, kcfg);
        if (!descended.empty()) {
            basin_optima.push_back(descended);
            if (descended.size() < best.size()) best = descended;
        }
    }

    // 3. Merge old-basis and all new-basis optima via Union Hypergraph Marginal-Cost Set-Cover!
    if (basin_optima.size() >= 2) {
        auto hybrid = extract_union_hypergraph_dag(puz, basin_optima, 96, rng());
        if (!hybrid.empty()) {
            if (hybrid.size() < best.size()) best = hybrid;
            // Final local ALNS polish on the cross-basin hybrid
            AlnsConfig pcfg;
            pcfg.iterations = std::max(600, alns_iters / 2);
            pcfg.seed = rng();
            auto polished = run_value_dag_alns(puz, hybrid, pcfg);
            if (!polished.empty() && polished.size() < best.size()) best = std::move(polished);
        }
    }

    // 4. Post-process with Multi-Constant Backbone Compactor (packing-verified, strictly non-regressing)
    if (use_backbone_compaction) {
        auto comp = compact_small_constant_backbone(puz, best, rng(), scaling.backbone_thresholds);
        if (!comp.empty() && comp.size() < best.size() && allocate_registers_belady(puz, comp).has_value()) {
            best = std::move(comp);
        }
    }
    return best;
}

inline std::vector<std::vector<DagNode>> run_memetic_value_dag_alns(
    const Puzzle& puz,
    const std::vector<std::vector<DagNode>>& portfolio,
    int alns_iters,
    uint64_t seed = 42,
    size_t elite_k = 6,
    bool use_ils_kick = true,
    bool use_backbone_compaction = true,
    int ils_kicks = 2,
    double time_budget_sec = 0.0,
    const ScalingParams& scaling = ScalingParams{}) {
    if (portfolio.empty()) return {};
    std::vector<std::vector<DagNode>> elites;
    std::vector<std::unordered_set<u64>> elite_mids;

    auto try_insert_elite = [&](std::vector<DagNode> dag) {
        dag = global_peephole_collapse(puz, std::move(dag));
        if (dag.empty()) return;
        auto mid = intermediate_values(puz, dag);
        for (size_t i = 0; i < elites.size(); ++i) {
            if (jaccard_similarity(mid, elite_mids[i]) >= 0.86) {
                if (dag.size() < elites[i].size()) {
                    elites[i] = std::move(dag);
                    elite_mids[i] = std::move(mid);
                }
                return;
            }
        }
        elites.push_back(std::move(dag));
        elite_mids.push_back(std::move(mid));
    };

    // Generation 0: Diverse ALNS trajectories on top seeds
    size_t n_seeds = std::min<size_t>(std::max<size_t>(4, elite_k), portfolio.size());
    for (size_t i = 0; i < n_seeds; ++i) {
        AlnsConfig acfg;
        acfg.iterations = (i == 0) ? alns_iters : std::max(400, (alns_iters * 2) / 3);
        acfg.seed = seed ^ (0x9e3779b97f4a7c15ULL * (i + 1));
        acfg.scaling = scaling;
        acfg.time_budget_sec = time_budget_sec > 0.0 ? time_budget_sec * 0.25 : 0.0;
        try_insert_elite(run_value_dag_alns(puz, portfolio[i], acfg));
    }

    // Generations 1..2: Union Hypergraph Set-Cover Extraction + ALNS Re-Squeeze
    std::mt19937_64 rng(seed ^ 0xbf58476d1ce4e5b9ULL);
    for (int gen = 0; gen < 2 && elites.size() >= 2; ++gen) {
        std::sort(elites.begin(), elites.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
        elite_mids.clear();
        for (const auto& e : elites) elite_mids.push_back(intermediate_values(puz, e));
        if (elites.size() > elite_k) {
            elites.resize(elite_k);
            elite_mids.resize(elite_k);
        }

        // Extract from full elite union AND from top-3 union
        std::vector<std::vector<DagNode>> hybrids;
        hybrids.push_back(extract_union_hypergraph_dag(puz, elites, 96, rng()));
        if (elites.size() >= 3) {
            std::vector<std::vector<DagNode>> top3(elites.begin(), elites.begin() + 3);
            hybrids.push_back(extract_union_hypergraph_dag(puz, top3, 64, rng()));
        }
        // Pairwise union of #1 with a diverse elite
        if (elites.size() >= 2) {
            size_t pick = 1 + (rng() % (elites.size() - 1));
            std::vector<std::vector<DagNode>> pair_e = {elites[0], elites[pick]};
            hybrids.push_back(extract_union_hypergraph_dag(puz, pair_e, 64, rng()));
        }

        // Re-polish best hybrids with Value-DAG ALNS!
        for (size_t hi = 0; hi < hybrids.size(); ++hi) {
            try_insert_elite(hybrids[hi]);
            AlnsConfig acfg;
            acfg.iterations = std::max(400, alns_iters / 2);
            acfg.seed = rng();
            try_insert_elite(run_value_dag_alns(puz, hybrids[hi], acfg));
        }
    }

    std::sort(elites.begin(), elites.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    // v26: Stagnation-Triggered Macro Top-Hub Eviction + Tabu-Banned Recreate ILS Kicks on best elite!
    if (use_ils_kick && !elites.empty() && ils_kicks > 0) {
        for (int k = 0; k < ils_kicks; ++k) {
            auto kicked = macro_tabu_eviction_kick(puz, elites[0], rng, k);
            AlnsConfig kcfg;
            kcfg.iterations = std::max(600, alns_iters / 2);
            kcfg.seed = rng();
            try_insert_elite(run_value_dag_alns(puz, kicked, kcfg));
        }
        // Final Union Hypergraph Set-Cover across old-basis + kicked new-basis elites!
        std::sort(elites.begin(), elites.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
        if (elites.size() >= 2) {
            auto final_hyb = extract_union_hypergraph_dag(puz, elites, 96, rng());
            AlnsConfig fcfg;
            fcfg.iterations = std::max(600, alns_iters / 2);
            fcfg.seed = rng();
            try_insert_elite(final_hyb);
            try_insert_elite(run_value_dag_alns(puz, final_hyb, fcfg));
        }
    }
    std::sort(elites.begin(), elites.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    if (use_backbone_compaction) {
        // Append compacted candidates WITHOUT overwriting originals (protects 48-reg packability!)
        size_t n_comp = std::min<size_t>(3, elites.size());
        std::vector<std::vector<DagNode>> compacted_extras;
        for (size_t i = 0; i < n_comp; ++i) {
            auto comp = compact_small_constant_backbone(puz, elites[i], seed ^ (0x12345ULL + i), scaling.backbone_thresholds);
            if (!comp.empty() && comp.size() < elites[i].size()) {
                compacted_extras.push_back(std::move(comp));
            }
        }
        for (auto& c : compacted_extras) elites.push_back(std::move(c));
    }
    std::sort(elites.begin(), elites.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    return elites;
}

} // namespace tumbleweed
