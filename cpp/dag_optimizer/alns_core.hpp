#pragma once

#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"

namespace tumbleweed {

enum class AlnsOperator : int {
    UniformRandomTargetRuin = 0,
    MarginalCostBiasedRuin = 1,
    MagnitudeClusterRuin = 2,
    SharedHubClusterRuin = 3,
    SmallIntermediateRebridge = 4,
    AnyIntermediateRebridge = 5,
    MultiOutputSubdagContract = 6,
    Count = 7
};

inline size_t alns_op_index(AlnsOperator op) {
    return static_cast<size_t>(op);
}

namespace alns_ops {

// Unified Simulated Annealing acceptance + elite tracking + ALNS reward helper.
inline double accept_sa_candidate(
    std::vector<DagNode>& cur_dag,
    std::vector<DagNode>& best_dag,
    std::vector<DagNode>&& cand,
    double temp,
    int& no_improve,
    std::mt19937_64& rng) {
    const int delta = static_cast<int>(cand.size()) - static_cast<int>(cur_dag.size());
    bool accept = (delta <= 0) ||
        (std::uniform_real_distribution<double>(0.0, 1.0)(rng) <
         std::exp(-static_cast<double>(delta) / std::max(1e-6, temp)));
    if (!accept) {
        ++no_improve;
        return 0.0;
    }
    cur_dag = std::move(cand);
    if (cur_dag.size() < best_dag.size()) {
        best_dag = cur_dag;
        no_improve = 0;
        return 8.0;
    }
    if (delta < 0) {
        no_improve = 0;
        return 4.0;
    }
    ++no_improve;
    return 0.8;
}

// Op 6: Multi-Output Connected Sub-DAG Contraction.
// Returns true if the operator was applicable (even if rejected), false to fall back.
inline bool try_multi_output_subdag_contract(
    const Puzzle& puz,
    const std::vector<u64>& targets,
    const AlnsConfig& cfg,
    std::vector<DagNode>& cur_dag,
    std::vector<DagNode>& best_dag,
    SimdFrontierMap& f1,
    SimdFrontierMap& f2,
    double temp,
    int& no_improve,
    double& out_reward,
    std::mt19937_64& rng) {
            size_t seed_i = rng() % cur_dag.size();
            int sub_lim = 3 + static_cast<int>(rng() % 3); // 3..5 ops
            std::unordered_set<size_t> S_idx;
            S_idx.insert(seed_i);
            std::unordered_set<u64> S_vals;
            S_vals.insert(cur_dag[seed_i].out);
            // Grow connected component by grabbing direct parents/children in cur_dag
            for (int grow = 0; grow < sub_lim - 1; ++grow) {
                std::vector<size_t> nbrs;
                for (size_t i = 0; i < cur_dag.size(); ++i) {
                    if (S_idx.count(i)) continue;
                    bool is_child = S_vals.count(cur_dag[i].va) || S_vals.count(cur_dag[i].vb);
                    bool is_parent = false;
                    for (size_t si : S_idx) {
                        if (cur_dag[si].va == cur_dag[i].out || cur_dag[si].vb == cur_dag[i].out) {
                            is_parent = true; break;
                        }
                    }
                    if (is_child || is_parent) nbrs.push_back(i);
                }
                if (nbrs.empty()) break;
                size_t pick = nbrs[rng() % nbrs.size()];
                S_idx.insert(pick);
                S_vals.insert(cur_dag[pick].out);
            }
            // Forward taint descendants of S (including S)
            std::unordered_set<u64> desc = S_vals;
            for (const auto& vi : cur_dag) {
                if (desc.count(vi.va) || desc.count(vi.vb)) desc.insert(vi.out);
            }
            std::vector<DagNode> non_desc, tail_desc;
            non_desc.reserve(cur_dag.size());
            tail_desc.reserve(cur_dag.size());
            for (const auto& vi : cur_dag) {
                if (!desc.count(vi.out)) non_desc.push_back(vi);
                else if (!S_vals.count(vi.out)) tail_desc.push_back(vi);
            }
            // Required outputs Y_out from S: nodes in S that are targets or read by tail_desc
            std::unordered_set<u64> tset(targets.begin(), targets.end());
            std::unordered_set<u64> y_need;
            for (u64 sv : S_vals) if (tset.count(sv)) y_need.insert(sv);
            for (const auto& vi : tail_desc) {
                if (S_vals.count(vi.va)) y_need.insert(vi.va);
                if (S_vals.count(vi.vb)) y_need.insert(vi.vb);
            }
            std::vector<u64> Y_out;
            for (const auto& vi : cur_dag) if (y_need.count(vi.out)) Y_out.push_back(vi.out);

            if (!Y_out.empty() && Y_out.size() <= 4) {
                std::unordered_set<u64> keep_outside;
                for (u64 tv : targets) if (!desc.count(tv)) keep_outside.insert(tv);
                for (const auto& vi : tail_desc) {
                    if (!desc.count(vi.va)) keep_outside.insert(vi.va);
                    if (!desc.count(vi.vb)) keep_outside.insert(vi.vb);
                }
                std::vector<DagNode> base_cand = alns_detail::prune_dag_to_subset(puz, non_desc, keep_outside);
                std::vector<u64> base_avail = puz.starts;
                std::unordered_set<u64> base_avail_set(puz.starts.begin(), puz.starts.end());
                for (const auto& vi : base_cand) {
                    if (base_avail_set.insert(vi.out).second) base_avail.push_back(vi.out);
                }
                alns_detail::build_one_op_frontier(puz, base_avail, base_avail_set, f1, rng, cfg.scaling.f1_core_cap);
                alns_detail::build_two_op_frontier(puz, base_avail, base_avail_set, f1, f2, rng, cfg.scaling.f2_small_core_cap, cfg.scaling.f2_f1_vals_cap);

                // Try up to 4 permutations of Y_out to find the shortest multi-output contraction!
                std::vector<DagNode> best_sub;
                size_t best_sub_sz = std::numeric_limits<size_t>::max();
                int perms = (Y_out.size() <= 2) ? 2 : 4;
                for (int pm = 0; pm < perms; ++pm) {
                    std::vector<u64> y_ord = Y_out;
                    if (pm > 0) std::shuffle(y_ord.begin(), y_ord.end(), rng);
                    auto cand = base_cand;
                    auto avail = base_avail;
                    auto avail_set = base_avail_set;
                    bool ok = true;
                    for (u64 yv : y_ord) {
                        if (avail_set.count(yv)) continue;
                        if (!alns_detail::synthesize_single_target_randomized(puz, yv, cand, avail, avail_set, f1, rng, &f2)) {
                            ok = false; break;
                        }
                    }
                    if (ok && cand.size() < best_sub_sz) {
                        best_sub_sz = cand.size();
                        best_sub = std::move(cand);
                    }
                }
                if (!best_sub.empty()) {
                    std::unordered_set<u64> bset(puz.starts.begin(), puz.starts.end());
                    for (const auto& vi : best_sub) bset.insert(vi.out);
                    for (const auto& vi : tail_desc) {
                        if (!bset.count(vi.out)) { best_sub.push_back(vi); bset.insert(vi.out); }
                    }
                    best_sub = global_peephole_collapse(puz, std::move(best_sub));
                    std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
                    for (const auto& vi : best_sub) cov.insert(vi.out);
                    bool all_cov = true;
                    for (u64 tv : targets) if (!cov.count(tv)) { all_cov = false; break; }
                    if (all_cov) {
                        out_reward = accept_sa_candidate(cur_dag, best_dag, std::move(best_sub), temp, no_improve, rng);
                    } else {
                        ++no_improve;
                    }
                } else {
                    ++no_improve;
                }
                return true;
            }
            return false;
}

// Op 4 & Op 5: Intermediate-Node Direct Re-Bridging.
// Returns true if an intermediate node was available, false to fall back to target ruin.
inline bool try_intermediate_node_rebridge(
    const Puzzle& puz,
    const std::unordered_set<u64>& start_set,
    const std::vector<u64>& targets,
    const AlnsConfig& cfg,
    AlnsOperator op,
    int iter,
    std::vector<DagNode>& cur_dag,
    std::vector<DagNode>& best_dag,
    SimdFrontierMap& f1,
    SimdFrontierMap& f2,
    double temp,
    int& no_improve,
    double& out_reward,
    std::mt19937_64& rng) {
    out_reward = 0.0;
            std::unordered_set<u64> tset(targets.begin(), targets.end());
            std::vector<size_t> inter_idxs;
            std::vector<size_t> small_inter_idxs;
            inter_idxs.reserve(cur_dag.size());
            for (size_t i = 0; i < cur_dag.size(); ++i) {
                if (!tset.count(cur_dag[i].out)) {
                    inter_idxs.push_back(i);
                    if (cur_dag[i].out <= 1000000ULL) small_inter_idxs.push_back(i);
                }
            }
            if (!inter_idxs.empty()) {
                std::unordered_set<u64> H_set;
                std::vector<u64> H_vec;
                if (op == AlnsOperator::SmallIntermediateRebridge) {
                    // Single intermediate node (60% biased toward small/medium constants <= 1e6)
                    size_t idx = (!small_inter_idxs.empty() && (rng() % 10 < 6))
                                     ? small_inter_idxs[rng() % small_inter_idxs.size()]
                                     : inter_idxs[rng() % inter_idxs.size()];
                    H_set.insert(cur_dag[idx].out);
                    H_vec.push_back(cur_dag[idx].out);
                } else {
                    // Multi-intermediate (2..3 nodes: either parent+child pair or small constant cluster)
                    int cnt = 2 + static_cast<int>(rng() % 2);
                    const auto& pool_idx = (!small_inter_idxs.empty() && (rng() % 10 < 7)) ? small_inter_idxs : inter_idxs;
                    size_t first_i = pool_idx[rng() % pool_idx.size()];
                    H_set.insert(cur_dag[first_i].out);
                    // Optionally include a direct non-target parent of first_i for chain collapse!
                    if (rng() & 1) {
                        u64 pa = cur_dag[first_i].va;
                        u64 pb = cur_dag[first_i].vb;
                        if (!start_set.count(pa) && !tset.count(pa)) H_set.insert(pa);
                        else if (!start_set.count(pb) && !tset.count(pb)) H_set.insert(pb);
                    }
                    for (int tries = 0; tries < 8 && static_cast<int>(H_set.size()) < cnt; ++tries) {
                        size_t idx = pool_idx[rng() % pool_idx.size()];
                        H_set.insert(cur_dag[idx].out);
                    }
                    // Preserve original topological order of H
                    for (const auto& vi : cur_dag) {
                        if (H_set.count(vi.out)) H_vec.push_back(vi.out);
                    }
                }

                // Forward taint: mark all descendants of H (including H itself)
                std::unordered_set<u64> desc = H_set;
                for (const auto& vi : cur_dag) {
                    if (desc.count(vi.va) || desc.count(vi.vb)) desc.insert(vi.out);
                }
                // Split cur_dag into non_desc and tail_desc (desc \ H)
                std::vector<DagNode> non_desc;
                std::vector<DagNode> tail_desc;
                non_desc.reserve(cur_dag.size());
                tail_desc.reserve(cur_dag.size());
                for (const auto& vi : cur_dag) {
                    if (!desc.count(vi.out)) non_desc.push_back(vi);
                    else if (!H_set.count(vi.out)) tail_desc.push_back(vi);
                }
                // Values in non_desc that MUST survive: targets not in desc + operands of tail_desc not in desc
                std::unordered_set<u64> keep_outside;
                for (u64 tv : targets) {
                    if (!desc.count(tv)) keep_outside.insert(tv);
                }
                for (const auto& vi : tail_desc) {
                    if (!desc.count(vi.va)) keep_outside.insert(vi.va);
                    if (!desc.count(vi.vb)) keep_outside.insert(vi.vb);
                }
                std::vector<DagNode> cand = alns_detail::prune_dag_to_subset(puz, non_desc, keep_outside);

                // Build safe acyclic avail pool + F1 forward frontier
                std::vector<u64> avail = puz.starts;
                std::unordered_set<u64> avail_set(puz.starts.begin(), puz.starts.end());
                avail.reserve(puz.starts.size() + cand.size() + 32);
                for (const auto& vi : cand) {
                    if (avail_set.insert(vi.out).second) avail.push_back(vi.out);
                }
                alns_detail::build_one_op_frontier(puz, avail, avail_set, f1, rng, cfg.scaling.f1_core_cap);
                const SimdFrontierMap* f2_ptr = nullptr;
                if ((iter & 1) == 0) {
                    alns_detail::build_two_op_frontier(puz, avail, avail_set, f1, f2, rng, cfg.scaling.f2_small_core_cap, cfg.scaling.f2_f1_vals_cap);
                    f2_ptr = &f2;
                }

                // Re-bridge each h in H directly from avail_safe!
                bool ok = true;
                for (u64 hv : H_vec) {
                    if (avail_set.count(hv)) continue;
                    if (!alns_detail::synthesize_single_target_randomized(puz, hv, cand, avail, avail_set, f1, rng, f2_ptr)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    for (const auto& vi : tail_desc) {
                        if (!avail_set.count(vi.out)) {
                            cand.push_back(vi);
                            avail_set.insert(vi.out);
                        }
                    }
                    cand = global_peephole_collapse(puz, std::move(cand));
                    std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
                    for (const auto& vi : cand) cov.insert(vi.out);
                    bool all_cov = true;
                    for (u64 tv : targets) if (!cov.count(tv)) { all_cov = false; break; }
                    if (all_cov) {
                        out_reward = accept_sa_candidate(cur_dag, best_dag, std::move(cand), temp, no_improve, rng);
                    } else {
                        ++no_improve;
                    }
                } else {
                    ++no_improve;
                }
                return true;
            }
            return false;
}

// Op 0..3: Select subset of targets to destroy and re-synthesize.
inline void select_ruin_targets(
    const std::vector<DagNode>& cur_dag,
    const std::vector<u64>& targets,
    const std::vector<u64>& sorted_targets,
    const std::vector<int>& marg_costs,
    AlnsOperator op,
    int k,
    int k_max,
    std::vector<u64>& removed,
    std::unordered_set<u64>& removed_set,
    std::mt19937_64& rng) {
        if (op == AlnsOperator::UniformRandomTargetRuin) {
            // Op 0: Uniform random 1..k
            std::vector<size_t> idxs(targets.size());
            std::iota(idxs.begin(), idxs.end(), 0);
            for (int j = 0; j < k; ++j) {
                size_t pick = j + (rng() % (idxs.size() - j));
                std::swap(idxs[j], idxs[pick]);
                u64 tv = targets[idxs[j]];
                removed.push_back(tv);
                removed_set.insert(tv);
            }
        } else if (op == AlnsOperator::MarginalCostBiasedRuin) {
            // Op 1: Marginal-cost biased (expensive targets)
            std::vector<double> tw(targets.size());
            for (size_t i = 0; i < targets.size(); ++i) {
                double c = static_cast<double>(marg_costs[i]);
                tw[i] = c * c;
            }
            for (int j = 0; j < k; ++j) {
                double s = 0.0;
                for (size_t i = 0; i < targets.size(); ++i) if (!removed_set.count(targets[i])) s += tw[i];
                if (s <= 0.0) break;
                double u = std::uniform_real_distribution<double>(0.0, s)(rng);
                double a = 0.0;
                for (size_t i = 0; i < targets.size(); ++i) {
                    if (removed_set.count(targets[i])) continue;
                    a += tw[i];
                    if (u <= a) {
                        removed.push_back(targets[i]);
                        removed_set.insert(targets[i]);
                        break;
                    }
                }
            }
        } else if (op == AlnsOperator::MagnitudeClusterRuin) {
            // Op 2: Magnitude-proximity cluster
            size_t pos = rng() % sorted_targets.size();
            int lo = static_cast<int>(pos);
            int hi = static_cast<int>(pos);
            removed.push_back(sorted_targets[pos]);
            removed_set.insert(sorted_targets[pos]);
            while (static_cast<int>(removed.size()) < k) {
                bool can_lo = lo > 0;
                bool can_hi = hi + 1 < static_cast<int>(sorted_targets.size());
                if (!can_lo && !can_hi) break;
                if (can_lo && (!can_hi || (rng() & 1))) {
                    --lo;
                    removed.push_back(sorted_targets[lo]);
                    removed_set.insert(sorted_targets[lo]);
                } else {
                    ++hi;
                    removed.push_back(sorted_targets[hi]);
                    removed_set.insert(sorted_targets[hi]);
                }
            }
        } else {
            // Op 3: Shared-hub / intermediate-node dependent target cluster
            std::unordered_set<u64> tset(targets.begin(), targets.end());
            std::vector<u64> hubs;
            for (const auto& vi : cur_dag) {
                if (!tset.count(vi.out)) hubs.push_back(vi.out);
            }
            if (!hubs.empty()) {
                u64 hub = hubs[rng() % hubs.size()];
                // Forward taint from `hub`
                std::unordered_set<u64> tainted;
                tainted.insert(hub);
                for (const auto& vi : cur_dag) {
                    if (tainted.count(vi.va) || tainted.count(vi.vb)) tainted.insert(vi.out);
                }
                for (u64 tv : targets) {
                    if (tainted.count(tv)) {
                        removed.push_back(tv);
                        removed_set.insert(tv);
                    }
                }
                if (static_cast<int>(removed.size()) > k_max + 2) {
                    std::shuffle(removed.begin(), removed.end(), rng);
                    removed.resize(static_cast<size_t>(k_max + 2));
                    removed_set.clear();
                    for (u64 tv : removed) removed_set.insert(tv);
                }
            }
            if (removed.empty()) {
                u64 tv = targets[rng() % targets.size()];
                removed.push_back(tv);
                removed_set.insert(tv);
            }
        }

}

} // namespace alns_ops

// Pure Value-DAG Adaptive Large Neighborhood Search (ALNS) with Simulated Annealing
inline std::vector<DagNode> run_value_dag_alns(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    const AlnsConfig& cfg) {
    if (init_dag.empty()) return init_dag;

    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::vector<u64> targets;
    for (u64 t : puz.targets) {
        if (!start_set.count(t)) targets.push_back(t);
    }
    if (targets.empty()) return init_dag;

    std::mt19937_64 rng(cfg.seed);
    std::vector<DagNode> cur_dag = global_peephole_collapse(puz, init_dag);
    std::vector<DagNode> best_dag = cur_dag;

    // Reuse per-worker scratchpad frontier maps (eliminates repeated 2MB+ heap allocs)
    auto& pad = thread_scratchpad();
    auto& f1 = pad.f1;
    auto& f2 = pad.f2;

    std::array<double, static_cast<size_t>(AlnsOperator::Count)> weights = {1.0, 1.2, 1.0, 1.0, 1.6, 1.4, 1.5};
    std::vector<int> marg_costs = alns_detail::compute_target_marginal_costs(puz, cur_dag, targets);

    double temp = cfg.temp_start;
    const double cool = std::pow(cfg.temp_end / cfg.temp_start, 1.0 / std::max(1, cfg.iterations));
    int no_improve = 0;

    std::vector<u64> sorted_targets = targets;
    std::sort(sorted_targets.begin(), sorted_targets.end());

    const auto alns_t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < cfg.iterations; ++iter) {
        if (cfg.time_budget_sec > 0.0 && (iter & 15) == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - alns_t0).count();
            if (el >= cfg.time_budget_sec) break;
        }
        if (iter % 16 == 0) {
            marg_costs = alns_detail::compute_target_marginal_costs(puz, cur_dag, targets);
        }

        // Roulette-wheel select ALNS operator
        double wsum = 0.0;
        for (double w : weights) wsum += w;
        double r_pick = std::uniform_real_distribution<double>(0.0, wsum)(rng);
        AlnsOperator op = AlnsOperator::UniformRandomTargetRuin;
        double acc = 0.0;
        for (int i = 0; i < static_cast<int>(AlnsOperator::Count); ++i) {
            acc += weights[static_cast<size_t>(i)];
            if (r_pick <= acc) { op = static_cast<AlnsOperator>(i); break; }
        }

        double reward = 0.0;
        bool handled = false;
        if (op == AlnsOperator::MultiOutputSubdagContract && cur_dag.size() >= 6) {
            handled = alns_ops::try_multi_output_subdag_contract(
                puz, targets, cfg, cur_dag, best_dag, f1, f2, temp, no_improve, reward, rng);
            if (!handled) op = AlnsOperator::SmallIntermediateRebridge;
        }
        if (!handled && (op == AlnsOperator::SmallIntermediateRebridge || op == AlnsOperator::AnyIntermediateRebridge)) {
            handled = alns_ops::try_intermediate_node_rebridge(
                puz, start_set, targets, cfg, op, iter, cur_dag, best_dag, f1, f2, temp, no_improve, reward, rng);
            if (!handled) op = AlnsOperator::UniformRandomTargetRuin;
        }

        if (!handled) {
            const int k_max = std::min<int>(cfg.max_destroy_k, static_cast<int>(targets.size()));
            const int k = 1 + static_cast<int>(rng() % std::max(1, k_max));
            std::vector<u64> removed;
            std::unordered_set<u64> removed_set;
            alns_ops::select_ruin_targets(
                cur_dag, targets, sorted_targets, marg_costs, op, k, k_max, removed, removed_set, rng);

            std::unordered_set<u64> keep_targets;
            keep_targets.reserve(targets.size());
            for (u64 tv : targets) {
                if (!removed_set.count(tv)) keep_targets.insert(tv);
            }
            std::vector<DagNode> cand = alns_detail::prune_dag_to_subset(puz, cur_dag, keep_targets);

            std::vector<u64> avail = puz.starts;
            std::unordered_set<u64> avail_set(puz.starts.begin(), puz.starts.end());
            avail.reserve(puz.starts.size() + cand.size() + 32);
            for (const auto& vi : cand) {
                if (avail_set.insert(vi.out).second) avail.push_back(vi.out);
            }
            alns_detail::build_one_op_frontier(puz, avail, avail_set, f1, rng, cfg.scaling.f1_core_cap);
            const SimdFrontierMap* f2_ptr = nullptr;
            if ((iter & 1) == 0) {
                alns_detail::build_two_op_frontier(
                    puz, avail, avail_set, f1, f2, rng,
                    cfg.scaling.f2_small_core_cap, cfg.scaling.f2_f1_vals_cap);
                f2_ptr = &f2;
            }

            const int ord_mode = static_cast<int>(rng() % 3);
            if (ord_mode == 0) std::shuffle(removed.begin(), removed.end(), rng);
            else if (ord_mode == 1) std::sort(removed.begin(), removed.end());
            else std::sort(removed.begin(), removed.end(), std::greater<u64>());

            bool ok = true;
            for (u64 tv : removed) {
                if (avail_set.count(tv)) continue;
                if (!alns_detail::synthesize_single_target_randomized(puz, tv, cand, avail, avail_set, f1, rng, f2_ptr)) {
                    ok = false;
                    break;
                }
            }

            if (ok) {
                cand = global_peephole_collapse(puz, std::move(cand));
                std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
                for (const auto& vi : cand) cov.insert(vi.out);
                bool all_cov = true;
                for (u64 tv : targets) if (!cov.count(tv)) { all_cov = false; break; }
                if (all_cov) {
                    reward = alns_ops::accept_sa_candidate(cur_dag, best_dag, std::move(cand), temp, no_improve, rng);
                } else {
                    ++no_improve;
                }
            } else {
                ++no_improve;
            }
        }

        weights[alns_op_index(op)] = std::max(0.15, 0.88 * weights[alns_op_index(op)] + 0.12 * reward);
        temp = std::max(cfg.temp_end, temp * cool);
        if (no_improve >= cfg.reheat_patience) {
            cur_dag = best_dag;
            temp = cfg.temp_start * 0.75;
            no_improve = 0;
        }
    }

    return best_dag;
}

} // namespace tumbleweed
