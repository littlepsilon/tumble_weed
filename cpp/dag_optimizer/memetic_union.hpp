#pragma once

#include "optimizer_core.hpp"

#include <algorithm>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

// ============================================================================
// v21: Memetic Elite-Pool Union Hypergraph + Randomized Marginal-Cost Set-Cover Extraction
// ============================================================================
inline std::vector<DagNode> extract_union_hypergraph_dag(
    const Puzzle& puz,
    const std::vector<std::vector<DagNode>>& parents,
    int restarts = 96,
    uint64_t seed = 1337) {
    if (parents.empty()) return {};
    std::vector<DagNode> best = parents.front();
    for (const auto& p : parents) {
        if (!p.empty() && p.size() < best.size()) best = p;
    }

    // Build Union Hypergraph U: map value -> unique candidate derivations (op, va, vb)
    std::unordered_map<u64, std::vector<OneOpRecipe>> derivs;
    derivs.reserve(512);
    for (const auto& dag : parents) {
        for (const auto& vi : dag) {
            auto& vec = derivs[vi.out];
            bool dup = false;
            for (const auto& d : vec) {
                if (d.op == vi.op && d.a == vi.va && d.b == vi.vb) { dup = true; break; }
            }
            if (!dup) vec.push_back({vi.op, vi.va, vi.vb});
        }
    }

    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::vector<u64> targets;
    for (u64 t : puz.targets) {
        if (!start_set.count(t)) targets.push_back(t);
    }
    if (targets.empty()) return best;

    // Collect all nodes in U for fast Bellman-Ford-style min-cost relaxation
    std::vector<u64> all_nodes;
    all_nodes.reserve(derivs.size());
    for (const auto& kv : derivs) all_nodes.push_back(kv.first);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> jitter(0.0, 0.45);

    auto relax_costs = [&](const std::unordered_set<u64>& built, std::unordered_map<u64, double>& cost) {
        cost.clear();
        cost.reserve(all_nodes.size() * 2 + 16);
        constexpr double INF = 1e9;
        for (u64 v : all_nodes) cost[v] = built.count(v) ? 0.0 : INF;
        for (u64 s : puz.starts) cost[s] = 0.0;
        for (u64 b : built) cost[b] = 0.0;

        for (int pass = 0; pass < 14; ++pass) {
            bool changed = false;
            for (u64 v : all_nodes) {
                if (cost[v] == 0.0) continue;
                double best_c = cost[v];
                for (const auto& d : derivs[v]) {
                    auto ita = cost.find(d.a);
                    auto itb = cost.find(d.b);
                    if (ita == cost.end() || itb == cost.end()) continue;
                    double c = 1.0 + ita->second + (d.a == d.b ? 0.0 : itb->second);
                    if (c < best_c - 1e-9) {
                        best_c = c;
                        changed = true;
                    }
                }
                cost[v] = best_c;
            }
            if (!changed) break;
        }
    };

    for (int r = 0; r < restarts; ++r) {
        std::unordered_set<u64> built(puz.starts.begin(), puz.starts.end());
        std::vector<DagNode> out_dag;
        out_dag.reserve(best.size() + 16);

        std::unordered_map<u64, double> cost;
        relax_costs(built, cost);

        // Choose target extraction ordering
        std::vector<u64> order = targets;
        if (r == 0) {
            std::sort(order.begin(), order.end(), [&](u64 x, u64 y) { return cost[x] < cost[y]; });
        } else if (r == 1) {
            std::sort(order.begin(), order.end(), [&](u64 x, u64 y) { return cost[x] > cost[y]; });
        } else {
            std::shuffle(order.begin(), order.end(), rng);
        }

        // Exact marginal-cost recursive extraction with cycle guard
        std::unordered_set<u64> visiting;
        std::function<bool(u64)> extract = [&](u64 v) -> bool {
            if (built.count(v)) return true;
            if (visiting.count(v)) return false;
            auto it = derivs.find(v);
            if (it == derivs.end() || it->second.empty()) return false;

            visiting.insert(v);
            // Rank derivations by relaxed marginal cost + randomized tie-breaking
            struct CandD { double sc; const OneOpRecipe* d; };
            std::vector<CandD> cands;
            cands.reserve(it->second.size());
            for (const auto& d : it->second) {
                if (visiting.count(d.a) || visiting.count(d.b)) continue;
                auto ita = cost.find(d.a);
                auto itb = cost.find(d.b);
                double ca = (ita != cost.end()) ? ita->second : 1e8;
                double cb = (itb != cost.end()) ? itb->second : 1e8;
                if (ca >= 1e8 || cb >= 1e8) continue;
                double sc = 1.0 + ca + (d.a == d.b ? 0.0 : cb) + (r >= 2 ? jitter(rng) : 0.0);
                cands.push_back({sc, &d});
            }
            std::sort(cands.begin(), cands.end(), [](const CandD& x, const CandD& y) { return x.sc < y.sc; });

            for (const auto& cd : cands) {
                size_t snap_dag = out_dag.size();
                if (extract(cd.d->a) && extract(cd.d->b)) {
                    auto chk = eval_op(cd.d->op, cd.d->a, cd.d->b, puz.limit);
                    if (chk && *chk == v) {
                        out_dag.push_back({cd.d->op, cd.d->a, cd.d->b, v});
                        built.insert(v);
                        cost[v] = 0.0;
                        visiting.erase(v);
                        return true;
                    }
                }
                // Rollback partial failed branch if needed (note: built nodes added remain valid!)
                (void)snap_dag;
            }
            visiting.erase(v);
            return false;
        };

        bool ok = true;
        for (size_t ti = 0; ti < order.size(); ++ti) {
            if (!extract(order[ti])) { ok = false; break; }
            // Periodically re-relax costs so newly extracted shared hubs become 0-cost!
            if ((ti + 1) % 4 == 0 && ti + 1 < order.size()) {
                relax_costs(built, cost);
            }
        }
        if (ok) {
            out_dag = global_peephole_collapse(puz, std::move(out_dag));
            std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
            for (const auto& vi : out_dag) cov.insert(vi.out);
            bool all_cov = true;
            for (u64 tv : targets) if (!cov.count(tv)) { all_cov = false; break; }
            if (all_cov && out_dag.size() < best.size()) {
                best = std::move(out_dag);
            }
        }
    }
    return best;
}

} // namespace tumbleweed
