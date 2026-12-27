#pragma once
// include/elf/deep_horner_peel.hpp
// Deep Recursive Meet-in-the-Middle Horner / Euclidean / Near-Diff Peel Oracle (v30)
//
// Designed specifically to break tight warm-start solutions (like submission1.txt)
// where single-target exclusive cones are 4..7 ops deep and require 2..3 chained
// multiplications/additions (Horner peels) over the surviving pool K0 + K1.

#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"
#include "oracle_rewriter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

// Fast larger L2/L3-resident K1Pool (131072 slots = ~2.5MB) covering ALL K0 x K0 ops
struct DeepK1Pool {
    L2OracleHT ht;
    std::vector<DagNode> k1_recipes;
    std::vector<std::pair<u64, uint8_t>> sorted_vals; // (val, cost 0 or 1) sorted ascending for O(M) two-pointer A*B~T scan!

    void build(const std::vector<u64>& K, u64 L, int max_k1_nodes = 85000) {
        ht.init(17); // 131072 slots
        k1_recipes.clear();
        k1_recipes.reserve(std::min(max_k1_nodes, 90000));

        for (u64 v : K) ht.insert(v, 0, 0xFFFFFFFFU);

        int n = (int)K.size();
        auto try_add = [&](Op op, u64 a, u64 b, u64 r) {
            if (r == 0 || r > L) return;
            if ((int)k1_recipes.size() >= max_k1_nodes) return;
            if (ht.find(r) != nullptr) return;
            uint32_t id = (uint32_t)k1_recipes.size();
            if (ht.insert(r, 1, id)) {
                k1_recipes.push_back(DagNode{op, a, b, r});
            }
        };

        // Pass 1: Add & Sub (prefer non-mul, Pillar (a))
        int lim_a = std::min(n, 260);
        for (int i = 0; i < lim_a && (int)k1_recipes.size() < max_k1_nodes; ++i) {
            u64 a = K[i];
            if (a <= L / 2) try_add(Op::Add, a, a, a + a);
            for (int j = i + 1; j < lim_a; ++j) {
                u64 b = K[j];
                if (a <= L - b) try_add(Op::Add, a, b, a + b);
                if (a > b) try_add(Op::Sub, a, b, a - b);
                else if (b > a) try_add(Op::Sub, b, a, b - a);
            }
        }
        // Pass 2: Mul & exact Div
        int lim_m = std::min(n, 240);
        for (int i = 0; i < lim_m && (int)k1_recipes.size() < max_k1_nodes; ++i) {
            u64 a = K[i];
            if (a > 1 && a <= L / a) try_add(Op::Mul, a, a, a * a);
            for (int j = i + 1; j < lim_m; ++j) {
                u64 b = K[j];
                if (a > 1 && b > 1 && a <= L / b) try_add(Op::Mul, a, b, a * b);
                if (b > 1 && a >= b && a % b == 0) try_add(Op::Div, a, b, a / b);
                if (a > 1 && b >= a && b % a == 0) try_add(Op::Div, b, a, b / a);
            }
        }
        // Build sorted_vals for O(M) Two-Pointer A*B ~ T product-contour scan!
        sorted_vals.clear();
        sorted_vals.reserve(K.size() + k1_recipes.size());
        for (u64 v : K) if (v >= 2) sorted_vals.push_back({v, 0});
        for (const auto& r : k1_recipes) if (r.out >= 2) sorted_vals.push_back({r.out, 1});
        std::sort(sorted_vals.begin(), sorted_vals.end());
    }

    inline int cost_of(u64 v) const noexcept {
        const auto* s = ht.find(v);
        return s ? int(s->cost) : -1;
    }

    inline void emit(u64 v, std::vector<DagNode>& out) const {
        const auto* s = ht.find(v);
        if (!s || s->cost == 0) return;
        out.push_back(k1_recipes[s->rec]);
    }
};

// Recursive Deep Meet-in-the-Middle Horner & Euclidean Peel Solver
// Synthesizes `val` in <= `budget` ops from `K0` + `pool` (K1).
// Guarantees every emitted DagNode's inputs are either in K0 or produced by an earlier emitted node.
struct DeepHornerOracle {
    const std::vector<u64>& K0;
    const DeepK1Pool& pool;
    u64 L;
    int node_visits = 0;
    int visit_limit = 600;

    // Fast Cost <= 2 exact check:
    //   0 ops: val in K0
    //   1 op:  val in K1
    //   2 ops: val = x (+|-|*|/) y  (x in K0, y in K1)
    bool solve_le2(u64 val, int budget, std::vector<DagNode>& out) {
        if (val == 0 || val > L || budget < 0) return false;
        int c = pool.cost_of(val);
        if (c == 0) { out.clear(); return true; }
        if (c == 1 && budget >= 1) {
            out.clear();
            pool.emit(val, out);
            return true;
        }
        if (budget < 2) return false;

        // Cost 2: val = x op y, x in K0, y in K1 (prefer non-mul!)
        bool found = false;
        int best_mul = 99;
        std::vector<DagNode> best;

        auto try_cand = [&](Op op, u64 a, u64 b, u64 y_in_k1) {
            int mc = (op == Op::Mul ? 1 : 0);
            const auto* sy = pool.ht.find(y_in_k1);
            if (sy && sy->cost == 1 && pool.k1_recipes[sy->rec].op == Op::Mul) mc++;
            if (found && mc >= best_mul) return;
            best.clear();
            pool.emit(y_in_k1, best);
            best.push_back(DagNode{op, a, b, val});
            best_mul = mc;
            found = true;
        };

        for (u64 x : K0) {
            if (val > x) {
                u64 y = val - x;
                if (pool.cost_of(y) == 1) { try_cand(Op::Add, x, y, y); if (best_mul == 0) break; }
            }
            if (x > val) {
                u64 y = x - val;
                if (pool.cost_of(y) == 1) { try_cand(Op::Sub, x, y, y); if (best_mul == 0) break; }
            }
            if (x <= L - val) {
                u64 y = val + x;
                if (pool.cost_of(y) == 1) { try_cand(Op::Sub, y, x, y); if (best_mul == 0) break; }
            }
            if (x > 1 && val % x == 0) {
                u64 y = val / x;
                if (pool.cost_of(y) == 1) try_cand(Op::Mul, x, y, y);
            }
            if (x > 1 && val <= L / x) {
                u64 y = val * x;
                if (pool.cost_of(y) == 1) try_cand(Op::Div, y, x, y);
            }
        }
        if (found) { out = std::move(best); return true; }
        return false;
    }

    // Main recursive search up to `budget` (typically 3..6)
    bool solve(u64 val, int budget, std::vector<DagNode>& out) {
        if (val == 0 || val > L || budget < 0) return false;
        if (solve_le2(val, budget, out)) return true;
        if (budget <= 2 || node_visits >= visit_limit) return false;
        node_visits++;

        int best_cost = budget + 1;
        std::vector<DagNode> best_ops;

        auto record = [&](std::vector<DagNode>& cand) {
            // Deduplicate against K0 and prior emitted ops
            std::vector<DagNode> clean;
            clean.reserve(cand.size());
            for (const auto& nd : cand) {
                if (pool.cost_of(nd.out) == 0) continue;
                bool dup = false;
                for (const auto& p : clean) if (p.out == nd.out) { dup = true; break; }
                if (!dup) clean.push_back(nd);
            }
            if ((int)clean.size() < best_cost) {
                best_cost = (int)clean.size();
                best_ops = std::move(clean);
            }
        };

        std::vector<DagNode> sub;

        // Branch 0 (BREAKTHROUGH!): O(M) Two-Pointer (K0 U K1) x (K0 U K1) Product-Contour Scan!
        // Scans the T-contour of up to ~7e9 pairs (A, B) in <0.2ms, finding ultra-tight A*B ~ val
        // whose residual |A*B - val| is small enough to synthesize in 0..3 ops!
        if (budget >= 3 && val >= 1000ULL && pool.sorted_vals.size() >= 4) {
            const auto& sv = pool.sorted_vals;
            int lo = 0, hi = (int)sv.size() - 1;
            struct ProdHit { u64 a, b, prod, err; uint8_t ca, cb; bool add; };
            std::vector<ProdHit> top_hits;
            top_hits.reserve(32);
            u64 worst_err = std::numeric_limits<u64>::max();

            // Two-pointer contour walk: advance lo if a*b < val, retreat hi if a*b > val
            while (lo <= hi) {
                u64 a = sv[lo].first;
                u64 b = sv[hi].first;
                u128 p128 = (u128)a * (u128)b;
                if (p128 <= (u128)L) {
                    u64 p = (u64)p128;
                    u64 err = (p <= val) ? (val - p) : (p - val);
                    int base_c = (int)sv[lo].second + (int)sv[hi].second + 1;
                    if (err == 0 && base_c < best_cost) {
                        sub.clear();
                        pool.emit(a, sub);
                        pool.emit(b, sub);
                        sub.push_back(DagNode{Op::Mul, a, b, val});
                        record(sub);
                    } else if (err > 0 && base_c + 1 < best_cost) {
                        // Instant O(1) check if err is already in K0 or K1!
                        int ce = pool.cost_of(err);
                        if (ce >= 0 && base_c + ce + 1 < best_cost) {
                            sub.clear();
                            pool.emit(a, sub);
                            pool.emit(b, sub);
                            pool.emit(err, sub);
                            if (pool.cost_of(p) != 0) sub.push_back(DagNode{Op::Mul, a, b, p});
                            sub.push_back(DagNode{(p < val) ? Op::Add : Op::Sub, p, err, val});
                            record(sub);
                        } else if (budget >= 4 && (top_hits.size() < 24 || err < worst_err)) {
                            // Keep top-24 tightest residuals for 2..3 op recursive residual solve!
                            top_hits.push_back(ProdHit{a, b, p, err, sv[lo].second, sv[hi].second, p < val});
                            if (top_hits.size() > 36) {
                                std::nth_element(top_hits.begin(), top_hits.begin() + 24, top_hits.end(),
                                    [](const ProdHit& x, const ProdHit& y) { return x.err < y.err; });
                                top_hits.resize(24);
                                worst_err = 0;
                                for (const auto& h : top_hits) if (h.err > worst_err) worst_err = h.err;
                            }
                        }
                    }
                }
                if (p128 < (u128)val) lo++;
                else hi--;
            }

            // Try solving the tightest residuals in 2..3 ops!
            if (!top_hits.empty() && best_cost > 3) {
                std::sort(top_hits.begin(), top_hits.end(), [](const ProdHit& x, const ProdHit& y) {
                    if (x.err != y.err) return x.err < y.err;
                    return (x.ca + x.cb) < (y.ca + y.cb);
                });
                int lim = std::min((int)top_hits.size(), 16);
                for (int i = 0; i < lim && node_visits < visit_limit; ++i) {
                    const auto& h = top_hits[i];
                    int base_c = (int)h.ca + (int)h.cb + 1;
                    int rem_b = best_cost - 1 - base_c - 1;
                    if (rem_b < 2) continue;
                    sub.clear();
                    if (solve_le2(h.err, std::min(2, rem_b), sub) ||
                        (rem_b >= 3 && solve(h.err, std::min(3, rem_b), sub))) {
                        std::vector<DagNode> full;
                        pool.emit(h.a, full);
                        pool.emit(h.b, full);
                        for (const auto& nd : sub) full.push_back(nd);
                        if (pool.cost_of(h.prod) != 0) full.push_back(DagNode{Op::Mul, h.a, h.b, h.prod});
                        full.push_back(DagNode{h.add ? Op::Add : Op::Sub, h.prod, h.err, val});
                        record(full);
                    }
                }
            }
        }

        // Branch 1: Exact Horner / Remainder Peel: val = q * x +- r  where x in K0, r in K0 U K1 (c_r in {0,1})
        //           Recurse on `q` with remaining budget = best_cost - 1 - (1 + c_r + (r>0?1:0))
        struct PeelCand {
            u64 q, x, r, prod;
            int cr;
            bool add;
            int priority; // lower = better
        };
        std::vector<PeelCand> horner_cands;
        horner_cands.reserve(64);

        for (u64 x : K0) {
            if (x < 2) continue;
            // Exact divisor check (r == 0): val = q * x
            if (val % x == 0) {
                u64 q = val / x;
                if (q >= 2 && q < val) {
                    horner_cands.push_back(PeelCand{q, x, 0, val, 0, true, 0});
                }
            }
            // Remainder peel: q0 = val / x, r0 = val - q0*x; q1 = q0 + 1, r1 = q1*x - val
            if (val > x) {
                u64 q0 = val / x;
                u64 r0 = val - q0 * x;
                if (q0 >= 2 && r0 > 0) {
                    int cr0 = pool.cost_of(r0);
                    if (cr0 >= 0 && cr0 + 2 < best_cost) {
                        horner_cands.push_back(PeelCand{q0, x, r0, q0 * x, cr0, true, cr0 * 10 + (x > 10000ULL ? 0 : 3)});
                    }
                }
                u64 q1 = q0 + 1;
                if (q1 >= 2 && q1 <= L / x) {
                    u64 prod1 = q1 * x;
                    u64 r1 = prod1 - val;
                    if (r1 > 0) {
                        int cr1 = pool.cost_of(r1);
                        if (cr1 >= 0 && cr1 + 2 < best_cost) {
                            horner_cands.push_back(PeelCand{q1, x, r1, prod1, cr1, false, cr1 * 10 + (x > 10000ULL ? 0 : 3)});
                        }
                    }
                }
            }
        }
        // Sort Horner candidates: exact divisors & cost-0 remainders with largest x (smallest q!) first
        std::sort(horner_cands.begin(), horner_cands.end(), [](const PeelCand& a, const PeelCand& b) {
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.q < b.q;
        });

        int h_lim = std::min((int)horner_cands.size(), (budget >= 5 ? 24 : 16));
        for (int i = 0; i < h_lim && node_visits < visit_limit; ++i) {
            const auto& hc = horner_cands[i];
            int step_cost = (hc.r == 0) ? 1 : (2 + hc.cr);
            int rem_b = best_cost - 1 - step_cost;
            if (rem_b < 0) continue;
            sub.clear();
            if (solve(hc.q, rem_b, sub)) {
                if (hc.r == 0) {
                    sub.push_back(DagNode{Op::Mul, hc.q, hc.x, val});
                } else {
                    pool.emit(hc.r, sub);
                    sub.push_back(DagNode{Op::Mul, hc.q, hc.x, hc.prod});
                    sub.push_back(DagNode{hc.add ? Op::Add : Op::Sub, hc.prod, hc.r, val});
                }
                record(sub);
            }
        }

        // Branch 2: Large-Anchor Quotient Peel: val = q * x +- r  where x in K0, q in K0 U K1 (c_q in {0,1})
        //           Recurse on `r`! (Catches T = 81 * X + (a*b - c)!)
        struct QPeelCand {
            u64 q, x, r, prod;
            int cq;
            bool add;
        };
        std::vector<QPeelCand> q_cands;
        q_cands.reserve(48);
        for (u64 x : K0) {
            if (x < 2 || x >= val) continue;
            u64 q0 = val / x;
            for (int dq = 0; dq <= 1; ++dq) {
                u64 q = q0 + (u64)dq;
                if (q < 2 || q > L / x) continue;
                int cq = pool.cost_of(q);
                if (cq < 0 || cq + 2 >= best_cost) continue;
                u64 prod = q * x;
                u64 r = (prod <= val) ? (val - prod) : (prod - val);
                if (r == 0) continue; // already covered in Branch 1
                if (r >= val) continue;
                q_cands.push_back(QPeelCand{q, x, r, prod, cq, prod <= val});
            }
        }
        std::sort(q_cands.begin(), q_cands.end(), [](const QPeelCand& a, const QPeelCand& b) {
            if (a.cq != b.cq) return a.cq < b.cq;
            return a.r < b.r;
        });
        int q_lim = std::min((int)q_cands.size(), (budget >= 5 ? 20 : 12));
        for (int i = 0; i < q_lim && node_visits < visit_limit; ++i) {
            const auto& qc = q_cands[i];
            int step_cost = 2 + qc.cq;
            int rem_b = best_cost - 1 - step_cost;
            if (rem_b < 0) continue;
            sub.clear();
            if (solve(qc.r, rem_b, sub)) {
                pool.emit(qc.q, sub);
                if (pool.cost_of(qc.prod) != 0)
                    sub.push_back(DagNode{Op::Mul, qc.q, qc.x, qc.prod});
                sub.push_back(DagNode{qc.add ? Op::Add : Op::Sub, qc.prod, qc.r, val});
                record(sub);
            }
        }

        // Branch 3: Near-Difference Peel: val = x +- d  for closest x in K0 (minimizing |val - x|)
        //           Catches T2 = T1 +- (a*b +- c) and T2 = Anchor +- (3-op expr)!
        std::vector<std::pair<u64, u64>> near_x; // (dist, x)
        near_x.reserve(K0.size());
        for (u64 x : K0) {
            if (x == val) continue;
            u64 d = (val > x) ? (val - x) : (x - val);
            if (d < val) near_x.push_back({d, x});
        }
        std::sort(near_x.begin(), near_x.end());
        int n_lim = std::min((int)near_x.size(), (budget >= 5 ? 12 : 8));
        for (int i = 0; i < n_lim && node_visits < visit_limit; ++i) {
            u64 d = near_x[i].first;
            u64 x = near_x[i].second;
            int rem_b = best_cost - 2;
            if (rem_b < 0) continue;
            sub.clear();
            if (solve(d, rem_b, sub)) {
                if (val > x) sub.push_back(DagNode{Op::Add, x, d, val});
                else         sub.push_back(DagNode{Op::Sub, x, d, val});
                record(sub);
            }
        }

        if (best_cost <= budget) {
            out = std::move(best_ops);
            return true;
        }
        return false;
    }
};

// Run Deep Recursive Horner-Peel Cone Rewriter across ALL nodes (targets + internals)
// with cone size up to 8 (searching replacements up to budget = cone_sz - 1 or cone_sz)!
inline std::vector<DagNode> run_deep_horner_cone_rewrite(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int max_passes = 6,
    double time_budget_sec = 4.0,
    bool allow_neutral_struct = false,
    int visit_limit_per_node = 500) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<DagNode> cur = init_dag;
    if (cur.empty()) return cur;

    StructuralScore cur_sc = evaluate_structural_score(puz, cur);
    DeepK1Pool pool;

    for (int pass = 0; pass < max_passes; ++pass) {
        bool any_change = false;

        // Precompute cone sizes for all nodes and sort by largest cone first!
        struct NodeTask { int idx; int cone_sz; u64 val; };
        std::vector<NodeTask> tasks;
        tasks.reserve(cur.size());
        std::vector<int> cone;
        std::vector<uint8_t> forbidden;
        for (int i = 0; i < (int)cur.size(); ++i) {
            compute_node_cone_and_forbidden(puz, cur, i, cone, forbidden);
            if ((int)cone.size() >= 2) {
                tasks.push_back(NodeTask{i, (int)cone.size(), cur[i].out});
            }
        }
        std::sort(tasks.begin(), tasks.end(), [](const NodeTask& a, const NodeTask& b) {
            if (a.cone_sz != b.cone_sz) return a.cone_sz > b.cone_sz;
            return a.val > b.val;
        });

        for (const auto& tk : tasks) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= time_budget_sec) return cur;
            if (tk.idx >= (int)cur.size()) continue;

            compute_node_cone_and_forbidden(puz, cur, tk.idx, cone, forbidden);
            int cone_sz = (int)cone.size();
            if (cone_sz < 2) continue;

            std::vector<u64> K0;
            std::unordered_set<u64> seen;
            for (u64 v : puz.starts) if (seen.insert(v).second) K0.push_back(v);
            for (int i = 0; i < (int)cur.size(); ++i) {
                if (!forbidden[i] && seen.insert(cur[i].out).second) K0.push_back(cur[i].out);
            }

            int max_new = std::min(6, allow_neutral_struct ? cone_sz : (cone_sz - 1));
            if (max_new < 1) continue;

            pool.build(K0, puz.limit, 85000);
            DeepHornerOracle oracle{K0, pool, puz.limit, 0, visit_limit_per_node};
            std::vector<DagNode> repl;
            if (!oracle.solve(cur[tk.idx].out, max_new, repl)) continue;
            if ((int)repl.size() > cone_sz) continue;
            if (!allow_neutral_struct && (int)repl.size() >= cone_sz) continue;

            std::vector<uint8_t> in_cone(cur.size(), 0);
            for (int c : cone) in_cone[c] = 1;

            std::vector<DagNode> cand;
            cand.reserve(cur.size() - cone_sz + repl.size());
            for (int i = 0; i < (int)cur.size(); ++i) if (!forbidden[i]) cand.push_back(cur[i]);
            for (const auto& r : repl) cand.push_back(r);
            for (int i = 0; i < (int)cur.size(); ++i) if (forbidden[i] && !in_cone[i]) cand.push_back(cur[i]);

            std::unordered_set<u64> all_t(puz.targets.begin(), puz.targets.end());
            auto pruned = alns_detail::prune_dag_to_subset(puz, cand, all_t);
            if (pruned.empty()) continue;

            // Verify all targets covered
            std::unordered_set<u64> got(puz.starts.begin(), puz.starts.end());
            for (const auto& nd : pruned) got.insert(nd.out);
            bool ok = true;
            for (u64 t : puz.targets) if (!got.count(t)) { ok = false; break; }
            if (!ok) continue;

            StructuralScore sc = evaluate_structural_score(puz, pruned);
            if (sc.strictly_better_than(cur_sc, allow_neutral_struct)) {
                cur = std::move(pruned);
                cur_sc = sc;
                any_change = true;
                break; // restart pass on improved DAG!
            }
        }
        if (!any_change) break;
    }
    return cur;
}

// Multi-Target Cluster Destroy (k=2..4) + Deep Recursive Horner-Peel Joint Repair!
// Frees 6..18 ops at once and re-synthesizes removed targets sequentially using DeepHornerOracle
// so newly synthesized targets immediately enter K0+K1 as anchors for the remaining targets!
inline std::vector<DagNode> run_deep_horner_cluster_tunnel(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int trials = 30,
    double time_budget_sec = 4.0,
    uint64_t seed = 42,
    bool allow_neutral_struct = true) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    std::vector<DagNode> cur = init_dag;
    if (cur.empty() || puz.targets.size() < 2) return cur;

    StructuralScore cur_sc = evaluate_structural_score(puz, cur);
    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    int nt = (int)sorted_t.size();
    DeepK1Pool pool;

    for (int tr = 0; tr < trials; ++tr) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        // Pick k in [2, min(4, nt)] targets
        int k_max = std::min(4, nt);
        int k = 2 + int(rng() % uint64_t(k_max - 1));
        std::unordered_set<u64> removed;
        if ((tr % 3) == 0 && nt > k) {
            int start = int(rng() % uint64_t(nt - k + 1));
            for (int i = 0; i < k; ++i) removed.insert(sorted_t[start + i]);
        } else {
            while ((int)removed.size() < k) removed.insert(sorted_t[rng() % uint64_t(nt)]);
        }

        std::unordered_set<u64> keep_t;
        for (u64 t : puz.targets) if (!removed.count(t)) keep_t.insert(t);

        auto base = alns_detail::prune_dag_to_subset(puz, cur, keep_t);
        int freed = (int)cur.size() - (int)base.size();
        if (freed < 3) continue;

        std::vector<u64> rem_vec(removed.begin(), removed.end());
        std::sort(rem_vec.begin(), rem_vec.end());
        if ((tr % 3) == 1) std::reverse(rem_vec.begin(), rem_vec.end());
        else if ((tr % 3) == 2) std::shuffle(rem_vec.begin(), rem_vec.end(), rng);

        std::vector<DagNode> cand = base;
        std::vector<u64> K0;
        std::unordered_set<u64> seen;
        for (u64 v : puz.starts) if (seen.insert(v).second) K0.push_back(v);
        for (const auto& nd : base) if (seen.insert(nd.out).second) K0.push_back(nd.out);

        int rem_budget = allow_neutral_struct ? freed : (freed - 1);
        bool all_ok = true;
        for (size_t ri = 0; ri < rem_vec.size(); ++ri) {
            u64 t = rem_vec[ri];
            if (seen.count(t)) continue;
            int min_needed_for_rest = (int)(rem_vec.size() - 1 - ri);
            int this_budget = std::min(6, rem_budget - min_needed_for_rest);
            if (this_budget < 1) { all_ok = false; break; }

            pool.build(K0, puz.limit, 65000);
            DeepHornerOracle oracle{K0, pool, puz.limit, 0, 350};
            std::vector<DagNode> repl;
            if (!oracle.solve(t, this_budget, repl)) { all_ok = false; break; }

            for (const auto& nd : repl) {
                if (seen.insert(nd.out).second) {
                    cand.push_back(nd);
                    K0.push_back(nd.out);
                    rem_budget--;
                }
            }
            if (!seen.count(t) || rem_budget < 0) { all_ok = false; break; }
        }
        if (!all_ok) continue;

        std::unordered_set<u64> all_t(puz.targets.begin(), puz.targets.end());
        auto pruned = alns_detail::prune_dag_to_subset(puz, cand, all_t);
        if (pruned.empty()) continue;

        std::unordered_set<u64> got(puz.starts.begin(), puz.starts.end());
        for (const auto& nd : pruned) got.insert(nd.out);
        bool ok = true;
        for (u64 t : puz.targets) if (!got.count(t)) { ok = false; break; }
        if (!ok) continue;

        StructuralScore sc = evaluate_structural_score(puz, pruned);
        if (sc.strictly_better_than(cur_sc, allow_neutral_struct)) {
            cur = std::move(pruned);
            cur_sc = sc;
        }
    }
    return cur;
}

} // namespace tumbleweed
