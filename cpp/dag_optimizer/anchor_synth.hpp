#pragma once
// include/elf/anchor_synth.hpp
// Pillar (a) Setup Suppression + Pillar (b) Fast Shared-Anchor & Base-B Horner Cold-Start (v29.3)
//
// Key breakthroughs from Experiments 1-5:
//   1. Replaces binary-doubling fallback (which caused 600+ small/med bloat) with
//      a shared Large-Base Horner synthesis (B in [256, 65536] built from puz.starts)
//      so 30 targets share a single compact small-digit pool (Pillar (a)) and large
//      powers B^2, B^3 (>10^8) act as shared anchors (Pillar (b)).
//   2. Processes targets in ascending magnitude order with Euclidean ratio-peel
//      (T = q*X +- r) and K1Pool deep-oracle lookups so earlier targets directly
//      generate later targets in 1-4 ops (increasing DAG depth & target reuse).

#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"
#include "oracle_rewriter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

// Synthesize a small/medium digit `val` (typically <= 65536) using existing K + K1Pool
// or minimal radix-R / binary chain without bloating small intermediates.
inline void synth_small_reusing_pool(
    u64 val, u64 L,
    std::vector<DagNode>& dag,
    std::vector<u64>& K,
    std::unordered_set<u64>& seen,
    K1Pool& pool,
    bool& pool_dirty,
    int depth = 0) {
    if (val == 0 || val > L || seen.count(val)) return;
    if (depth >= 4) { synth_small_reusing_pool(val, L, dag, K, seen, pool, pool_dirty, 2); return; }

    auto add_node = [&](Op op, u64 a, u64 b, u64 r) {
        if (r == 0 || r > L || seen.count(r)) return;
        dag.push_back(DagNode{op, a, b, r});
        seen.insert(r);
        K.push_back(r);
        pool_dirty = true;
    };

    if (pool_dirty && (pool.ht.tab.empty() || K.size() <= 320)) {
        pool.build(K, L, 18000);
        pool_dirty = false;
    }

    // 1) Try 1..3 op deep oracle first!
    if (depth <= 2) {
        std::vector<DagNode> repl;
        if (deep_oracle_resynthesize(val, L, (depth == 0 ? 3 : 2), K, pool, repl)) {
            for (const auto& nd : repl) add_node(nd.op, nd.va, nd.vb, nd.out);
            if (seen.count(val)) return;
        }
    }

    // 2) Best 1-step peel val = q * x +- r against existing K
    if (depth <= 4 && val > 32) {
        u64 best_x = 0, best_q = 0, best_r = 0;
        bool best_add = true;
        double best_sc = 1e18;

        for (u64 x : K) {
            if (x < 2 || x >= val) continue;
            u64 q0 = val / x;
            for (int dq = 0; dq <= 1; ++dq) {
                u64 q = q0 + (u64)dq;
                if (q < 1 || q >= val || q > L / x) continue;
                u64 prod = q * x;
                u64 r = (prod <= val) ? (val - prod) : (prod - val);
                if (r >= val) continue;
                double cq = (q == 1) ? 0.0 : (seen.count(q) ? 0.0 : (pool.cost_of(q) == 1 ? 1.0 : 1.15 * std::log2(double(q) + 1.0)));
                double cr = (r == 0) ? 0.0 : (seen.count(r) ? 0.0 : (pool.cost_of(r) == 1 ? 1.0 : 1.15 * std::log2(double(r) + 1.0)));
                double sc = cq + cr + (q > 1 ? 1.0 : 0.0) + (r > 0 ? 1.0 : 0.0);
                if (x > 100000000ULL) sc -= 1.8; // strong Pillar (b) anchor bonus
                else if (x > 10000ULL) sc -= 0.8;
                if (sc < best_sc) {
                    best_sc = sc; best_x = x; best_q = q; best_r = r; best_add = (prod <= val);
                }
            }
        }
        if (best_x >= 2 && best_sc < 1.35 * std::log2(double(val) + 1.0) + 0.5) {
            if (best_q > 1 && !seen.count(best_q))
                synth_small_reusing_pool(best_q, L, dag, K, seen, pool, pool_dirty, depth + 1);
            if (best_r > 0 && !seen.count(best_r))
                synth_small_reusing_pool(best_r, L, dag, K, seen, pool, pool_dirty, depth + 1);
            u64 prod = best_q * best_x;
            if (best_q > 1 && seen.count(best_q) && seen.count(best_x) && !seen.count(prod))
                add_node(Op::Mul, best_q, best_x, prod);
            if (best_r == 0) {
                if (seen.count(val)) return;
            } else if (seen.count(prod) && seen.count(best_r)) {
                add_node(best_add ? Op::Add : Op::Sub, prod, best_r, val);
                if (seen.count(val)) return;
            }
        }
    }

    // 3) Fallback: nearest value in K or compact binary chain
    if (!seen.count(1) && !K.empty()) add_node(Op::Div, K[0], K[0], 1);
    if (val == 1) return;

    std::vector<u64> chain;
    u64 cur = val;
    while (cur > 1 && !seen.count(cur)) {
        chain.push_back(cur);
        if (cur & 1ULL) {
            if (seen.count(cur - 1)) { cur = cur - 1; break; }
            if (cur < L && seen.count(cur + 1)) { cur = cur + 1; break; }
            cur = cur - 1;
        } else {
            cur >>= 1;
        }
    }
    std::reverse(chain.begin(), chain.end());
    for (u64 v : chain) {
        if (seen.count(v)) continue;
        if ((v & 1ULL) == 0 && seen.count(v >> 1)) add_node(Op::Add, v >> 1, v >> 1, v);
        else if (seen.count(v - 1) && seen.count(1)) add_node(Op::Add, v - 1, 1, v);
        else if (v < L && seen.count(v + 1) && seen.count(1)) add_node(Op::Sub, v + 1, 1, v);
    }
}

// Synthesize a large target using Shared-Base Signed Horner when no 1-3 op anchor peel wins:
//   val = ((d_k * B +- d_{k-1}) * B +- ...)
// Signed balanced digits |d_i| <= B/2 reduce digit magnitude and share small/medium pool!
inline void synth_with_shared_base(
    u64 val, u64 L, u64 base_B,
    std::vector<DagNode>& dag,
    std::vector<u64>& K,
    std::unordered_set<u64>& seen,
    K1Pool& pool,
    bool& pool_dirty,
    int depth = 0) {
    if (val == 0 || val > L || seen.count(val)) return;
    if (depth >= 4) { synth_small_reusing_pool(val, L, dag, K, seen, pool, pool_dirty, 2); return; }

    auto add_node = [&](Op op, u64 a, u64 b, u64 r) {
        if (r == 0 || r > L || seen.count(r)) return;
        dag.push_back(DagNode{op, a, b, r});
        seen.insert(r);
        K.push_back(r);
        pool_dirty = true;
    };

    if (pool_dirty && (pool.ht.tab.empty() || K.size() <= 320)) {
        pool.build(K, L, 18000);
        pool_dirty = false;
    }

    if (base_B == 0) { synth_small_reusing_pool(val, L, dag, K, seen, pool, pool_dirty, 0); return; }
    // First try 1..4 op deep oracle (catches direct anchor/target reuse!)
    {
        std::vector<DagNode> repl;
        if (deep_oracle_resynthesize(val, L, 4, K, pool, repl)) {
            for (const auto& nd : repl) add_node(nd.op, nd.va, nd.vb, nd.out);
            if (seen.count(val)) return;
        }
    }

    // Check if an existing large anchor X (> max(base_B, 10^5)) gives a very tight ratio peel!
    u64 best_x = 0, best_q = 0, best_r = 0;
    bool best_add = true;
    double best_sc = 1e18;
    for (u64 x : K) {
        if (x <= base_B || x >= val) continue;
        u64 q0 = val / x;
        for (int dq = 0; dq <= 1; ++dq) {
            u64 q = q0 + (u64)dq;
            if (q < 1 || q > L / x) continue;
            u64 prod = q * x;
            u64 r = (prod <= val) ? (val - prod) : (prod - val);
            if (r >= val) continue;
            // Estimate cost of q and r
            double cq = (q == 1) ? 0.0 : (seen.count(q) ? 0.0 : (pool.cost_of(q) == 1 ? 1.0 : std::log2(double(q) + 1.0) * 0.85));
            double cr = (r == 0) ? 0.0 : (seen.count(r) ? 0.0 : (pool.cost_of(r) == 1 ? 1.0 : std::log2(double(r) + 1.0) * 0.85));
            double sc = cq + cr + (q > 1 ? 1.0 : 0.0) + (r > 0 ? 1.0 : 0.0);
            if (x > 100000000ULL) sc -= 2.5; // massive Pillar (b) bonus!
            if (sc < best_sc) {
                best_sc = sc; best_x = x; best_q = q; best_r = r; best_add = (prod <= val);
            }
        }
    }

    // Compare against balanced base-B Horner cost estimate
    double horner_est = (base_B >= 64 && val > base_B)
        ? (std::log(double(val)) / std::log(double(base_B))) * 4.5
        : 1e18;

    if (best_x > base_B && best_sc < horner_est) {
        if (best_q > 1 && !seen.count(best_q))
            synth_small_reusing_pool(best_q, L, dag, K, seen, pool, pool_dirty, 0);
        if (best_r > 0 && !seen.count(best_r))
            synth_with_shared_base(best_r, L, base_B, dag, K, seen, pool, pool_dirty, depth + 1);
        u64 prod = best_q * best_x;
        if (best_q > 1 && seen.count(best_q) && seen.count(best_x) && !seen.count(prod))
            add_node(Op::Mul, best_q, best_x, prod);
        if (best_r == 0 && seen.count(val)) return;
        if (seen.count(prod) && seen.count(best_r)) {
            add_node(best_add ? Op::Add : Op::Sub, prod, best_r, val);
            if (seen.count(val)) return;
        }
    }

    // Balanced base-B Horner decomposition (when base_B >= 64 and val > base_B)
    if (base_B >= 64 && seen.count(base_B) && val > base_B) {
        struct Step { u64 d; bool add; };
        std::vector<Step> steps;
        u64 cur = val;
        bool ok = true;
        while (cur > base_B) {
            u64 q = cur / base_B;
            u64 r = cur % base_B;
            bool add = true;
            if (r > base_B / 2 && q + 1 <= L / base_B) {
                q += 1;
                r = base_B - r;
                add = false;
            }
            if (q >= cur) { ok = false; break; }
            steps.push_back(Step{r, add});
            cur = q;
        }
        if (ok && cur >= 1) {
            synth_small_reusing_pool(cur, L, dag, K, seen, pool, pool_dirty, 0);
            u64 acc = cur;
            for (int i = (int)steps.size() - 1; i >= 0; --i) {
                u64 d = steps[i].d;
                if (d > 0 && !seen.count(d))
                    synth_small_reusing_pool(d, L, dag, K, seen, pool, pool_dirty, 0);
                if (acc > L / base_B) { ok = false; break; }
                u64 prod = acc * base_B;
                if (!seen.count(prod)) add_node(Op::Mul, acc, base_B, prod);
                if (d == 0) {
                    acc = prod;
                } else {
                    u64 nxt = steps[i].add ? (prod + d) : (prod - d);
                    if (nxt == 0 || nxt > L) { ok = false; break; }
                    if (!seen.count(nxt)) add_node(steps[i].add ? Op::Add : Op::Sub, prod, d, nxt);
                    acc = nxt;
                }
            }
            if (ok && seen.count(val)) return;
        }
    }

    // Final guaranteed fallback
    synth_small_reusing_pool(val, L, dag, K, seen, pool, pool_dirty, 0);
}

// Build a single compact, setup-suppressed, shared-anchor cold-start DAG.
inline std::vector<DagNode> build_anchor_cold_dag(
    const Puzzle& puz, uint64_t seed, int style_variant = 0) {
    std::mt19937_64 rng(seed);
    std::vector<DagNode> dag;
    std::vector<u64> K;
    std::unordered_set<u64> seen;

    for (u64 v : puz.starts) {
        if (v > 0 && v <= puz.limit && seen.insert(v).second) K.push_back(v);
    }

    auto add_op = [&](Op op, u64 a, u64 b, u64 r) {
        if (r == 0 || r > puz.limit || seen.count(r)) return;
        dag.push_back(DagNode{op, a, b, r});
        seen.insert(r);
        K.push_back(r);
    };

    // Pillar (a): minimal small seed (1, 2)
    if (!seen.count(1) && !K.empty()) add_op(Op::Div, K[0], K[0], 1);
    if (!seen.count(2) && seen.count(1)) add_op(Op::Add, 1, 1, 2);

    // Choose a shared Horner base B built cleanly from puz.starts (different per variant!)
    // Variant 0: max_start^3 (~10^3..10^4)
    // Variant 1: max_start^4 (~10^4..10^5)
    // Variant 2: (max_start * second_start)^2
    // Variant 3: no forced base (pure ratio-peel)
    u64 max_t = *std::max_element(puz.targets.begin(), puz.targets.end());
    u64 base_B = 0;
    if (max_t > 1000000ULL && (style_variant % 4) >= 2) {
        std::vector<u64> sv = puz.starts;
        std::sort(sv.begin(), sv.end());
        u64 s_hi = sv.back();
        u64 s_lo = sv.size() >= 2 ? sv[sv.size() - 2] : s_hi;
        u64 sq = (s_hi <= puz.limit / s_hi) ? (s_hi * s_hi) : 0;
        if (sq >= 4) add_op(Op::Mul, s_hi, s_hi, sq);

        if (style_variant % 4 == 2 && sq > 0 && sq <= puz.limit / s_hi) {
            u64 cb = sq * s_hi;
            add_op(Op::Mul, sq, s_hi, cb);
            base_B = (cb >= 64 && cb <= 200000ULL) ? cb : sq;
        } else if (style_variant % 4 == 3 && sq > 0 && sq <= puz.limit / sq) {
            u64 q4 = sq * sq;
            add_op(Op::Mul, sq, sq, q4);
            base_B = (q4 >= 64 && q4 <= 500000ULL) ? q4 : sq;
        } else if (false && s_lo >= 2 && s_hi <= puz.limit / s_lo) {
            u64 pr = s_hi * s_lo;
            add_op(Op::Mul, s_hi, s_lo, pr);
            if (pr <= puz.limit / pr) {
                u64 pr2 = pr * pr;
                add_op(Op::Mul, pr, pr, pr2);
                base_B = (pr2 >= 64 && pr2 <= 500000ULL) ? pr2 : pr;
            } else {
                base_B = pr;
            }
        }
        // Pillar (b): also pre-lift B^2 as a shared >10^8 anchor if within limit!
        if (base_B >= 64 && base_B <= puz.limit / base_B) {
            add_op(Op::Mul, base_B, base_B, base_B * base_B);
        }
    }

    // Order targets ascending so smaller targets immediately serve as large shared anchors!
    std::vector<u64> targets = puz.targets;
    std::sort(targets.begin(), targets.end());
    if (style_variant >= 4 && targets.size() >= 4) {
        for (size_t i = 0; i + 1 < targets.size(); i += 2) {
            if (rng() & 1ULL) std::swap(targets[i], targets[i + 1]);
        }
    }

    K1Pool pool;
    bool pool_dirty = true;

    for (u64 t : targets) {
        if (seen.count(t)) continue;
        synth_with_shared_base(t, puz.limit, base_B, dag, K, seen, pool, pool_dirty);
    }

    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    return alns_detail::prune_dag_to_subset(puz, dag, tset);
}

// Synthesize a diverse portfolio of fast, setup-suppressed, shared-anchor DAGs
inline std::vector<std::vector<DagNode>> synthesize_anchor_portfolio(
    const Puzzle& puz, int num_variants = 4, uint64_t seed = 42) {
    std::vector<std::vector<DagNode>> out;
    out.reserve(num_variants);
    for (int v = 0; v < num_variants; ++v) {
        auto d = build_anchor_cold_dag(puz, seed + uint64_t(v) * 1337ULL, v);
        if (!d.empty()) out.push_back(std::move(d));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.size() < b.size();
    });
    return out;
}

// Multi-Target Cluster Tunneling (v3 CPU Tunneling Operator!):
// Simultaneously removes k in [2..5] targets (and all intermediates exclusive to them),
// then jointly re-synthesizes them on top of the surviving DAG using K1Pool + Deep Oracle
// + Shared-Base Horner, accepting any strict op reduction or Pillar (a)+(b)+(c) structural gain!
inline std::vector<DagNode> run_v3_cluster_tunnel(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int trials = 24,
    double time_budget_sec = 2.5,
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
    K1Pool pool;

    for (int tr = 0; tr < trials; ++tr) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        // Pick k in [2, min(5, nt)] targets (50% contiguous magnitude cluster, 50% random)
        int k_max = std::min(5, nt);
        int k = 2 + int(rng() % uint64_t(k_max - 1));
        std::unordered_set<u64> removed;
        if ((tr & 1) == 0 && nt > k) {
            int start = int(rng() % uint64_t(nt - k + 1));
            for (int i = 0; i < k; ++i) removed.insert(sorted_t[start + i]);
        } else {
            while ((int)removed.size() < k) {
                removed.insert(sorted_t[rng() % uint64_t(nt)]);
            }
        }

        std::unordered_set<u64> keep_t;
        for (u64 t : puz.targets) {
            if (!removed.count(t)) keep_t.insert(t);
        }

        // Destroy removed targets + their exclusive sub-DAG!
        std::vector<DagNode> base_dag = alns_detail::prune_dag_to_subset(puz, cur, keep_t);
        int freed_ops = (int)cur.size() - (int)base_dag.size();
        if (freed_ops < 2) continue;

        // Build surviving pool K
        std::vector<u64> K;
        std::unordered_set<u64> seen;
        for (u64 v : puz.starts) if (seen.insert(v).second) K.push_back(v);
        for (const auto& nd : base_dag) if (seen.insert(nd.out).second) K.push_back(nd.out);

        // Pick an existing medium value in K as shared base if available
        u64 best_base = 0;
        for (u64 v : K) {
            if (v >= 256 && v <= 65536 && v > best_base) best_base = v;
        }

        // Re-synthesize removed targets in ascending order (with optional shuffle)
        std::vector<u64> rem_vec(removed.begin(), removed.end());
        std::sort(rem_vec.begin(), rem_vec.end());
        if (tr % 3 == 2) std::reverse(rem_vec.begin(), rem_vec.end());

        std::vector<DagNode> cand = base_dag;
        bool pool_dirty = true;
        bool aborted = false;
        for (u64 t : rem_vec) {
            if (seen.count(t)) continue;
            synth_with_shared_base(t, puz.limit, best_base, cand, K, seen, pool, pool_dirty);
            if ((int)cand.size() > (int)cur.size() + 2) { aborted = true; break; }
        }
        if (aborted) continue;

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
        }
    }
    return cur;
}

} // namespace tumbleweed
