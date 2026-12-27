#pragma once
// include/elf/graver_hub_gauge.hpp
// Standalone Pure-CPU Graver-Basis Algebraic Ring & Covariant Hub Gauge Optimizer (v30)
//
// Adapts the algebraic ring / Graver-basis invariance operators (from v2 graver_gauge.hpp)
// into a 100% self-contained SSA DAG optimizer for elf_v29_hybrid:
//   G1: Distributive Factoring:   a*b +- a*c  ->  a*(b +- c)   (-1 or -2 ops!)
//   G2: Associative Commutator:   (a op b) op c -> (a op c) op b  (when a op c in K0: -1 op!)
//   G3: Consumer-Pivot Elimination (Grobner chain): y_j = H +- r_j -> y_j = y_p +- d (chaining off pivot!)
//   G4: Covariant Additive Hub Gauge Shift:   H -> H' in K0/K1 with all consumers y_j = H' +- r'_j in K0
//   G5: Covariant Multiplicative Hub Scale:   H -> H' = c*H or H/c in K0/K1 with all consumers y_j = m'_j * H'

#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"
#include "oracle_rewriter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

struct GraverStats {
    int g1_dist = 0;
    int g2_assoc = 0;
    int g3_pivot = 0;
    int g4_add_gauge = 0;
    int g5_mul_gauge = 0;
    int total_ops_saved = 0;
};

static inline bool graver_valid_dag(const Puzzle& puz, const std::vector<DagNode>& dag) {
    std::unordered_set<u64> got(puz.starts.begin(), puz.starts.end());
    for (const auto& nd : dag) {
        if (!got.count(nd.va) || !got.count(nd.vb)) return false;
        auto r = eval_op(nd.op, nd.va, nd.vb, puz.limit);
        if (!r.has_value() || *r != nd.out) return false;
        got.insert(nd.out);
    }
    for (u64 t : puz.targets) if (!got.count(t)) return false;
    return true;
}

// Re-toposort a DAG (in case a rewrite reordered dependencies) and prune dead nodes.
static inline std::vector<DagNode> graver_topo_prune(
    const Puzzle& puz, const std::vector<DagNode>& raw) {
    std::unordered_set<u64> avail(puz.starts.begin(), puz.starts.end());
    std::vector<DagNode> ordered;
    ordered.reserve(raw.size());
    std::vector<uint8_t> done(raw.size(), 0);

    bool progress = true;
    while (progress) {
        progress = false;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (done[i]) continue;
            if (avail.count(raw[i].out)) { done[i] = 1; continue; }
            if (avail.count(raw[i].va) && avail.count(raw[i].vb)) {
                auto r = eval_op(raw[i].op, raw[i].va, raw[i].vb, puz.limit);
                if (!r.has_value() || *r != raw[i].out) return {};
                ordered.push_back(raw[i]);
                avail.insert(raw[i].out);
                done[i] = 1;
                progress = true;
            }
        }
    }
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    for (u64 t : tset) if (!avail.count(t)) return {};
    return alns_detail::prune_dag_to_subset(puz, ordered, tset);
}

// Run full Graver-Basis Algebraic Ring & Covariant Hub Gauge optimization loop on `init_dag`
inline std::vector<DagNode> run_graver_hub_gauge(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    GraverStats& stats,
    int max_passes = 8,
    double time_budget_sec = 2.0) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<DagNode> cur = init_dag;
    if (cur.empty()) return cur;
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());

    for (int pass = 0; pass < max_passes; ++pass) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= time_budget_sec) break;

        bool improved = false;
        int n = (int)cur.size();
        std::unordered_map<u64, int> prod;
        prod.reserve(n * 2 + 16);
        for (int i = 0; i < n; ++i) prod[cur[i].out] = i;

        std::vector<std::vector<int>> cons(n);
        for (int i = 0; i < n; ++i) {
            auto ia = prod.find(cur[i].va); if (ia != prod.end()) cons[ia->second].push_back(i);
            if (cur[i].vb != cur[i].va) {
                auto ib = prod.find(cur[i].vb); if (ib != prod.end()) cons[ib->second].push_back(i);
            }
        }

        // Helper: compute set of values available strictly BEFORE node idx (non-downstream of idx)
        auto get_avail_before = [&](int idx) -> std::unordered_set<u64> {
            std::vector<uint8_t> forb(n, 0);
            std::vector<int> q = {idx};
            forb[idx] = 1;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                for (int v : cons[q[qi]]) if (!forb[v]) { forb[v] = 1; q.push_back(v); }
            }
            std::unordered_set<u64> av(puz.starts.begin(), puz.starts.end());
            for (int i = 0; i < n; ++i) if (!forb[i]) av.insert(cur[i].out);
            return av;
        };

        auto try_commit = [&](const std::vector<DagNode>& raw, int& stat_counter) -> bool {
            auto pruned = graver_topo_prune(puz, raw);
            if (!pruned.empty() && pruned.size() < cur.size() && graver_valid_dag(puz, pruned)) {
                stats.total_ops_saved += (int)(cur.size() - pruned.size());
                stat_counter++;
                cur = std::move(pruned);
                improved = true;
                return true;
            }
            return false;
        };

        // --- G1: Distributive Factoring: (a*b) +- (a*c) -> a * (b +- c) ---
        for (int i = 0; i < n && !improved; ++i) {
            if (cur[i].op != Op::Add && cur[i].op != Op::Sub) continue;
            auto ia = prod.find(cur[i].va);
            auto ib = prod.find(cur[i].vb);
            if (ia == prod.end() || ib == prod.end()) continue;
            const auto& na = cur[ia->second];
            const auto& nb = cur[ib->second];
            if (na.op != Op::Mul || nb.op != Op::Mul) continue;

            // Check shared factor `a`
            u64 pairs[4][3] = {
                {na.va, na.vb, nb.vb}, // if na.va == nb.va
                {na.va, na.vb, nb.va}, // if na.va == nb.vb
                {na.vb, na.va, nb.vb}, // if na.vb == nb.va
                {na.vb, na.va, nb.va}  // if na.vb == nb.vb
            };
            bool match[4] = {
                na.va == nb.va, na.va == nb.vb, na.vb == nb.va, na.vb == nb.vb
            };
            for (int m = 0; m < 4 && !improved; ++m) {
                if (!match[m]) continue;
                u64 a = pairs[m][0], b = pairs[m][1], c = pairs[m][2];
                auto s = eval_op(cur[i].op, b, c, puz.limit);
                if (!s.has_value()) continue;
                auto p = eval_op(Op::Mul, a, *s, puz.limit);
                if (!p.has_value() || *p != cur[i].out) continue;
                std::vector<DagNode> cand = cur;
                cand[i] = DagNode{Op::Mul, a, *s, cur[i].out};
                cand.push_back(DagNode{cur[i].op, b, c, *s});
                try_commit(cand, stats.g1_dist);
            }
        }
        if (improved) continue;

        // --- G2: Associative Commutator: (a op1 b) op2 c -> (a op2 c) op1 b (or b op2 c) ---
        for (int i = 0; i < n && !improved; ++i) {
            Op op2 = cur[i].op;
            if (op2 != Op::Add && op2 != Op::Sub && op2 != Op::Mul) continue;
            auto av = get_avail_before(i);

            // Try both sides (va as child, or vb as child)
            for (int side = 0; side < 2 && !improved; ++side) {
                u64 child_v = (side == 0) ? cur[i].va : cur[i].vb;
                u64 c = (side == 0) ? cur[i].vb : cur[i].va;
                auto ic = prod.find(child_v);
                if (ic == prod.end()) continue;
                const auto& ch = cur[ic->second];

                // Additive group: (a +- b) +- c
                if ((op2 == Op::Add || op2 == Op::Sub) && (ch.op == Op::Add || ch.op == Op::Sub)) {
                    // Express cur[i].out = s_a*a + s_b*b + s_c*c
                    int sa = 1, sb = (ch.op == Op::Add ? 1 : -1), sc = (op2 == Op::Add ? 1 : -1);
                    if (side == 1 && op2 == Op::Sub) { sa = -sa; sb = -sb; sc = 1; } // c - (a +- b)

                    // Try pairing (a, c) -> w = |sa*a + sc*c|
                    u64 a = ch.va, b = ch.vb;
                    struct PairTry { u64 x, y, rem; int sx, sy, sr; };
                    PairTry pts[2] = { {a, c, b, sa, sc, sb}, {b, c, a, sb, sc, sa} };
                    for (int k = 0; k < 2 && !improved; ++k) {
                        u64 x = pts[k].x, y = pts[k].y, rem = pts[k].rem;
                        int sx = pts[k].sx, sy = pts[k].sy, sr = pts[k].sr;
                        // Compute w = sx*x + sy*y (must be positive and in av!)
                        u64 w = 0;
                        bool w_ok = false;
                        if (sx == 1 && sy == 1 && x <= puz.limit - y) { w = x + y; w_ok = true; }
                        else if (sx == 1 && sy == -1 && x > y) { w = x - y; w_ok = true; }
                        else if (sx == -1 && sy == 1 && y > x) { w = y - x; w_ok = true; }
                        if (w_ok && av.count(w)) {
                            Op fin_op = (sr == 1) ? Op::Add : Op::Sub;
                            auto r = eval_op(fin_op, w, rem, puz.limit);
                            if (r.has_value() && *r == cur[i].out) {
                                std::vector<DagNode> cand = cur;
                                cand[i] = DagNode{fin_op, w, rem, cur[i].out};
                                try_commit(cand, stats.g2_assoc);
                            }
                        }
                    }
                }
                // Multiplicative group: (a * b) * c -> (a * c) * b or (b * c) * a
                if (op2 == Op::Mul && ch.op == Op::Mul) {
                    u64 a = ch.va, b = ch.vb;
                    if (a <= puz.limit / c && av.count(a * c)) {
                        std::vector<DagNode> cand = cur;
                        cand[i] = DagNode{Op::Mul, a * c, b, cur[i].out};
                        try_commit(cand, stats.g2_assoc);
                    }
                    if (!improved && b <= puz.limit / c && av.count(b * c)) {
                        std::vector<DagNode> cand = cur;
                        cand[i] = DagNode{Op::Mul, b * c, a, cur[i].out};
                        try_commit(cand, stats.g2_assoc);
                    }
                }
            }
        }
        if (improved) continue;

        // --- G3: Consumer-Pivot Binomial Elimination (Grobner chain) ---
        // For every internal hub H (not a target) with >= 2 additive consumers y_j = H +- r_j:
        // Pick a pivot consumer y_p; if another consumer y_j satisfies |y_j - y_p| in avail_before(y_j),
        // rewire y_j = y_p +- |y_j - y_p|, shedding H's fanout! If ALL consumers except y_p shed H,
        // or if y_p itself can be rewritten, H's exclusive cone collapses!
        for (int h = 0; h < n && !improved; ++h) {
            if (cons[h].size() < 2) continue;
            u64 H = cur[h].out;
            // Collect all additive consumers of H
            std::vector<int> add_cons;
            for (int cidx : cons[h]) {
                if (cur[cidx].op == Op::Add || cur[cidx].op == Op::Sub) add_cons.push_back(cidx);
            }
            if (add_cons.size() < 2) continue;

            // Try rewiring all other additive consumers off pivot p = add_cons[0]
            for (size_t pi = 0; pi < add_cons.size() && !improved; ++pi) {
                int p_idx = add_cons[pi];
                u64 Yp = cur[p_idx].out;
                std::vector<DagNode> cand = cur;
                int rewired = 0;
                for (size_t ji = 0; ji < add_cons.size(); ++ji) {
                    if (ji == pi) continue;
                    int j_idx = add_cons[ji];
                    u64 Yj = cur[j_idx].out;
                    if (Yj == Yp) continue;
                    u64 d = (Yj > Yp) ? (Yj - Yp) : (Yp - Yj);
                    auto av_j = get_avail_before(j_idx);
                    if (av_j.count(Yp) && av_j.count(d)) {
                        cand[j_idx] = DagNode{(Yj > Yp) ? Op::Add : Op::Sub, Yp, d, Yj};
                        rewired++;
                    }
                }
                if (rewired > 0) {
                    try_commit(cand, stats.g3_pivot);
                }
            }
        }
        if (improved) continue;

        // --- G4: Covariant Additive Hub Gauge Shift: H -> H' in K0 (eliminates H completely!) ---
        // For every internal non-target hub H whose ALL consumers are additive (y_j = H + r_j or H - r_j or r_j - H):
        // Check if ANY existing value H' (available before all consumers of H) can replace H such that
        // EVERY consumer y_j has |y_j - H'| ALREADY available before y_j!
        // If so, H is 100% eliminated -> saves >= 1 op (often 2-4 ops if H's ancestors die too)!
        for (int h = 0; h < n && !improved; ++h) {
            if (tset.count(cur[h].out) || cons[h].empty()) continue;
            bool all_add = true;
            for (int cidx : cons[h]) {
                if (cur[cidx].op != Op::Add && cur[cidx].op != Op::Sub) { all_add = false; break; }
            }
            if (!all_add) continue;

            // Compute values available before ALL consumers of h (not downstream of h)
            auto av_h = get_avail_before(h);
            // Candidate H' values: for consumer 0 (y0), H' must satisfy y0 = H' +- x (x in av_h)
            // -> H' in av_h such that |y0 - H'| in av_h!
            u64 y0 = cur[cons[h][0]].out;
            for (u64 Hp : av_h) {
                if (Hp == cur[h].out) continue;
                // Quick check on consumer 0 first
                auto ok_one = [&](u64 y, u64 Hcand, Op& out_op, u64& oa, u64& ob) -> bool {
                    if (y > Hcand && av_h.count(y - Hcand)) {
                        out_op = Op::Add; oa = Hcand; ob = y - Hcand; return true;
                    }
                    if (Hcand > y && av_h.count(Hcand - y)) {
                        out_op = Op::Sub; oa = Hcand; ob = Hcand - y; return true;
                    }
                    if (Hcand <= puz.limit - y && av_h.count(y + Hcand)) {
                        out_op = Op::Sub; oa = y + Hcand; ob = Hcand; return true;
                    }
                    return false;
                };
                Op op0; u64 a0, b0;
                if (!ok_one(y0, Hp, op0, a0, b0)) continue;

                // Check ALL consumers of h!
                std::vector<DagNode> cand = cur;
                bool all_ok = true;
                for (int cidx : cons[h]) {
                    Op opj; u64 aj, bj;
                    if (!ok_one(cur[cidx].out, Hp, opj, aj, bj)) { all_ok = false; break; }
                    cand[cidx] = DagNode{opj, aj, bj, cur[cidx].out};
                }
                if (all_ok) {
                    if (try_commit(cand, stats.g4_add_gauge)) break;
                }
            }
        }
        if (improved) continue;

        // --- G5: Covariant Multiplicative Hub Gauge Scale: H -> H' in K0 ---
        // For every internal non-target hub H whose ALL consumers are multiplicative (y_j = m_j * H):
        // If there exists H' in av_h dividing ALL y_j with (y_j / H') in av_h, eliminate H!
        for (int h = 0; h < n && !improved; ++h) {
            if (tset.count(cur[h].out) || cons[h].empty()) continue;
            bool all_mul = true;
            for (int cidx : cons[h]) {
                if (cur[cidx].op != Op::Mul) { all_mul = false; break; }
            }
            if (!all_mul) continue;

            auto av_h = get_avail_before(h);
            u64 y0 = cur[cons[h][0]].out;
            for (u64 Hp : av_h) {
                if (Hp < 2 || Hp == cur[h].out) continue;
                if (y0 % Hp != 0 || !av_h.count(y0 / Hp)) continue;
                std::vector<DagNode> cand = cur;
                bool all_ok = true;
                for (int cidx : cons[h]) {
                    u64 yj = cur[cidx].out;
                    if (yj % Hp != 0 || !av_h.count(yj / Hp)) { all_ok = false; break; }
                    cand[cidx] = DagNode{Op::Mul, Hp, yj / Hp, yj};
                }
                if (all_ok) {
                    if (try_commit(cand, stats.g5_mul_gauge)) break;
                }
            }
        }

        if (!improved) break;
    }
    return cur;
}

} // namespace tumbleweed
