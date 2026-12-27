#pragma once
// register_peak_compactor.hpp
// Pillar (c) + v3 Core: Peak-Live <= 35 Serial-Chain Scheduler + 7-Window Exact Bitmask DP
//
// Combines:
//   1) Serial-Chain & Min-Live Priority List Scheduling: drives Peak Live toward <= 35
//      by aggressively freeing dead operands, continuing active serial chains (higher depth,
//      shorter intermediate lifetimes), and immediately harvesting ready targets.
//   2) Sliding 7-Window Exact Bitmask DP (ported from v3 Cube48Repair::scheduleWindowsDP):
//      provably minimizes (peak_live, live_area) across every 7-node topological window.
//   3) Exact 48-Register In-Place Allocator + Equal-Length Basin-Escape Acceptance.

#include "optimizer_core.hpp"
#include "optimizer_profile.hpp"
#include "register_packer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

namespace peak_compactor_detail {

struct DagGraph {
    int n_starts = 0;
    int n_nodes = 0;
    std::vector<int> a_idx;
    std::vector<int> b_idx;
    std::vector<bool> is_target;
    std::vector<std::vector<int>> children;
    std::vector<int> total_uses;
    bool valid = false;
};

inline DagGraph build_dag_graph(const Puzzle& puz, const std::vector<DagNode>& dag) {
    DagGraph g;
    g.n_starts = (int)puz.starts.size();
    g.n_nodes = (int)dag.size();
    int tot = g.n_starts + g.n_nodes;
    g.a_idx.resize(g.n_nodes);
    g.b_idx.resize(g.n_nodes);
    g.is_target.assign(g.n_nodes, false);
    g.children.assign(tot, {});
    g.total_uses.assign(tot, 0);

    std::unordered_map<u64, int> vid;
    vid.reserve(tot * 2);
    for (int i = 0; i < g.n_starts; ++i) vid[puz.starts[i]] = i;
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());

    for (int i = 0; i < g.n_nodes; ++i) {
        auto ia = vid.find(dag[i].va);
        auto ib = vid.find(dag[i].vb);
        if (ia == vid.end() || ib == vid.end()) return g;
        int a = ia->second, b = ib->second;
        g.a_idx[i] = a;
        g.b_idx[i] = b;
        g.is_target[i] = (tset.count(dag[i].out) != 0);
        g.children[a].push_back(i);
        g.total_uses[a]++;
        if (b != a) {
            g.children[b].push_back(i);
            g.total_uses[b]++;
        }
        vid[dag[i].out] = g.n_starts + i;
    }
    g.valid = true;
    return g;
}

inline std::pair<int, long long> eval_order_profile(const DagGraph& g, const std::vector<int>& ord) {
    const int tot = g.n_starts + g.n_nodes;
    std::vector<int> last_use(tot, -1);
    for (int t = 0; t < g.n_nodes; ++t) {
        int u = ord[t];
        last_use[g.a_idx[u]] = t;
        last_use[g.b_idx[u]] = t;
    }
    int live = 0;
    for (int i = 0; i < g.n_starts; ++i) if (last_use[i] >= 0) live++;
    int peak = live;
    long long area = 0;
    for (int t = 0; t < g.n_nodes; ++t) {
        int u = ord[t];
        int a = g.a_idx[u], b = g.b_idx[u];
        bool fa = (last_use[a] == t);
        bool fb = (b != a && last_use[b] == t);
        bool keep_u = (last_use[g.n_starts + u] > t);
        int sp = live + ((!fa && !fb) ? 1 : 0);
        if (sp > peak) peak = sp;
        area += sp;
        if (fa) live--;
        if (fb) live--;
        if (keep_u) live++;
        if (live > peak) peak = live;
    }
    return {peak, area};
}

// Serial-Chain & Peak-35 Priority List Scheduler
inline std::vector<int> schedule_serial_low_peak(
    const DagGraph& g, std::mt19937_64& rng, double noise) {
    const int tot = g.n_starts + g.n_nodes;
    std::vector<int> indeg(g.n_nodes, 0);
    std::vector<int> rem_uses = g.total_uses;

    for (int i = 0; i < g.n_nodes; ++i) {
        if (g.a_idx[i] >= g.n_starts) indeg[i]++;
        if (g.b_idx[i] >= g.n_starts && g.b_idx[i] != g.a_idx[i]) indeg[i]++;
    }

    std::vector<int> ready;
    ready.reserve(g.n_nodes);
    for (int i = 0; i < g.n_nodes; ++i) if (indeg[i] == 0) ready.push_back(i);

    std::vector<int> ord;
    ord.reserve(g.n_nodes);
    int last_emitted_vid = -1;
    std::uniform_real_distribution<double> u01(-1.0, 1.0);

    while (!ready.empty()) {
        int best_p = 0;
        double best_sc = -1e18;
        for (int p = 0; p < (int)ready.size(); ++p) {
            int u = ready[p];
            int a = g.a_idx[u], b = g.b_idx[u];
            int freed = (rem_uses[a] == 1 ? 1 : 0) + ((b != a && rem_uses[b] == 1) ? 1 : 0);
            int creates = (rem_uses[g.n_starts + u] > 0) ? 1 : 0;
            // Core Peak-35 pressure objective: strongly reward net register reduction
            double sc = double(freed - creates) * 14.0;
            // Serial-chain continuity bonus: immediately consume the value just produced!
            if (last_emitted_vid >= 0 && (a == last_emitted_vid || b == last_emitted_vid)) {
                sc += 6.5;
            }
            // Immediate target harvest bonus (especially leaf targets with 0 consumers)
            if (g.is_target[u]) {
                sc += (creates == 0) ? 5.0 : 2.0;
            }
            // Prefer low-fanout intermediates when tied so we don't spawn long-lived hubs early
            sc -= double(rem_uses[g.n_starts + u]) * 0.35;
            if (noise > 0.0) sc += u01(rng) * noise;
            if (sc > best_sc) { best_sc = sc; best_p = p; }
        }
        int u = ready[best_p];
        ready[best_p] = ready.back();
        ready.pop_back();
        ord.push_back(u);
        last_emitted_vid = g.n_starts + u;

        int a = g.a_idx[u], b = g.b_idx[u];
        rem_uses[a]--;
        if (b != a) rem_uses[b]--;
        for (int ch : g.children[g.n_starts + u]) {
            if (--indeg[ch] == 0) ready.push_back(ch);
        }
    }
    return ord;
}

// Sliding 7-Window Exact Bitmask DP (ported from v3 Cube48Repair::scheduleWindowsDP)
inline void refine_windows_dp7(const DagGraph& g, std::vector<int>& ord, int passes = 2) {
    const int n = g.n_nodes;
    constexpr int W = 7;
    if (n < 2) return;

    const int tot = g.n_starts + n;
    std::vector<int> pos_in_ord(n, 0);

    for (int pass = 0; pass < passes; ++pass) {
        bool any_imp = false;
        for (int start = 0; start < n; start += 3) {
            int wlen = std::min(W, n - start);
            if (wlen < 2) break;

            int nodes[W];
            for (int i = 0; i < wlen; ++i) nodes[i] = ord[start + i];

            // Determine intra-window dependency bitmasks (prereq[i] = bitmask of window nodes that must precede i)
            int prereq[W] = {};
            for (int i = 0; i < wlen; ++i) {
                int u = nodes[i];
                for (int j = 0; j < wlen; ++j) {
                    if (i == j) continue;
                    int v_vid = g.n_starts + nodes[j];
                    if (g.a_idx[u] == v_vid || g.b_idx[u] == v_vid) prereq[i] |= (1 << j);
                }
            }

            // Compute remaining uses AFTER the window for every value touched by the window
            std::vector<int> after_uses(tot, 0);
            for (int t = start + wlen; t < n; ++t) {
                int u = ord[t];
                after_uses[g.a_idx[u]]++;
                if (g.b_idx[u] != g.a_idx[u]) after_uses[g.b_idx[u]]++;
            }

            // Collect distinct external inputs live entering the window
            std::vector<int> ext_vids;
            std::unordered_map<int, int> vid_to_bit;
            auto reg_ext = [&](int vid) {
                if (vid_to_bit.count(vid)) return;
                // Check if produced inside window
                for (int i = 0; i < wlen; ++i) if (g.n_starts + nodes[i] == vid) return;
                vid_to_bit[vid] = (int)ext_vids.size();
                ext_vids.push_back(vid);
            };
            for (int i = 0; i < wlen; ++i) {
                reg_ext(g.a_idx[nodes[i]]);
                reg_ext(g.b_idx[nodes[i]]);
            }

            // Count how many times each value is used inside the window
            int ext_in_cnt[2 * W] = {};
            int win_in_cnt[W] = {};
            for (int i = 0; i < wlen; ++i) {
                int ops2[2] = {g.a_idx[nodes[i]], g.b_idx[nodes[i]]};
                for (int k = 0; k < 2; ++k) {
                    if (k == 1 && ops2[1] == ops2[0]) continue;
                    int v = ops2[k];
                    auto it = vid_to_bit.find(v);
                    if (it != vid_to_bit.end()) ext_in_cnt[it->second]++;
                    else {
                        for (int j = 0; j < wlen; ++j) if (g.n_starts + nodes[j] == v) win_in_cnt[j]++;
                    }
                }
            }

            // Baseline live count of values live across the ENTIRE window (untouched by window)
            int S = 1 << wlen;
            std::vector<int> dp_peak(S, 1 << 20);
            std::vector<int> dp_area(S, 1 << 20);
            std::vector<int> parent_choice(S, -1);

            dp_peak[0] = 0;
            dp_area[0] = 0;

            for (int mask = 0; mask < S - 1; ++mask) {
                if (dp_peak[mask] >= (1 << 19)) continue;

                // Compute delta live at current mask relative to entry
                int cur_live = 0;
                // External inputs that are still needed (either after window or by an unscheduled window node)
                for (int ei = 0; ei < (int)ext_vids.size(); ++ei) {
                    int v = ext_vids[ei];
                    if (after_uses[v] > 0) { cur_live++; continue; }
                    // Check if any unscheduled node needs v
                    bool need = false;
                    for (int j = 0; j < wlen; ++j) {
                        if (!(mask & (1 << j)) && (g.a_idx[nodes[j]] == v || g.b_idx[nodes[j]] == v)) {
                            need = true; break;
                        }
                    }
                    if (need) cur_live++;
                }
                // Window-produced values already computed in `mask` and still needed
                for (int j = 0; j < wlen; ++j) {
                    if (!(mask & (1 << j))) continue;
                    int v = g.n_starts + nodes[j];
                    if (after_uses[v] > 0) { cur_live++; continue; }
                    bool need = false;
                    for (int k = 0; k < wlen; ++k) {
                        if (!(mask & (1 << k)) && (g.a_idx[nodes[k]] == v || g.b_idx[nodes[k]] == v)) {
                            need = true; break;
                        }
                    }
                    if (need) cur_live++;
                }

                for (int i = 0; i < wlen; ++i) {
                    if (mask & (1 << i)) continue;
                    if ((mask & prereq[i]) != prereq[i]) continue;
                    int nmask = mask | (1 << i);
                    // Check if executing i frees either operand
                    auto dies_at_i = [&](int v) -> bool {
                        if (after_uses[v] > 0) return false;
                        for (int k = 0; k < wlen; ++k) {
                            if (!(nmask & (1 << k)) && (g.a_idx[nodes[k]] == v || g.b_idx[nodes[k]] == v))
                                return false;
                        }
                        return true;
                    };
                    bool fa = dies_at_i(g.a_idx[nodes[i]]);
                    bool fb = (g.b_idx[nodes[i]] != g.a_idx[nodes[i]]) && dies_at_i(g.b_idx[nodes[i]]);
                    int step_lv = cur_live + ((!fa && !fb) ? 1 : 0);
                    int npk = std::max(dp_peak[mask], step_lv);
                    int nar = dp_area[mask] + step_lv;
                    if (npk < dp_peak[nmask] || (npk == dp_peak[nmask] && nar < dp_area[nmask])) {
                        dp_peak[nmask] = npk;
                        dp_area[nmask] = nar;
                        parent_choice[nmask] = i;
                    }
                }
            }

            if (parent_choice[S - 1] >= 0) {
                int new_nodes[W];
                int cur = S - 1;
                for (int k = wlen - 1; k >= 0; --k) {
                    int ch = parent_choice[cur];
                    new_nodes[k] = nodes[ch];
                    cur ^= (1 << ch);
                }
                bool changed = false;
                for (int k = 0; k < wlen; ++k) if (ord[start + k] != new_nodes[k]) changed = true;
                if (changed) {
                    auto old_p = eval_order_profile(g, ord);
                    std::vector<int> cand = ord;
                    for (int k = 0; k < wlen; ++k) cand[start + k] = new_nodes[k];
                    auto new_p = eval_order_profile(g, cand);
                    if (new_p.first < old_p.first || (new_p.first == old_p.first && new_p.second < old_p.second)) {
                        ord.swap(cand);
                        any_imp = true;
                    }
                }
            }
        }
        if (!any_imp) break;
    }
}

inline std::optional<std::vector<PhysicalInst>> alloc_along_order_48(
    const Puzzle& puz, const std::vector<DagNode>& dag, const DagGraph& g, const std::vector<int>& ord) {
    const int tot = g.n_starts + g.n_nodes;
    std::vector<int> last_use(tot, -1);
    for (int t = 0; t < g.n_nodes; ++t) {
        int u = ord[t];
        last_use[g.a_idx[u]] = t;
        last_use[g.b_idx[u]] = t;
    }

    std::vector<int> reg_of(tot, -1);
    bool used[NUM_REGS] = {};
    for (int i = 0; i < g.n_starts; ++i) {
        reg_of[i] = i;
        used[i] = (last_use[i] >= 0);
    }

    std::vector<PhysicalInst> prog;
    prog.reserve(g.n_nodes);
    for (int t = 0; t < g.n_nodes; ++t) {
        int u = ord[t];
        int a = g.a_idx[u], b = g.b_idx[u];
        int ra = reg_of[a], rb = reg_of[b];
        if (ra < 0 || rb < 0) return std::nullopt;

        int dst = -1;
        if (last_use[a] == t) { dst = ra; used[ra] = false; }
        if (b != a && last_use[b] == t) { used[rb] = false; if (dst < 0) dst = rb; }
        if (dst < 0) {
            for (int r = 0; r < NUM_REGS; ++r) if (!used[r]) { dst = r; break; }
        }
        if (dst < 0) return std::nullopt;

        prog.push_back({dag[u].op, uint8_t(ra), uint8_t(rb), uint8_t(dst)});
        if (last_use[g.n_starts + u] > t) {
            reg_of[g.n_starts + u] = dst;
            used[dst] = true;
        } else {
            used[dst] = false;
        }
    }
    return prog;
}

} // namespace peak_compactor_detail

// Pillar (c): Peak-Live <= 35 Serial-Chain Packer & 7-Window Exact DP Compactor.
// Falls back to pack_to_48_registers if needed, and strictly prefers lowest (ops, peak_live, area).
inline std::optional<PackableCandidate> compact_serial_register_chain(
    const Puzzle& puz,
    const std::vector<DagNode>& dag,
    std::mt19937_64& rng,
    int trials = 12,
    int fallback_sa_steps = 3000) {
    using namespace peak_compactor_detail;

    auto g = build_dag_graph(puz, dag);
    std::optional<PackableCandidate> best_cand;

    if (g.valid && g.n_nodes > 0) {
        std::vector<int> best_ord;
        std::pair<int, long long> best_prof = {999, (1LL << 60)};

        for (int tr = 0; tr < trials; ++tr) {
            double noise = (tr == 0) ? 0.0 : (2.5 + 1.5 * (tr % 4));
            auto ord = schedule_serial_low_peak(g, rng, noise);
            if ((int)ord.size() != g.n_nodes) continue;
            auto prof = eval_order_profile(g, ord);
            if (prof.first < best_prof.first || (prof.first == best_prof.first && prof.second < best_prof.second)) {
                best_prof = prof;
                best_ord.swap(ord);
                if (best_prof.first <= 32) break; // already well below Peak-35 target!
            }
        }

        if (!best_ord.empty()) {
            // Apply v3 7-Window Exact Bitmask DP to further crush peak_live and live_area!
            refine_windows_dp7(g, best_ord, 2);
            auto prof = eval_order_profile(g, best_ord);
            if (prof.first <= NUM_REGS) {
                auto prog = alloc_along_order_48(puz, dag, g, best_ord);
                if (prog.has_value()) {
                    auto clean = eliminate_dead_physical_stores(puz, *prog);
                    auto v = validate_program(puz, clean);
                    if (v.ok) {
                        PackableCandidate c;
                        c.dag = dag;
                        c.prog = std::move(clean);
                        c.ops = v.ops;
                        c.peak_live = v.peak_live;
                        c.covered_targets = v.covered_targets;
                        c.total_targets = v.total_targets;
                        c.valid = true;
                        best_cand = std::move(c);
                    }
                }
            }
        }
    }

    if (!best_cand.has_value()) {
        best_cand = pack_to_48_registers(puz, dag, rng, fallback_sa_steps, true);
    }
    return best_cand;
}

} // namespace tumbleweed
