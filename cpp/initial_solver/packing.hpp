#pragma once
#include "solver_types.hpp"
namespace tumbleweed {

// Fast O(|dag|) peak live register count along the given topological order.
// Used by walk.hpp for register-aware candidate ranking.
inline int estimate_peak_regs(const Puzzle& p, const Dag& dag) {
    if (dag.empty()) return (int)p.starts.size();
    unordered_map<u64, int> id_of;
    id_of.reserve((p.starts.size() + dag.size()) * 2 + 16);
    int n = 0;
    for (u64 x : p.starts) id_of.emplace(x, n++);
    int s = n;
    for (const auto& r : dag) id_of.emplace(r.out, n++);
    vector<int> rem(n, 0);
    vector<int> la(dag.size()), lb(dag.size()), lc(dag.size());
    for (size_t i = 0; i < dag.size(); ++i) {
        auto ita = id_of.find(dag[i].a);
        auto itb = id_of.find(dag[i].b);
        auto itc = id_of.find(dag[i].out);
        if (ita == id_of.end() || itb == id_of.end() || itc == id_of.end()) return 99;
        la[i] = ita->second;
        lb[i] = itb->second;
        lc[i] = itc->second;
        rem[la[i]]++;
        if (lb[i] != la[i]) rem[lb[i]]++;
    }
    vector<uint8_t> live(n, 0);
    int cur = 0;
    for (int i = 0; i < s; ++i) {
        if (rem[i] > 0) { live[i] = 1; ++cur; }
    }
    int peak = cur;
    for (size_t i = 0; i < dag.size(); ++i) {
        int a = la[i], b = lb[i], c = lc[i];
        int freed = 0;
        if (live[a] && --rem[a] == 0) { live[a] = 0; ++freed; }
        if (b != a && live[b] && --rem[b] == 0) { live[b] = 0; ++freed; }
        // At write time we need 1 destination slot; freed operands can be reused.
        int need_at_write = cur - freed + 1;
        if (need_at_write > peak) peak = need_at_write;
        cur -= freed;
        if (rem[c] > 0 && !live[c]) {
            live[c] = 1;
            ++cur;
            if (cur > peak) peak = cur;
        }
    }
    return peak;
}

// Minimum Register Instruction Sequencing (MRIS, Govindarajan et al. 2003):
// Forward lineage & Sethi-Ullman demand-guided scheduler that prioritizes
// last-use register freeing and active-lineage continuation to stay within <= 48 regs.
inline bool mris_pack(const Job& job, const DagGraph& g, Program& pr) {
    int n = g.n_nodes, s = g.n_starts;
    int m = n - s;
    if (m <= 0 || m > 640) return false;

    // Bottom-up Sethi-Ullman / Ershov register demand number & distance-to-sink
    vector<int> su(n, 1);
    for (int v = s; v < n; ++v) {
        int a = g.left_id[v], b = g.right_id[v];
        su[v] = (su[a] == su[b]) ? (su[a] + 1) : max(su[a], su[b]);
    }
    vector<int> dist_sink(n, 0);
    for (int v = n - 1; v >= s; --v) {
        int md = 0;
        for (int c : g.consumers[v]) md = max(md, dist_sink[c] + 1);
        dist_sink[v] = md;
    }

    for (int mode = 0; mode < 5; ++mode) {
        vector<int> rem_deps(n, 0);
        vector<int> rem_uses(n, 0);
        vector<uint8_t> live(n, 0);
        vector<int> ready;
        vector<int> order;
        ready.reserve(m);
        order.reserve(m);

        for (int v = s; v < n; ++v) {
            int a = g.left_id[v], b = g.right_id[v];
            rem_uses[a]++;
            if (b != a) rem_uses[b]++;
            rem_deps[v] = (a >= s ? 1 : 0) + (b != a && b >= s ? 1 : 0);
            if (rem_deps[v] == 0) ready.push_back(v);
        }
        int cur = 0;
        for (int i = 0; i < s; ++i) {
            if (rem_uses[i] > 0) { live[i] = 1; ++cur; }
        }
        int peak = cur;
        int last_sched = -1;

        while (!ready.empty()) {
            int best_idx = -1;
            double best_sc = -1e100;
            for (int j = 0; j < (int)ready.size(); ++j) {
                int v = ready[j];
                int a = g.left_id[v], b = g.right_id[v];
                int freed = (live[a] && rem_uses[a] == 1 ? 1 : 0)
                          + (b != a && live[b] && rem_uses[b] == 1 ? 1 : 0);
                int need_write = cur - freed + 1;
                int net = (rem_uses[v] > 0 ? 1 : 0) - freed;
                if (need_write > 48 || cur + net > 48) continue;

                double sc = -120.0 * double(net) + 40.0 * double(freed);
                if (mode == 0) {
                    // Sethi-Ullman: prefer heaviest demand subtree when net delta ties
                    sc += 3.0 * double(su[v]) - 0.5 * double(rem_uses[v]);
                } else if (mode == 1) {
                    // Lineage continuation: immediately consume last_sched if it frees it
                    if (last_sched >= 0 && (a == last_sched || b == last_sched)) {
                        sc += (rem_uses[last_sched] == 1) ? 260.0 : 45.0;
                    }
                    sc += 1.5 * double(su[v]);
                } else if (mode == 2) {
                    // Low-fanout-first: avoid spawning long-lived high-fanout hubs early
                    sc -= 4.0 * double(rem_uses[v]) + 0.5 * double(su[v]);
                } else if (mode == 3) {
                    // V5 Mode 3: 2-Ply Register-Pressure Relief Lookahead
                    // Rewards ready nodes that immediately unlock register-draining consumers.
                    int relief = 0;
                    if (cur >= 26) {
                        for (int c : g.consumers[v]) {
                            if (rem_deps[c] != 1) continue;
                            int ca = g.left_id[c], cb = g.right_id[c];
                            int c_freed = (ca == v ? (rem_uses[v] == 1 ? 1 : 0) : (live[ca] && rem_uses[ca] == 1 ? 1 : 0))
                                        + (cb != ca ? (cb == v ? (rem_uses[v] == 1 ? 1 : 0) : (live[cb] && rem_uses[cb] == 1 ? 1 : 0)) : 0);
                            int c_net = (rem_uses[c] > 0 ? 1 : 0) - c_freed;
                            if (c_net <= 0) relief += (1 - c_net);
                        }
                    }
                    sc += 95.0 * double(relief) + 1.2 * double(su[v]) - 1.5 * double(rem_uses[v]);
                } else {
                    // V5 Mode 4: Critical-Path / Shallow-Sink Drain
                    // Finishes shallow dead-end target branches first to reclaim registers early.
                    sc -= 8.0 * double(dist_sink[v]) + 2.0 * double(rem_uses[v]);
                    if (last_sched >= 0 && (a == last_sched || b == last_sched)) sc += 55.0;
                }
                if (sc > best_sc) { best_sc = sc; best_idx = j; }
            }
            if (best_idx < 0) break;
            int v = ready[best_idx];
            ready[best_idx] = ready.back();
            ready.pop_back();
            order.push_back(v);

            int a = g.left_id[v], b = g.right_id[v];
            int freed = 0;
            if (live[a] && --rem_uses[a] == 0) { live[a] = 0; ++freed; }
            if (b != a && live[b] && --rem_uses[b] == 0) { live[b] = 0; ++freed; }
            peak = max(peak, cur - freed + 1);
            cur -= freed;
            if (rem_uses[v] > 0 && !live[v]) {
                live[v] = 1;
                ++cur;
                peak = max(peak, cur);
            }
            for (int c : g.consumers[v]) {
                if (--rem_deps[c] == 0) ready.push_back(c);
            }
            last_sched = v;
        }
        if ((int)order.size() == m && peak <= 48 &&
            allocate_order_with_remat(job.p, g, order, pr, false)) {
            return true;
        }
    }
    return false;
}

// Beam-search reverse packer (pack48-inspired): searches backward from terminal
// vertices to find a topological schedule whose peak live register count <= 48.
inline bool beam_pack48(const Job& job, const DagGraph& g, const vector<int>& hint,
                        Program& pr, int beam_w = 20) {
    int n = g.n_nodes, s = g.n_starts;
    int m = n - s;
    if (m <= 0 || m > 512) return false;
    if (m > 360) beam_w = min(beam_w, 12);
    struct State {
        vector<int> left;
        vector<uint8_t> live;
        vector<int> order;
        int count = 0;
        int peak = 0;
        double tie = 0.0;
    };
    State init;
    init.left.assign(n, 0);
    init.live.assign(n, 0);
    init.order.reserve(m);
    for (int v = s; v < n; ++v) init.left[v] = (int)g.consumers[v].size();

    vector<State> beam;
    beam.push_back(move(init));
    vector<State> next_beam;

    for (int step = 0; step < m; ++step) {
        next_beam.clear();
        struct Cand {
            int bi, v, new_count, new_peak;
            double score;
        };
        vector<Cand> cands;
        cands.reserve(beam.size() * 8);
        for (int bi = 0; bi < (int)beam.size(); ++bi) {
            const auto& st = beam[bi];
            for (int v = s; v < n; ++v) {
                if (st.left[v] != 0) continue;
                int a = g.left_id[v], b = g.right_id[v];
                int write_need = st.count + (!st.live[v] ? 1 : 0);
                int delta = (!st.live[a] ? 1 : 0) + (a != b && !st.live[b] ? 1 : 0) - (st.live[v] ? 1 : 0);
                int nc = st.count + delta;
                int np = max({st.peak, write_need, nc});
                if (np > 48) continue;
                int live_reuse = (st.live[a] ? 1 : 0) + (a != b && st.live[b] ? 1 : 0);
                double sc = np * 1000.0 + nc * 18.0 - 7.5 * double(live_reuse) - 0.15 * hint[v] + st.tie * 0.01;
                cands.push_back({bi, v, nc, np, sc});
            }
        }
        if (cands.empty()) return false;
        int keep = min<int>(cands.size(), beam_w);
        partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                     [](const Cand& x, const Cand& y) { return x.score < y.score; });
        unordered_set<u64> seen;
        seen.reserve(keep * 2 + 8);
        for (int ci = 0; ci < (int)cands.size() && (int)next_beam.size() < beam_w; ++ci) {
            const auto& c = cands[ci];
            State ns = beam[c.bi];
            int v = c.v;
            ns.left[v] = -1; // mark scheduled
            ns.order.push_back(v);
            if (ns.live[v]) { ns.live[v] = 0; --ns.count; }
            auto push = [&](int x) {
                if (!ns.live[x]) { ns.live[x] = 1; ++ns.count; }
                if (x >= s && ns.left[x] > 0) --ns.left[x];
            };
            push(g.left_id[v]);
            if (g.right_id[v] != g.left_id[v]) push(g.right_id[v]);
            ns.peak = c.new_peak;
            ns.tie = c.score;
            // Deduplicate states by live-set + remaining-set hash
            u64 h = 0x9e3779b97f4a7c15ULL;
            for (int i = 0; i < n; ++i) {
                if (ns.live[i]) h ^= mix64((u64)i * 1315423911ULL + 17ULL);
                if (i >= s && ns.left[i] < 0) h ^= mix64((u64)i * 2654435761ULL + 97ULL);
            }
            if (seen.insert(h).second) next_beam.push_back(move(ns));
        }
        if (next_beam.empty()) return false;
        beam.swap(next_beam);
    }

    for (auto& st : beam) {
        if ((int)st.order.size() != m) continue;
        reverse(st.order.begin(), st.order.end());
        if (allocate_order_with_remat(job.p, g, st.order, pr, false)) return true;
    }
    return false;
}

// Preserve position hints from the last feasible program. In reverse order,
// ready vertices have no remaining users. Scheduling such a vertex replaces
// its live output by up to two distinct input values. A terminal target still
// requires a destination at the instant of the write.
bool reverse_pack(const Job& job, const DagGraph& g, Program& pr, u64 seed) {
    int n = g.n_nodes, s = g.n_starts;
    unordered_map<u64, int> ranks;
    int pos = 0;
    for (auto& r : replay_to_recipes(job.p, job.out)) ranks.emplace(r.out, ++pos);
    vector<int> hint(n), left(n), ready, order;
    vector<uint8_t> live(n);
    // Compute topological depth for Sethi-Ullman / shallow-first tie-breaking
    vector<int> depth(n, 0);
    for (int v = s; v < n; v++) {
        depth[v] = 1 + max(depth[g.left_id[v]], depth[g.right_id[v]]);
        auto f = ranks.find(g.val[v]);
        if (f != ranks.end()) hint[v] = f->second;
        else hint[v] = 1 + max(hint[g.left_id[v]], hint[g.right_id[v]]);
    }
    Rng rng(seed);
    vector<int> best_soft_order;
    int best_soft_peak = 999;

    // 1) Diversified greedy reverse packing (spill-free first, tracking lowest-peak soft order)
    for (int trial = 0; trial < 36; trial++) {
        bool soft = (trial >= 28);
        int cap_regs = soft ? 52 : 48;
        fill(live.begin(), live.end(), 0);
        ready.clear(); order.clear();
        for (int v = s; v < n; v++) {
            left[v] = (int)g.consumers[v].size();
            if (!left[v]) ready.push_back(v);
        }
        int count = 0, peak = 0;
        while (!ready.empty()) {
            double best = -1e100;
            int take = -1;
            for (int j = 0; j < (int)ready.size(); j++) {
                int v = ready[j], a = g.left_id[v], b = g.right_id[v];
                int delta = (!live[a]) + (a != b && !live[b]) - live[v];
                int write_need = count + !live[v];
                if (count + delta > cap_regs || write_need > cap_regs) continue;
                double sc = 0.0;
                if (trial == 0) {
                    sc = hint[v];
                } else if (trial == 1) {
                    // Pure min-register-pressure (min delta, prefer deepest remaining)
                    sc = -100.0 * delta + 0.5 * depth[v] + 0.05 * hint[v];
                } else if (trial == 2) {
                    // Min delta with shallow-release bias
                    sc = -100.0 * delta - 0.5 * depth[v] + 0.05 * hint[v];
                } else {
                    double cost = (trial % 5 + 1) * (count > 38 ? 12.0 : 2.5);
                    if (soft && (count + delta > 48 || write_need > 48)) cost += 80.0;
                    sc = hint[v] - cost * delta + (trial % 3 == 0 ? 0.8 * depth[v] : 0.0)
                         + rng.uniform() * (trial % 7 + 1) * 3.0;
                }
                if (sc > best) { best = sc; take = j; }
            }
            if (take < 0) break;
            int v = ready[take];
            ready[take] = ready.back(); ready.pop_back();
            order.push_back(v);
            peak = max(peak, count + !live[v]);
            count -= live[v];
            auto push = [&](int x) {
                if (!live[x]) { ++count; live[x] = 1; }
                if (x >= s && !--left[x]) ready.push_back(x);
            };
            push(g.left_id[v]);
            if (g.right_id[v] != g.left_id[v]) push(g.right_id[v]);
            peak = max(peak, count);
        }
        if ((int)order.size() != n - s) continue;
        reverse(order.begin(), order.end());
        if (peak <= 48 && allocate_order_with_remat(job.p, g, order, pr, false)) return true;
        if (peak < best_soft_peak) {
            best_soft_peak = peak;
            best_soft_order = order;
        }
    }

    // 2) MRIS forward lineage & Sethi-Ullman minimum-register scheduler
    if (mris_pack(job, g, pr)) return true;

    // 3) Beam-search pack48 for boundary 48-register DAGs
    if (beam_pack48(job, g, hint, pr, 20)) return true;

    // 4) Belady rematerialization on the lowest-peak reverse order when DAG has >=2 ops headroom
    if (!best_soft_order.empty() && (n - s) + 1 < (int)job.out.size()) {
        Program cand;
        if (allocate_order_with_remat(job.p, g, best_soft_order, cand, true) &&
            cand.size() < job.out.size()) {
            pr = move(cand);
            return true;
        }
    }
    return false;
}
}
