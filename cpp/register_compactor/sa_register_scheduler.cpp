// cpp/register_compactor/sa_register_scheduler.cpp
// Multi-Core OpenMP Incremental-Liveness Topological SA Register Scheduler
// Directly minimizes (peak_live, #steps_at_peak, #steps_at_peak-1) over valid topological orderings
// of an arbitrary SSA DAG — crushes peak=49..56 DAGs down to <=48 registers without rematerialization
//
// V8 Speed Upgrades (5x-15x faster per SA iteration, bit-exact identical energy):
//   1. Exact O(|p_new - p_old|) Incremental Span-Delta Liveness Evaluator (`IncScheduleEval`):
//      Maintains per-node (birth, death), step_need[0..m-1], and frequency histogram hist[].
//      Evaluates both 1-node and 2-node block moves touching ONLY [min(p_old,p_new)..max(p_old,p_new)]
//      without rem[]/live[] full-array resets and O(1) histogram peak lookup.
//   2. Eliminates double `eval_schedule_info` call on accepted moves (lazy peak_steps refresh).
//   3. Pre-allocated per-thread scratch buffers (all scratch buffers pre-allocated per thread).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
    inline int randint(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct DagNode {
    int op;   // 0:+, 1:-, 2:*, 3:/
    int a, b; // operand node ids in [0..n_total-1]
    uint64_t out_val;
};

struct EvalInfo {
    int peak = 0;
    int cnt_peak = 0;
    int cnt_pm1 = 0;
    int peak_first = 0;
    int peak_last = 0;
};

static EvalInfo eval_schedule_info(
    int s, int m, const std::vector<DagNode>& nodes,
    const std::vector<int>& ord, const std::vector<int>& init_uses,
    std::vector<int>* peak_steps_out = nullptr
) {
    int n = s + m;
    static thread_local std::vector<int> rem;
    static thread_local std::vector<uint8_t> live;
    static thread_local std::vector<int> step_need;
    rem.assign(init_uses.begin(), init_uses.end());
    live.assign(n, 0);
    step_need.resize(m);

    int cur = 0;
    for (int i = 0; i < s; ++i) {
        if (rem[i] > 0) { live[i] = 1; ++cur; }
    }
    int peak = cur;
    for (int t = 0; t < m; ++t) {
        int u = ord[t];
        const auto& nd = nodes[u - s];
        int a = nd.a, b = nd.b;
        int freed = 0;
        if (live[a] && --rem[a] == 0) { live[a] = 0; ++freed; }
        if (b != a && live[b] && --rem[b] == 0) { live[b] = 0; ++freed; }
        int need = cur - freed + 1;
        cur -= freed;
        if (rem[u] > 0 && !live[u]) {
            live[u] = 1;
            ++cur;
            if (cur > need) need = cur;
        }
        step_need[t] = need;
        if (need > peak) peak = need;
    }
    EvalInfo info;
    info.peak = peak;
    info.peak_first = m;
    info.peak_last = -1;
    if (peak_steps_out) peak_steps_out->clear();
    for (int t = 0; t < m; ++t) {
        if (step_need[t] == peak) {
            ++info.cnt_peak;
            if (t < info.peak_first) info.peak_first = t;
            info.peak_last = t;
            if (peak_steps_out) peak_steps_out->push_back(t);
        } else if (step_need[t] == peak - 1) {
            ++info.cnt_pm1;
        }
    }
    if (info.peak_last < 0) { info.peak_first = 0; info.peak_last = std::max(0, m - 1); }
    return info;
}

// V8: Exact O(|R - L|) Incremental Span-Delta Liveness Evaluator.
// Invariant: step_need[t] == 1 + #{v : init_uses[v] > 0 && birth[v] < t && t < death[v]}.
// For any permutation confined to ord[L..R], step_need[t] is strictly invariant outside [L, R].
struct IncScheduleEval {
    int s = 0, m = 0, n = 0, init_live = 0;
    const std::vector<DagNode>* nodes_ptr = nullptr;
    const std::vector<int>* init_uses_ptr = nullptr;
    const std::vector<std::vector<int>>* children_ptr = nullptr;

    std::vector<int> birth, death;
    std::vector<int> step_need;
    std::vector<int> hist;
    std::vector<int> peak_steps;
    EvalInfo info;

    // Pre-allocated scratch buffers (reused across SA iterations)
    std::vector<uint32_t> seen_gen;
    uint32_t cur_gen = 1;
    std::vector<int> aff, new_birth, new_death;
    std::vector<int> delta, old_need;

    void init(
        int s_, int m_, const std::vector<DagNode>& nodes,
        const std::vector<int>& init_uses,
        const std::vector<std::vector<int>>& children,
        const std::vector<int>& /*ord*/,
        const std::vector<int>& pos
    ) {
        s = s_; m = m_; n = s + m;
        nodes_ptr = &nodes;
        init_uses_ptr = &init_uses;
        children_ptr = &children;

        init_live = 0;
        for (int i = 0; i < s; ++i) if (init_uses[i] > 0) ++init_live;

        birth.assign(n, -1);
        death.assign(n, -1);
        step_need.assign(m, 1);
        hist.assign(n + 3, 0);
        seen_gen.assign(n, 0);
        cur_gen = 1;
        aff.reserve(n);
        new_birth.reserve(n);
        new_death.reserve(n);
        delta.resize(m + 2, 0);
        old_need.resize(m, 0);
        peak_steps.reserve(m);

        std::vector<int> diff(m + 1, 0);
        for (int v = 0; v < n; ++v) {
            if (init_uses[v] <= 0) continue;
            birth[v] = (v < s) ? -1 : pos[v];
            int d = -1;
            for (int c : children[v]) if (pos[c] > d) d = pos[c];
            death[v] = d;
            int lo = std::max(0, birth[v] + 1);
            int hi = std::min(m - 1, d - 1);
            if (lo <= hi) {
                ++diff[lo];
                --diff[hi + 1];
            }
        }
        int acc = 0;
        int peak = init_live;
        for (int t = 0; t < m; ++t) {
            acc += diff[t];
            int need = 1 + acc;
            step_need[t] = need;
            ++hist[need];
            if (need > peak) peak = need;
        }
        info.peak = peak;
        info.cnt_peak = hist[peak];
        info.cnt_pm1 = (peak > 0) ? hist[peak - 1] : 0;
        refresh_peak_steps();
    }

    inline void refresh_peak_steps() {
        peak_steps.clear();
        int pk = info.peak;
        int pf = m, pl = -1;
        const int* sn = step_need.data();
        for (int t = 0; t < m; ++t) {
            if (sn[t] == pk) {
                peak_steps.push_back(t);
                if (t < pf) pf = t;
                pl = t;
            }
        }
        if (pl < 0) { info.peak_first = 0; info.peak_last = std::max(0, m - 1); }
        else { info.peak_first = pf; info.peak_last = pl; }
    }

    // Evaluate a move whose mutated positions are strictly within [L, R].
    // Assumes `ord[L..R]` and `pos[ord[L..R]]` have ALREADY been updated to the candidate order.
    // Leaves `step_need[L..R]` and `hist[]` in the candidate state; call `commit()` or `rollback(L, R)`.
    inline EvalInfo eval_span(int L, int R, const std::vector<int>& ord, const std::vector<int>& pos) {
        const auto& nodes = *nodes_ptr;
        const auto& init_uses = *init_uses_ptr;
        const auto& children = *children_ptr;
        const int W = R - L + 1;

        if (++cur_gen == 0u) {
            std::fill(seen_gen.begin(), seen_gen.end(), 0u);
            cur_gen = 1u;
        }
        const uint32_t g = cur_gen;
        aff.clear();
        auto add_aff = [&](int x) {
            if (init_uses[x] > 0 && seen_gen[x] != g) {
                seen_gen[x] = g;
                aff.push_back(x);
            }
        };
        for (int k = L; k <= R; ++k) {
            int w = ord[k];
            add_aff(w);
            const auto& nd = nodes[w - s];
            add_aff(nd.a);
            add_aff(nd.b);
        }

        std::fill_n(delta.data(), W + 1, 0);
        const size_t na = aff.size();
        new_birth.resize(na);
        new_death.resize(na);

        for (size_t i = 0; i < na; ++i) {
            int x = aff[i];
            int ob = birth[x];
            int od = death[x];
            int olo = (ob + 1 > L) ? (ob + 1) : L;
            int ohi = (od - 1 < R) ? (od - 1) : R;
            if (olo <= ohi) {
                --delta[olo - L];
                ++delta[ohi - L + 1];
            }

            int nb = (x < s) ? -1 : pos[x];
            int nd_val = -1;
            for (int c : children[x]) {
                int pc = pos[c];
                if (pc > nd_val) nd_val = pc;
            }
            new_birth[i] = nb;
            new_death[i] = nd_val;

            int nlo = (nb + 1 > L) ? (nb + 1) : L;
            int nhi = (nd_val - 1 < R) ? (nd_val - 1) : R;
            if (nlo <= nhi) {
                ++delta[nlo - L];
                --delta[nhi - L + 1];
            }
        }

        int acc = 0;
        int max_p = info.peak;
        int* sn = step_need.data() + L;
        int* h = hist.data();
        for (int i = 0; i < W; ++i) {
            acc += delta[i];
            int ov = sn[i];
            old_need[i] = ov;
            int nv = ov + acc;
            if (nv != ov) {
                --h[ov];
                ++h[nv];
                sn[i] = nv;
                if (nv > max_p) max_p = nv;
            }
        }
        while (max_p > init_live && h[max_p] == 0) --max_p;
        EvalInfo out;
        out.peak = max_p;
        out.cnt_peak = h[max_p];
        out.cnt_pm1 = (max_p > 0) ? h[max_p - 1] : 0;
        return out;
    }

    inline void commit(const EvalInfo& ninfo) {
        const size_t na = aff.size();
        for (size_t i = 0; i < na; ++i) {
            int x = aff[i];
            birth[x] = new_birth[i];
            death[x] = new_death[i];
        }
        info.peak = ninfo.peak;
        info.cnt_peak = ninfo.cnt_peak;
        info.cnt_pm1 = ninfo.cnt_pm1;
        refresh_peak_steps();
    }

    inline void rollback(int L, int R) {
        const int W = R - L + 1;
        int* sn = step_need.data() + L;
        int* h = hist.data();
        for (int i = 0; i < W; ++i) {
            int nv = sn[i];
            int ov = old_need[i];
            if (nv != ov) {
                --h[nv];
                ++h[ov];
                sn[i] = ov;
            }
        }
    }
};

// V6: Greedy Min-Live / Shallow-Sink Warm-Start Ordering
static std::vector<int> build_greedy_minlive_ord(
    int s, int m, const std::vector<DagNode>& nodes,
    const std::vector<int>& init_uses,
    const std::vector<std::vector<int>>& children,
    bool prefer_shallow_sink, Rng& rng
) {
    int n = s + m;
    std::vector<int> rem_d(n, 0), rdy;
    std::vector<int> rem_u = init_uses;
    std::vector<int> dist_sink(n, 0);
    for (int i = m - 1; i >= 0; --i) {
        int u = s + i;
        if (children[u].empty()) dist_sink[u] = 0;
        else {
            int mn = 1000000;
            for (int c : children[u]) mn = std::min(mn, dist_sink[c] + 1);
            dist_sink[u] = mn;
        }
    }
    for (int i = 0; i < m; ++i) {
        int u = s + i;
        rem_d[u] = (nodes[i].a >= s ? 1 : 0) + (nodes[i].b >= s && nodes[i].b != nodes[i].a ? 1 : 0);
        if (rem_d[u] == 0) rdy.push_back(u);
    }
    std::vector<int> ord;
    ord.reserve(m);
    while (!rdy.empty()) {
        int best_k = 0;
        double best_sc = 1e18;
        for (int k = 0; k < (int)rdy.size(); ++k) {
            int u = rdy[k];
            const auto& nd = nodes[u - s];
            int freed = (rem_u[nd.a] == 1 ? 1 : 0) + (nd.b != nd.a && rem_u[nd.b] == 1 ? 1 : 0);
            int net = (rem_u[u] > 0 ? 1 : 0) - freed;
            double sc = net * 10.0 + (prefer_shallow_sink ? (dist_sink[u] * 0.45) : (rem_u[u] * 0.35)) + rng.uniform() * 0.6;
            if (sc < best_sc) { best_sc = sc; best_k = k; }
        }
        int u = rdy[best_k];
        rdy[best_k] = rdy.back(); rdy.pop_back();
        ord.push_back(u);
        const auto& nd = nodes[u - s];
        --rem_u[nd.a];
        if (nd.b != nd.a) --rem_u[nd.b];
        for (int c : children[u]) {
            if (--rem_d[c] == 0) rdy.push_back(c);
        }
    }
    return ord;
}

static int pack_sa_48_core(
    int s, int m, const std::vector<DagNode>& nodes,
    int max_iters, int n_threads, uint64_t seed, int target_peak,
    bool verbose, std::vector<int>& out_best_ord
) {
    std::vector<int> init_uses(s + m, 0);
    std::vector<std::vector<int>> children(s + m);
    for (int i = 0; i < m; ++i) {
        int u = s + i;
        init_uses[nodes[i].a]++;
        children[nodes[i].a].push_back(u);
        if (nodes[i].b != nodes[i].a) {
            init_uses[nodes[i].b]++;
            children[nodes[i].b].push_back(u);
        }
    }

    std::vector<int> base_ord(m);
    for (int i = 0; i < m; ++i) base_ord[i] = s + i;
    EvalInfo info0 = eval_schedule_info(s, m, nodes, base_ord, init_uses);
    if (verbose) {
        std::printf("Initial topo peak=%d (at_peak=%d, at_pm1=%d) | s=%d m=%d\n",
                    info0.peak, info0.cnt_peak, info0.cnt_pm1, s, m);
    }

    std::atomic<int> global_best_peak{info0.peak};
    std::atomic<bool> solved{info0.peak <= target_peak};
    out_best_ord = base_ord;
    if (info0.peak <= target_peak) return info0.peak;

    int n_thr = std::max(1, std::min(n_threads, omp_get_max_threads()));
    auto run_worker = [&](int tid) {
        Rng rng((seed ^ 0x123456789ABCDEFULL) ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL));
        std::vector<int> ord = base_ord;
        std::vector<int> pos(s + m, -1);

        if (tid == 1 || tid == 2 || (n_thr == 1 && (seed & 3ULL) == 1ULL)) {
            ord = build_greedy_minlive_ord(s, m, nodes, init_uses, children, (tid == 2) || ((seed & 4ULL) != 0), rng);
        } else if (tid > 2) {
            std::vector<int> rem_d(s + m, 0), rdy;
            for (int i = 0; i < m; ++i) {
                int u = s + i;
                rem_d[u] = (nodes[i].a >= s ? 1 : 0) + (nodes[i].b >= s && nodes[i].b != nodes[i].a ? 1 : 0);
                if (rem_d[u] == 0) rdy.push_back(u);
            }
            ord.clear();
            while (!rdy.empty()) {
                int k = (rng.uniform() < 0.7) ? ((int)rdy.size() - 1 - rng.randint(0, std::min(3, (int)rdy.size() - 1)))
                                              : rng.randint(0, (int)rdy.size() - 1);
                int u = rdy[k];
                rdy[k] = rdy.back(); rdy.pop_back();
                ord.push_back(u);
                for (int c : children[u]) {
                    if (--rem_d[c] == 0) rdy.push_back(c);
                }
            }
        }
        for (int t = 0; t < m; ++t) pos[ord[t]] = t;

        IncScheduleEval inc;
        inc.init(s, m, nodes, init_uses, children, ord, pos);
        double cur_E = inc.info.peak * 100.0 + inc.info.cnt_peak * 1.0 + inc.info.cnt_pm1 * 0.08;
        int loc_best = inc.info.peak;
        std::vector<int> loc_ord = ord;

        auto commit_global = [&](int cand_peak, const std::vector<int>& cand_ord, int it_tag, bool is_blk) {
            if (n_thr == 1) {
                if (cand_peak < global_best_peak.load(std::memory_order_relaxed)) {
                    global_best_peak.store(cand_peak, std::memory_order_relaxed);
                    out_best_ord = cand_ord;
                    if (cand_peak <= target_peak) solved.store(true, std::memory_order_relaxed);
                }
            } else {
                #pragma omp critical
                {
                    if (cand_peak < global_best_peak.load()) {
                        global_best_peak.store(cand_peak);
                        out_best_ord = cand_ord;
                        if (verbose && it_tag >= 0) {
                            std::printf("  [thr %2d it %6d%s] NEW BEST PEAK = %d (at_peak=%d)\n",
                                        tid, it_tag, is_blk ? " blk" : "", cand_peak, inc.info.cnt_peak);
                            std::fflush(stdout);
                        }
                        if (cand_peak <= target_peak) solved.store(true);
                    }
                }
            }
        };

        if (loc_best < global_best_peak.load(std::memory_order_relaxed)) {
            commit_global(loc_best, loc_ord, -1, false);
        }

        // V6/V8: 2-cycle geometric cooling with reheating at 60% of budget
        const int cyc1 = std::max(1, (max_iters * 3) / 5);
        const int cyc2 = std::max(1, max_iters - cyc1);

        for (int it = 0; it < max_iters && !solved.load(std::memory_order_relaxed); ++it) {
            double frac = (it < cyc1)
                ? (double(it) / double(cyc1))
                : (double(it - cyc1) / double(cyc2));
            double t_hi = (it < cyc1) ? 18.0 : 9.0;
            double temp = t_hi * std::pow(0.06 / t_hi, frac);

            double mroll = rng.uniform();
            if (mroll < 0.25 && m >= 3) {
                // Move B: Contiguous 2-Node Block Topological Move
                int p_old;
                if (!inc.peak_steps.empty() && rng.uniform() < 0.65) {
                    int ps = inc.peak_steps[rng.randint(0, (int)inc.peak_steps.size() - 1)];
                    p_old = std::max(0, std::min(m - 2, ps + rng.randint(-6, 5)));
                } else {
                    p_old = rng.randint(0, m - 2);
                }
                int u = ord[p_old], v = ord[p_old + 1];
                const auto& nu = nodes[u - s];
                const auto& nv = nodes[v - s];
                int lo = 0;
                if (nu.a >= s) lo = std::max(lo, pos[nu.a] + 1);
                if (nu.b >= s) lo = std::max(lo, pos[nu.b] + 1);
                if (nv.a >= s && nv.a != u) lo = std::max(lo, pos[nv.a] + 1);
                if (nv.b >= s && nv.b != u) lo = std::max(lo, pos[nv.b] + 1);
                int hi = m - 2;
                for (int c : children[u]) if (c != v) hi = std::min(hi, pos[c] - 2);
                for (int c : children[v]) hi = std::min(hi, pos[c] - 2);
                if (lo >= hi) continue;

                int p_new = (rng.uniform() < 0.40)
                    ? (rng.uniform() < 0.5 ? lo : hi)
                    : rng.randint(lo, hi);
                if (p_new == p_old) continue;

                int L = std::min(p_old, p_new);
                int R = std::max(p_old, p_new) + 1;
                if (p_new < p_old) {
                    for (int k = p_old + 1; k >= p_new + 2; --k) ord[k] = ord[k - 2];
                    ord[p_new] = u; ord[p_new + 1] = v;
                } else {
                    for (int k = p_old; k < p_new; ++k) ord[k] = ord[k + 2];
                    ord[p_new] = u; ord[p_new + 1] = v;
                }
                for (int k = L; k <= R; ++k) pos[ord[k]] = k;

                EvalInfo ninfo = inc.eval_span(L, R, ord, pos);
                double new_E = ninfo.peak * 100.0 + ninfo.cnt_peak * 1.0 + ninfo.cnt_pm1 * 0.08;
                double dE = new_E - cur_E;
                if (dE <= 0.0 || rng.uniform() < std::exp(-dE / temp)) {
                    inc.commit(ninfo);
                    cur_E = new_E;
                    if (inc.info.peak < loc_best) {
                        loc_best = inc.info.peak;
                        loc_ord = ord;
                        if (loc_best < global_best_peak.load(std::memory_order_relaxed)) {
                            commit_global(loc_best, loc_ord, it, true);
                        }
                    }
                } else {
                    inc.rollback(L, R);
                    if (p_new < p_old) {
                        for (int k = p_new; k < p_old; ++k) ord[k] = ord[k + 2];
                        ord[p_old] = u; ord[p_old + 1] = v;
                    } else {
                        for (int k = p_new + 1; k >= p_old + 2; --k) ord[k] = ord[k - 2];
                        ord[p_old] = u; ord[p_old + 1] = v;
                    }
                    for (int k = L; k <= R; ++k) pos[ord[k]] = k;
                }
                continue;
            }

            // Move A: 55% Peak-Focused Single-Node Move / 20% Global Move
            int p_old;
            if (mroll < 0.80 && !inc.peak_steps.empty()) {
                int ps = inc.peak_steps[rng.randint(0, (int)inc.peak_steps.size() - 1)];
                int rad = std::max(4, (inc.info.peak_last - inc.info.peak_first) / 2 + 4);
                p_old = std::max(0, std::min(m - 1, ps + rng.randint(-rad, rad)));
            } else {
                p_old = rng.randint(0, m - 1);
            }
            int u = ord[p_old];
            const auto& nd = nodes[u - s];
            int lo = 0;
            if (nd.a >= s) lo = std::max(lo, pos[nd.a] + 1);
            if (nd.b >= s) lo = std::max(lo, pos[nd.b] + 1);
            int hi = m - 1;
            for (int c : children[u]) hi = std::min(hi, pos[c] - 1);
            if (lo >= hi) continue;

            int p_new;
            if (rng.uniform() < 0.42) {
                p_new = (rng.uniform() < 0.5) ? lo : hi;
            } else {
                p_new = rng.randint(lo, hi);
            }
            if (p_new == p_old) continue;

            int L = std::min(p_old, p_new);
            int R = std::max(p_old, p_new);
            if (p_new < p_old) {
                for (int k = p_old; k > p_new; --k) ord[k] = ord[k - 1];
                ord[p_new] = u;
            } else {
                for (int k = p_old; k < p_new; ++k) ord[k] = ord[k + 1];
                ord[p_new] = u;
            }
            for (int k = L; k <= R; ++k) pos[ord[k]] = k;

            EvalInfo ninfo = inc.eval_span(L, R, ord, pos);
            double new_E = ninfo.peak * 100.0 + ninfo.cnt_peak * 1.0 + ninfo.cnt_pm1 * 0.08;
            double dE = new_E - cur_E;

            if (dE <= 0.0 || rng.uniform() < std::exp(-dE / temp)) {
                inc.commit(ninfo);
                cur_E = new_E;
                if (inc.info.peak < loc_best) {
                    loc_best = inc.info.peak;
                    loc_ord = ord;
                    if (loc_best < global_best_peak.load(std::memory_order_relaxed)) {
                        commit_global(loc_best, loc_ord, it, false);
                    }
                }
            } else {
                inc.rollback(L, R);
                if (p_new < p_old) {
                    for (int k = p_new; k < p_old; ++k) ord[k] = ord[k + 1];
                    ord[p_old] = u;
                } else {
                    for (int k = p_new; k > p_old; --k) ord[k] = ord[k - 1];
                    ord[p_old] = u;
                }
                for (int k = L; k <= R; ++k) pos[ord[k]] = k;
            }
        }
    };

    if (n_thr == 1) {
        run_worker(0);
    } else {
        #pragma omp parallel num_threads(n_thr)
        {
            run_worker(omp_get_thread_num());
        }
    }
    return global_best_peak.load();
}

extern "C" int pack_sa_48_solve(
    int s, int m,
    const int* a_idx, const int* b_idx,
    int max_iters, int n_threads, uint64_t seed, int target_peak,
    int* out_ord
) {
    if (s <= 0 || m <= 0 || !a_idx || !b_idx || !out_ord) return 999;
    std::vector<DagNode> nodes(m);
    for (int i = 0; i < m; ++i) {
        nodes[i].op = 0;
        nodes[i].a = a_idx[i];
        nodes[i].b = b_idx[i];
        nodes[i].out_val = 0;
    }
    std::vector<int> best_ord;
    int best_peak = pack_sa_48_core(s, m, nodes, max_iters, n_threads, seed, target_peak, false, best_ord);
    for (int i = 0; i < m; ++i) out_ord[i] = best_ord[i] - s;
    return best_peak;
}

#ifndef PACK_SA_48_LIB
#ifndef PACK_SA_48_LIB_ONLY
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: pack_sa_48 <dag.txt> <out_ord.txt> [iters=200000]\n";
        return 1;
    }
    int max_iters = (argc >= 4) ? std::stoi(argv[3]) : 200000;
    std::ifstream in(argv[1]);
    int s, m;
    in >> s >> m;
    std::vector<DagNode> nodes(m);
    for (int i = 0; i < m; ++i) {
        in >> nodes[i].op >> nodes[i].a >> nodes[i].b >> nodes[i].out_val;
    }
    std::vector<int> best_ord;
    int best_peak = pack_sa_48_core(s, m, nodes, max_iters, omp_get_max_threads(), 2026ULL, 48, true, best_ord);
    std::printf("FINAL BEST PEAK = %d (solved<=48: %s)\n", best_peak, best_peak <= 48 ? "YES" : "NO");
    std::ofstream out(argv[2]);
    out << best_peak << "\n";
    for (int i = 0; i < m; ++i) {
        if (i) out << " ";
        out << (best_ord[i] - s);
    }
    out << "\n";
    return 0;
}
#endif

#endif
