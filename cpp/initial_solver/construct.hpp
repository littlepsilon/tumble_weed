#pragma once
#include <numeric>
#include "solver_types.hpp"
#include <algorithm>
#include <cmath>

namespace tumbleweed {

// Register-Aware Mid-Bit Bilinear + LRU-Windowed F1 + Divmod-MITM Constructor (v12):
// Maintains the 1-step forward closure F1 over a register-bounded active pool `W`
// (`|W| <= max_live`, default ~100-110: pinned mid-bit spine + LRU working set prioritizing <=38b
// values so F1 stays dense in 20..36b and 50..60b products instead of wasting slots on >38b values).
// Combines two complementary synthesis engines per target:
//   (A) Unified 8-layer backward beam (nearest alive diff, nearest F1 anchor diff, alive divmod)
//   (B) Mid-Bit Bilinear Jump (`midbit_bilinear_synth`):
//       - F1 x F1 near-product MITM: searches `a in avail U F1`, `q in F1` via binary search on `sf1`
//         so `m = a * q` jumps directly from 25..35b -> 55..60b, skipping the 40..49b ladder
//       - Small-remainder F1 divisor split: mid-bit `a in F1` (24..36b) where `|tgt - a*q| <= 21b` or in F1
// Exact 64-bit unsigned divmod via 128-bit Granlund-Montgomery magic multiplier (3 cycles, avoids divq)
struct FastDivMod64 {
    u64 d = 1;
    u64 m = 0;
    uint8_t s = 0;
    static inline FastDivMod64 make(u64 div) {
        FastDivMod64 f;
        f.d = div ? div : 1ULL;
        if (f.d == 1ULL) return f;
        int l = 63 - __builtin_clzll(f.d);
        if ((f.d & (f.d - 1ULL)) == 0ULL) {
            f.m = 0ULL;
            f.s = (uint8_t)l;
        } else {
            f.s = (uint8_t)l;
            // Exact Granlund-Montgomery: M = floor((2^(64+l+1) - 1) / d) + 1 in (2^64, 2^65)
            // Storing low 64 bits m = M - 2^64 guarantees q = (hi + ((n - hi) >> 1)) >> l == n / d!
            u128 num = (u128(1) << (64 + l + 1)) - 1;
            f.m = (u64)(num / f.d) + 1ULL;
        }
        return f;
    }
    inline void divmod(u64 n, u64& q, u64& r) const {
        if (m == 0ULL) {
            q = n >> s;
            r = n - (q << s);
        } else {
            u64 hi = (u64)(((u128)n * m) >> 64);
            q = (hi + ((n - hi) >> 1)) >> s;
            u64 p = q * d;
            if (p > n) { --q; p -= d; }
            else if (n - p >= d) { ++q; p += d; }
            r = n - p;
        }
    }
};

struct IncF1Pool {
    struct Rec {
        uint8_t op;
        u64 a, b, out;
    };
    u64 lim = 0;
    vector<u64> avail;
    vector<FastDiv64> fdiv;
    vector<u64> sa;
    vector<FastDivMod64> sa_dm;
    FlatMap64 seen;
    FlatMap64 f1_map;
    vector<Rec> f1_list;
    vector<u64> sf1;
    size_t built_n = 0;
    size_t sorted_f1_n = 0;
    bool sf1_dirty = true;

    void init(u64 limit, const vector<u64>& init_vals) {
        lim = limit;
        avail.clear();
        fdiv.clear();
        sa.clear();
        sa_dm.clear();
        seen.clear();
        f1_map.clear();
        f1_list.clear();
        sf1.clear();
        built_n = 0;
        sorted_f1_n = 0;
        sf1_dirty = true;
        if (seen.tab.size() < 512) seen.reserve(256);
        if (f1_map.tab.size() < 65536) f1_map.reserve(32768);
        f1_list.reserve(32768);
        sf1.reserve(32768);
        for (u64 v : init_vals) add_alive(v);
    }

    inline bool has_seen(u64 x) const { return seen.find(x) != nullptr; }

    inline void add_alive(u64 v) {
        if (v == 0 || v > lim || has_seen(v)) return;
        int id = (int)avail.size();
        seen.emplace(v, id);
        avail.push_back(v);
        fdiv.push_back(FastDiv64::make(v));
    }

    inline void offer_f1(u64 out, uint8_t op, u64 a, u64 b) {
        if (out == 0 || out > lim || has_seen(out)) return;
        if (f1_map.find(out) != nullptr) return;
        int idx = (int)f1_list.size();
        f1_list.push_back({op, a, b, out});
        f1_map.emplace(out, idx);
        sf1_dirty = true;
    }

    void sync_f1() {
        size_t n = avail.size();
        for (size_t i = built_n; i < n; ++i) {
            u64 vi = avail[i];
            const FastDiv64& fdi = fdiv[i];
            for (size_t j = 0; j <= i; ++j) {
                u64 x = vi, y = avail[j];
                const FastDiv64* fdy = &fdiv[j];
                if (x < y) {
                    swap(x, y);
                    fdy = &fdi;
                }
                if (x + y <= lim) offer_f1(x + y, OP_ADD, x, y);
                if (x > y) offer_f1(x - y, OP_SUB, x, y);
                if ((u128)x * y <= lim) offer_f1(x * y, OP_MUL, x, y);
                u64 q;
                if (y > 1 && fdy->divides(x, q)) offer_f1(q, OP_DIV, x, y);
            }
        }
        if (n > built_n) {
            sa = avail;
            sort(sa.begin(), sa.end());
            sa_dm.resize(sa.size());
            for (size_t k = 0; k < sa.size(); ++k) sa_dm[k] = FastDivMod64::make(sa[k]);
        }
        built_n = n;
        if (sf1_dirty) {
            size_t tot = f1_list.size();
            if (sorted_f1_n == 0 || sorted_f1_n > tot) {
                sf1.resize(tot);
                for (size_t i = 0; i < tot; ++i) sf1[i] = f1_list[i].out;
                sort(sf1.begin(), sf1.end());
            } else if (tot > sorted_f1_n) {
                size_t old_n = sf1.size();
                sf1.resize(old_n + (tot - sorted_f1_n));
                for (size_t i = sorted_f1_n; i < tot; ++i) sf1[old_n + (i - sorted_f1_n)] = f1_list[i].out;
                sort(sf1.begin() + (ptrdiff_t)old_n, sf1.end());
                inplace_merge(sf1.begin(), sf1.begin() + (ptrdiff_t)old_n, sf1.end());
            }
            sorted_f1_n = tot;
            sf1_dirty = false;
        }
    }

    inline const Rec* find_f1(u64 x) const {
        const auto* slot = f1_map.find(x);
        return slot ? &f1_list[slot->second] : nullptr;
    }
};

// Reconstruct a single target using an 8-layer unified F1-approx + Divmod-MITM backward beam.
// Returns true and fills `out_steps` (in forward topological order) if cost <= max_cost.
inline bool beam_synthesize_target(
    u64 tgt,
    const IncF1Pool& pool,
    const vector<u64>& sa,
    int beam_w,
    int max_cost,
    Rng& rng,
    double jitter,
    vector<Recipe>& out_steps,
    const FlatMap64* syn_map = nullptr
) {
    out_steps.clear();
    if (pool.has_seen(tgt)) return true;
    if (const auto* r = pool.find_f1(tgt)) {
        out_steps.push_back({r->op, r->a, r->b, r->out});
        return true;
    }

    struct BNode {
        u64 val;
        int parent;
        int cost;
        uint8_t n_rec;
        Recipe recs[3];
        double score;
    };

    // Pre-allocated thread_local scratch buffers (eliminates ~5,000 malloc/free/memset per trial!)
    thread_local vector<BNode> nodes;
    thread_local vector<int> frontier, next_frontier;
    thread_local FlatMap64 best_c(2048);
    thread_local vector<pair<float, int>> sc_nf;

    nodes.clear();
    if (nodes.capacity() < 1024) nodes.reserve(1024);
    nodes.push_back({tgt, -1, 0, 0, {}, 0.0});
    frontier.clear();
    frontier.push_back(0);
    next_frontier.clear();
    best_c.clear();
    best_c.emplace(tgt, 0);

    int best_tot = max_cost + 1;
    int best_leaf = -1;
    uint8_t best_leaf_n = 0;
    Recipe best_leaf_recs[4];

    auto record_hit = [&](int par, int tot, uint8_t nr, const Recipe* rr) {
        if (tot >= best_tot) return;
        best_tot = tot;
        best_leaf = par;
        best_leaf_n = nr;
        for (uint8_t i = 0; i < nr; ++i) best_leaf_recs[i] = rr[i];
    };

    const int sa_n = (int)sa.size();
    const int sf1_n = (int)pool.sf1.size();
    const u64 lim = pool.lim;

    for (int layer = 0; layer < 8 && !frontier.empty(); ++layer) {
        next_frontier.clear();

        auto push_state = [&](u64 nv, int par, int nc, uint8_t nr, const Recipe* rr) {
            if (nv == 0 || nv > lim || nc >= best_tot) return;
            if (pool.has_seen(nv)) {
                record_hit(par, nc, nr, rr);
                return;
            }
            if (nc + 1 < best_tot) {
                if (const auto* f = pool.find_f1(nv)) {
                    Recipe tmp[4];
                    tmp[0] = {f->op, f->a, f->b, f->out};
                    for (uint8_t i = 0; i < nr; ++i) tmp[i + 1] = rr[i];
                    record_hit(par, nc + 1, nr + 1, tmp);
                    return;
                }
            }
            auto* it = best_c.find(nv);
            if (it && it->second <= nc) return;
            best_c[nv] = nc;
            double sc = (double)nc + 0.16 * (double)bit_len(nv) + (jitter > 0.0 ? rng.uniform() * jitter : 0.0);
            if (syn_map) {
                if (const auto* sp = syn_map->find(nv)) {
                    sc -= min(2.4, 0.08 * (double)sp->second);
                }
            }
            int id = (int)nodes.size();
            BNode bn{nv, par, nc, nr, {}, sc};
            for (uint8_t i = 0; i < nr; ++i) bn.recs[i] = rr[i];
            nodes.push_back(bn);
            next_frontier.push_back(id);
        };

        for (int ni : frontier) {
            int c0 = nodes[ni].cost;
            u64 y = nodes[ni].val;
            if (c0 + 1 >= best_tot) continue;
            int yb = bit_len(y);

            // 1) Nearest alive diff (1 op)
            int idx_a = (int)(lower_bound(sa.begin(), sa.end(), y) - sa.begin());
            for (int k = max(0, idx_a - 2); k < min(sa_n, idx_a + 2); ++k) {
                u64 a = sa[k];
                if (a == y) continue;
                u64 d = (y > a) ? (y - a) : (a - y);
                if (bit_len(d) <= yb - 2 || pool.has_seen(d) || pool.find_f1(d)) {
                    Recipe r = (y > a) ? Recipe{OP_ADD, a, d, y} : Recipe{OP_SUB, a, d, y};
                    push_state(d, ni, c0 + 1, 1, &r);
                }
            }

            // 2) Nearest F1 anchor diff (2 ops)
            if (c0 + 2 < best_tot && sf1_n > 0) {
                int idx_f = (int)(lower_bound(pool.sf1.begin(), pool.sf1.end(), y) - pool.sf1.begin());
                for (int k = max(0, idx_f - 2); k < min(sf1_n, idx_f + 2); ++k) {
                    u64 anc = pool.sf1[k];
                    if (anc == y) continue;
                    u64 d = (y > anc) ? (y - anc) : (anc - y);
                    if (bit_len(d) <= yb - 3 || pool.has_seen(d) || pool.find_f1(d)) {
                        const auto* fr = pool.find_f1(anc);
                        if (!fr) continue;
                        Recipe rr[2] = {
                            {fr->op, fr->a, fr->b, fr->out},
                            (y > anc) ? Recipe{OP_ADD, anc, d, y} : Recipe{OP_SUB, anc, d, y}
                        };
                        push_state(d, ni, c0 + 2, 2, rr);
                    }
                }
            }

            // 3) Divmod by alive a (division-free Granlund-Montgomery FastDivMod64!)
            if (c0 + 2 < best_tot) {
                const bool use_dm = (pool.sa_dm.size() == sa.size());
                for (int k = 0; k < sa_n; ++k) {
                    u64 a = sa[k];
                    if (a <= 1) continue;
                    if (a >= y) break;
                    u64 q, r;
                    if (use_dm) pool.sa_dm[k].divmod(y, q, r);
                    else { q = y / a; r = y - q * a; }
                    if (r == 0) {
                        Recipe rr[1] = {{OP_MUL, a, q, y}};
                        push_state(q, ni, c0 + 1, 1, rr);
                    } else {
                        u64 m = y - r;
                        if (pool.has_seen(r)) {
                            Recipe rr[2] = {{OP_MUL, a, q, m}, {OP_ADD, m, r, y}};
                            push_state(q, ni, c0 + 2, 2, rr);
                        } else if (c0 + 3 < best_tot) {
                            if (const auto* fr = pool.find_f1(r)) {
                                Recipe rr[3] = {{fr->op, fr->a, fr->b, fr->out}, {OP_MUL, a, q, m}, {OP_ADD, m, r, y}};
                                push_state(q, ni, c0 + 3, 3, rr);
                            }
                        }
                        u64 r2 = a - r;
                        if (y + r2 <= lim) {
                            u64 m2 = y + r2;
                            if (pool.has_seen(r2)) {
                                Recipe rr[2] = {{OP_MUL, a, q + 1, m2}, {OP_SUB, m2, r2, y}};
                                push_state(q + 1, ni, c0 + 2, 2, rr);
                            } else if (c0 + 3 < best_tot) {
                                if (const auto* fr2 = pool.find_f1(r2)) {
                                    Recipe rr[3] = {{fr2->op, fr2->a, fr2->b, fr2->out}, {OP_MUL, a, q + 1, m2}, {OP_SUB, m2, r2, y}};
                                    push_state(q + 1, ni, c0 + 3, 3, rr);
                                }
                            }
                        }
                    }
                }
            }
        }

        if ((int)next_frontier.size() > beam_w) {
            sc_nf.clear();
            for (int id : next_frontier) sc_nf.emplace_back((float)nodes[id].score, id);
            nth_element(sc_nf.begin(), sc_nf.begin() + beam_w, sc_nf.end(),
                        [](const auto& a, const auto& b) { return a.first < b.first; });
            next_frontier.resize(beam_w);
            for (int k = 0; k < beam_w; ++k) next_frontier[k] = sc_nf[k].second;
        }
        frontier.swap(next_frontier);
    }

    if (best_leaf < 0) return false;
    for (uint8_t i = 0; i < best_leaf_n; ++i) out_steps.push_back(best_leaf_recs[i]);
    for (int cur = best_leaf; cur >= 0; cur = nodes[cur].parent) {
        for (uint8_t i = 0; i < nodes[cur].n_rec; ++i) {
            out_steps.push_back(nodes[cur].recs[i]);
        }
    }
    return true;
}

inline double fast_f1_cost_est(u64 x, const IncF1Pool& pool) {
    if (x == 0 || x > pool.lim) return 99.0;
    if (pool.has_seen(x)) return 0.0;
    if (pool.find_f1(x)) return 1.0;
    double best = 2.0 + 0.14 * (double)bit_len(x);
    int sf_n = (int)pool.sf1.size();
    if (sf_n > 0) {
        int if1 = (int)(lower_bound(pool.sf1.begin(), pool.sf1.end(), x) - pool.sf1.begin());
        for (int k = max(0, if1 - 1); k < min(sf_n, if1 + 1); ++k) {
            u64 d = (x > pool.sf1[k]) ? (x - pool.sf1[k]) : (pool.sf1[k] - x);
            if (d == 0) return 1.0;
            if (pool.has_seen(d)) return 2.0;
            if (pool.find_f1(d)) best = min(best, 3.0);
            else best = min(best, 3.0 + 0.14 * (double)bit_len(d));
        }
    }
    return best;
}

// Mid-Bit Bilinear Jump Synthesizer:
// Jumps directly from 25..35b factors to 55..60b targets via:
//   (A) F1 x F1 near-product MITM (`a in avail U F1, q in F1 -> m = a*q, small residual r = |tgt - m|`)
//   (B) Small-remainder F1 divisor split (`a in F1 (24..36b)` with `|tgt - a*q| <= 21b` or in F1)
inline bool midbit_bilinear_synth(
    u64 tgt,
    const IncF1Pool& pool,
    const vector<u64>& sa,
    int max_cost,
    Rng& rng,
    vector<Recipe>& out_steps
) {
    int tb = bit_len(tgt);
    if (tb < 38 || pool.sf1.empty()) return false;
    const auto& sf1 = pool.sf1;
    const int sf_n = (int)sf1.size();
    const u64 lim = pool.lim;

    struct Cand {
        double score;
        u64 a, q, r;
        uint8_t base_cost;
        bool a_f1, q_known, sub_r;
    };
    vector<Cand> top;
    top.reserve(32);
    double worst_top = 1e9;
    const int TOP_K = 14;

    auto push_cand = [&](const Cand& c) {
        if ((int)top.size() < TOP_K) {
            top.push_back(c);
            if ((int)top.size() == TOP_K) {
                sort(top.begin(), top.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });
                worst_top = top.back().score;
            }
        } else if (c.score < worst_top) {
            top.back() = c;
            sort(top.begin(), top.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });
            worst_top = top.back().score;
        }
    };

    // A1) a in sa (0 op), q in sf1 (1 op) — division-free via pool.sa_dm!
    const bool use_dm = (pool.sa_dm.size() == sa.size());
    for (size_t ai = 0; ai < sa.size(); ++ai) {
        u64 a = sa[ai];
        if (a < 16 || a >= tgt) continue;
        u64 q0, r0_tmp;
        if (use_dm) pool.sa_dm[ai].divmod(tgt, q0, r0_tmp);
        else q0 = tgt / a;
        int iq = (int)(lower_bound(sf1.begin(), sf1.end(), q0) - sf1.begin());
        for (int k = max(0, iq - 1); k < min(sf_n, iq + 1); ++k) {
            u64 q = sf1[k];
            if (q <= 1 || (u128)a * q > lim) continue;
            u64 m = a * q;
            if (m == tgt) { push_cand({2.0, a, q, 0, 2, false, true, false}); continue; }
            u64 r = (tgt > m) ? (tgt - m) : (m - tgt);
            int rb = bit_len(r);
            if (rb > tb - 16) continue;
            double lb = 3.0 + 0.13 * (double)rb;
            if ((int)top.size() >= TOP_K && lb >= worst_top) continue;
            push_cand({3.0 + fast_f1_cost_est(r, pool), a, q, r, 3, false, true, (m > tgt)});
        }
    }

    // A2) a in sf1 (1 op, up to ~2*sqrt(tgt)), q in sf1 (1 op) + Mode B small-remainder divisor split
    //     FP64 pipelined vdivsd (~8x faster than u64 divq!) + monotone downward galloping pointer `iq`!
    u64 root = (u64)sqrt((double)tgt);
    u64 a_min = max<u64>(1ULL << 16, root >> 10);
    u64 a_max = min<u64>(lim, root << 2);
    int lo_i = (int)(lower_bound(sf1.begin(), sf1.end(), a_min) - sf1.begin());
    int hi_i = (int)(upper_bound(sf1.begin(), sf1.end(), a_max) - sf1.begin());
    int span = hi_i - lo_i;
    int stride = max(1, span / 1600);
    const double d_tgt = (double)tgt;
    int iq = sf_n;
    for (int i = lo_i; i < hi_i; i += stride) {
        u64 a = sf1[i];
        // Fast exact q0 via FP64 division (q0 <= 2^44 < 2^53 -> exact within +-1, verified by 1 mul!)
        u64 q0 = (u64)(d_tgt / (double)a);
        u64 pa = q0 * a;
        if (pa > tgt) { --q0; pa -= a; }
        else if (tgt - pa >= a) { ++q0; pa += a; }
        // Gallop downward from previous `iq` since `q0` is strictly decreasing with `a`!
        if (iq > 0 && sf1[iq - 1] >= q0) {
            int step = 1;
            while (iq - step > 0 && sf1[iq - step - 1] >= q0) {
                iq -= step;
                step <<= 1;
            }
            int lo_b = max(0, iq - step);
            iq = (int)(lower_bound(sf1.begin() + lo_b, sf1.begin() + iq, q0) - sf1.begin());
        }
        for (int k = max(0, iq - 1); k < min(sf_n, iq + 1); ++k) {
            u64 q = sf1[k];
            if (q <= 1 || (u128)a * q > lim) continue;
            u64 m = a * q;
            if (m == tgt) { push_cand({3.0, a, q, 0, 3, true, true, false}); continue; }
            u64 r = (tgt > m) ? (tgt - m) : (m - tgt);
            int rb = bit_len(r);
            if (rb > tb - 18) continue;
            double lb = 4.0 + 0.13 * (double)rb;
            if ((int)top.size() >= TOP_K && lb >= worst_top) continue;
            push_cand({4.0 + fast_f1_cost_est(r, pool), a, q, r, 4, true, true, (m > tgt)});
        }
        int ab = bit_len(a);
        if (ab >= 24 && ab <= 36) {
            u64 r = tgt - pa;
            u64 r2 = a - r;
            bool use_sub = (r2 < r && tgt + r2 <= lim);
            u64 rb_val = use_sub ? r2 : r;
            u64 q_val = use_sub ? (q0 + 1) : q0;
            if (rb_val == 0) {
                push_cand({2.0 + fast_f1_cost_est(q_val, pool), a, q_val, 0, 2, true, false, false});
            } else if (bit_len(rb_val) <= 21 || pool.has_seen(rb_val) || pool.find_f1(rb_val)) {
                double sc = 3.0 + fast_f1_cost_est(q_val, pool) + fast_f1_cost_est(rb_val, pool);
                if ((int)top.size() < TOP_K || sc < worst_top) {
                    push_cand({sc, a, q_val, rb_val, 3, true, false, use_sub});
                }
            }
        }
    }

    if (top.empty()) return false;
    sort(top.begin(), top.end(), [](const Cand& x, const Cand& y) { return x.score < y.score; });

    int best_cost = max_cost + 1;
    vector<Recipe> best_seq;
    int n_eval = min((int)top.size(), 6);

    for (int ci = 0; ci < n_eval; ++ci) {
        const auto& c = top[ci];
        if ((int)c.base_cost >= best_cost) continue;

        vector<Recipe> prefix;
        unordered_set<u64> lseen;
        auto add_f1_rec = [&](u64 v) -> bool {
            if (pool.has_seen(v) || lseen.count(v)) return true;
            const auto* fr = pool.find_f1(v);
            if (!fr) return false;
            prefix.push_back({fr->op, fr->a, fr->b, fr->out});
            lseen.insert(v);
            return true;
        };
        if (c.a_f1 && !add_f1_rec(c.a)) continue;
        if (c.q_known) {
            if (!add_f1_rec(c.q)) continue;
        } else {
            int cap_q = best_cost - 1 - (int)prefix.size() - (c.r ? 2 : 1);
            if (cap_q < 0) continue;
            vector<Recipe> seq_q;
            if (!pool.has_seen(c.q) && !lseen.count(c.q)) {
                if (!beam_synthesize_target(c.q, pool, sa, 14, cap_q, rng, 0.0, seq_q)) continue;
                for (const auto& rr : seq_q)
                    if (!pool.has_seen(rr.out) && lseen.insert(rr.out).second) prefix.push_back(rr);
            }
        }

        u64 m = c.a * c.q;
        if (c.r == 0) {
            int tot = (int)prefix.size() + (pool.has_seen(m) ? 0 : 1);
            if (tot < best_cost) {
                best_cost = tot;
                best_seq = prefix;
                if (!pool.has_seen(m)) best_seq.push_back({OP_MUL, c.a, c.q, m});
            }
            continue;
        }

        int cap_r = best_cost - 1 - (int)prefix.size() - 2;
        if (cap_r < 0) continue;
        vector<Recipe> seq_r;
        if (!lseen.count(c.r) && !pool.has_seen(c.r)) {
            if (!beam_synthesize_target(c.r, pool, sa, 16, cap_r, rng, 0.0, seq_r)) continue;
        }

        vector<Recipe> comb = prefix;
        for (const auto& rr : seq_r)
            if (!pool.has_seen(rr.out) && lseen.insert(rr.out).second) comb.push_back(rr);
        if (!pool.has_seen(m) && lseen.insert(m).second) comb.push_back({OP_MUL, c.a, c.q, m});
        comb.push_back({c.sub_r ? OP_SUB : OP_ADD, m, c.r, tgt});

        if ((int)comb.size() < best_cost) {
            best_cost = (int)comb.size();
            best_seq = move(comb);
        }
    }

    if (best_cost <= max_cost) {
        out_steps = move(best_seq);
        return true;
    }
    return false;
}


// Multi-Target Joint Reverse Subgoal Table (used by Joint-Reverse cold mode):
inline void build_goal_synergy(
    const vector<u64>& rem,
    const IncF1Pool& pool,
    const vector<u64>& sa,
    FlatMap64& syn_map
) {
    syn_map.clear();
    if (rem.size() < 2) return;
    syn_map.reserve(rem.size() * 48 + 128);
    auto add_w = [&](u64 v, int w) {
        if (v == 0 || v > pool.lim || pool.has_seen(v)) return;
        if (auto* it = syn_map.find(v)) {
            it->second = min(60, it->second + w);
        } else {
            syn_map.emplace(v, w);
        }
    };
    const int sa_n = (int)sa.size();
    for (u64 t : rem) {
        add_w(t, 30);
        int tb = bit_len(t);
        int idx_a = (int)(lower_bound(sa.begin(), sa.end(), t) - sa.begin());
        for (int k = max(0, idx_a - 2); k < min(sa_n, idx_a + 2); ++k) {
            u64 a = sa[k];
            if (a == t) continue;
            u64 d = (t > a) ? (t - a) : (a - t);
            if (bit_len(d) <= tb - 3) add_w(d, 14);
        }
        const bool use_dm = (pool.sa_dm.size() == sa.size());
        for (int k = 0; k < sa_n; ++k) {
            u64 a = sa[k];
            if (a < 3) continue;
            if (a >= t) break;
            u64 q, r;
            if (use_dm) pool.sa_dm[k].divmod(t, q, r);
            else { q = t / a; r = t - q * a; }
            if (r == 0) {
                add_w(q, 18);
            } else {
                if (pool.has_seen(r)) add_w(q, 12);
                else if (bit_len(r) <= 22) add_w(r, 8);
                u64 r2 = a - r;
                if (t + r2 <= pool.lim) {
                    if (pool.has_seen(r2)) add_w(q + 1, 12);
                    else if (bit_len(r2) <= 22) add_w(r2, 8);
                }
            }
        }
    }
}

// Multi-Target Shared F1 Hub Selection (used by Joint-Reverse cold mode):
inline bool find_best_shared_f1_hub(
    const vector<u64>& rem,
    const IncF1Pool& pool,
    const vector<u64>& sa,
    Recipe& out_hub,
    int max_scan = 700
) {
    if (rem.size() < 3 || pool.sf1.empty()) return false;
    vector<u64> big_rem;
    big_rem.reserve(rem.size());
    for (u64 t : rem) if (bit_len(t) >= 40) big_rem.push_back(t);
    if (big_rem.size() < 3) return false;

    const auto& sf1 = pool.sf1;
    const int sf_n = (int)sf1.size();
    const u64 lim = pool.lim;
    const int B = (int)big_rem.size();

    vector<int> base_rb(B, 60);
    for (int i = 0; i < B; ++i) {
        u64 t = big_rem[i];
        int best_b = bit_len(t);
        for (u64 a : sa) {
            if (a < 16 || a >= t) continue;
            u64 q0 = t / a;
            int iq = (int)(lower_bound(sf1.begin(), sf1.end(), q0) - sf1.begin());
            for (int k = max(0, iq - 1); k < min(sf_n, iq + 1); ++k) {
                u64 q = sf1[k];
                if (q <= 1 || (u128)a * q > lim) continue;
                u64 m = a * q;
                u64 r = (t > m) ? (t - m) : (m - t);
                int rb = (r == 0) ? 0 : bit_len(r);
                if (rb < best_b) best_b = rb;
            }
        }
        base_rb[i] = best_b;
    }

    u64 h_min = 1ULL << 19;
    u64 h_max = min<u64>(lim, 1ULL << 36);
    int lo_i = (int)(lower_bound(sf1.begin(), sf1.end(), h_min) - sf1.begin());
    int hi_i = (int)(upper_bound(sf1.begin(), sf1.end(), h_max) - sf1.begin());
    int span = hi_i - lo_i;
    if (span <= 0) return false;
    int stride = max(1, span / max_scan);

    u64 best_h = 0;
    double best_gain = 0.0;
    int best_helped = 0;

    for (int idx = lo_i; idx < hi_i; idx += stride) {
        u64 h = sf1[idx];
        double gain = 0.0;
        int helped = 0;
        for (int i = 0; i < B; ++i) {
            u64 t = big_rem[i];
            if (h >= t) continue;
            u64 q0 = t / h;
            int iq = (int)(lower_bound(sf1.begin(), sf1.end(), q0) - sf1.begin());
            double tg = 0.0;
            for (int k = max(0, iq - 1); k < min(sf_n, iq + 1); ++k) {
                u64 q = sf1[k];
                if (q <= 1 || (u128)h * q > lim) continue;
                u64 m = h * q;
                u64 r = (t > m) ? (t - m) : (m - t);
                double g = 0.0;
                if (r == 0) g = 3.5;
                else if (pool.has_seen(r)) g = 2.8;
                else if (pool.find_f1(r)) g = 2.2;
                else {
                    int rb = bit_len(r);
                    if (rb + 4 <= base_rb[i] && rb <= 32) {
                        g = min(2.0, 0.16 * (double)(base_rb[i] - rb));
                    }
                }
                if (g > tg) tg = g;
            }
            if (tg >= 0.85) {
                gain += tg;
                ++helped;
            }
        }
        if (helped >= 2 && gain > best_gain) {
            best_gain = gain;
            best_helped = helped;
            best_h = h;
        }
    }

    if (best_h && best_helped >= 2 && best_gain >= 2.6) {
        if (const auto* fr = pool.find_f1(best_h)) {
            out_hub = {fr->op, fr->a, fr->b, fr->out};
            return true;
        }
    }
    return false;
}

// Complete Register-Aware Mid-Bit Bilinear Multi-Target Constructor (pure cold start).
// Prioritizes <=38b intermediates in the LRU working set (`max_live` ~98..110 across modes)
// so F1 stays packed with mid-bit (20..36b) values and 55..60b products without register spills.
inline bool rebuild_targets_f1_divmod(
    const Puzzle& p,
    const vector<u64>& avail_init,
    const vector<u64>& rem_targets,
    Rng& rng,
    Dag& out_added,
    int beam_w,
    int max_live
);


// GCD-Hub Anchor & Lean-Warmup Orthogonal Constructor (Experiment C3):
// Mines pairwise and 2nd-level target GCDs (>=16), greedily selects non-redundant
// high-savings GCD anchors, synthesizes & pins them smallest-first with a lean
// warmup (eliminating bloated 17-op power-of-2 spines on small/mid regimes), and
// keeps solved targets in `dyn` on <45b regimes for immediate target-to-target reuse.
inline Dag construct_gcd_forest_dag(const Puzzle& p, int mode, u64 seed, int beam_w = 18) {
    Rng rng(seed);
    u64 lim = p.limit;
    Dag code;
    code.reserve(360);
    unordered_set<u64> emitted(p.starts.begin(), p.starts.end());

    vector<u64> ts = p.needed_targets;
    sort(ts.begin(), ts.end());
    const int T = (int)ts.size();
    int max_tb = ts.empty() ? 0 : bit_len(ts.back());

    // Mine pairwise GCDs + 2nd-level GCDs
    unordered_map<u64, int> gcd_cnt;
    vector<u64> raw_gcds;
    for (int i = 0; i < T; ++i) {
        for (int j = i + 1; j < T; ++j) {
            u64 g = std::gcd(ts[i], ts[j]);
            if (g >= 16 && !emitted.count(g)) {
                if (gcd_cnt.emplace(g, 0).second) raw_gcds.push_back(g);
            }
        }
    }
    int ng1 = min((int)raw_gcds.size(), 80);
    for (int i = 0; i < ng1; ++i) {
        for (int j = i + 1; j < ng1; ++j) {
            u64 g = std::gcd(raw_gcds[i], raw_gcds[j]);
            if (g >= 16 && !emitted.count(g)) gcd_cnt.emplace(g, 0);
        }
    }
    vector<pair<double, u64>> scored_gcds;
    for (auto& kv : gcd_cnt) {
        u64 g = kv.first;
        int cnt = 0;
        for (u64 t : ts) if (t % g == 0) ++cnt;
        if (cnt >= 2) {
            double sc = (double)(cnt - 1) * (double)bit_len(g);
            if (binary_search(ts.begin(), ts.end(), g)) sc += 15.0;
            scored_gcds.push_back({sc, g});
        }
    }
    sort(scored_gcds.begin(), scored_gcds.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int max_hubs = (mode % 2 == 0) ? 10 : 6;
    vector<u64> chosen_hubs;
    vector<int> best_div_bits(T, 0);
    for (int step = 0; step < max_hubs; ++step) {
        u64 best_g = 0;
        double best_gain = 0.0;
        for (const auto& [sc, g] : scored_gcds) {
            (void)sc;
            int gb = bit_len(g);
            double gain = 0.0;
            int helped = 0;
            for (int i = 0; i < T; ++i) {
                if (ts[i] % g == 0 && gb > best_div_bits[i]) {
                    gain += (double)(gb - best_div_bits[i]);
                    ++helped;
                }
            }
            double net = gain - 0.85 * (double)gb;
            if (helped >= 2 && net > best_gain) {
                best_gain = net;
                best_g = g;
            }
        }
        if (best_g == 0 || best_gain < 6.0) break;
        chosen_hubs.push_back(best_g);
        int gb = bit_len(best_g);
        for (int i = 0; i < T; ++i) {
            if (ts[i] % best_g == 0 && gb > best_div_bits[i]) best_div_bits[i] = gb;
        }
    }
    sort(chosen_hubs.begin(), chosen_hubs.end());

    // Return empty if >=45b puzzle has no meaningful GCD anchors so caller falls back cleanly
    if (chosen_hubs.empty() && max_tb >= 45) return {};

    vector<u64> pinned = p.starts, dyn;
    unordered_set<u64> pin_set(p.starts.begin(), p.starts.end());
    int max_live = 104;
    bool filter_midbit = (max_tb >= 45);
    unordered_set<u64> tset(ts.begin(), ts.end());

    auto emit_op = [&](uint8_t op, u64 a, u64 b, bool is_pin) -> u64 {
        u64 out = eval_op(op, a, b, lim);
        if (out == 0) return 0;
        if (emitted.insert(out).second) code.push_back({op, a, b, out});
        if (is_pin) {
            if (pin_set.insert(out).second) pinned.push_back(out);
        } else if (!pin_set.count(out)) {
            if (!filter_midbit || (bit_len(out) <= 38 && !tset.count(out))) {
                auto it = find(dyn.begin(), dyn.end(), out);
                if (it != dyn.end()) dyn.erase(it);
                dyn.push_back(out);
            }
        }
        return out;
    };

    if (max_tb >= 8) {
        if (!emitted.count(1)) emit_op(OP_DIV, p.starts[0], p.starts[0], true);
        u64 v2 = emit_op(OP_ADD, 1, 1, true);
        if (v2 && v2 * 2 <= lim) emit_op(OP_ADD, v2, v2, true);
        if (mode % 2 == 1) {
            emit_op(OP_ADD, v2, 1, true);
            if (emitted.count(4)) emit_op(OP_ADD, 4, 4, true);
        }
    }

    IncF1Pool pool;
    vector<u64> live, sa;
    vector<Recipe> steps, best_steps;
    FlatMap64 syn_map(2048);

    auto solve_goal_list = [&](vector<u64> rem, bool pin_goals) {
        rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 x) { return emitted.count(x) > 0; }), rem.end());
        while (!rem.empty()) {
            int max_dyn = max(0, max_live - (int)pinned.size());
            if ((int)dyn.size() > max_dyn) {
                dyn.erase(dyn.begin(), dyn.begin() + ((int)dyn.size() - max_dyn));
            }
            live = pinned;
            live.insert(live.end(), dyn.begin(), dyn.end());
            pool.init(lim, live);
            pool.sync_f1();
            sa = pool.avail;
            sort(sa.begin(), sa.end());

            int best_ti = -1, best_cost = 999;
            best_steps.clear();
            for (int i = 0; i < (int)rem.size(); ++i) {
                if (const auto* f = pool.find_f1(rem[i])) {
                    best_ti = i; best_cost = 1; best_steps = {{f->op, f->a, f->b, f->out}}; break;
                }
            }
            if (best_ti < 0) {
                build_goal_synergy(rem, pool, sa, syn_map);
                unordered_set<u64> rem_set(rem.begin(), rem.end());
                double best_eff = 1e9;
                int R = (int)rem.size(), n_try = min(R, 24);
                int stride = max(1, R / n_try), off = rng.randint(0, max(0, stride - 1));
                for (int c = 0; c < n_try; ++c) {
                    int ti = (off + c * stride) % R;
                    int cap = min(best_cost + 1, 20);
                    if (beam_synthesize_target(rem[ti], pool, sa, beam_w, cap, rng, 0.12, steps, &syn_map)) {
                        double bonus = 0.0;
                        for (const auto& rr : steps) {
                            if (rr.out == rem[ti]) continue;
                            if (rem_set.count(rr.out)) bonus += 1.4;
                            else if (const auto* sp = syn_map.find(rr.out))
                                bonus += min(1.0, 0.045 * (double)sp->second);
                        }
                        double eff = (double)steps.size() - min(2.4, bonus);
                        if (eff < best_eff || (fabs(eff - best_eff) < 1e-9 && (int)steps.size() < best_cost)) {
                            best_eff = eff; best_cost = (int)steps.size(); best_ti = ti; best_steps = steps;
                        }
                    }
                }
            }
            if (best_ti < 0) {
                if (!beam_synthesize_target(rem[0], pool, sa, beam_w + 6, 36, rng, 0.0, best_steps, nullptr))
                    return;
                best_ti = 0;
            }
            u64 solved_goal = rem[best_ti];
            for (const auto& r : best_steps) emit_op(r.op, r.a, r.b, pin_goals && (r.out == solved_goal));
            rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 x) { return emitted.count(x) > 0; }), rem.end());
        }
    };

    if (!chosen_hubs.empty()) solve_goal_list(chosen_hubs, true);
    solve_goal_list(ts, false);
    return prune_recipes(p, code);
}

inline Dag construct_f1_divmod_dag(const Puzzle& p, int mode, u64 seed, int beam_w = 18, int max_live_in = 0) {
    if (mode == 1 || (mode >= 4 && (mode % 5) == 4)) {
        Dag gd = construct_gcd_forest_dag(p, mode, seed, beam_w);
        if (!gd.empty()) return gd;
    }
    Rng rng(seed);
    u64 lim = p.limit;
    Dag code;
    code.reserve(380);
    unordered_set<u64> emitted(p.starts.begin(), p.starts.end());

    // Diversify active window size across modes right along the spill-free boundary (98 / 108 / 102)
    static const int k_by_mode[3] = {98, 108, 102};
    int max_live = (max_live_in > 0) ? max_live_in : k_by_mode[mode % 3];

    vector<u64> pinned = p.starts;
    vector<u64> dyn;
    unordered_set<u64> pin_set(p.starts.begin(), p.starts.end());
    unordered_set<u64> tset(p.needed_targets.begin(), p.needed_targets.end());

    vector<u64> ts = p.needed_targets;
    sort(ts.begin(), ts.end());
    int max_tb = ts.empty() ? 0 : bit_len(ts.back());
    bool filter_midbit = (max_tb >= 45);

    auto emit_op = [&](uint8_t op, u64 a, u64 b, bool is_pin) -> u64 {
        u64 out = eval_op(op, a, b, lim);
        if (out == 0) return 0;
        if (emitted.insert(out).second) {
            code.push_back({op, a, b, out});
        }
        if (is_pin) {
            if (pin_set.insert(out).second) pinned.push_back(out);
        } else if (!pin_set.count(out)) {
            // On 60-bit puzzles, keep <=38b intermediates in `dyn` so F1 produces dense 55..60b products!
            if (!filter_midbit || (bit_len(out) <= 38 && !tset.count(out))) {
                auto it = find(dyn.begin(), dyn.end(), out);
                if (it != dyn.end()) dyn.erase(it);
                dyn.push_back(out);
            }
        }
        return out;
    };

    // Build compact high-leverage pinned spine rich in 10..34b values
    if (max_tb >= 8) {
        if (!emitted.count(1)) emit_op(OP_DIV, p.starts[0], p.starts[0], true);
        int m = mode % 4;
        if (m == 3) {
            // Lean Start-Native Spine: minimal small constants + native products of p.starts
            u64 v2 = emit_op(OP_ADD, 1, 1, true);
            if (v2 && v2 * 2 <= lim) emit_op(OP_ADD, v2, v2, true);
            u64 s0 = p.starts[0];
            u64 s0sq = ((u128)s0 * s0 <= lim) ? emit_op(OP_MUL, s0, s0, true) : 0;
            if (s0sq && (u128)s0sq * s0 <= lim) emit_op(OP_MUL, s0sq, s0, true);
            if (p.starts.size() >= 2) {
                u64 s1 = p.starts[1];
                if ((u128)s0 * s1 <= lim) emit_op(OP_MUL, s0, s1, true);
                if ((u128)s1 * s1 <= lim) emit_op(OP_MUL, s1, s1, true);
                if (s1 > s0) emit_op(OP_SUB, s1, s0, true);
                else if (s0 > s1) emit_op(OP_SUB, s0, s1, true);
                if (s0 <= lim - s1) emit_op(OP_ADD, s0, s1, true);
                if ((s1 & 1ULL) == 0 && s1 > 2 && emitted.count(2)) emit_op(OP_DIV, s1, 2, true);
            }
            if (p.starts.size() >= 3) {
                u64 s2 = p.starts[2];
                if ((u128)s0 * s2 <= lim) emit_op(OP_MUL, s0, s2, true);
                if ((u128)p.starts[1] * s2 <= lim) emit_op(OP_MUL, p.starts[1], s2, true);
            }
        } else if (m == 0) {
            u64 v = 1;
            for (int k = 0; k < 8 && v * 2 <= lim; ++k) v = emit_op(OP_ADD, v, v, true);
            u64 v16 = emit_op(OP_MUL, 256, 256, true);
            if (v16 && (u128)v16 * 256 <= lim) emit_op(OP_MUL, v16, 256, true);
            if (v16 && (u128)v16 * v16 <= lim) emit_op(OP_MUL, v16, v16, true);
            u64 s0 = p.starts[0];
            if (v16 && (u128)s0 * v16 <= lim) emit_op(OP_MUL, s0, v16, true);
            for (auto [op, a, b] : initializer_list<tuple<uint8_t, u64, u64>>{
                     {OP_ADD, 2, 1}, {OP_ADD, 4, 1}, {OP_SUB, 8, 1}, {OP_ADD, 8, 1}, {OP_SUB, 16, 1}}) {
                if (emitted.count(a) && emitted.count(b)) emit_op(op, a, b, true);
            }
        } else if (m == 1) {
            u64 v = 1;
            for (int k = 0; k < 8 && v * 2 <= lim; ++k) v = emit_op(OP_ADD, v, v, true);
            u64 v16 = emit_op(OP_MUL, 256, 256, true);
            if (v16 && (u128)v16 * v16 <= lim) emit_op(OP_MUL, v16, v16, true);
            u64 s0 = p.starts[0];
            if ((u128)s0 * 256 <= lim) emit_op(OP_MUL, s0, 256, true);
            if (v16 && (u128)s0 * v16 <= lim) emit_op(OP_MUL, s0, v16, true);
            if (p.starts.size() >= 2 && v16 && (u128)p.starts[1] * v16 <= lim) emit_op(OP_MUL, p.starts[1], v16, true);
            for (auto [op, a, b] : initializer_list<tuple<uint8_t, u64, u64>>{
                     {OP_ADD, 2, 1}, {OP_ADD, 4, 1}, {OP_SUB, 8, 1}, {OP_MUL, 3, 3}, {OP_MUL, 3, 5}}) {
                if (emitted.count(a) && emitted.count(b)) emit_op(op, a, b, true);
            }
        } else {
            u64 v2 = emit_op(OP_ADD, 1, 1, true);
            u64 v3 = emit_op(OP_ADD, v2, 1, true);
            u64 v5 = emit_op(OP_ADD, v3, v2, true);
            u64 v10 = emit_op(OP_MUL, v5, v2, true);
            u64 v100 = emit_op(OP_MUL, v10, v10, true);
            u64 v10k = (v100 && (u128)v100 * v100 <= lim) ? emit_op(OP_MUL, v100, v100, true) : 0;
            u64 v1m = (v10k && v100 && (u128)v10k * v100 <= lim) ? emit_op(OP_MUL, v10k, v100, true) : 0;
            if (v10k && (u128)v10k * v10k <= lim) emit_op(OP_MUL, v10k, v10k, true);
            if (v1m && v10k && (u128)v1m * v10k <= lim) emit_op(OP_MUL, v1m, v10k, true);
            u64 p2 = v2;
            for (int k = 0; k < 6 && p2 * 2 <= lim; ++k) p2 = emit_op(OP_ADD, p2, p2, true);
        }
    }

    vector<u64> rem;
    for (u64 t : ts) if (!emitted.count(t)) rem.push_back(t);

    double jitter = (mode >= 2) ? 0.18 : 0.10;
    IncF1Pool pool;
    vector<u64> live, sa;
    vector<Recipe> steps, bsteps, best_steps;
    const bool use_joint_reverse = ((mode % 4) == 3);
    FlatMap64 syn_map(use_joint_reverse ? 2048 : 16);
    int hubs_emitted = 0;
    int consec_hubs = 0;

    bool pool_ready = false;
    while (!rem.empty()) {
        int max_dyn = max(0, max_live - (int)pinned.size());
        bool evicted = false;
        if ((int)dyn.size() > max_dyn) {
            dyn.erase(dyn.begin(), dyn.begin() + ((int)dyn.size() - max_dyn));
            evicted = true;
        }

        if (!pool_ready || evicted) {
            live = pinned;
            live.insert(live.end(), dyn.begin(), dyn.end());
            pool.init(lim, live);
            pool_ready = true;
        } else {
            for (u64 v : dyn) pool.add_alive(v);
        }
        pool.sync_f1();
        const auto& sa_ref = pool.sa;
        sa = sa_ref;

        int best_ti = -1;
        int best_cost = 999;
        best_steps.clear();

        for (int i = 0; i < (int)rem.size(); ++i) {
            if (const auto* f = pool.find_f1(rem[i])) {
                best_ti = i;
                best_cost = 1;
                best_steps = {{f->op, f->a, f->b, f->out}};
                break;
            }
        }

        if (use_joint_reverse && best_ti < 0 && hubs_emitted < 6 && consec_hubs < 2 && rem.size() >= 3) {
            Recipe hub_rec;
            if (find_best_shared_f1_hub(rem, pool, sa, hub_rec, 700)) {
                emit_op(hub_rec.op, hub_rec.a, hub_rec.b, false);
                ++hubs_emitted;
                ++consec_hubs;
                rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 t) { return emitted.count(t) > 0; }), rem.end());
                continue;
            }
        }
        consec_hubs = 0;
        if (best_ti < 0) {
            if (use_joint_reverse) {
                build_goal_synergy(rem, pool, sa, syn_map);
                unordered_set<u64> rem_set(rem.begin(), rem.end());
                auto eval_eff = [&](const vector<Recipe>& seq, u64 cur_t) -> double {
                    double bonus = 0.0;
                    for (const auto& rr : seq) {
                        if (rr.out == cur_t) continue;
                        if (rem_set.count(rr.out)) bonus += 1.2;
                        else if (bit_len(rr.out) <= 38) {
                            if (const auto* sp = syn_map.find(rr.out)) bonus += min(0.9, 0.04 * (double)sp->second);
                        }
                    }
                    return (double)seq.size() - min(2.2, bonus);
                };
                double best_eff = 1e9;
                int R = (int)rem.size();
                int n_try = min(R, 18);
                int stride = max(1, R / n_try);
                int off = rng.randint(0, max(0, stride - 1));
                for (int c = 0; c < n_try; ++c) {
                    int ti = (off + c * stride) % R;
                    int cap = min(best_cost + 1, 22);
                    if (cap <= 0) break;
                    if (beam_synthesize_target(rem[ti], pool, sa, beam_w, cap, rng, jitter, steps, &syn_map)) {
                        double ef = eval_eff(steps, rem[ti]);
                        if (ef < best_eff - 1e-9 || (fabs(ef - best_eff) <= 1e-9 && (int)steps.size() < best_cost)) {
                            best_eff = ef;
                            best_cost = (int)steps.size();
                            best_ti = ti;
                            best_steps = steps;
                        }
                    }
                    int bcap = min(best_cost + 1, 14);
                    if (bcap >= 3 && midbit_bilinear_synth(rem[ti], pool, sa, bcap, rng, bsteps)) {
                        double ef = eval_eff(bsteps, rem[ti]);
                        if (ef < best_eff - 1e-9 || (fabs(ef - best_eff) <= 1e-9 && (int)bsteps.size() < best_cost)) {
                            best_eff = ef;
                            best_cost = (int)bsteps.size();
                            best_ti = ti;
                            best_steps = bsteps;
                        }
                    }
                }
            } else {
                int R = (int)rem.size();
                int n_try = min(R, 14);
                int stride = max(1, R / n_try);
                int off = rng.randint(0, max(0, stride - 1));
                for (int c = 0; c < n_try; ++c) {
                    int ti = (off + c * stride) % R;
                    int cap = min(best_cost - 1, 22);
                    if (cap <= 0) break;
                    if (beam_synthesize_target(rem[ti], pool, sa, beam_w, cap, rng, jitter, steps)) {
                        if ((int)steps.size() < best_cost) {
                            best_cost = (int)steps.size();
                            best_ti = ti;
                            best_steps = steps;
                        }
                    }
                    int bcap = min(best_cost - 1, 14);
                    if (bcap >= 3 && midbit_bilinear_synth(rem[ti], pool, sa, bcap, rng, bsteps)) {
                        if ((int)bsteps.size() < best_cost) {
                            best_cost = (int)bsteps.size();
                            best_ti = ti;
                            best_steps = bsteps;
                        }
                    }
                }
            }
        }

        if (best_ti < 0) {
            unordered_set<u64> seen_set = emitted;
            vector<u64> av_copy = live;
            for (u64 t : rem) {
                solve_goal_smart(t, lim, p.starts, av_copy, seen_set, code, 4, 24, 0, &rng, 0.0);
            }
            break;
        }

        for (const auto& r : best_steps) {
            for (u64 opv : {r.a, r.b}) {
                auto it = find(dyn.begin(), dyn.end(), opv);
                if (it != dyn.end()) {
                    dyn.erase(it);
                    dyn.push_back(opv);
                }
            }
            emit_op(r.op, r.a, r.b, false);
        }
        rem.erase(rem.begin() + best_ti);
        rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 t) { return emitted.count(t) > 0; }), rem.end());
    }

    Dag best_dag = prune_recipes(p, code);

    // Pass-2 Iterative Arithmetic Dictionary Learning:
    // Extract the high-fanout shared dictionary core (fo >= 2 + ancestors) from Pass 1,
    // discard early-target private chains, and re-synthesize all targets against the
    // full learned dictionary so early targets can also exploit late-discovered hubs.
    if (best_dag.size() >= 40 && p.needed_targets.size() >= 8) {
        unordered_set<u64> tgt_set(p.needed_targets.begin(), p.needed_targets.end());
        unordered_set<u64> start_set(p.starts.begin(), p.starts.end());
        for (int iter = 0; iter < 2; ++iter) {
            unordered_map<u64, int> fo;
            unordered_map<u64, int> idx_of;
            fo.reserve(best_dag.size() * 2 + 16);
            idx_of.reserve(best_dag.size() * 2 + 16);
            for (int i = 0; i < (int)best_dag.size(); ++i) {
                idx_of[best_dag[i].out] = i;
                fo[best_dag[i].a]++;
                if (best_dag[i].b != best_dag[i].a) fo[best_dag[i].b]++;
            }
            vector<pair<int, int>> hub_cands;
            for (int i = 0; i < (int)best_dag.size(); ++i) {
                u64 v = best_dag[i].out;
                if (tgt_set.count(v)) continue;
                int f = fo[v];
                if (f >= 2) hub_cands.push_back({f, i});
            }
            if (hub_cands.size() < 4) break;
            sort(hub_cands.begin(), hub_cands.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            int keep_hubs = min<int>((int)hub_cands.size(), (iter == 0) ? 28 : 20);
            vector<uint8_t> keep(best_dag.size(), 0);
            vector<int> st_idx;
            for (int k = 0; k < keep_hubs; ++k) {
                int idx = hub_cands[k].second;
                if (!keep[idx]) { keep[idx] = 1; st_idx.push_back(idx); }
            }
            while (!st_idx.empty()) {
                int cur = st_idx.back(); st_idx.pop_back();
                for (u64 dep : {best_dag[cur].a, best_dag[cur].b}) {
                    if (start_set.count(dep)) continue;
                    auto it = idx_of.find(dep);
                    if (it != idx_of.end() && !keep[it->second]) {
                        keep[it->second] = 1;
                        st_idx.push_back(it->second);
                    }
                }
            }
            Dag core_dag;
            vector<u64> avail_init = p.starts;
            unordered_set<u64> core_vals(p.starts.begin(), p.starts.end());
            for (int i = 0; i < (int)best_dag.size(); ++i) {
                if (keep[i]) {
                    core_dag.push_back(best_dag[i]);
                    if (core_vals.insert(best_dag[i].out).second) {
                        avail_init.push_back(best_dag[i].out);
                    }
                }
            }
            vector<u64> rem_tgts;
            for (u64 t : p.needed_targets) {
                if (!core_vals.count(t)) rem_tgts.push_back(t);
            }
            if (rem_tgts.empty()) break;
            Dag added_p2;
            if (rebuild_targets_f1_divmod(p, avail_init, rem_tgts, rng, added_p2, 16, 104)) {
                Dag cand = core_dag;
                cand.insert(cand.end(), added_p2.begin(), added_p2.end());
                cand = prune_recipes(p, cand);
                if (!cand.empty() && cand.size() < best_dag.size()) {
                    best_dag = move(cand);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }
    return best_dag;
}

// Register-Aware Joint Multi-Target Rebuild for Macro-LNS (with Mid-Bit Bilinear Jump).
inline bool rebuild_targets_f1_divmod(
    const Puzzle& p,
    const vector<u64>& avail_init,
    const vector<u64>& rem_targets,
    Rng& rng,
    Dag& out_added,
    int beam_w = 16,
    int max_live = 104
) {
    out_added.clear();
    unordered_set<u64> emitted(avail_init.begin(), avail_init.end());

    vector<u64> pinned = p.starts;
    unordered_set<u64> pin_set(p.starts.begin(), p.starts.end());
    vector<u64> dyn;
    dyn.reserve(avail_init.size());
    for (u64 v : avail_init) {
        if (!pin_set.count(v)) dyn.push_back(v);
    }

    auto emit_op = [&](uint8_t op, u64 a, u64 b) -> u64 {
        u64 out = eval_op(op, a, b, p.limit);
        if (out == 0) return 0;
        if (emitted.insert(out).second) {
            out_added.push_back({op, a, b, out});
        }
        if (!pin_set.count(out) && bit_len(out) <= 38) {
            auto it = find(dyn.begin(), dyn.end(), out);
            if (it != dyn.end()) dyn.erase(it);
            dyn.push_back(out);
        }
        return out;
    };

    vector<u64> rem;
    for (u64 t : rem_targets) if (!emitted.count(t)) rem.push_back(t);

    IncF1Pool pool;
    vector<u64> live, sa;
    vector<Recipe> steps, bsteps, best_steps;

    while (!rem.empty() && out_added.size() < 240) {
        int max_dyn = max(0, max_live - (int)pinned.size());
        if ((int)dyn.size() > max_dyn) {
            dyn.erase(dyn.begin(), dyn.begin() + ((int)dyn.size() - max_dyn));
        }

        live = pinned;
        live.insert(live.end(), dyn.begin(), dyn.end());
        pool.init(p.limit, live);
        pool.sync_f1();
        sa = pool.avail;
        sort(sa.begin(), sa.end());

        int best_ti = -1;
        int best_cost = 999;
        best_steps.clear();

        for (int i = 0; i < (int)rem.size(); ++i) {
            if (const auto* f = pool.find_f1(rem[i])) {
                best_ti = i;
                best_cost = 1;
                best_steps = {{f->op, f->a, f->b, f->out}};
                break;
            }
        }
        if (best_ti < 0) {
            int R = (int)rem.size();
            int n_try = min(R, 8);
            for (int c = 0; c < n_try; ++c) {
                int ti = c;
                int cap = min(best_cost - 1, 18);
                if (cap <= 0) break;
                if (beam_synthesize_target(rem[ti], pool, sa, beam_w, cap, rng, 0.16, steps)) {
                    if ((int)steps.size() < best_cost) {
                        best_cost = (int)steps.size();
                        best_ti = ti;
                        best_steps = steps;
                    }
                }
                int bcap = min(best_cost - 1, 14);
                if (bcap >= 3 && bit_len(rem[ti]) >= 52 && midbit_bilinear_synth(rem[ti], pool, sa, bcap, rng, bsteps)) {
                    if ((int)bsteps.size() < best_cost) {
                        best_cost = (int)bsteps.size();
                        best_ti = ti;
                        best_steps = bsteps;
                    }
                }
            }
        }
        if (best_ti < 0) return false;
        for (const auto& r : best_steps) {
            for (u64 opv : {r.a, r.b}) {
                auto it = find(dyn.begin(), dyn.end(), opv);
                if (it != dyn.end()) {
                    dyn.erase(it);
                    dyn.push_back(opv);
                }
            }
            emit_op(r.op, r.a, r.b);
        }
        rem.erase(rem.begin() + best_ti);
        rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 t) { return emitted.count(t) > 0; }), rem.end());
    }
    return rem.empty();
}

} // namespace tumbleweed
