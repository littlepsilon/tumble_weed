#pragma once
#include "closure.hpp"
#include <cmath>
#include <numeric>

namespace tumbleweed {
// Epoch-local multimap. Do not keep just one recipe per value: one producer
// may be a descendant of the node we are replacing, another may be usable.
struct PairIndex {
    struct Hit { u64 value; int next; uint16_t a,b; };
    vector<int> heads;
    vector<Hit> rows;
    array<u64, 16384> bloom{}; // 128 KiB 1-word 3-bit Blocked Bloom filter (1 cache-line load, ~2.5% FP)
    vector<FastDiv64> fdiv;
    int shift;
    static inline u64 mix_h(u64 x) { return x * 0x9e3779b97f4a7c15ULL; }
    static inline u64 word_mask(u64 mh) {
        return (1ULL << ((mh >> 44) & 63)) | (1ULL << ((mh >> 38) & 63)) | (1ULL << ((mh >> 32) & 63));
    }
    inline int hash(u64 x) const { return (int)(mix_h(x) >> shift); }
    inline bool bloom_hit(u64 x) const {
        u64 mh = mix_h(x);
        u64 m = word_mask(mh);
        return (bloom[mh >> 50] & m) == m;
    }
    inline void put(u64 x,int a,int b) {
        u64 mh = mix_h(x);
        bloom[mh >> 50] |= word_mask(mh);
        int& h = heads[(int)(mh >> shift)];
        rows.push_back({x, h, (uint16_t)a, (uint16_t)b});
        h = (int)rows.size() - 1;
    }
    void build(const Network& g) {
        int n=g.base;
        int bits=bit_width((unsigned)(2*n*n+32));
        shift=64-bits;
        heads.assign(1u<<bits,-1);
        bloom.fill(0ULL);
        rows.clear(); rows.reserve(2*n*n+4*n);
        fdiv.resize(n);
        for(int i=0;i<n;i++) fdiv[i] = FastDiv64::make(g.val[i]);
        for(int i=0;i<n;i++) {
            u64 vi = g.val[i];
            for(int j=0;j<=i;j++) {
                u64 x = vi, y = g.val[j];
                int lo_id = j;
                if(x < y) { swap(x, y); lo_id = i; }
                if(x+y<=g.limit) put(x+y,i,j);
                if(x>y) put(x-y,i,j);
                if((u128)x*y<=g.limit) put(x*y,i,j);
                u64 q;
                if(fdiv[lo_id].divides(x, q)) put(q,i,j);
            }
        }
    }
    inline bool has(u64 x,const vector<uint8_t>& blocked) const {
        u64 mh = mix_h(x);
        u64 m = word_mask(mh);
        if((bloom[mh >> 50] & m) != m) return false;
        for(int i=heads[(int)(mh >> shift)];i>=0;i=rows[i].next) {
            const auto& h=rows[i];
            if(h.value==x && !(blocked[h.a]|blocked[h.b])) return true;
        }
        return false;
    }
    inline bool has_any(u64 x) const {
        u64 mh = mix_h(x);
        u64 m = word_mask(mh);
        if((bloom[mh >> 50] & m) != m) return false;
        for(int i=heads[(int)(mh >> shift)];i>=0;i=rows[i].next) {
            if(rows[i].value==x) return true;
        }
        return false;
    }
};

// Any inverse below gives a legal way to recover x from a and the returned z.
// Direction and exact operands are reconstructed by Network::build().
// Fast bit-guards reject >75% of hardware 64-bit divisions in 1-2 cycles.
template<class F> inline bool inverse(u64 x,u64 a,u64 lim,F&& emit) {
    if(x!=a && emit(x>a ? x-a : a-x)) return true;
    if(x+a<=lim && emit(x+a)) return true;
    if(a>1 && (u128)x*a<=lim && emit(x*a)) return true;
    if(a>1 && x>=a && ((x & (~x + 1)) >= (a & (~a + 1))) && x%a==0 && emit(x/a)) return true;
    return x>1 && a>=x && ((a & (~a + 1)) >= (x & (~x + 1))) && a%x==0 && emit(a/x);
}

// FastDiv64-accelerated inverse when a = g.val[b] has precomputed odd-inverse fd_a.
template<class F> inline bool inverse_fd(u64 x,u64 a,const FastDiv64& fd_a,u64 lim,F&& emit) {
    if(x!=a && emit(x>a ? x-a : a-x)) return true;
    if(x+a<=lim && emit(x+a)) return true;
    if(a>1 && (u128)x*a<=lim && emit(x*a)) return true;
    u64 q;
    if(a>1 && x>=a && fd_a.divides(x, q) && emit(q)) return true;
    return x>1 && a>=x && ((a & (~a + 1)) >= (x & (~x + 1))) && a%x==0 && emit(a/x);
}

template<class F> inline bool inverse_fd2(u64 x,const FastDiv64& fd_x,u64 a,const FastDiv64& fd_a,u64 lim,F&& emit) {
    if(x!=a && emit(x>a ? x-a : a-x)) return true;
    if(x+a<=lim && emit(x+a)) return true;
    if(a>1 && (u128)x*a<=lim && emit(x*a)) return true;
    u64 q;
    if(a>1 && x>=a && fd_a.divides(x, q) && emit(q)) return true;
    return x>1 && a>=x && fd_x.divides(a, q) && emit(q);
}

// Fast-path when x > max(a): skips the a >= x upward division check completely (no FastDiv64::make(x) needed).
template<class F> inline bool inverse_fd_gt(u64 x,u64 a,const FastDiv64& fd_a,u64 lim,F&& emit) {
    if(emit(x-a)) return true;
    if(x+a<=lim && emit(x+a)) return true;
    if(a>1 && (u128)x*a<=lim && emit(x*a)) return true;
    u64 q;
    return a>1 && fd_a.divides(x, q) && emit(q);
}

// Fast-path when x has precomputed fd_x and a is arbitrary (e.g. PairIndex rows).
template<class F> inline bool inverse_fdx(u64 x,const FastDiv64& fd_x,u64 a,u64 lim,F&& emit) {
    if(x!=a && emit(x>a ? x-a : a-x)) return true;
    if(x+a<=lim && emit(x+a)) return true;
    if(a>1 && (u128)x*a<=lim && emit(x*a)) return true;
    if(a>1 && x>=a && ((x & (~x + 1)) >= (a & (~a + 1))) && x%a==0 && emit(x/a)) return true;
    u64 q;
    return x>1 && a>=x && fd_x.divides(a, q) && emit(q);
}

// Thurber-style exact small-residual addition/multiplication chain synthesis (Thurber 1999):
// For small residuals d <= 65535 not already in g, seeds minimal 1-to-2 step intermediates
// (halving, exact small-factor split, or nearest-alive product+offset) in O(1).
inline void seed_small_residual(Network& g, u64 d, const vector<u64>& alive,
                                const PairIndex& idx, u64 lim, int& added_cap) {
    if (added_cap <= 0 || d <= 1 || d > 65535 || g.ids.count(d) || (int)g.val.size() >= 766) return;
    if (idx.has_any(d)) {
        g.add(d); --added_cap;
        return;
    }
    // 1) Halving chain: if d is even and d/2 is alive or 1-step reachable
    if ((d & 1ULL) == 0 && (g.ids.count(d >> 1) || idx.has_any(d >> 1))) {
        if (!g.ids.count(d >> 1) && added_cap > 0) { g.add(d >> 1); --added_cap; }
        if (added_cap > 0 && (int)g.val.size() < 766) { g.add(d); --added_cap; }
        return;
    }
    // 2) Exact divisor from alive values <= 256
    for (u64 a : alive) {
        if (a <= 1) continue;
        if (a > 256 || a * a > d) break;
        if (d % a == 0) {
            u64 q = d / a;
            if (g.ids.count(q) || idx.has_any(q)) {
                if (!g.ids.count(q) && added_cap > 0) { g.add(q); --added_cap; }
                if (added_cap > 0 && (int)g.val.size() < 766) { g.add(d); --added_cap; }
                return;
            }
        }
    }
    // 3) Nearest-alive difference: d = a ± r where r is 1-step reachable
    auto it = lower_bound(alive.begin(), alive.end(), d);
    int idx_d = (int)(it - alive.begin());
    for (int k = max(0, idx_d - 2); k < min<int>((int)alive.size(), idx_d + 2); ++k) {
        u64 a = alive[k];
        if (a == d) continue;
        u64 r = (d > a) ? (d - a) : (a - d);
        if (r > 0 && r <= lim && idx.has_any(r)) {
            if (!g.ids.count(r) && added_cap > 0) { g.add(r); --added_cap; }
            if (added_cap > 0 && (int)g.val.size() < 766) { g.add(d); --added_cap; }
            return;
        }
    }
}

// Exact 128-bit 4x5 LLL lattice basis reduction (Lenstra, Lenstra & Lovasz 1982)
inline void lll_seed_target(Network& g, u64 target, const vector<u64>& alive,
                            const PairIndex& idx, u64 lim, int& added_cap) {
    if (added_cap <= 0 || target < 1024 || alive.size() < 4) return;
    u64 v[3] = {0, 0, 0};
    int found = 0;
    auto it = lower_bound(alive.begin(), alive.end(), target);
    while (it != alive.begin() && found < 3) {
        --it;
        if (*it > 1) v[found++] = *it;
    }
    if (found < 3) return;

    using i128 = __int128;
    constexpr int D = 4, C = 5;
    i128 Z[D][C] = {
        {(i128)target, 1, 0, 0, 0},
        {(i128)v[0],   0, 1, 0, 0},
        {(i128)v[1],   0, 0, 1, 0},
        {(i128)v[2],   0, 0, 0, 1}
    };
    double Wc = max(1.0, pow((double)target, 0.25));

    auto dot_scaled = [&](const double a[C], const double b[C]) -> double {
        double s = a[0] * b[0];
        for (int c = 1; c < C; ++c) s += (a[c] * Wc) * (b[c] * Wc);
        return s;
    };

    double B[D][C], Bs[D][C], mu[D][D], Bnorm[D];
    auto recompute_gs = [&]() {
        for (int i = 0; i < D; ++i) {
            for (int c = 0; c < C; ++c) B[i][c] = (double)Z[i][c];
            for (int c = 0; c < C; ++c) Bs[i][c] = B[i][c];
            for (int j = 0; j < i; ++j) {
                mu[i][j] = (Bnorm[j] > 1e-18) ? (dot_scaled(B[i], Bs[j]) / Bnorm[j]) : 0.0;
                for (int c = 0; c < C; ++c) Bs[i][c] -= mu[i][j] * Bs[j][c];
            }
            Bnorm[i] = dot_scaled(Bs[i], Bs[i]);
        }
    };

    recompute_gs();
    int k = 1, swaps = 0;
    while (k < D && swaps < 36) {
        for (int j = k - 1; j >= 0; --j) {
            if (fabs(mu[k][j]) > 0.5) {
                long long q = llround(mu[k][j]);
                if (q != 0) {
                    for (int c = 0; c < C; ++c) Z[k][c] -= (i128)q * Z[j][c];
                    recompute_gs();
                }
            }
        }
        if (Bnorm[k] >= (0.75 - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]) {
            ++k;
        } else {
            for (int c = 0; c < C; ++c) swap(Z[k][c], Z[k - 1][c]);
            recompute_gs();
            k = max(1, k - 1);
            ++swaps;
        }
    }

    auto offer_val = [&](i128 x) {
        if (added_cap <= 0 || (int)g.val.size() >= 766) return;
        if (x < 0) x = -x;
        if (x > 1 && x <= (i128)lim) {
            u64 ux = (u64)x;
            if (!g.ids.count(ux)) {
                g.add(ux);
                --added_cap;
            }
        }
    };

    for (int i = 0; i < D && added_cap > 0; ++i) {
        i128 c0 = Z[i][1];
        if (c0 != 1 && c0 != -1) continue;
        i128 res = Z[i][0];
        i128 ares = res < 0 ? -res : res;
        if (ares > (i128)target / 4) continue;
        i128 c1 = -c0 * Z[i][2], c2 = -c0 * Z[i][3], c3 = -c0 * Z[i][4];
        auto abs128 = [](i128 x) { return x < 0 ? -x : x; };
        if (abs128(c1) > 6 || abs128(c2) > 6 || abs128(c3) > 6) continue;
        bool res_ok = (ares == 0) || (ares <= (i128)lim && (g.ids.count((u64)ares) || idx.has_any((u64)ares)))
                      || (ares <= 65535);
        if (!res_ok) continue;
        i128 t1 = c1 * (i128)v[0];
        i128 t2 = c2 * (i128)v[1];
        i128 t3 = c3 * (i128)v[2];
        if (abs128(c1) >= 2) offer_val(t1);
        if (abs128(c2) >= 2) offer_val(t2);
        if (abs128(c3) >= 2) offer_val(t3);
        if (t1 != 0 && t2 != 0) offer_val(t1 + t2);
        if (t1 != 0 && t3 != 0) offer_val(t1 + t3);
        if (t2 != 0 && t3 != 0) offer_val(t2 + t3);
        if (ares > 0 && ares <= 65535) seed_small_residual(g, (u64)ares, alive, idx, lim, added_cap);
        else if (ares > 0) offer_val(ares);
    }
}

struct Bridges {
    PairIndex idx;
    FlatMap64 rc_best_cost, rc_extra, rc_peer_hits, rc_set;
    vector<int> refs, left,right,work,perm;
    vector<uint8_t> blocked,protect;
    int cut(int v,int s,int n) {
        work=refs;
        blocked.assign(n,0);
        blocked[v]=1;
        int count=1;
        for(int x=v;x>=s;--x) if(blocked[x]) {
            auto dec=[&](int a) {
                if(!protect[a] && --work[a]==0) { blocked[a]=1; ++count; }
            };
            dec(left[x]);
            if(right[x]!=left[x]) dec(right[x]);
        }
        for(int x=v+1;x<n;x++) blocked[x]=blocked[left[x]]|blocked[right[x]];
        return count;
    }
    int cut_multi(const vector<int>& nodes,int s,int n) {
        work=refs;
        blocked.assign(n,0);
        int hi=s, lo=n;
        int count=0;
        for(int v:nodes) if(v>=s && v<n && !blocked[v]) {
            blocked[v]=1; ++count;
            if(v>hi) hi=v;
            if(v<lo) lo=v;
        }
        if(count==0) return 0;
        for(int x=hi;x>=s;--x) if(blocked[x]) {
            auto dec=[&](int a) {
                if(!protect[a] && --work[a]==0) { blocked[a]=1; ++count; }
            };
            dec(left[x]);
            if(right[x]!=left[x]) dec(right[x]);
        }
        for(int x=lo+1;x<n;x++) blocked[x]=blocked[left[x]]|blocked[right[x]];
        return count;
    }
    int cut_pair(int v1,int v2,int s,int n) {
        return cut_multi({v1, v2}, s, n);
    }

    bool rebuild_cone(Network& g, int v, int cost, Rng& rng, Stats& st, int beam_w,
                      vector<u64>* out_added = nullptr,
                      const vector<u64>* extra_alive = nullptr,
                      const vector<u64>* peer_targets = nullptr,
                      double jit_mul_bias = 0.0) {
        int n = g.base;
        u64 lim = g.limit;
        u64 target = g.val[v];
        int max_ops = cost;

        bool has_extra = (extra_alive && !extra_alive->empty());
        if (has_extra) {
            rc_extra.clear();
            rc_extra.reserve(extra_alive->size() * 2 + 8);
            for (u64 x : *extra_alive) rc_extra.emplace(x, 1);
        }

        auto is_alive = [&](u64 x) -> bool {
            auto it = g.ids.find(x);
            if (it != g.ids.end() && it->second < n && !blocked[it->second]) return true;
            return has_extra && rc_extra.count(x) > 0;
        };
        auto probe = [&](u64 z) -> bool {
            ++st.probes;
            return idx.has(z, blocked);
        };

        bool has_peers = (peer_targets && !peer_targets->empty());
        if (has_peers) {
            rc_peer_hits.clear();
            if (rc_peer_hits.tab.size() < 4096) rc_peer_hits.reserve(2048);
            int p_step = max(1, n / 48);
            for (u64 pt : *peer_targets) {
                if (pt == target) continue;
                for (int i = 0; i < n; i += p_step) {
                    if (blocked[i]) continue;
                    u64 a = g.val[i];
                    if (pt != a) {
                        u64 d = (pt > a) ? (pt - a) : (a - pt);
                        if (d > 1) rc_peer_hits[d] += 1;
                    }
                    if (pt + a <= lim) rc_peer_hits[pt + a] += 1;
                    if (a > 1 && (u128)pt * a <= lim) rc_peer_hits[pt * a] += 1;
                    u64 q;
                    if (a > 1 && pt >= a && idx.fdiv[i].divides(pt, q) && q > 1) {
                        rc_peer_hits[q] += 1;
                    }
                }
            }
        }
        auto mcm_benefit = [&](u64 nv) -> int {
            if (!has_peers || nv <= 1) return 0;
            auto it = rc_peer_hits.find(nv);
            return (it != rc_peer_hits.end()) ? it->second : 0;
        };

        vector<u64> alive;
        alive.reserve(n + (extra_alive ? extra_alive->size() : 0));
        for (int i = 0; i < n; ++i) if (!blocked[i]) alive.push_back(g.val[i]);
        if (extra_alive) {
            for (u64 x : *extra_alive) alive.push_back(x);
        }
        if (alive.empty()) return false;
        sort(alive.begin(), alive.end());
        alive.erase(unique(alive.begin(), alive.end()), alive.end());
        int al_sz = (int)alive.size();

        struct Node {
            u64 val;
            int parent;
            int cost_so_far;
            u64 aux1, aux2;
            double score;
        };
        vector<Node> pool;
        pool.reserve(512);
        pool.push_back({target, -1, 0, 0, 0, 0.0});

        vector<int> frontier{0};
        vector<int> next_frontier;
        auto& best_cost = rc_best_cost;
        best_cost.clear();
        if (best_cost.tab.size() < 4096) best_cost.reserve(2048);
        best_cost[target] = 0;

        int best_total = max_ops + 1;
        vector<u64> best_path;

        auto record_solution = [&](int idx_node, int extra_ops, u64 e1, u64 e2) {
            int tot = pool[idx_node].cost_so_far + extra_ops;
            if (tot >= best_total) return;
            best_total = tot;
            best_path.clear();
            if (e1) best_path.push_back(e1);
            if (e2) best_path.push_back(e2);
            for (int cur = idx_node; cur >= 0; cur = pool[cur].parent) {
                if (pool[cur].val != target) best_path.push_back(pool[cur].val);
                if (pool[cur].aux1) best_path.push_back(pool[cur].aux1);
                if (pool[cur].aux2) best_path.push_back(pool[cur].aux2);
            }
        };

        int max_layers = (cost >= 6) ? 5 : 4;
        for (int layer = 0; layer < max_layers && !frontier.empty(); ++layer) {
            for (int ni : frontier) {
                const auto& nd = pool[ni];
                int rem_budget = best_total - 1 - nd.cost_so_far;
                if (rem_budget <= 0) continue;
                u64 y = nd.val;
                if (is_alive(y)) {
                    record_solution(ni, 0, 0, 0);
                    continue;
                }
                if (rem_budget >= 1 && probe(y)) {
                    record_solution(ni, 1, 0, 0);
                    continue;
                }
                if (rem_budget >= 2) {
                    int off = rng.randint(0, al_sz - 1);
                    int check_lim = min(al_sz, 96);
                    for (int j = 0; j < check_lim; ++j) {
                        u64 a = alive[(off + j) % al_sz];
                        bool hit = inverse(y, a, lim, [&](u64 z) {
                            if (z == y || !probe(z)) return false;
                            record_solution(ni, 2, z, 0);
                            return true;
                        });
                        if (hit) break;
                    }
                }
            }
            if (best_total < cost) break;

            next_frontier.clear();
            auto push_cand = [&](u64 nv, int parent, int new_cost, u64 aux1, u64 aux2, bool is_mul_step) {
                if (nv == 0 || nv > lim || new_cost >= best_total) return;
                if (is_alive(nv)) {
                    int tot = new_cost;
                    if (tot < best_total) {
                        best_total = tot;
                        best_path.clear();
                        if (aux1) best_path.push_back(aux1);
                        if (aux2) best_path.push_back(aux2);
                        for (int cur = parent; cur >= 0; cur = pool[cur].parent) {
                            if (pool[cur].val != target) best_path.push_back(pool[cur].val);
                            if (pool[cur].aux1) best_path.push_back(pool[cur].aux1);
                            if (pool[cur].aux2) best_path.push_back(pool[cur].aux2);
                        }
                    }
                    return;
                }
                auto it = best_cost.find(nv);
                if (it != best_cost.end() && it->second <= new_cost) return;
                best_cost[nv] = new_cost;
                double sc = (double)new_cost + 0.14 * (double)bit_len(nv) + rng.uniform() * 0.20;
                if (is_mul_step) sc -= jit_mul_bias;
                else sc += jit_mul_bias;
                int mb = mcm_benefit(nv);
                if (mb > 0) sc -= 0.55 * (double)min(mb, 4);
                int id = (int)pool.size();
                pool.push_back({nv, parent, new_cost, aux1, aux2, sc});
                next_frontier.push_back(id);
            };

            for (int ni : frontier) {
                int c0 = pool[ni].cost_so_far;
                u64 y = pool[ni].val;
                if (c0 + 1 >= best_total) continue;
                int ybits = bit_len(y);

                auto it_y = lower_bound(alive.begin(), alive.end(), y);
                int idx_y = (int)(it_y - alive.begin());
                for (int k = max(0, idx_y - 4); k < min(al_sz, idx_y + 4); ++k) {
                    u64 a = alive[k];
                    if (a != y) push_cand(y > a ? y - a : a - y, ni, c0 + 1, 0, 0, false);
                }

                // Backward Squaring: y = s*s or y = s*s +- r (O(1) per frontier node)
                if (y >= 4) {
                    u64 s = (u64)std::sqrt((long double)y);
                    while ((u128)(s + 1) * (s + 1) <= y) ++s;
                    while (s > 1 && (u128)s * s > y) --s;
                    u64 s2 = s * s;
                    if (s2 == y) {
                        push_cand(s, ni, c0 + 1, 0, 0, true);
                    } else if (c0 + 2 < best_total) {
                        u64 r_lo = y - s2;
                        if (is_alive(r_lo)) {
                            push_cand(s, ni, c0 + 2, s2, 0, true);
                        } else if (c0 + 3 < best_total && probe(r_lo)) {
                            push_cand(s, ni, c0 + 3, s2, r_lo, true);
                        }
                        if ((u128)(s + 1) * (s + 1) <= lim) {
                            u64 s1 = s + 1;
                            u64 s1_2 = s1 * s1;
                            u64 r_hi = s1_2 - y;
                            if (is_alive(r_hi)) {
                                push_cand(s1, ni, c0 + 2, s1_2, 0, true);
                            } else if (c0 + 3 < best_total && probe(r_hi)) {
                                push_cand(s1, ni, c0 + 3, s1_2, r_hi, true);
                            }
                        }
                    }
                }

                // Backward Integer-Division inverse: y = (y * a) / a for small alive a <= 24
                if (ybits <= 48 && c0 + 1 < best_total) {
                    for (int k = 0; k < al_sz; ++k) {
                        u64 a = alive[k];
                        if (a <= 1) continue;
                        if (a > 24) break;
                        if ((u128)y * a > lim) break;
                        u64 mul_ya = y * a;
                        if (probe(mul_ya)) {
                            record_solution(ni, 2, mul_ya, 0);
                        } else if (layer < 2 && c0 + 2 < best_total) {
                            push_cand(mul_ya, ni, c0 + 1, 0, 0, true);
                        }
                    }
                }

                for (int k = 0; k < al_sz; ++k) {
                    u64 a = alive[k];
                    if (a <= 1) continue;
                    if (a > y) break;
                    if (a == y) { push_cand(1, ni, c0 + 1, 0, 0, true); break; }
                    u64 q = y / a;
                    u64 r_mod = y - q * a;
                    if (r_mod == 0) push_cand(q, ni, c0 + 1, 0, 0, true);
                    if (c0 + 2 >= best_total) continue;
                    if (a <= q) {
                        auto it_q = lower_bound(alive.begin(), alive.end(), q);
                        int iq = (int)(it_q - alive.begin());
                        for (int dj = -1; dj <= 0; ++dj) {
                            int jb = iq + dj;
                            if (jb < 0 || jb >= al_sz) continue;
                            u64 b = alive[jb];
                            if (b <= 1 || (u128)a * b > lim) continue;
                            u64 prod = a * b;
                            if (prod == y) {
                                record_solution(ni, 1, 0, 0);
                                continue;
                            }
                            u64 diff = y > prod ? y - prod : prod - y;
                            if (bit_len(diff) <= ybits - 2) {
                                if (is_alive(diff)) {
                                    record_solution(ni, 2, prod, 0);
                                } else if (c0 + 3 < best_total && probe(diff)) {
                                    record_solution(ni, 3, prod, diff);
                                } else {
                                    push_cand(diff, ni, c0 + 2, prod, 0, true);
                                }
                            }
                        }
                    }

                    u64 r = r_mod;
                    if (r > 0) {
                        u64 m = y - r;
                        if (is_alive(r)) {
                            push_cand(q, ni, c0 + 2, m, 0, true);
                        } else if (c0 + 3 < best_total && probe(r)) {
                            push_cand(q, ni, c0 + 3, m, r, true);
                        }
                        u64 r2 = a - r;
                        if (y + r2 <= lim) {
                            u64 m2 = y + r2;
                            if (is_alive(r2)) {
                                push_cand(q + 1, ni, c0 + 2, m2, 0, true);
                            } else if (c0 + 3 < best_total && probe(r2)) {
                                push_cand(q + 1, ni, c0 + 3, m2, r2, true);
                            }
                        }
                    }
                }
            }
            if ((int)next_frontier.size() > beam_w) {
                vector<pair<float, int>> sc_nf;
                sc_nf.reserve(next_frontier.size());
                for (int id : next_frontier) sc_nf.emplace_back((float)pool[id].score, id);
                nth_element(sc_nf.begin(), sc_nf.begin() + beam_w, sc_nf.end(),
                            [](const auto& a, const auto& b) { return a.first < b.first; });
                next_frontier.resize(beam_w);
                for (int k = 0; k < beam_w; ++k) next_frontier[k] = sc_nf[k].second;
            }
            frontier.swap(next_frontier);
        }

        if (!best_path.empty() && best_total <= max_ops) {
            for (u64 z : best_path) {
                if ((int)g.val.size() < 766 && z > 0 && z <= lim && !g.ids.count(z)) {
                    g.add(z);
                    if (out_added) out_added->push_back(z);
                }
            }
            return true;
        }
        return false;
    }

    void expand(Network& g,const Dag& dag,Rng& rng,Stats& st,int width,int focus_arm=-1,int kick_cones=2) {
        int n=g.base,s=g.s;
        if(n<=s || n>768) return;
        idx.build(g);
        refs=g.use; left.resize(n); right.resize(n);
        protect.assign(n,0); fill_n(protect.begin(),s,1);
        for(int t:g.goals) protect[t]=1;
        vector<vector<int>> consumers(n);
        for(int i=s;i<n;i++) {
            left[i]=g.ids.at(dag[i-s].a);
            right[i]=g.ids.at(dag[i-s].b);
            consumers[left[i]].push_back(i);
            if(right[i]!=left[i]) consumers[right[i]].push_back(i);
        }

        int mul_cnt = 0, add_cnt = 0;
        for (int i = s; i < n; ++i) {
            if (dag[i - s].op == OP_MUL || dag[i - s].op == OP_DIV) ++mul_cnt;
            else ++add_cnt;
        }
        double jit_mul_bias = 0.25 * (double(mul_cnt - add_cnt) / double(max(1, mul_cnt + add_cnt)));

        perm.resize(n); iota(perm.begin(),perm.end(),0);
        for(int i=n-1;i>0;i--) swap(perm[i],perm[rng.randint(0,i)]);
        vector<int> deep;
        vector<pair<int,int>> heavy_cones;
        int added=0;
        u64 lim=g.limit;
        auto fresh=[&](u64 z){return !g.ids.count(z);};
        auto insert=[&](u64 z){
            if((int)g.val.size()>=768) return;
            if(g.add(z)>=n) ++added;
        };
        auto probe=[&](u64 z){++st.probes; return idx.has(z,blocked);};

        struct HubStat { int count=0; int weight=0; };
        unordered_map<u64, HubStat> hub_map;
        hub_map.reserve(512);
        vector<u64> local_hits;

        // 1) Two-step replacements + Shared 1-Step Hub aggregation
        int hub_cap_local = (focus_arm == 1) ? 10 : 6;
        for(int v:perm) if(v>=s) {
            int cost=cut(v,s,n);
            if(cost>=4) heavy_cones.push_back({cost, v});
            if(cost>=3 || (cost==2 && rng.uniform()<0.18)) deep.push_back(v);
            bool direct_ok=(added<width*2 && !(cost==1 && rng.uniform()>0.12));
            bool is_goal=protect[v]!=0;
            if(!direct_ok && !is_goal && cost<2) continue;
            u64 t=g.val[v];
            int start=rng.randint(0,n-1);
            local_hits.clear();
            bool inserted_one=false;
            for(int j=0;j<n;j++) {
                int a=perm[(start+j)%n];
                if(blocked[a]) continue;
                inverse_fd2(t,idx.fdiv[v],g.val[a],idx.fdiv[a],lim,[&](u64 z){
                    if(!probe(z) || !fresh(z)) return false;
                    if(direct_ok && !inserted_one) {
                        insert(z);
                        inserted_one=true;
                    }
                    if((int)local_hits.size()<hub_cap_local &&
                       find(local_hits.begin(),local_hits.end(),z)==local_hits.end()) {
                        local_hits.push_back(z);
                    }
                    return (int)local_hits.size()>=hub_cap_local;
                });
                if((int)local_hits.size()>=hub_cap_local) break;
            }
            int w=(is_goal ? 2 : 1) + min(cost, 3);
            for(u64 z:local_hits) {
                auto& hs=hub_map[z];
                hs.count++;
                hs.weight+=w;
            }
        }
        if(!hub_map.empty() && (int)g.val.size()<746) {
            struct HubRow { u64 val; int count, weight; };
            vector<HubRow> hubs;
            hubs.reserve(hub_map.size());
            for(const auto& kv:hub_map) {
                if(kv.second.count>=2 && fresh(kv.first))
                    hubs.push_back({kv.first, kv.second.count, kv.second.weight});
            }
            if(!hubs.empty()) {
                int keep=min<int>(hubs.size(), (focus_arm==1) ? max(8, width*2) : max(4, width));
                partial_sort(hubs.begin(), hubs.begin()+keep, hubs.end(),
                             [](const HubRow& x, const HubRow& y){
                                 if(x.count!=y.count) return x.count>y.count;
                                 if(x.weight!=y.weight) return x.weight>y.weight;
                                 return x.val<y.val;
                             });
                for(int i=0;i<keep;++i) insert(hubs[i].val);
            }
        }

        // Prepare peer target list (up to 12 heaviest cones)
        vector<u64> heavy_vals;
        if(!heavy_cones.empty()) {
            sort(heavy_cones.begin(), heavy_cones.end(),
                 [](const auto& a, const auto& b){
                     if(a.first != b.first) return a.first > b.first;
                     return a.second < b.second;
                 });
            int lim_hv = min<int>((int)heavy_cones.size(), 12);
            heavy_vals.reserve(lim_hv);
            for(int i=0; i<lim_hv; ++i) heavy_vals.push_back(g.val[heavy_cones[i].second]);
        }

        // 1B) Bos & Coster (1989) Vector Target Descent + LLL 4x5 Integer Relation Seeding (1982)
        if(heavy_vals.size() >= 2 && (int)g.val.size() < 744) {
            vector<u64> hv_desc = heavy_vals;
            sort(hv_desc.begin(), hv_desc.end(), greater<u64>());
            hv_desc.erase(unique(hv_desc.begin(), hv_desc.end()), hv_desc.end());
            int bc_added = 0;
            for(size_t i = 0; i + 1 < hv_desc.size() && bc_added < 6 && (int)g.val.size() < 752; ++i) {
                u64 hi = hv_desc[i], lo = hv_desc[i + 1];
                if(lo <= 1 || hi <= lo) continue;
                u64 diff = hi - lo;
                if(fresh(diff) && (bit_len(diff) <= bit_len(hi) - 2 || idx.has_any(diff))) {
                    insert(diff); ++bc_added;
                }
                u64 q = hi / lo, r = hi % lo;
                if(q > 1 && r > 0 && (g.ids.count(r) || idx.has_any(r))) {
                    if(fresh(q)) { insert(q); ++bc_added; }
                    u64 prod = q * lo;
                    if(fresh(prod)) { insert(prod); ++bc_added; }
                    if(fresh(r)) { insert(r); ++bc_added; }
                }
            }
        }
        if(!heavy_cones.empty() && (int)g.val.size() < 748 &&
           (focus_arm == 0 || focus_arm == 2 || focus_arm == 3)) {
            int lll_cap = 6;
            int try_lll = min<int>((int)heavy_cones.size(), 3);
            for(int ci = 0; ci < try_lll && lll_cap > 0 && (int)g.val.size() < 754; ++ci) {
                int v = heavy_cones[ci].second;
                if(heavy_cones[ci].first < 5) break;
                cut(v, s, n);
                vector<u64> alive;
                alive.reserve(n);
                for(int i = 0; i < n; ++i) if(!blocked[i]) alive.push_back(g.val[i]);
                sort(alive.begin(), alive.end());
                alive.erase(unique(alive.begin(), alive.end()), alive.end());
                lll_seed_target(g, g.val[v], alive, idx, lim, lll_cap);
            }
        }

        // 1C) Multi-Target Common Kernel CSE (Hosangadi, Fallah & Kastner 2006):
        // Find shared divisors/kernels k such that >=2 heavy targets satisfy t_i = q_i*k ± r_i
        // with alive or 1-step reachable remainders r_i.
        if(heavy_vals.size() >= 3 && (int)g.val.size() < 748 && (focus_arm == 1 || focus_arm == 2 || focus_arm == 3)) {
            vector<u64> all_base;
            all_base.reserve(n);
            for (int i = 0; i < n; ++i) if (g.val[i] >= 64) all_base.push_back(g.val[i]);
            sort(all_base.begin(), all_base.end());
            all_base.erase(unique(all_base.begin(), all_base.end()), all_base.end());
            int k_added = 0;
            int step = max(1, (int)all_base.size() / 24);
            for (size_t ki = 0; ki < all_base.size() && k_added < 8 && (int)g.val.size() < 756; ki += step) {
                u64 kv = all_base[ki];
                vector<u64> pending;
                int hits = 0;
                for (u64 t : heavy_vals) {
                    if (t <= kv * 2) continue;
                    u64 q = t / kv, r = t % kv;
                    if (r == 0) {
                        ++hits;
                        if (fresh(q)) pending.push_back(q);
                    } else if (g.ids.count(r) || idx.has_any(r)) {
                        ++hits;
                        if (fresh(q)) pending.push_back(q);
                        if (fresh(q * kv)) pending.push_back(q * kv);
                        if (fresh(r)) pending.push_back(r);
                    } else if (kv - r < r && t + (kv - r) <= lim && (g.ids.count(kv - r) || idx.has_any(kv - r))) {
                        ++hits;
                        u64 q1 = q + 1, r2 = kv - r;
                        if (fresh(q1)) pending.push_back(q1);
                        if ((u128)q1 * kv <= lim && fresh(q1 * kv)) pending.push_back(q1 * kv);
                        if (fresh(r2)) pending.push_back(r2);
                    }
                }
                if (hits >= 2) {
                    for (u64 z : pending) {
                        if (k_added >= 8 || (int)g.val.size() >= 756) break;
                        if (fresh(z)) { insert(z); ++k_added; }
                    }
                }
            }
        }

        // 2) Multi-Cone ALNS Destroy-and-Repair + Minima-Hopping adaptive kick + MCM Lookahead
        if(heavy_cones.size()>=2 && (int)g.val.size()<740 &&
           (focus_arm==3 || focus_arm==0 || kick_cones>=3)) {
            int k_cones = min<int>((int)heavy_cones.size(), max(kick_cones, (focus_arm==3) ? 3 : 2));
            k_cones = min(k_cones, 5);
            vector<int> victims;
            int pool_top = min<int>((int)heavy_cones.size(), max(10, k_cones * 3));
            for(int c=0; c<k_cones; ++c) {
                int pick = (c==0) ? rng.randint(0, min(2, pool_top-1)) : rng.randint(0, pool_top-1);
                int v = heavy_cones[pick].second;
                if(find(victims.begin(), victims.end(), v) == victims.end()) victims.push_back(v);
            }
            if(victims.size()>=2) {
                int joint_cost = cut_multi(victims, s, n);
                int per_budget = max(4, joint_cost / (int)victims.size() + 1);
                vector<u64> shared_new;
                for(size_t vi=0; vi<victims.size(); ++vi) {
                    if((int)g.val.size()>=756) break;
                    int v = victims[vi];
                    vector<u64> rem_peers;
                    for(size_t vj=vi+1; vj<victims.size(); ++vj) rem_peers.push_back(g.val[victims[vj]]);
                    rebuild_cone(g, v, per_budget, rng, st, max(12, width*2), &shared_new, &shared_new, &rem_peers, jit_mul_bias);
                    shared_new.push_back(g.val[v]);
                }
            }
        }

        // 2B) Hub Ejection Chain (Glover 1996 / Lin & Kernighan 1973)
        if((focus_arm==3 || focus_arm==1) && (int)g.val.size()<746) {
            vector<pair<int,int>> eject_hubs;
            for(int h=s; h<n; ++h) {
                if(protect[h]) continue;
                int deg = (int)consumers[h].size();
                if(deg >= 2 && deg <= 3) {
                    int joint = cut_multi(consumers[h], s, n);
                    if(joint >= deg + 2) eject_hubs.push_back({joint, h});
                }
            }
            if(!eject_hubs.empty()) {
                sort(eject_hubs.begin(), eject_hubs.end(), [](const auto& a, const auto& b){
                    if(a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                int try_ej = min<int>((int)eject_hubs.size(), 2);
                for(int ei=0; ei<try_ej && (int)g.val.size()<754; ++ei) {
                    int pick = (ei == 0) ? 0 : rng.randint(0, min<int>((int)eject_hubs.size()-1, 5));
                    int h = eject_hubs[pick].second;
                    const auto& victims = consumers[h];
                    int joint = cut_multi(victims, s, n);
                    int per_budget = max(3, joint / (int)victims.size() + 1);
                    vector<u64> shared_new;
                    for(size_t vi=0; vi<victims.size() && (int)g.val.size()<758; ++vi) {
                        vector<u64> rem_peers;
                        for(size_t vj=vi+1; vj<victims.size(); ++vj) rem_peers.push_back(g.val[victims[vj]]);
                        rebuild_cone(g, victims[vi], per_budget, rng, st, max(10, width*2), &shared_new, &shared_new, &rem_peers, jit_mul_bias);
                        shared_new.push_back(g.val[victims[vi]]);
                    }
                }
            }
        }

        // 2C) Reconvergence-Driven Joint 2-Root Window Exact MITM Resynthesis (Riener et al. 2019/2022):
        // Cuts a 2-root heavy window (u, v) and finds a single shared intermediate z that is
        // simultaneously 1-step backward from BOTH u and v and 1-step forward from alive nodes
        // (or synthesizable via Thurber small-residual), replacing two cones in 3 ops.
        if(heavy_cones.size() >= 2 && (int)g.val.size() < 748 &&
           (focus_arm == 0 || focus_arm == 2 || focus_arm == 3)) {
            int max_pairs = min<int>(4, (int)heavy_cones.size() * ((int)heavy_cones.size() - 1) / 2);
            int win_added = 0;
            auto& back_u = rc_set;
            if (back_u.tab.size() < 512) back_u.reserve(256);
            vector<u64> alive_top;
            alive_top.reserve(32);
            for(int pi = 0; pi < max_pairs && win_added < 6 && (int)g.val.size() < 756; ++pi) {
                int i1 = (pi < 2) ? pi : rng.randint(0, min<int>((int)heavy_cones.size() - 1, 7));
                int i2 = (pi == 0) ? 1 : rng.randint(0, min<int>((int)heavy_cones.size() - 1, 7));
                if(i1 == i2) continue;
                int u = heavy_cones[i1].second, v = heavy_cones[i2].second;
                vector<int> pair_roots = {u, v};
                int joint_cost = cut_multi(pair_roots, s, n);
                if(joint_cost < 4) continue;
                alive_top.clear();
                for(int i = 0; i < n; ++i) if(!blocked[i]) alive_top.push_back(g.val[i]);
                if(alive_top.size() > 28) {
                    // Keep smallest/most-reused values plus random sample
                    sort(alive_top.begin(), alive_top.end());
                    alive_top.erase(unique(alive_top.begin(), alive_top.end()), alive_top.end());
                    if(alive_top.size() > 28) {
                        vector<u64> sub;
                        sub.reserve(28);
                        for(int k = 0; k < 14; ++k) sub.push_back(alive_top[k]);
                        for(int k = 0; k < 14; ++k) sub.push_back(alive_top[14 + rng.randint(0, (int)alive_top.size() - 15)]);
                        alive_top.swap(sub);
                    }
                }
                u64 tu = g.val[u], tv = g.val[v];
                back_u.clear();
                for(u64 a : alive_top) {
                    inverse(tu, a, lim, [&](u64 z) {
                        if(z > 1 && z != tu && z != tv && fresh(z)) back_u.emplace(z, 1);
                        return false;
                    });
                }
                if(back_u.cnt == 0) continue;
                int res_budget = 3;
                for(u64 a : alive_top) {
                    if(win_added >= 6 || (int)g.val.size() >= 756) break;
                    inverse(tv, a, lim, [&](u64 z) {
                        if(win_added >= 6 || (int)g.val.size() >= 756) return true;
                        if(back_u.count(z)) {
                            ++st.probes;
                            if(idx.has(z, blocked)) {
                                insert(z);
                                ++win_added;
                                return false;
                            } else if(z <= 65535 && res_budget > 0 && joint_cost >= 5) {
                                insert(z);
                                ++win_added;
                                seed_small_residual(g, z, alive_top, idx, lim, res_budget);
                                return false;
                            }
                        }
                        return false;
                    });
                }
            }
        }

        // 3) Single-Cone Backward Beam + Product-Nudge + MCM Lookahead on highest-cost cones (cost >= 4)
        if(!heavy_cones.empty() && (int)g.val.size()<748) {
            int try_cones = min<int>(heavy_cones.size(), (focus_arm==0) ? max(7, width+2) : max(4, width));
            int beam_w = (focus_arm==0) ? max(28, width * 4) : max(18, width * 3);
            for(int ci=0; ci<try_cones && (int)g.val.size()<754; ++ci) {
                int pick = (ci < 3) ? ci : rng.randint(0, min<int>((int)heavy_cones.size()-1, try_cones*2));
                int v = heavy_cones[pick].second;
                int cost = cut(v, s, n);
                if(cost >= 4) rebuild_cone(g, v, cost, rng, st, beam_w, nullptr, nullptr, &heavy_vals, jit_mul_bias);
            }
        }

        // 4) 3-Factor Product & Additive Chain Reassociation + 4B) DAG-Aware Distributive/Factoring Rewriting
        if((int)g.val.size()<750) {
            int reassoc_added=0;
            int reassoc_cap=(focus_arm==2) ? max(12, width*3) : max(7, width*2);
            auto try_free_mid=[&](u64 M, bool strictly_free) {
                if(reassoc_added>=reassoc_cap || !fresh(M) || M<=1 || M>lim) return;
                bool connected=false;
                for(int ti:g.goals) {
                    u64 t=g.val[ti];
                    if(inverse(t, M, lim, [&](u64 z){
                        if(g.ids.count(z)) return true;
                        ++st.probes;
                        if(idx.has_any(z)) {
                            if(fresh(z)) insert(z);
                            return true;
                        }
                        return false;
                    })) { connected=true; break; }
                }
                if(connected || (strictly_free && rng.uniform()<0.35)) {
                    insert(M);
                    ++reassoc_added;
                }
            };
            for(int i=s;i<n && reassoc_added<reassoc_cap;++i) {
                uint8_t op=dag[i-s].op;
                int l=left[i], r=right[i];
                if(op==OP_MUL || op==OP_ADD) {
                    int kids[2]={l, r};
                    for(int side=0;side<2;++side) {
                        int m=kids[side], c=kids[1-side];
                        if(m<s || m==c) continue;
                        if(dag[m-s].op!=op) continue;
                        bool free_m=(refs[m]==1 && !protect[m]);
                        if(!free_m && refs[m]>2) continue;
                        u64 a=g.val[left[m]], b=g.val[right[m]], cv=g.val[c];
                        if(op==OP_MUL) {
                            if(a>1 && cv>1 && (u128)a*cv<=lim) try_free_mid(a*cv, free_m);
                            if(b!=a && b>1 && cv>1 && (u128)b*cv<=lim) try_free_mid(b*cv, free_m);
                        } else {
                            if(a+cv<=lim) try_free_mid(a+cv, free_m);
                            if(b!=a && b+cv<=lim) try_free_mid(b+cv, free_m);
                        }
                    }
                }
                if((op==OP_ADD || op==OP_SUB) && l>=s && r>=s &&
                   dag[l-s].op==OP_MUL && dag[r-s].op==OP_MUL) {
                    int la=left[l], lb=right[l], ra=left[r], rb=right[r];
                    int other1=-1, other2=-1;
                    if(la==ra) { other1=lb; other2=rb; }
                    else if(la==rb) { other1=lb; other2=ra; }
                    else if(lb==ra) { other1=la; other2=rb; }
                    else if(lb==rb) { other1=la; other2=ra; }
                    if(other1>=0) {
                        u64 x=g.val[other1], y=g.val[other2];
                        u64 alt = (op==OP_ADD) ? (x+y<=lim ? x+y : 0)
                                               : (x>y ? x-y : (y>x ? y-x : 0));
                        bool free_pair = (refs[l]==1 && !protect[l]) || (refs[r]==1 && !protect[r]);
                        if(alt>1 && alt<=lim && fresh(alt) && (free_pair || idx.has_any(alt))) {
                            insert(alt);
                            ++reassoc_added;
                        }
                    }
                }
                if(op==OP_MUL) {
                    int kids[2]={l, r};
                    for(int side=0; side<2 && reassoc_added<reassoc_cap; ++side) {
                        int m=kids[side], c=kids[1-side];
                        if(m<s || refs[m]>1 || protect[m]) continue;
                        uint8_t mop=dag[m-s].op;
                        if(mop!=OP_ADD && mop!=OP_SUB) continue;
                        u64 a=g.val[left[m]], b=g.val[right[m]], cv=g.val[c];
                        if(cv<=1 || (u128)a*cv>lim || (u128)b*cv>lim) continue;
                        u64 ac=a*cv, bc=b*cv;
                        bool has_ac = g.ids.count(ac) || idx.has_any(ac);
                        bool has_bc = g.ids.count(bc) || idx.has_any(bc);
                        if(has_ac && fresh(bc)) { insert(bc); ++reassoc_added; }
                        else if(has_bc && fresh(ac)) { insert(ac); ++reassoc_added; }
                    }
                }
            }
        }

        // 5) Pair-Cut (2-node simultaneous cut + 2-Target Residual MITM & GCD/Diff Hub)
        if(deep.size()>=2 && (int)g.val.size()<750) {
            int npairs=min<int>((int)deep.size()/2, (focus_arm==1) ? max(6, width) : max(3, width/2));
            vector<u64> cand1_list;
            cand1_list.reserve(32);
            for(int pi=0;pi<npairs;++pi) {
                if((int)g.val.size()>=762) break;
                int v1=deep[2*pi], v2=deep[2*pi+1];
                cut_pair(v1, v2, s, n);
                u64 t1=g.val[v1], t2=g.val[v2];

                // 5a) Pairwise GCD / Diff 1-op hub injection
                u64 g12 = std::gcd(t1, t2);
                if(g12 >= 16 && fresh(g12) && probe(g12)) {
                    u64 q1 = t1 / g12, q2 = t2 / g12;
                    bool ok1 = (q1 <= 1) || g.ids.count(q1) || probe(q1);
                    bool ok2 = (q2 <= 1) || g.ids.count(q2) || probe(q2);
                    if(ok1 && ok2) {
                        insert(g12);
                        if(q1 > 1 && fresh(q1)) insert(q1);
                        if(q2 > 1 && fresh(q2)) insert(q2);
                    }
                }
                u64 d12 = (t1 > t2) ? (t1 - t2) : (t2 - t1);
                if(d12 >= 2 && fresh(d12) && probe(d12)) {
                    insert(d12);
                }

                auto& cand1 = rc_set;
                cand1.clear();
                cand1_list.clear();
                int start=rng.randint(0,n-1);
                int cap1=min(n, 32);
                for(int j=0;j<cap1;++j) {
                    int a=perm[(start+j)%n];
                    if(blocked[a]) continue;
                    inverse_fd2(t1, idx.fdiv[v1], g.val[a], idx.fdiv[a], lim, [&](u64 z){
                        if(fresh(z) && probe(z)) {
                            if(!cand1.count(z)) {
                                cand1.emplace(z, 1);
                                if(cand1_list.size() < 24) cand1_list.push_back(z);
                            }
                        }
                        return false;
                    });
                }
                if(cand1.cnt == 0) continue;
                bool pair_hit=false;
                for(int j=0;j<n && !pair_hit;++j) {
                    int a=perm[(start+j)%n];
                    if(blocked[a]) continue;
                    pair_hit=inverse_fd2(t2, idx.fdiv[v2], g.val[a], idx.fdiv[a], lim, [&](u64 z){
                        if(!cand1.count(z)) return false;
                        insert(z);
                        return true;
                    });
                }
                // 5b) Opposite/Same Residual & Quotient MITM:
                // z is 1-op from alive and 1-op from (alive, t1); check if B = t2 +/- z or t2 / z
                // is also 1-op reachable from unblocked alive (4 ops total for 2 targets).
                if(!pair_hit) {
                    for(u64 z : cand1_list) {
                        if(t2 > z) {
                            u64 b = t2 - z;
                            if(fresh(b) && probe(b)) { insert(z); insert(b); break; }
                        }
                        if(t2 + z <= lim) {
                            u64 b = t2 + z;
                            if(fresh(b) && probe(b)) { insert(z); insert(b); break; }
                        }
                        if(z > 1 && (t2 % z) == 0) {
                            u64 b = t2 / z;
                            if(b > 1 && fresh(b) && probe(b)) { insert(z); insert(b); break; }
                        }
                    }
                }
            }
        }

        // 6) Three operations, or four with an exact scale factor.
        int budget=width*max(2500,n*100);
        vector<u64> s6_val;
        vector<FastDiv64> s6_fd;
        s6_val.reserve(n);
        s6_fd.reserve(n);
        for(int v:deep) {
            if(budget<=0 || (int)g.val.size()>=766) break;
            int cost=cut(v,s,n);
            u64 t=g.val[v];
            int start=rng.randint(0,n-1);
            // Pre-extract contiguous unblocked alive values & FastDiv64 rotated by start:
            // eliminates modulo, perm indirection, and blocked[] branch in match2 inner loops.
            s6_val.clear(); s6_fd.clear();
            u64 max_alive = 0;
            for(int j=0;j<n;++j) {
                int idx_p = j + start;
                if(idx_p >= n) idx_p -= n;
                int b = perm[idx_p];
                if(blocked[b]) continue;
                u64 vb = g.val[b];
                s6_val.push_back(vb);
                s6_fd.push_back(idx.fdiv[b]);
                if(vb > max_alive) max_alive = vb;
            }
            const int al_n = (int)s6_val.size();
            const u64* aval = s6_val.data();
            const FastDiv64* afd = s6_fd.data();

            auto match2=[&](u64 y)->bool {
                if(!fresh(y) || budget <= 0) return false;
                const int lim_k = min(al_n, budget);
                auto emit_z = [&](u64 z) {
                    if(z==y || !probe(z) || !fresh(z)) return false;
                    insert(z); insert(y); return true;
                };
                if(y > max_alive) {
                    for(int k=0;k<lim_k;++k) {
                        if(k + 4 < lim_k) {
                            u64 a4 = aval[k + 4];
                            __builtin_prefetch(&idx.bloom[PairIndex::mix_h(y - a4) >> 50], 0, 1);
                            __builtin_prefetch(&idx.bloom[PairIndex::mix_h(y + a4) >> 50], 0, 1);
                        }
                        if(inverse_fd_gt(y, aval[k], afd[k], lim, emit_z)) {
                            budget -= (k + 1);
                            return true;
                        }
                    }
                    budget -= lim_k;
                    return false;
                }
                FastDiv64 fd_y = FastDiv64::make(y);
                for(int k=0;k<lim_k;++k) {
                    if(k + 4 < lim_k) {
                        u64 a4 = aval[k + 4];
                        __builtin_prefetch(&idx.bloom[PairIndex::mix_h(y > a4 ? y - a4 : a4 - y) >> 50], 0, 1);
                        __builtin_prefetch(&idx.bloom[PairIndex::mix_h(y + a4) >> 50], 0, 1);
                    }
                    if(inverse_fd2(y, fd_y, aval[k], afd[k], lim, emit_z)) {
                        budget -= (k + 1);
                        return true;
                    }
                }
                budget -= lim_k;
                return false;
            };
            bool found=false;
            int cap=min(n,12+2*width);
            for(int j=0;j<cap && budget>0 && !found;j++) {
                int idx_p = start + j;
                if(idx_p >= n) idx_p -= n;
                int a=perm[idx_p];
                if(blocked[a]) continue;
                found=inverse_fd2(t,idx.fdiv[v],g.val[a],idx.fdiv[a],lim,[&](u64 y){
                    if(match2(y)) return true;
                    if(cost<4 || !fresh(y)) return false;
                    for(int k=0;k<al_n;++k) if(aval[k]>1) {
                        u64 q; if(!afd[k].divides(y, q)) continue;
                        if(match2(q)) { insert(y); return true; }
                    }
                    return false;
                });
            }
            if(!found && budget>0) {
                int m=idx.rows.size(),off=rng.randint(0,m-1);
                u64 goal=t;
                if(cost>=4 && rng.uniform()<0.55) {
                    int a=perm[start];
                    if(!blocked[a] && t>g.val[a] && fresh(t-g.val[a])) goal=t-g.val[a];
                }
                FastDiv64 fd_goal = (goal == t) ? idx.fdiv[v] : FastDiv64::make(goal);
                int row_lim = min(m, 5000);
                for(int j=0;j<row_lim && budget>0;j++) {
                    int ri = j + off;
                    if(ri >= m) ri -= m;
                    const auto& h=idx.rows[ri];
                    if(blocked[h.a]|blocked[h.b]) continue;
                    --budget;
                    if(inverse_fdx(goal,fd_goal,h.value,lim,[&](u64 z){
                        if(!probe(z) || !fresh(h.value) || !fresh(z)) return false;
                        insert(z); insert(h.value); if(goal!=t) insert(goal);
                        return true;
                    })) break;
                }
            }
        }
        st.bridges+=g.val.size()-n;
    }
};
}
