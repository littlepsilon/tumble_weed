#pragma once
#include "closure.hpp"
#include <numeric>
namespace tumbleweed {

// Deterministic 64-bit Miller-Rabin + Pollard-Rho factorization (HYPERWALK-inspired)
namespace factor_detail {
inline u64 mul_mod(u64 a, u64 b, u64 m) {
    return (u64)((u128)a * b % m);
}
inline u64 pow_mod(u64 a, u64 d, u64 m) {
    u64 r = 1;
    a %= m;
    while (d) {
        if (d & 1) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        d >>= 1;
    }
    return r;
}
inline bool is_prime(u64 n) {
    if (n < 2) return false;
    static constexpr u64 small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}
inline u64 pollard_rho(u64 n, Rng& rng) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (int attempt = 0; attempt < 6; ++attempt) {
        u64 c = 1 + (rng.next() % (n - 1));
        u64 y = 2 + (rng.next() % (n - 2));
        u64 g = 1, q = 1, r = 1, x = y, ys = y;
        int steps = 0;
        while (g == 1 && steps < 4096) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = (mul_mod(y, y, n) + c) % n;
            u64 k = 0;
            while (k < r && g == 1 && steps < 4096) {
                ys = y;
                u64 lim = min<u64>(64, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = (mul_mod(y, y, n) + c) % n;
                    u64 diff = x > y ? x - y : y - x;
                    q = mul_mod(q, diff ? diff : 1, n);
                }
                g = std::gcd(q, n);
                k += lim;
                steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = (mul_mod(ys, ys, n) + c) % n;
                u64 diff = x > ys ? x - ys : ys - x;
                g = std::gcd(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}
inline void collect_factors(u64 n, vector<u64>& out, Rng& rng, int depth = 0) {
    if (n <= 1 || depth > 12 || out.size() >= 12) return;
    if (is_prime(n)) { out.push_back(n); return; }
    // Trial division for small primes first
    static constexpr u64 sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
    for (u64 p : sp) {
        if (n % p == 0) {
            out.push_back(p);
            collect_factors(n / p, out, rng, depth + 1);
            return;
        }
    }
    u64 d = pollard_rho(n, rng);
    if (d > 1 && d < n) {
        collect_factors(d, out, rng, depth + 1);
        collect_factors(n / d, out, rng, depth + 1);
    }
}
} // namespace factor_detail

// Introduce a group of mutually supporting values:
// 1) Target quotients and inter-target differences (original motif)
// 2) Pollard-Rho non-trivial factors of targets and shifted targets (HYPERWALK)
// 3) Modular quotient/remainder backward bridges against existing pool values (raunakdey07)
// 4) Hcub / Boyar-Peralta (Voronenko & Puschel 2007; Boyar et al. 2013) cumulative-benefit
//    multi-target shared hub bundles (GCD, pairwise differences, half-sums + 2-step bridges)
void motifs(Network& g, Rng& rng, int width) {
    struct Candidate { u64 x, y, m; double score; };
    vector<Candidate> offers;
    int scale = 6 + rng.randint(0, 18);
    for (int i : g.goals) {
        u64 x = g.val[i];
        for (int k = 2; k <= scale; k++) if (x % (u64)k == 0) {
            u64 q = x / k;
            for (int j : g.goals) if (i != j && g.val[j] != q) {
                u64 t = g.val[j], d = q > t ? q - t : t - q;
                double score = bit_len(x) - bit_len(d) + rng.uniform() * 4.0;
                if (g.ids.count(d)) score += 3;
                if (d > 1 && q % d == 0) score += 2;
                offers.push_back({q, d, (u64)k, score});
            }
        }
    }
    int cap = min<int>(offers.size(), max(6, width * 2));
    partial_sort(offers.begin(), offers.begin() + cap, offers.end(),
                 [](auto& a, auto& b) { return a.score > b.score; });
    for (int i = 0; i < cap; ++i) {
        auto& c = offers[i];
        g.add(c.x); g.add(c.y); g.add(c.m);
    }

    // 2) Pollard-Rho factorization of targets & target +/- pool shifts
    int base_n = g.base;
    int fac_budget = max(4, width);
    int gsz = (int)g.goals.size();
    if (gsz > 0 && base_n <= 700) {
        vector<u64> pfs;
        for (int k = 0; k < min(gsz, fac_budget); ++k) {
            int gi = g.goals[rng.randint(0, gsz - 1)];
            u64 t = g.val[gi];
            u64 cand = t;
            bool shifted = false;
            if (rng.uniform() < 0.55 && base_n > 0) {
                u64 a = g.val[rng.randint(0, base_n - 1)];
                if (a < t && rng.uniform() < 0.5) { cand = t - a; shifted = true; }
                else if (t + a <= g.limit) { cand = t + a; shifted = true; }
            }
            if (cand <= 3) continue;
            pfs.clear();
            factor_detail::collect_factors(cand, pfs, rng);
            if (pfs.size() >= 2) {
                u64 f = 1;
                for (size_t idx = 0; idx < pfs.size(); ++idx) {
                    if (idx % 2 == 0) f *= pfs[idx];
                }
                if (f > 1 && f < cand) {
                    if (shifted) g.add(cand);
                    g.add(f);
                    g.add(cand / f);
                }
            }
        }
    }

    // 3) Modular quotient/remainder backward transitions: t = q*a + r or q2*a - r2
    if (gsz > 0 && base_n > 0 && base_n <= 700) {
        int qr_added = 0;
        int qr_cap = max(6, width * 2);
        for (int k = 0; k < min(gsz, 8) && qr_added < qr_cap; ++k) {
            int gi = g.goals[rng.randint(0, gsz - 1)];
            u64 t = g.val[gi];
            for (int j = 0; j < min(base_n, 48) && qr_added < qr_cap; ++j) {
                u64 a = g.val[rng.randint(0, base_n - 1)];
                if (a <= 1 || a >= t) continue;
                u64 r = t % a;
                u64 q = t / a;
                if (r == 0) {
                    if (!g.ids.count(q)) { g.add(q); ++qr_added; }
                } else if (g.ids.count(r)) {
                    u64 m = t - r;
                    if (!g.ids.count(m)) { g.add(m); ++qr_added; }
                    if (!g.ids.count(q)) { g.add(q); ++qr_added; }
                } else {
                    u64 r2 = a - r;
                    if (g.ids.count(r2) && t + r2 <= g.limit) {
                        u64 m2 = t + r2;
                        if (!g.ids.count(m2)) { g.add(m2); ++qr_added; }
                        if (!g.ids.count(q + 1)) { g.add(q + 1); ++qr_added; }
                    }
                }
            }
        }
    }

    // 4) Hcub / Boyar-Peralta Multi-Target Cumulative-Benefit Hub Bundles:
    // Propose candidate algebraic hubs (pairwise GCDs, shifted GCDs, pairwise differences,
    // half-sums) scored by cumulative benefit across ALL targets, then inject the top
    // hubs together with their 2-step quotient/remainder bridges.
    if (gsz >= 3 && (int)g.val.size() <= 710) {
        vector<u64> gvals;
        gvals.reserve(gsz);
        for (int gi : g.goals) gvals.push_back(g.val[gi]);
        vector<u64> hub_pool;
        hub_pool.reserve(96);
        auto push_hub = [&](u64 h) {
            if (h > 2 && h <= g.limit && !g.ids.count(h)) hub_pool.push_back(h);
        };
        int pairs = min(gsz * (gsz - 1) / 2, 48);
        for (int p_it = 0; p_it < pairs; ++p_it) {
            int i = rng.randint(0, gsz - 1);
            int j = rng.randint(0, gsz - 1);
            if (i == j) continue;
            u64 ti = gvals[i], tj = gvals[j];
            if (ti < tj) swap(ti, tj);
            u64 gd = std::gcd(ti, tj);
            push_hub(gd);
            u64 diff = ti - tj;
            push_hub(diff);
            if (((ti ^ tj) & 1ULL) == 0 && (u128)ti + tj <= (u128)g.limit * 2) {
                u64 mid = (u64)(((u128)ti + tj) >> 1);
                push_hub(mid);
                if (mid > tj) push_hub(mid - tj);
            }
            // Shifted GCD using a random existing small/medium pool value
            if (base_n > 0) {
                u64 a = g.val[rng.randint(0, base_n - 1)];
                if (a < tj) push_hub(std::gcd(ti - a, tj - a));
                if (ti + a <= g.limit) push_hub(std::gcd(ti + a, tj + a));
            }
        }
        sort(hub_pool.begin(), hub_pool.end());
        hub_pool.erase(unique(hub_pool.begin(), hub_pool.end()), hub_pool.end());

        vector<pair<double, u64>> scored_hubs;
        scored_hubs.reserve(hub_pool.size());
        for (u64 h : hub_pool) {
            double ben = 0.0;
            int covered = 0;
            for (u64 t : gvals) {
                if (t == h) continue;
                if (t > h && t % h == 0) {
                    ben += 3.0; ++covered;
                } else if (t > h) {
                    u64 r = t % h;
                    if (g.ids.count(r) || (r > 0 && g.ids.count(h - r) && t + (h - r) <= g.limit)) {
                        ben += 2.0; ++covered;
                    }
                }
                u64 d = (t > h) ? (t - h) : (h - t);
                if (d > 0 && g.ids.count(d)) {
                    ben += 1.5; ++covered;
                }
            }
            if (covered >= 2) {
                scored_hubs.emplace_back(ben + rng.uniform() * 0.4, h);
            }
        }
        if (!scored_hubs.empty()) {
            int keep = min<int>((int)scored_hubs.size(), max(2, width / 2));
            partial_sort(scored_hubs.begin(), scored_hubs.begin() + keep, scored_hubs.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
            int budget = 18;
            for (int hi = 0; hi < keep && budget > 0 && (int)g.val.size() < 752; ++hi) {
                u64 h = scored_hubs[hi].second;
                g.add(h); --budget;
                for (u64 t : gvals) {
                    if (budget <= 0 || (int)g.val.size() >= 752) break;
                    if (t <= h) continue;
                    u64 r = t % h, q = t / h;
                    if (r == 0) {
                        if (!g.ids.count(q)) { g.add(q); --budget; }
                    } else if (g.ids.count(r)) {
                        if (!g.ids.count(q)) { g.add(q); --budget; }
                        if (!g.ids.count(t - r)) { g.add(t - r); --budget; }
                    } else if (g.ids.count(h - r) && t + (h - r) <= g.limit) {
                        if (!g.ids.count(q + 1)) { g.add(q + 1); --budget; }
                        if (!g.ids.count(t + (h - r))) { g.add(t + (h - r)); --budget; }
                    }
                }
            }
        }
    }

    // 5) V5 GroupB / Dense-Target Continued-Fraction & 2nd-Order Difference Hubs:
    // When multiple targets share the same magnitude/digit-length (e.g. GroupB),
    // pairwise quotients q = T_i / T_j lie in [1..16], so T_i = q*T_j +/- r and
    // 2nd-order gap differences |(T_{i+1}-T_i) - (T_{j+1}-T_j)| expose direct
    // cross-target affine chains that single-target factorization misses.
    if (gsz >= 3 && (int)g.val.size() <= 730) {
        vector<u64> sg;
        sg.reserve(gsz);
        for (int gi : g.goals) sg.push_back(g.val[gi]);
        sort(sg.begin(), sg.end());
        sg.erase(unique(sg.begin(), sg.end()), sg.end());

        vector<u64> cf_cands;
        cf_cands.reserve(96);
        auto push_cf = [&](u64 v) {
            if (v > 2 && v <= g.limit && !g.ids.count(v)) cf_cands.push_back(v);
        };
        int sm = (int)sg.size();
        vector<u64> adj_gaps;
        adj_gaps.reserve(sm);
        for (int i = 0; i + 1 < sm; ++i) {
            u64 gap = sg[i + 1] - sg[i];
            if (gap > 0) {
                adj_gaps.push_back(gap);
                push_cf(gap);
            }
        }
        // Small-quotient continued-fraction remainders & overshoots
        for (int i = 0; i < sm; ++i) {
            for (int step = 1; step <= 3 && i + step < sm; ++step) {
                u64 lo = sg[i], hi = sg[i + step];
                if (lo < 2 || hi <= lo) continue;
                u64 q = hi / lo;
                if (q >= 1 && q <= 16) {
                    u64 r = hi % lo;
                    if (r > 0) {
                        push_cf(r);
                        if (q >= 2 && (u128)q * lo <= g.limit) push_cf(q * lo);
                        u64 r2 = lo - r;
                        if (r2 > 0 && (u128)(q + 1) * lo <= g.limit) {
                            push_cf(r2);
                            push_cf((q + 1) * lo);
                        }
                    }
                }
            }
        }
        // 2nd-order differences & pairwise GCDs of sorted target gaps
        int gn = (int)adj_gaps.size();
        int gpairs = min(gn * (gn - 1) / 2, 36);
        for (int it = 0; it < gpairs && gn >= 2; ++it) {
            int i = rng.randint(0, gn - 1);
            int j = rng.randint(0, gn - 1);
            if (i == j) continue;
            u64 d1 = adj_gaps[i], d2 = adj_gaps[j];
            if (d1 < d2) swap(d1, d2);
            if (d1 > d2) push_cf(d1 - d2);
            u64 gd = std::gcd(d1, d2);
            if (gd > 2) push_cf(gd);
        }
        sort(cf_cands.begin(), cf_cands.end());
        cf_cands.erase(unique(cf_cands.begin(), cf_cands.end()), cf_cands.end());
        int cf_budget = 16;
        for (u64 h : cf_cands) {
            if (cf_budget <= 0 || (int)g.val.size() >= 764) break;
            // Prioritize hubs that are already 1-op from an existing value or divide/bridge >=2 targets
            int hits = 0;
            for (u64 t : sg) {
                if (t == h) continue;
                if (t > h && (t % h == 0 || g.ids.count(t - h))) { ++hits; if (hits >= 2) break; }
                else if (h > t && g.ids.count(h - t)) { ++hits; if (hits >= 2) break; }
            }
            if (hits >= 1 || rng.uniform() < 0.25) {
                g.add(h);
                --cf_budget;
            }
        }
    }

    // 6) V6 Modular Residue / Divisible-Delta Hub Mining:
    // For small moduli m in existing pool (2..32), find target pairs with T_i == T_j (mod m),
    // so (T_i - T_j) / m is an exact integer hub bridging T_i and T_j via m*q +/- T_j.
    if ((int)g.goals.size() >= 2 && (int)g.val.size() < 756) {
        vector<u64> mods;
        for (int i = 0; i < min<int>(g.base, 256); ++i) {
            u64 v = g.val[i];
            if (v >= 2 && v <= 32) mods.push_back(v);
        }
        sort(mods.begin(), mods.end());
        mods.erase(unique(mods.begin(), mods.end()), mods.end());
        int mod_budget = 14;
        for (u64 m : mods) {
            if (mod_budget <= 0 || (int)g.val.size() >= 764) break;
            vector<u64> bucket(m, 0);
            for (int gi : g.goals) {
                u64 t = g.val[gi];
                u64 r = t % m;
                if (bucket[r] != 0 && bucket[r] != t) {
                    u64 hi = max(t, bucket[r]), lo = min(t, bucket[r]);
                    u64 diff = hi - lo;
                    u64 q = diff / m;
                    if (q > 1 && !g.ids.count(q)) {
                        g.add(q);
                        --mod_budget;
                        if (mod_budget <= 0) break;
                    }
                }
                bucket[r] = t;
            }
        }
    }

    // Vary the small core and divisor cover across reheating cycles.
    if (g.base <= 70) {
        for (int k = 1; k <= scale && (u64)k <= g.limit; k++) {
            if (k <= 6 || rng.uniform() < 0.45) g.add(k);
            for (int t : g.goals)
                if (g.val[t] % (u64)k == 0 && rng.uniform() < 0.72) g.add(g.val[t] / k);
        }
    }

    // 6) V9 TriWalk/Quartet Bridge Mining (values NOT in g.val participating in >=2 distinct identities):
    // A value w = a op b = c op' d outside the current value set can simultaneously derive itself and
    // unlock a second derivation, collapsing 2+ existing helpers into 1 shared bridge!
    if (g.base > 2 && g.val.size() < 700) {
        static thread_local FlatMap64 bridge_cnt(8192);
        static thread_local vector<u64> bridge_keys;
        bridge_cnt.clear();
        bridge_keys.clear();
        int nb = min(g.base, 140);
        // Sample up to 140 base values (prioritizing goals + high-use hubs + random tail)
        vector<int> sample_idx;
        sample_idx.reserve(nb);
        for (int gi : g.goals) if (gi < g.base) sample_idx.push_back(gi);
        for (int i = 0; i < g.base && (int)sample_idx.size() < nb; ++i) {
            if (i < g.s || (i < (int)g.use.size() && g.use[i] >= 2)) sample_idx.push_back(i);
        }
        for (int k = 0; k < nb && (int)sample_idx.size() < nb; ++k) {
            sample_idx.push_back(rng.randint(0, g.base - 1));
        }
        sort(sample_idx.begin(), sample_idx.end());
        sample_idx.erase(unique(sample_idx.begin(), sample_idx.end()), sample_idx.end());
        int ns = (int)sample_idx.size();
        vector<u64> sv(ns);
        vector<FastDiv64> sf(ns);
        for (int i = 0; i < ns; ++i) {
            sv[i] = g.val[sample_idx[i]];
            sf[i] = FastDiv64::make(sv[i]);
        }
        auto bump = [&](u64 w) {
            if (!w || w > g.limit || g.ids.count(w)) return;
            auto [ptr, ins] = bridge_cnt.emplace(w, 1);
            if (!ins) {
                if (++(ptr->second) == 2) bridge_keys.push_back(w);
            }
        };
        for (int i = 0; i < ns; ++i) {
            u64 vi = sv[i];
            for (int j = 0; j < i; ++j) {
                u64 a = vi, b = sv[j];
                int bi = j;
                if (a < b) { swap(a, b); bi = i; }
                if (a <= g.limit - b) bump(a + b);
                if (a > b) bump(a - b);
                if ((u128)a * b <= g.limit) bump(a * b);
                u64 q;
                if (b > 1 && sf[bi].divides(a, q)) bump(q);
            }
        }
        if (!bridge_keys.empty()) {
            vector<pair<int, u64>> ranked;
            ranked.reserve(bridge_keys.size());
            for (u64 w : bridge_keys) {
                int c = bridge_cnt.at(w);
                ranked.emplace_back(min(c, 16) * 16 + (int)(rng.next() & 15ULL), w);
            }
            int bcap = min<int>((int)ranked.size(), max(12, width * 3));
            partial_sort(ranked.begin(), ranked.begin() + bcap, ranked.end(),
                         [](const auto& x, const auto& y) { return x.first > y.first; });
            for (int i = 0; i < bcap && g.val.size() < 740; ++i) {
                g.add(ranked[i].second);
            }
        }
    }

    // 8) V10 Virtual 2D Lattice Shared-Modulus Hub Mining (GroupB / Large Multi-Target):
    // Projects all targets T_i onto candidate shared moduli M near sqrt(max_T):
    //     T_i = q_i * M +/- r_i   (|r_i| <= M/2)
    // Picks the lowest-entropy modulus M (maximizing shared quotients/remainders &
    // existing DAG hits) and injects {M, shared q_i, q_i*M, shared/small |r_i|} into g.
    if (gsz >= 4 && (int)g.val.size() < 745) {
        u64 tmax = 0;
        vector<u64> tvals;
        tvals.reserve(gsz);
        for (int gi : g.goals) {
            u64 tv = g.val[gi];
            tvals.push_back(tv);
            if (tv > tmax) tmax = tv;
        }
        if (tmax >= (1ULL << 16)) {
            double lg = log2((double)tmax);
            u64 loM = max<u64>(16, (u64)pow(2.0, max(4.0, lg * 0.34)));
            u64 hiM = min<u64>(g.limit / 2, (u64)pow(2.0, min(61.0, lg * 0.64)));

            // Gather up to 24 candidate moduli M from existing mid-scale DAG nodes & 1-op products
            vector<u64> mcands;
            mcands.reserve(32);
            int cur_n = (int)g.val.size();
            for (int i = 0; i < cur_n && (int)mcands.size() < 16; ++i) {
                u64 v = g.val[i];
                if (v >= loM && v <= hiM) mcands.push_back(v);
            }
            for (int tries = 0; tries < 24 && (int)mcands.size() < 24 && cur_n >= 2; ++tries) {
                u64 a = g.val[rng.randint(0, cur_n - 1)];
                u64 b = g.val[rng.randint(0, cur_n - 1)];
                if (a > 1 && b > 1 && (u128)a * b <= hiM) {
                    u64 pr = a * b;
                    if (pr >= loM && pr <= hiM) mcands.push_back(pr);
                }
            }
            sort(mcands.begin(), mcands.end());
            mcands.erase(unique(mcands.begin(), mcands.end()), mcands.end());

            u64 bestM = 0;
            double bestSc = 1e18;
            for (u64 M : mcands) {
                u64 halfM = M >> 1;
                int hits = 0, zero_r = 0;
                vector<u64> qs;
                qs.reserve(gsz);
                for (u64 T : tvals) {
                    if (T < M) continue;
                    u64 num = (T <= g.limit - halfM) ? (T + halfM) : T;
                    u64 q = num / M;
                    if ((u128)q * M > g.limit) q = T / M;
                    u64 prod = q * M;
                    u64 r = (prod >= T) ? (prod - T) : (T - prod);
                    if (q > 1) qs.push_back(q);
                    if (r == 0) ++zero_r;
                    if (g.ids.count(q)) ++hits;
                    if (r > 0 && g.ids.count(r)) ++hits;
                    if (prod > 0 && g.ids.count(prod)) hits += 2;
                }
                sort(qs.begin(), qs.end());
                int q_dups = 0;
                for (size_t i = 1; i < qs.size(); ++i) {
                    if (qs[i] == qs[i - 1]) ++q_dups;
                }
                double sc = (double)qs.size() - 2.2 * q_dups - 2.0 * zero_r - 1.4 * hits
                          + (g.ids.count(M) ? -1.5 : 1.0) + rng.uniform() * 0.25;
                if (sc < bestSc) {
                    bestSc = sc;
                    bestM = M;
                }
            }

            if (bestM >= loM) {
                u64 halfM = bestM >> 1;
                int budget = min(28, 760 - (int)g.val.size());
                auto inject = [&](u64 v) {
                    if (budget > 0 && v > 0 && v <= g.limit && !g.ids.count(v) && (int)g.val.size() < 760) {
                        g.add(v);
                        --budget;
                    }
                };
                inject(bestM);
                // Inject shared quotients, their q*M products, and small/anchored remainders
                FlatMap64 qfreq(gsz * 4 + 16);
                vector<tuple<u64, u64, u64>> proj;
                proj.reserve(gsz);
                for (u64 T : tvals) {
                    if (T < bestM) continue;
                    u64 num = (T <= g.limit - halfM) ? (T + halfM) : T;
                    u64 q = num / bestM;
                    if ((u128)q * bestM > g.limit) q = T / bestM;
                    u64 prod = q * bestM;
                    u64 r = (prod >= T) ? (prod - T) : (T - prod);
                    proj.emplace_back(q, prod, r);
                    if (q > 1) qfreq[q]++;
                }
                for (auto [q, prod, r] : proj) {
                    if (budget <= 0) break;
                    int qc = qfreq.count(q) ? qfreq.at(q) : 0;
                    bool useful = (qc >= 2) || (r == 0) || g.ids.count(q) || (r > 0 && g.ids.count(r));
                    if (useful) {
                        if (q > 1) inject(q);
                        if (prod > 0 && prod != q) inject(prod);
                        if (r > 0) inject(r);
                    }
                }

                // V11 Structured-Remainder Extensions on bestM:
                // (a) eps-Shift Structured Remainder: q' = q0 +/- eps (eps in [-4..+4]) where r' hits g.ids or 0
                // (b) Rational Division-Lift Lattice: T = (q_d * bestM +/- r_d) / d for small d in g.ids
                // (c) Differential Remainder Gaps: |r_i - r_j| between sorted remainders
                vector<u64> small_d;
                for (u64 d : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL, 12ULL}) {
                    if (g.ids.count(d)) small_d.push_back(d);
                }
                vector<u64> rem_list;
                rem_list.reserve(gsz);
                for (u64 T : tvals) {
                    if (budget <= 0) break;
                    if (T >= bestM) {
                        u64 num0 = (T <= g.limit - halfM) ? (T + halfM) : T;
                        u64 q0 = num0 / bestM;
                        if ((u128)q0 * bestM > g.limit) q0 = T / bestM;
                        u64 prod0 = q0 * bestM;
                        u64 r0 = (prod0 >= T) ? (prod0 - T) : (T - prod0);
                        if (r0 > 0) rem_list.push_back(r0);

                        // (a) eps-Shift search for anchored/cheap r'
                        for (int eps = -4; eps <= 4 && budget > 0; ++eps) {
                            if (eps == 0) continue;
                            if (eps < 0 && q0 <= (u64)(-eps)) continue;
                            u64 qp = (eps < 0) ? (q0 - (u64)(-eps)) : (q0 + (u64)eps);
                            if (qp == 0 || (u128)qp * bestM > g.limit) continue;
                            u64 pp = qp * bestM;
                            u64 rp = (pp >= T) ? (pp - T) : (T - pp);
                            if (rp == 0 || g.ids.count(rp)) {
                                if (qp > 1) inject(qp);
                                if (pp > 0 && pp != qp) inject(pp);
                                break;
                            }
                        }
                    }
                    // (b) Rational Division-Lift: d * T = q_d * bestM +/- r_d
                    for (u64 d : small_d) {
                        if (budget <= 0) break;
                        if ((u128)T * d > g.limit) continue;
                        u64 Td = T * d;
                        if (Td < bestM) continue;
                        u64 numd = (Td <= g.limit - halfM) ? (Td + halfM) : Td;
                        u64 qd = numd / bestM;
                        if (qd == 0 || (u128)qd * bestM > g.limit) continue;
                        u64 pd = qd * bestM;
                        u64 rd = (pd >= Td) ? (pd - Td) : (Td - pd);
                        if (rd == 0 || g.ids.count(rd) || (g.ids.count(qd) && rd * 8 < bestM)) {
                            inject(Td);
                            if (qd > 1) inject(qd);
                            if (pd > 0 && pd != qd) inject(pd);
                            if (rd > 0) inject(rd);
                            break;
                        }
                    }
                }
                // (c) Differential Remainder Chain gaps |r_{k+1} - r_k|
                if (budget > 0 && rem_list.size() >= 2) {
                    sort(rem_list.begin(), rem_list.end());
                    rem_list.erase(unique(rem_list.begin(), rem_list.end()), rem_list.end());
                    for (size_t i = 1; i < rem_list.size() && budget > 0; ++i) {
                        u64 gap = rem_list[i] - rem_list[i - 1];
                        if (gap > 0 && (gap < (bestM >> 4) || g.ids.count(gap))) {
                            inject(gap);
                            inject(rem_list[i - 1]);
                            inject(rem_list[i]);
                        }
                    }
                }

                // (d) V12 Double-Lattice (2중 격자) Level-2 Sub-Modulus & Horner Bridge Mining:
                // Projects 1st-level remainders r1 = q2 * M2 +/- r2 (with eps2 in [-2..+2]),
                // and when M1 = M2 * B', also injects Horner bridges Q_i = q1*M2 +/- q2, Q_i*B'!
                if (budget > 0 && rem_list.size() >= 2 && bestM >= 64) {
                    u64 rmax = rem_list.back();
                    if (rmax >= 32) {
                        double lgR = log2((double)rmax);
                        u64 loM2 = max<u64>(4, (u64)pow(2.0, max(2.0, lgR * 0.25)));
                        u64 hiM2 = min<u64>(max<u64>(loM2, bestM / 2), (u64)pow(2.0, min(60.0, lgR * 0.78)));
                        vector<u64> m2cands;
                        m2cands.reserve(28);
                        int cur_n2 = (int)g.val.size();
                        for (int i = 0; i < cur_n2 && (int)m2cands.size() < 16; ++i) {
                            u64 v = g.val[i];
                            if (v >= loM2 && v <= hiM2) m2cands.push_back(v);
                        }
                        for (int tries = 0; tries < 20 && (int)m2cands.size() < 24 && cur_n2 >= 2; ++tries) {
                            u64 a = g.val[rng.randint(0, cur_n2 - 1)];
                            u64 b = g.val[rng.randint(0, cur_n2 - 1)];
                            if (a > 1 && b > 1 && (u128)a * b <= hiM2) {
                                u64 pr = a * b;
                                if (pr >= loM2 && pr <= hiM2) m2cands.push_back(pr);
                            }
                        }
                        sort(m2cands.begin(), m2cands.end());
                        m2cands.erase(unique(m2cands.begin(), m2cands.end()), m2cands.end());

                        u64 bestM2 = 0;
                        double bestSc2 = 1e18;
                        for (u64 M2 : m2cands) {
                            u64 halfM2 = M2 >> 1;
                            int hits2 = 0, zero2 = 0;
                            vector<u64> q2s;
                            q2s.reserve(rem_list.size());
                            for (u64 r1 : rem_list) {
                                if (r1 < M2) continue;
                                u64 num2 = (r1 <= g.limit - halfM2) ? (r1 + halfM2) : r1;
                                u64 q2 = num2 / M2;
                                if ((u128)q2 * M2 > g.limit) q2 = r1 / M2;
                                u64 p2 = q2 * M2;
                                u64 r2 = (p2 >= r1) ? (p2 - r1) : (r1 - p2);
                                if (q2 > 1) q2s.push_back(q2);
                                if (r2 == 0) ++zero2;
                                if (g.ids.count(q2)) ++hits2;
                                if (r2 > 0 && g.ids.count(r2)) ++hits2;
                                if (p2 > 0 && g.ids.count(p2)) hits2 += 2;
                            }
                            sort(q2s.begin(), q2s.end());
                            int q2_dups = 0;
                            for (size_t i = 1; i < q2s.size(); ++i) {
                                if (q2s[i] == q2s[i - 1]) ++q2_dups;
                            }
                            double horner_bonus = (bestM % M2 == 0 && (g.ids.count(bestM / M2) || bestM / M2 == M2)) ? -2.5 : 0.0;
                            double sc2 = (double)q2s.size() - 2.2 * q2_dups - 2.0 * zero2 - 1.4 * hits2
                                       + (g.ids.count(M2) ? -1.2 : 0.8) + horner_bonus + rng.uniform() * 0.2;
                            if (sc2 < bestSc2) {
                                bestSc2 = sc2;
                                bestM2 = M2;
                            }
                        }
                        if (bestM2 >= loM2 && budget > 0) {
                            u64 halfM2 = bestM2 >> 1;
                            inject(bestM2);
                            FlatMap64 q2freq(rem_list.size() * 4 + 16);
                            vector<tuple<u64, u64, u64, u64>> proj2; // (r1, q2, q2*M2, r2)
                            for (u64 r1 : rem_list) {
                                if (r1 < bestM2) continue;
                                u64 num2 = (r1 <= g.limit - halfM2) ? (r1 + halfM2) : r1;
                                u64 q2 = num2 / bestM2;
                                if ((u128)q2 * bestM2 > g.limit) q2 = r1 / bestM2;
                                u64 p2 = q2 * bestM2;
                                u64 r2 = (p2 >= r1) ? (p2 - r1) : (r1 - p2);
                                // eps2-shift check in [-2..+2] for exact/anchored r2
                                if (r2 > 0 && !g.ids.count(r2)) {
                                    for (int eps2 = -2; eps2 <= 2; ++eps2) {
                                        if (eps2 == 0) continue;
                                        if (eps2 < 0 && q2 <= (u64)(-eps2)) continue;
                                        u64 q2p = (eps2 < 0) ? (q2 - (u64)(-eps2)) : (q2 + (u64)eps2);
                                        if (q2p == 0 || (u128)q2p * bestM2 > g.limit) continue;
                                        u64 p2p = q2p * bestM2;
                                        u64 r2p = (p2p >= r1) ? (p2p - r1) : (r1 - p2p);
                                        if (r2p == 0 || g.ids.count(r2p)) {
                                            q2 = q2p; p2 = p2p; r2 = r2p;
                                            break;
                                        }
                                    }
                                }
                                proj2.emplace_back(r1, q2, p2, r2);
                                if (q2 > 1) q2freq[q2]++;
                            }
                            for (auto [r1, q2, p2, r2] : proj2) {
                                if (budget <= 0) break;
                                int qc2 = q2freq.count(q2) ? q2freq.at(q2) : 0;
                                if (qc2 >= 2 || r2 == 0 || g.ids.count(q2) || (r2 > 0 && g.ids.count(r2))) {
                                    if (q2 > 1) inject(q2);
                                    if (p2 > 0 && p2 != q2) inject(p2);
                                    if (r2 > 0) inject(r2);
                                    inject(r1);
                                }
                            }
                            // Horner 2-Level Bridge when bestM = bestM2 * B':
                            // T = Q_i * B' +/- r2 where Q_i = q1 * bestM2 +/- q2
                            if (budget > 0 && bestM % bestM2 == 0) {
                                u64 B_fac = bestM / bestM2;
                                if (B_fac >= 4) {
                                    u64 halfB = B_fac >> 1;
                                    inject(B_fac);
                                    for (u64 T : tvals) {
                                        if (budget <= 0) break;
                                        if (T < B_fac) continue;
                                        u64 numB = (T <= g.limit - halfB) ? (T + halfB) : T;
                                        u64 Q = numB / B_fac;
                                        if (Q < bestM2 || (u128)Q * B_fac > g.limit) continue;
                                        u64 pB = Q * B_fac;
                                        u64 r2h = (pB >= T) ? (pB - T) : (T - pB);
                                        if (r2h == 0 || g.ids.count(r2h)) {
                                            inject(Q);
                                            inject(pB);
                                            u64 numQ = (Q <= g.limit - halfM2) ? (Q + halfM2) : Q;
                                            u64 q1h = numQ / bestM2;
                                            if (q1h > 0 && (u128)q1h * bestM2 <= g.limit) {
                                                u64 pQ = q1h * bestM2;
                                                u64 q2h = (pQ >= Q) ? (pQ - Q) : (Q - pQ);
                                                if (q1h > 1) inject(q1h);
                                                if (pQ > 0 && pQ != q1h) inject(pQ);
                                                if (q2h > 0) inject(q2h);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 9) V13 Voronenko & Puschel (2007) Hcub Generalized A-Distance Reverse-Projection Hub Voting:
    // For unfinished targets T in g.goals and existing DAG nodes r in g.val, votes on reverse-projected
    // intermediate hubs s in {T - r, T + r, r - T, T / r, T * r}. Any s with votes >= 2 simultaneously
    // pulls >= 2 targets within 1 operation of the existing DAG and is injected as a shared hub!
    if (gsz >= 2 && (int)g.val.size() < 752) {
        int cur_n = min<int>((int)g.val.size(), 96);
        FlatMap64 hvotes(gsz * cur_n * 2 + 64);
        vector<u64> multi_keys;
        multi_keys.reserve(128);
        auto voteS = [&](u64 s) {
            if (s > 1 && s <= g.limit && !g.ids.count(s)) {
                int& cnt = hvotes[s];
                ++cnt;
                if (cnt == 2) multi_keys.push_back(s);
            }
        };
        for (int gi : g.goals) {
            u64 T = g.val[gi];
            for (int j = 0; j < cur_n; ++j) {
                u64 r = g.val[j];
                if (r == T) continue;
                if (T > r) voteS(T - r);
                if (T <= g.limit - r) voteS(T + r);
                if (r > T) voteS(r - T);
                if (r > 1 && T % r == 0) voteS(T / r);
                if (r > 1 && (u128)T * r <= g.limit) voteS(T * r);
            }
        }
        vector<pair<int, u64>> top_hubs;
        top_hubs.reserve(multi_keys.size());
        for (u64 k : multi_keys) {
            top_hubs.emplace_back(hvotes.at(k), k);
        }
        sort(top_hubs.rbegin(), top_hubs.rend());
        int hbudget = min<int>(12, 760 - (int)g.val.size());
        for (size_t i = 0; i < top_hubs.size() && hbudget > 0; ++i) {
            u64 hv = top_hubs[i].second;
            if (!g.ids.count(hv)) {
                g.add(hv);
                --hbudget;
            }
        }
    }
}

// Algebraic Neutral Drift Generator:
// Injects exact algebraic equivalence intermediates (Add-Sub re-association,
// Mul-Div re-association, Distributive expand + 3-step shift, and Distributive factoring)
// directly into Network `g` before `g.build()` so PT-WL can perform lossless Δ=0
// horizontal algebraic rewrites and immediately capture Δ=-1 collisions.
void algebraic_neutral_expand(Network& g, const Dag& cur, Rng& rng, int max_add = 56) {
    const int m = (int)cur.size();
    if (m < 2 || max_add <= 0 || (int)g.val.size() >= 780) return;

    FlatMap64 prod_idx(cur.size() * 2 + 32);
    for (int i = 0; i < m; ++i) prod_idx.emplace(cur[i].out, i);

    // Map each produced value to up to 2 downstream add/sub consumers for 3-step distributive shift
    vector<int> add_user1(m, -1), add_user2(m, -1);
    for (int i = 0; i < m; ++i) {
        const auto& r = cur[i];
        if (r.op != OP_ADD && r.op != OP_SUB) continue;
        if (auto* pa = prod_idx.find(r.a)) {
            int k = pa->second;
            if (add_user1[k] < 0) add_user1[k] = i;
            else if (add_user2[k] < 0) add_user2[k] = i;
        }
        if (r.b != r.a) {
            if (auto* pb = prod_idx.find(r.b)) {
                int k = pb->second;
                if (add_user1[k] < 0) add_user1[k] = i;
                else if (add_user2[k] < 0) add_user2[k] = i;
            }
        }
    }

    vector<int> order(m);
    iota(order.begin(), order.end(), 0);
    for (int i = m - 1; i > 0; --i) {
        int j = rng.randint(0, i);
        swap(order[i], order[j]);
    }

    int added = 0;
    const u64 lim = g.limit;
    auto can_add = [&](int need) -> bool {
        return (added + need <= max_add) && ((int)g.val.size() + need <= 780);
    };
    auto try_add1 = [&](u64 v) {
        if (v == 0 || v > lim || !can_add(1)) return;
        if (!g.ids.count(v)) {
            g.add(v);
            ++added;
        }
    };
    auto try_add2 = [&](u64 v1, u64 v2) {
        if (v1 == 0 || v1 > lim || v2 == 0 || v2 > lim) return;
        int need = (!g.ids.count(v1) ? 1 : 0) + ((v2 != v1 && !g.ids.count(v2)) ? 1 : 0);
        if (need == 0 || !can_add(need)) return;
        if (!g.ids.count(v1)) { g.add(v1); ++added; }
        if (!g.ids.count(v2)) { g.add(v2); ++added; }
    };
    auto try_add3 = [&](u64 v1, u64 v2, u64 v3) {
        if (v1 == 0 || v1 > lim || v2 == 0 || v2 > lim || v3 == 0 || v3 > lim) return;
        int need = 0;
        if (!g.ids.count(v1)) ++need;
        if (v2 != v1 && !g.ids.count(v2)) ++need;
        if (v3 != v1 && v3 != v2 && !g.ids.count(v3)) ++need;
        if (need == 0 || !can_add(need)) return;
        if (!g.ids.count(v1)) { g.add(v1); ++added; }
        if (!g.ids.count(v2)) { g.add(v2); ++added; }
        if (!g.ids.count(v3)) { g.add(v3); ++added; }
    };

    for (int idx : order) {
        if (added >= max_add || (int)g.val.size() >= 780) break;
        const auto& q = cur[idx];
        const auto* pa = prod_idx.find(q.a);
        const auto* pb = (q.b == q.a) ? pa : prod_idx.find(q.b);

        // 1) Add-Sub Re-association: (a ± b) ± c <-> (a ± c) ± b or a ± (b ± c)
        if (q.op == OP_ADD || q.op == OP_SUB) {
            auto do_addsub = [&](const Recipe& ch, u64 c, bool child_is_left) {
                if (ch.op != OP_ADD && ch.op != OP_SUB) return;
                u64 a = ch.a, b = ch.b;
                if (q.op == OP_ADD) {
                    if (ch.op == OP_ADD) {
                        // (a + b) + c -> (a + c) + b, (b + c) + a
                        if (a <= lim - c) try_add1(a + c);
                        if (b <= lim - c) try_add1(b + c);
                    } else {
                        // (a - b) + c -> (a + c) - b, a + (c - b), a - (b - c)
                        if (a <= lim - c) try_add1(a + c);
                        if (c > b) try_add1(c - b);
                        else if (b > c) try_add1(b - c);
                    }
                } else {
                    if (child_is_left) {
                        if (ch.op == OP_ADD) {
                            // (a + b) - c -> (a - c) + b, (b - c) + a, b - (c - a), a - (c - b)
                            if (a > c) try_add1(a - c);
                            else if (c > a) try_add1(c - a);
                            if (b > c) try_add1(b - c);
                            else if (c > b) try_add1(c - b);
                        } else {
                            // (a - b) - c -> (a - c) - b, a - (b + c)
                            if (a > c) try_add1(a - c);
                            if (b <= lim - c) try_add1(b + c);
                        }
                    } else {
                        if (ch.op == OP_ADD) {
                            // c - (a + b) -> (c - a) - b, (c - b) - a
                            if (c > a) try_add1(c - a);
                            if (c > b) try_add1(c - b);
                        } else {
                            // c - (a - b) -> (c + b) - a, (c - a) + b, b - (a - c)
                            if (c <= lim - b) try_add1(c + b);
                            if (c > a) try_add1(c - a);
                            else if (a > c) try_add1(a - c);
                        }
                    }
                }
            };
            if (pa) do_addsub(cur[pa->second], q.b, true);
            if (pb && q.b != q.a) do_addsub(cur[pb->second], q.a, false);

            // 4a) Distributive Factoring: (x * y) ± c or c - (x * y)
            auto do_factor_mul = [&](const Recipe& ch, u64 c, bool child_is_left) {
                if (ch.op != OP_MUL) return;
                u64 facs[2] = {ch.a, ch.b};
                u64 oths[2] = {ch.b, ch.a};
                int nfac = (ch.a == ch.b) ? 1 : 2;
                for (int f = 0; f < nfac; ++f) {
                    u64 x = facs[f], y = oths[f];
                    if (x <= 1 || c % x != 0) continue;
                    u64 k = c / x;
                    u64 comb = 0;
                    if (q.op == OP_ADD) {
                        if (y <= lim - k) comb = y + k;
                    } else if (child_is_left) {
                        if (y > k) comb = y - k;
                    } else {
                        if (k > y) comb = k - y;
                    }
                    if (comb > 0) try_add2(k, comb);
                }
            };
            if (pa) do_factor_mul(cur[pa->second], q.b, true);
            if (pb && q.b != q.a) do_factor_mul(cur[pb->second], q.a, false);

            // 4b) Common-factor merge: (x * y) ± (x * z) -> x * (y ± z)
            if (pa && pb && pa->second != pb->second) {
                const auto& ca = cur[pa->second];
                const auto& cb = cur[pb->second];
                if (ca.op == OP_MUL && cb.op == OP_MUL) {
                    u64 oa[2] = {ca.a, ca.b}, ob[2] = {cb.a, cb.b};
                    for (int i1 = 0; i1 < 2; ++i1) {
                        for (int i2 = 0; i2 < 2; ++i2) {
                            if (oa[i1] == ob[i2] && oa[i1] > 1) {
                                u64 y = oa[1 - i1], z = ob[1 - i2];
                                if (q.op == OP_ADD && y <= lim - z) try_add1(y + z);
                                else if (q.op == OP_SUB && y > z) try_add1(y - z);
                            }
                        }
                    }
                } else if (ca.op == OP_DIV && cb.op == OP_DIV && ca.b == cb.b) {
                    // (a / d) ± (b / d) -> (a ± b) / d
                    if (q.op == OP_ADD && ca.a <= lim - cb.a) try_add1(ca.a + cb.a);
                    else if (q.op == OP_SUB && ca.a > cb.a) try_add1(ca.a - cb.a);
                }
            }
        }

        // 2) Mul-Div Re-association & 3) Distributive Expand + 3-Step Shift
        if (q.op == OP_MUL || q.op == OP_DIV) {
            auto do_muldiv = [&](const Recipe& ch, u64 c, bool child_is_left) {
                if (ch.op == OP_MUL || ch.op == OP_DIV) {
                    u64 a = ch.a, b = ch.b;
                    if (q.op == OP_MUL) {
                        if (ch.op == OP_MUL) {
                            // (a * b) * c -> (a * c) * b, (b * c) * a
                            if ((u128)a * c <= lim) try_add1(a * c);
                            if ((u128)b * c <= lim) try_add1(b * c);
                        } else {
                            // (a / b) * c -> (a * c) / b, a * (c / b)
                            if ((u128)a * c <= lim) try_add1(a * c);
                            if (b > 0 && c % b == 0) try_add1(c / b);
                        }
                    } else {
                        if (child_is_left) {
                            if (ch.op == OP_MUL) {
                                // (a * b) / c -> (a / c) * b, a * (b / c)
                                if (c > 0 && a % c == 0) try_add1(a / c);
                                if (c > 0 && b % c == 0) try_add1(b / c);
                            } else {
                                // (a / b) / c -> a / (b * c), (a / c) / b
                                if ((u128)b * c <= lim) try_add1(b * c);
                                if (c > 0 && a % c == 0) try_add1(a / c);
                            }
                        } else {
                            if (ch.op == OP_MUL) {
                                // c / (a * b) -> (c / a) / b, (c / b) / a
                                if (a > 0 && c % a == 0) try_add1(c / a);
                                if (b > 0 && c % b == 0) try_add1(c / b);
                            } else {
                                // c / (a / b) -> (c * b) / a, (c / a) * b
                                if ((u128)c * b <= lim) try_add1(c * b);
                                if (a > 0 && c % a == 0) try_add1(c / a);
                            }
                        }
                    }
                } else if (ch.op == OP_ADD && ch.a == ch.b && q.op == OP_MUL && c <= lim / 2) {
                try_add1(c + c);
            } else if (ch.op == OP_ADD && ch.a == ch.b && q.op == OP_DIV && child_is_left && c > 1 && ch.a % c == 0) {
                try_add1(ch.a / c);
            } else if (ch.op == OP_ADD || ch.op == OP_SUB) {
                    u64 a = ch.a, b = ch.b;
                    if (q.op == OP_MUL) {
                        // 3a) Distributive expand: c * (a ± b) -> (c*a) ± (c*b)
                        if ((u128)c * a <= lim && (u128)c * b <= lim) {
                            u64 v1 = c * a, v2 = c * b;
                            // 3b) 3-Step Distributive Shift: c*(a ± b) ± d -> (c*a ± d) ± c*b
                            int u_ids[2] = {add_user1[idx], add_user2[idx]};
                            bool shifted = false;
                            for (int ui = 0; ui < 2; ++ui) {
                                int uid = u_ids[ui];
                                if (uid < 0) continue;
                                const auto& u = cur[uid];
                                bool p_left = (u.a == q.out);
                                u64 d = p_left ? u.b : u.a;
                                u64 s_cand = 0;
                                if (u.op == OP_ADD) {
                                    if (v1 <= lim - d) s_cand = v1 + d;
                                    else if (ch.op == OP_ADD && v2 <= lim - d) s_cand = v2 + d;
                                } else if (p_left) {
                                    // q - d
                                    if (v1 > d) s_cand = v1 - d;
                                    else if (ch.op == OP_SUB && v2 <= lim - d) s_cand = v2 + d;
                                    else if (ch.op == OP_ADD && v2 > d) s_cand = v2 - d;
                                } else {
                                    // d - q
                                    if (d > v1) s_cand = d - v1;
                                    else if (ch.op == OP_SUB && d <= lim - v2) s_cand = d + v2;
                                }
                                if (s_cand > 0) {
                                    try_add3(v1, v2, s_cand);
                                    shifted = true;
                                    break;
                                }
                            }
                            if (!shifted) try_add2(v1, v2);
                        }
                    } else if (child_is_left && c > 1 && a % c == 0 && b % c == 0) {
                        // (a ± b) / c -> (a / c) ± (b / c)
                        try_add2(a / c, b / c);
                    }
                }
            };
            if (pa) do_muldiv(cur[pa->second], q.b, true);
            if (pb && q.b != q.a) do_muldiv(cur[pb->second], q.a, false);

            // 3c) V6 Square Identity Neutral Drift: x^2 -> (x - 1) * (x + 1) + 1
            if (q.op == OP_MUL && q.a == q.b && q.a >= 3 && q.a < lim && g.ids.count(1)) {
                bool anchored = g.ids.count(q.a - 1) || g.ids.count(q.a + 1);
                if (anchored || rng.uniform() < 0.12) {
                    try_add2(q.a - 1, q.a + 1);
                }
            }
            // 4) V5 Polarized Product / Difference-of-Squares Neutral Drift:
            // a * b = ((a+b)/2)^2 - ((a-b)/2)^2 when a, b have same parity and a != b.
            if (q.op == OP_MUL && q.a != q.b && ((q.a ^ q.b) & 1ULL) == 0ULL) {
                u64 hi = max(q.a, q.b), lo = min(q.a, q.b);
                u64 m = lo + ((hi - lo) >> 1);
                u64 d = (hi - lo) >> 1;
                if (m > 1 && d > 0 && (u128)m * m <= lim) {
                    u64 m2 = m * m, d2 = d * d;
                    bool anchored = g.ids.count(m) || g.ids.count(d) || g.ids.count(m2) || g.ids.count(d2);
                    if (anchored || rng.uniform() < 0.14) {
                        try_add2(m, d);
                        try_add2(m2, d2);
                    }
                }
            }
        } else if (q.op == OP_SUB && pa && pb) {
            // 5) V5 Difference-of-Squares Factoring: x^2 - y^2 -> (x + y) * (x - y)
            const auto& ca = cur[pa->second];
            const auto& cb = cur[pb->second];
            if (ca.op == OP_MUL && ca.a == ca.b && cb.op == OP_MUL && cb.a == cb.b && ca.a > cb.a) {
                u64 x = ca.a, y = cb.a;
                if (x <= lim - y) try_add2(x + y, x - y);
            }
        }
    }
}
}
