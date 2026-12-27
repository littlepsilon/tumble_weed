#pragma once

#include "optimizer_core.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

namespace detail {

inline u64 mulmod_u64(u64 a, u64 b, u64 m) {
    return static_cast<u64>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline u64 powmod_u64(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e > 0) {
        if (e & 1ULL) r = mulmod_u64(r, a, m);
        a = mulmod_u64(a, a, m);
        e >>= 1;
    }
    return r;
}

inline bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static const u64 small_p[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1, s = 0;
    while ((d & 1ULL) == 0) { d >>= 1; ++s; }
    static const u64 bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powmod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (u64 r = 1; r < s; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

inline u64 pollard_rho(u64 n) {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c < 64; ++c) {
        u64 x = 2, y = 2, d = 1;
        auto f = [&](u64 v) { return (mulmod_u64(v, v, n) + c) % n; };
        int steps = 0;
        while (d == 1 && steps < 40000) {
            x = f(x);
            y = f(f(y));
            u64 diff = x > y ? x - y : y - x;
            d = std::gcd(diff, n);
            ++steps;
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

inline void factor_u64_rec(u64 n, std::vector<u64>& out, int depth = 0) {
    if (n <= 1) return;
    if (depth > 40 || is_prime_u64(n)) {
        out.push_back(n);
        return;
    }
    // Fast trial division for small primes first
    for (u64 p = 2; p <= 1000 && p * p <= n; p += (p == 2 ? 1 : 2)) {
        if (n % p == 0) {
            out.push_back(p);
            factor_u64_rec(n / p, out, depth + 1);
            return;
        }
    }
    u64 d = pollard_rho(n);
    if (d == n) {
        out.push_back(n);
        return;
    }
    factor_u64_rec(d, out, depth + 1);
    factor_u64_rec(n / d, out, depth + 1);
}

inline std::vector<u64> factor_u64(u64 n) {
    std::vector<u64> f;
    factor_u64_rec(n, f);
    std::sort(f.begin(), f.end());
    return f;
}

// Rough bit-complexity cost estimate (how many ops to build v from scratch)
inline double estimate_value_synthesis_cost(u64 v, const std::unordered_set<u64>& avail) {
    if (avail.count(v)) return 0.0;
    if (v <= 1) return 1.0;
    int bits = 64 - __builtin_clzll(v);
    int pop = __builtin_popcountll(v);
    // Powers of 2 and low-popcount integers are cheaper to build via doubling
    return 1.15 * static_cast<double>(bits) + 0.45 * static_cast<double>(pop - 1);
}


// Exact continued-fraction rational approximation (equivalent to Fraction(num, den).limit_denominator(max_den))
inline std::pair<u64, u64> limit_denominator_u64(u64 num, u64 den, u64 max_den) {
    if (den == 0 || max_den == 0) return {num, 1};
    u64 p0 = 0, q0 = 1, p1 = 1, q1 = 0;
    u64 n = num, d = den;
    while (true) {
        u64 a = n / d;
        u64 q2 = q0 + a * q1;
        if (q2 > max_den) {
            u64 k = (max_den - q0) / q1;
            u64 pk = p0 + k * p1;
            u64 qk = q0 + k * q1;
            // Compare |num/den - pk/qk| vs |num/den - p1/q1| using u128 cross-mult
            u128 e1 = static_cast<u128>(num) * q1 > static_cast<u128>(den) * p1
                      ? static_cast<u128>(num) * q1 - static_cast<u128>(den) * p1
                      : static_cast<u128>(den) * p1 - static_cast<u128>(num) * q1;
            u128 ek = static_cast<u128>(num) * qk > static_cast<u128>(den) * pk
                      ? static_cast<u128>(num) * qk - static_cast<u128>(den) * pk
                      : static_cast<u128>(den) * pk - static_cast<u128>(num) * qk;
            if (ek * q1 < e1 * qk) return {pk, qk};
            return {p1, q1};
        }
        u64 p2 = p0 + a * p1;
        p0 = p1; q0 = q1;
        p1 = p2; q1 = q2;
        u64 r = n % d;
        if (r == 0) return {p1, q1};
        n = d; d = r;
    }
}

// Discover hidden common hubs h such that multiple targets satisfy t ~= h * m + off (|off| << h)
// via exact pairwise continued-fraction approximations t_j / t_i ~= p / q.
inline std::vector<u64> discover_continued_fraction_hubs(const std::vector<u64>& targets, u64 limit, size_t max_hubs = 6) {
    if (targets.size() < 2) return {};
    std::unordered_map<u64, int> votes;
    const size_t n = targets.size();
    // Sample pairs (all pairs when n <= 36)
    size_t step_i = (n > 64) ? 2 : 1;
    for (size_t i = 0; i < n; i += step_i) {
        u64 b = targets[i];
        if (b < 10000) continue;
        for (size_t j = i + 1; j < n; ++j) {
            u64 a = targets[j];
            if (a <= b) continue;
            auto [p, q] = limit_denominator_u64(a, b, 50000);
            if (q == 0 || p == 0) continue;
            // Exact error |a*q - b*p|
            u128 lhs = static_cast<u128>(a) * q;
            u128 rhs = static_cast<u128>(b) * p;
            u128 err = lhs > rhs ? lhs - rhs : rhs - lhs;
            // Tight relative check: err / (a*q) < 1e-6 (scaled integer math)
            if (err * 1000000ULL > static_cast<u128>(a) * q) continue;
            // Candidate hub h = round(b / q)
            u64 h = (b + q / 2) / q;
            if (h < 1000 || h > limit) continue;
            votes[h]++;
        }
    }
    // Score top candidate hubs by how many targets are near-multiples of h
    std::vector<std::pair<int, u64>> cands;
    cands.reserve(votes.size());
    for (const auto& [h, v] : votes) {
        if (v >= 2) cands.push_back({v, h});
    }
    // Also merge very close hub estimates (e.g. off-by-1 rounding) by counting exact consensus
    std::sort(cands.begin(), cands.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    std::vector<u64> result;
    for (size_t k = 0; k < std::min<size_t>(cands.size(), 24) && result.size() < max_hubs; ++k) {
        u64 h = cands[k].second;
        // Skip if very close to an already selected hub
        bool near_dup = false;
        for (u64 prev : result) {
            u64 d = h > prev ? h - prev : prev - h;
            if (d * 1000ULL < std::max(h, prev)) { near_dup = true; break; }
        }
        if (near_dup) continue;
        // Verify at least 3 targets have small remainder mod h (|off| / h < 1e-4)
        int hits = 0;
        for (u64 t : targets) {
            u64 r = t % h;
            u64 off = std::min(r, h - r);
            if (off * 10000ULL <= h) ++hits;
        }
        if (hits >= 3) result.push_back(h);
    }
    return result;
}


// General quadratic-root & monomial hub discovery (100% puzzle-agnostic):
// 1. Detects any target (or small rational multiple p/q * target) that lies very close to a perfect square s^2.
// 2. Validates candidate roots `s` by checking if multiple targets are near-multiples of s^2 or s_i * s_j.
// 3. Returns both the discovered roots {s_i} and active quadratic monomials {s_i * s_j} as high-priority hubs.
inline std::vector<u64> discover_quadratic_hubs(const std::vector<u64>& targets, u64 limit) {
    std::vector<u64> roots;
    auto is_near_dup = [](const std::vector<u64>& vec, u64 v) {
        for (u64 x : vec) {
            u64 d = x > v ? x - v : v - x;
            if (d <= 2) return true;
        }
        return false;
    };

    // Pass 1: find candidate roots s where t ~= s^2 (|t - s^2| <= max(4096, s / 4))
    for (u64 t : targets) {
        if (t < 1000000ULL) continue; // only meaningful for >= 20-bit targets
        u64 s = static_cast<u64>(std::llround(std::sqrt(static_cast<long double>(t))));
        if (s < 1000 || static_cast<u128>(s) * s > limit) continue;
        u64 sq = s * s;
        u64 err = (t > sq) ? (t - sq) : (sq - t);
        if (err <= 4096ULL || err * 50ULL <= s) {
            if (!is_near_dup(roots, s)) roots.push_back(s);
        }
    }

    if (roots.empty()) return {};

    // Keep at most 6 roots (sorted ascending)
    std::sort(roots.begin(), roots.end());
    if (roots.size() > 6) roots.resize(6);

    // Pass 2: collect all roots + all quadratic monomials s_i * s_j that match >= 1 target closely
    std::vector<u64> hubs;
    for (u64 r : roots) hubs.push_back(r);

    for (size_t i = 0; i < roots.size(); ++i) {
        for (size_t j = i; j < roots.size(); ++j) {
            u128 m128 = static_cast<u128>(roots[i]) * static_cast<u128>(roots[j]);
            if (m128 == 0 || m128 > limit) continue;
            u64 m = static_cast<u64>(m128);
            // Check if any target t has t ~= (p/q) * m for small q in {1,2,4}
            bool matched = false;
            for (u64 t : targets) {
                for (u64 q : {1ULL, 2ULL, 4ULL}) {
                    if (t * q < m / 2) continue;
                    u64 p = (t * q + m / 2) / m;
                    if (p == 0 || p > 1000000ULL) continue;
                    u128 lhs = static_cast<u128>(t) * q;
                    u128 rhs = static_cast<u128>(m) * p;
                    u128 err = lhs > rhs ? lhs - rhs : rhs - lhs;
                    if (err * 100000ULL <= std::max(lhs, rhs)) {
                        matched = true;
                        break;
                    }
                }
                if (matched) break;
            }
            if (matched) hubs.push_back(m);
        }
    }
    return hubs;
}


// Discover shared multiplier hubs m >= 3 (and their non-trivial pairwise GCDs) that appear
// repeatedly as near-integer ratios round(t_j / t_i) across target pairs. 100% puzzle-agnostic.
inline std::vector<u64> discover_multiplier_hubs(const std::vector<u64>& targets, u64 limit, size_t max_hubs = 8) {
    std::unordered_map<u64, int> freq;
    const size_t n = targets.size();
    for (size_t i = 0; i < n; ++i) {
        u64 b = targets[i];
        if (b < 1000) continue;
        for (size_t j = i + 1; j < n; ++j) {
            u64 a = targets[j];
            if (a <= b) continue;
            u64 q = (a + b / 2) / b;
            if (q < 3 || q > 200000ULL) continue;
            u128 prod = static_cast<u128>(b) * q;
            u128 err = prod > a ? prod - a : a - prod;
            if (err * 100000ULL <= a) {
                freq[q]++;
            }
        }
    }
    // Also add pairwise GCDs among discovered multipliers (e.g., gcd(4810, 74) = 74, gcd(4810, 2405) = 2405)
    std::vector<u64> raw_m;
    for (const auto& [m, c] : freq) raw_m.push_back(m);
    for (size_t i = 0; i < raw_m.size(); ++i) {
        for (size_t j = i + 1; j < raw_m.size(); ++j) {
            u64 g = std::gcd(raw_m[i], raw_m[j]);
            if (g >= 3 && g <= limit) freq[g] += 2;
        }
    }
    std::vector<std::pair<int, u64>> scored;
    for (const auto& [m, c] : freq) {
        if (c >= 2 && m <= limit) scored.push_back({c, m});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& x, const auto& y) {
        if (x.first != y.first) return x.first > y.first;
        return x.second < y.second;
    });
    std::vector<u64> out;
    for (size_t i = 0; i < scored.size() && out.size() < max_hubs; ++i) {
        out.push_back(scored[i].second);
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace detail

// Smart backward factorization + GCD hub discovery + exact relation synthesizer.
// Produces a compact, valid DAG value program independent of puzzle origin.
inline std::vector<DagNode> synthesize_factor_dag(const Puzzle& puz, bool loose_near_ratio = false, bool use_cf_hubs = false, bool use_quad_hubs = false) {
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_set<u64> avail = start_set;
    std::vector<DagNode> vprog;
    std::unordered_map<u64, int> memo_depth;

    auto emit = [&](Op op, u64 a, u64 b, u64 out) -> bool {
        if (avail.count(out)) return true;
        if (!avail.count(a) || !avail.count(b)) return false;
        auto chk = eval_op(op, a, b, puz.limit);
        if (!chk || *chk != out) return false;
        vprog.push_back({op, a, b, out});
        avail.insert(out);
        return true;
    };

    // Check if t is directly 1 op away from current avail
    auto try_1op = [&](u64 t) -> bool {
        if (avail.count(t)) return true;
        for (u64 a : avail) {
            if (t > a && avail.count(t - a)) return emit(Op::Add, a, t - a, t);
            if (a > 0 && t % a == 0 && avail.count(t / a)) return emit(Op::Mul, a, t / a, t);
            if (a > t && avail.count(a - t)) return emit(Op::Sub, a, a - t, t);
            if (t > 0 && a % t == 0 && avail.count(a / t)) return emit(Op::Div, a, a / t, t);
        }
        return false;
    };

    // Cache of prime factors for speed
    std::unordered_map<u64, std::vector<u64>> pfac_cache;
    auto get_pfacs = [&](u64 n) -> const std::vector<u64>& {
        auto it = pfac_cache.find(n);
        if (it != pfac_cache.end()) return it->second;
        return pfac_cache.emplace(n, detail::factor_u64(n)).first->second;
    };

    // Track pairwise GCD hubs discovered across all targets (and intermediate quotients!)
    std::vector<u64> target_list = puz.targets;
    if (!loose_near_ratio && !use_cf_hubs && !use_quad_hubs) {
        std::sort(target_list.begin(), target_list.end());
    }

    // Priority hub pool: non-trivial pairwise GCDs appearing multiple times
    std::unordered_map<u64, int> hub_score;
    for (size_t i = 0; i < target_list.size(); ++i) {
        for (size_t j = i + 1; j < target_list.size(); ++j) {
            u64 g = std::gcd(target_list[i], target_list[j]);
            if (g > 1 && !start_set.count(g)) {
                hub_score[g]++;
            }
        }
    }
    // Also detect exact/near-ratio hubs: for t_j > t_i, check small remainders t_j % t_i
    std::vector<u64> extra_hubs;
    for (const auto& [g, cnt] : hub_score) {
        if (cnt >= 1 && g <= puz.limit) extra_hubs.push_back(g);
    }
    std::sort(extra_hubs.begin(), extra_hubs.end());
    // Deduplicate & cap to avoid explosion
    extra_hubs.erase(std::unique(extra_hubs.begin(), extra_hubs.end()), extra_hubs.end());
    if (extra_hubs.size() > 24) extra_hubs.resize(24);

    // Continued-Fraction pairwise ratio hub extraction (critical for GroupB uniform-digit puzzles!)
    if (use_cf_hubs) {
        auto cf_hubs = detail::discover_continued_fraction_hubs(target_list, puz.limit, 6);
        for (u64 ch : cf_hubs) {
            if (!start_set.count(ch)) extra_hubs.push_back(ch);
        }
    }
    if (use_quad_hubs) {
        auto m_hubs = detail::discover_multiplier_hubs(target_list, puz.limit, 8);
        auto q_hubs = detail::discover_quadratic_hubs(target_list, puz.limit);
        // Prepend shared multipliers + quadratic roots & monomials BEFORE all targets!
        std::vector<u64> merged;
        for (u64 mh : m_hubs) {
            if (!start_set.count(mh)) merged.push_back(mh);
        }
        for (u64 qh : q_hubs) {
            if (!start_set.count(qh)) merged.push_back(qh);
        }
        for (u64 eh : extra_hubs) merged.push_back(eh);
        extra_hubs = std::move(merged);
    }

    // Build recursive synthesizer
    std::function<bool(u64, int)> build = [&](u64 t, int depth) -> bool {
        if (t == 0 || t > puz.limit) return false;
        if (avail.count(t)) return true;
        if (try_1op(t)) return true;
        if (depth > 80) return false;

        // Score candidate 1-level decompositions: (est_cost, op, a, b)
        struct Plan {
            double est;
            Op op;
            u64 a, b;
        };
        std::vector<Plan> plans;

        // (1) Exact division by existing avail values (>= 2)
        u64 best_exact_a = 0;
        double best_exact_est = 1e30;
        for (u64 a : avail) {
            if (a >= 2 && t % a == 0) {
                u64 q = t / a;
                double e = 1.0 + detail::estimate_value_synthesis_cost(q, avail);
                if (e < best_exact_est) {
                    best_exact_est = e;
                    best_exact_a = a;
                }
            }
        }
        if (best_exact_a > 0) {
            plans.push_back({best_exact_est, Op::Mul, best_exact_a, t / best_exact_a});
        }

        // (2) Offset from an existing avail value (t = a*q +/- r with r in avail, or t = a +/- r)
        for (u64 a : avail) {
            if (a >= 2 && a < t) {
                u64 q = t / a;
                u64 r = t % a;
                if (r > 0 && avail.count(r)) {
                    double e = 2.0 + detail::estimate_value_synthesis_cost(q, avail);
                    // Wait: only worth it if a*q <= limit (always true since a*q < t <= limit)
                    plans.push_back({e, Op::Add, a * q, r});
                }
                u64 r2 = a - r;
                if (r > 0 && r2 > 0 && avail.count(r2) && static_cast<u128>(a) * (q + 1) <= puz.limit) {
                    double e = 2.0 + detail::estimate_value_synthesis_cost(q + 1, avail);
                    plans.push_back({e, Op::Sub, a * (q + 1), r2});
                }
            }
        }

        // (2b) 2-track approximate-multiple hub reuse (tight vs loose portfolio)
        const u64 min_a = loose_near_ratio ? 100ULL : 1000ULL;
        const u64 max_q = loose_near_ratio ? 2000000ULL : 1000000ULL;
        const u64 max_r = loose_near_ratio ? 1000000ULL : 512ULL;
        const u128 rel_den = loose_near_ratio ? 10000ULL : 1000000ULL;
        for (u64 a : avail) {
            if (a >= min_a && t > a && a <= puz.limit) {
                u64 q_lo = t / a;
                for (u64 q : {q_lo, q_lo + 1}) {
                    if (q < 1 || q > max_q) continue;
                    u128 aq128 = static_cast<u128>(a) * q;
                    if (aq128 == 0 || aq128 > puz.limit) continue;
                    u64 aq = static_cast<u64>(aq128);
                    u64 r = (t >= aq) ? (t - aq) : (aq - t);
                    if (r == 0) {
                        plans.push_back({0.5 + detail::estimate_value_synthesis_cost(q, avail), Op::Mul, a, q});
                    } else {
                        // General Distributive Pre-Shift: t = q * (a +/- k) +/- r' when r >= q/2 and q >= 2
                        if (q >= 2 && r >= q / 2) {
                            u64 k = (r + q / 2) / q;
                            if (k >= 1 && k <= 50000ULL) {
                                u64 a_shift = (t > aq) ? (a + k) : (a > k ? a - k : 0);
                                if (a_shift >= 1 && a_shift <= puz.limit && static_cast<u128>(a_shift) * q <= puz.limit) {
                                    u64 prod = a_shift * q;
                                    u64 rp = (t >= prod) ? (t - prod) : (prod - t);
                                    if (rp == 0) {
                                        // Exact distributive factorization: t = q * (a +/- k)!
                                        double e = 1.0 + detail::estimate_value_synthesis_cost(q, avail) + detail::estimate_value_synthesis_cost(k, avail) - 11.0;
                                        plans.push_back({e, Op::Mul, a_shift, q});
                                    } else if (rp <= 4096ULL || (static_cast<u128>(rp) * 1000000ULL <= t && rp < r / 4)) {
                                        double e = 2.0 + detail::estimate_value_synthesis_cost(q, avail) + detail::estimate_value_synthesis_cost(k, avail) + detail::estimate_value_synthesis_cost(rp, avail) - 9.0;
                                        plans.push_back({e, (t > prod) ? Op::Add : Op::Sub, prod, rp});
                                    }
                                }
                            }
                        }
                        if (r <= max_r || (a >= 100000000ULL && r <= 100000ULL) || (static_cast<u128>(r) * rel_den <= t && r < a)) {
                            double e = 1.5 + detail::estimate_value_synthesis_cost(q, avail) + detail::estimate_value_synthesis_cost(r, avail);
                            if (r <= (loose_near_ratio ? 256ULL : 128ULL)) e -= (loose_near_ratio ? 8.0 : 9.0);
                            else if (static_cast<u128>(r) * (loose_near_ratio ? 100000ULL : 1000000ULL) <= t) e -= (loose_near_ratio ? 5.0 : 6.0);
                            plans.push_back({e, (t > aq) ? Op::Add : Op::Sub, aq, r});
                        }
                    }
                }
            }
            // Also check half/quarter hub reuse: t = (a / q) * p +/- r for q in {2, 4} when q | a
            if (use_quad_hubs && a >= 1000000ULL && a <= puz.limit) {
                for (u64 div_q : {2ULL, 4ULL}) {
                    if (a % div_q != 0) continue;
                    u64 base = a / div_q;
                    if (t < base / 2) continue;
                    u64 p_lo = t / base;
                    for (u64 pm : {p_lo, p_lo + 1}) {
                        if (pm < 1 || pm > 10000ULL) continue;
                        u128 bp128 = static_cast<u128>(base) * pm;
                        if (bp128 == 0 || bp128 > puz.limit) continue;
                        u64 bp = static_cast<u64>(bp128);
                        u64 r = (t >= bp) ? (t - bp) : (bp - t);
                        if (r == 0) {
                            plans.push_back({1.0 + detail::estimate_value_synthesis_cost(pm, avail), Op::Mul, base, pm});
                        } else if (r <= 50000ULL && static_cast<u128>(r) * 100000ULL <= t) {
                            double e = 2.0 + detail::estimate_value_synthesis_cost(pm, avail) + detail::estimate_value_synthesis_cost(r, avail) - 7.0;
                            plans.push_back({e, (t > bp) ? Op::Add : Op::Sub, bp, r});
                        }
                    }
                }
            }
        }

        // (3) Offset from existing large avail value: t = a + d or t = a - d where d is small or easily factored
        for (u64 a : avail) {
            if (a == 0) continue;
            u64 d = (t > a) ? (t - a) : (a - t);
            if (d == 0 || d == t) continue;
            if (d < t / 2 || d <= 2000) {
                double e = 1.0 + detail::estimate_value_synthesis_cost(d, avail);
                if (t > a) plans.push_back({e, Op::Add, a, d});
                else plans.push_back({e, Op::Sub, a, d});
            }
        }

        // (4) Exact prime factorization: split t = d * (t/d) trying prime factors & balanced splits
        if (t >= 6) {
            const auto& pfacs = get_pfacs(t);
            if (pfacs.size() >= 2) {
                // Split A: largest prime factor vs rest (if composite)
                u64 p_hi = pfacs.back();
                u64 rest = t / p_hi;
                plans.push_back({1.0 + detail::estimate_value_synthesis_cost(p_hi, avail) + detail::estimate_value_synthesis_cost(rest, avail),
                                 Op::Mul, rest, p_hi});
                // Split B: smallest prime factor vs rest
                u64 p_lo = pfacs.front();
                u64 rest_lo = t / p_lo;
                if (p_lo != p_hi) {
                    plans.push_back({1.0 + detail::estimate_value_synthesis_cost(p_lo, avail) + detail::estimate_value_synthesis_cost(rest_lo, avail),
                                     Op::Mul, p_lo, rest_lo});
                }
                // Split C: balanced split (product of subset near sqrt(t))
                if (pfacs.size() >= 3) {
                    u64 sq = static_cast<u64>(std::sqrt(static_cast<long double>(t)));
                    u64 d1 = 1;
                    for (u64 p : pfacs) {
                        if (d1 * p <= sq) d1 *= p;
                    }
                    if (d1 > 1 && d1 < t) {
                        u64 d2 = t / d1;
                        plans.push_back({0.5 + detail::estimate_value_synthesis_cost(d1, avail) + detail::estimate_value_synthesis_cost(d2, avail),
                                         Op::Mul, d1, d2});
                    }
                }
            }
        }

        // (5) Exact/near-square: t = s*s +/- d (very effective for large numbers!)
        if (t >= 16) {
            u64 s = static_cast<u64>(std::llround(std::sqrt(static_cast<long double>(t))));
            if (s >= 2 && static_cast<u128>(s) * s <= puz.limit) {
                u64 sq = s * s;
                if (sq == t) {
                    plans.push_back({detail::estimate_value_synthesis_cost(s, avail) + 1.0, Op::Mul, s, s});
                } else {
                    u64 d = t > sq ? t - sq : sq - t;
                    if (d <= s) {
                        double e = detail::estimate_value_synthesis_cost(s, avail) + detail::estimate_value_synthesis_cost(d, avail) + 2.0;
                        plans.push_back({e, t > sq ? Op::Add : Op::Sub, sq, d});
                    }
                }
            }
        }

        // (6) Nearby composite numbers t +/- r (r in [1, 4]) when t is prime or hard-to-factor
        bool is_hard = (t >= 100 && get_pfacs(t).size() == 1);
        if (is_hard || plans.empty()) {
            // Ensure 1 is available only if needed
            for (u64 r : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL}) {
                if (avail.count(r) || r == 1) {
                    if (t > r) {
                        const auto& pf_m = get_pfacs(t - r);
                        if (pf_m.size() >= 2) {
                            double e = 1.5 + detail::estimate_value_synthesis_cost(t - r, avail) + detail::estimate_value_synthesis_cost(r, avail);
                            // Slight bonus if t-r has small factors
                            if (pf_m.back() < (t - r) / 4) e -= 4.0;
                            plans.push_back({e, Op::Add, t - r, r});
                        }
                    }
                    if (t <= puz.limit - r) {
                        const auto& pf_p = get_pfacs(t + r);
                        if (pf_p.size() >= 2) {
                            double e = 1.5 + detail::estimate_value_synthesis_cost(t + r, avail) + detail::estimate_value_synthesis_cost(r, avail);
                            if (pf_p.back() < (t + r) / 4) e -= 4.0;
                            plans.push_back({e, Op::Sub, t + r, r});
                        }
                    }
                }
            }
        }

        // (7) Check exact small-step neighbors t +/- a for a in avail (for prime numbers!)
        if (is_hard) {
            for (u64 a : avail) {
                if (a >= 2 && a <= 1000) {
                    if (t > a) {
                        const auto& pf_m = get_pfacs(t - a);
                        if (pf_m.size() >= 2 && pf_m.back() < (t - a) / 8) {
                            plans.push_back({1.0 + detail::estimate_value_synthesis_cost(t - a, avail) - 3.0, Op::Add, t - a, a});
                        }
                    }
                    if (t <= puz.limit - a) {
                        const auto& pf_p = get_pfacs(t + a);
                        if (pf_p.size() >= 2 && pf_p.back() < (t + a) / 8) {
                            plans.push_back({1.0 + detail::estimate_value_synthesis_cost(t + a, avail) - 3.0, Op::Sub, t + a, a});
                        }
                    }
                }
            }
        }

        // (8) Binary / doubling fallback (avoid +1,+1,+1 chains when starts lack 2)
        if (t % 2 == 0) {
            plans.push_back({1.0 + detail::estimate_value_synthesis_cost(t / 2, avail), Op::Add, t / 2, t / 2});
        } else if (t >= 5) {
            u64 h = t / 2;
            plans.push_back({2.0 + detail::estimate_value_synthesis_cost(h, avail), Op::Add, h, h + 1});
            plans.push_back({1.5 + detail::estimate_value_synthesis_cost(t - 1, avail), Op::Add, t - 1, 1});
            if (t <= puz.limit - 1) {
                plans.push_back({1.5 + detail::estimate_value_synthesis_cost(t + 1, avail), Op::Sub, t + 1, 1});
            }
        } else {
            plans.push_back({1.0 + detail::estimate_value_synthesis_cost(t - 1, avail), Op::Add, t - 1, 1});
        }

        // Sort plans by estimated cost and execute the best one that succeeds
        std::sort(plans.begin(), plans.end(), [](const Plan& x, const Plan& y) { return x.est < y.est; });

        for (const auto& pl : plans) {
            if (pl.a == t || pl.b == t) continue;
            if (pl.a == 1 && !avail.count(1)) {
                u64 s0 = puz.starts[0];
                emit(Op::Div, s0, s0, 1);
            }
            if (pl.b == 1 && !avail.count(1)) {
                u64 s0 = puz.starts[0];
                emit(Op::Div, s0, s0, 1);
            }
            size_t snap_len = vprog.size();
            auto snap_avail = avail;
            if (build(pl.a, depth + 1) && build(pl.b, depth + 1)) {
                if (emit(pl.op, pl.a, pl.b, t)) return true;
            }
            vprog.resize(snap_len);
            avail = std::move(snap_avail);
        }
        return false;
    };

    // Build shared GCD hubs first (ascending), then all targets (ascending)
    for (u64 h : extra_hubs) {
        if (!avail.count(h)) build(h, 0);
    }
    for (u64 t : target_list) {
        if (!avail.count(t)) build(t, 0);
    }

    return eliminate_dead_dag_nodes(puz, vprog);
}


// Multi-restart wrapper: explores diverse target orderings and keeps the shortest DAG
inline std::vector<DagNode> synthesize_best_factor_dag(const Puzzle& puz, int restarts = 12, uint64_t seed = 42) {
    auto best = synthesize_factor_dag(puz, false, false);
    for (auto [loose, cf] : {std::pair<bool,bool>{true, false}, {false, true}, {true, true}}) {
        auto b = synthesize_factor_dag(puz, loose, cf);
        if (b.size() < best.size()) best = std::move(b);
    }
    std::mt19937_64 rng(seed);
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    // Precompute pairwise near-ratio hubs across targets to help break large clusters
    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());

    for (int r = 0; r < restarts; ++r) {
        Puzzle trial = puz;
        // Alternate between ascending, descending, and shuffled target synthesis order via small extra hub injection
        std::vector<u64> order = sorted_t;
        if (r > 0) std::shuffle(order.begin(), order.end(), rng);
        // Pick a subset of pairwise GCDs / quotients from shuffled order as leading targets
        std::vector<u64> lead_hubs;
        for (size_t i = 0; i < order.size() && lead_hubs.size() < 4; ++i) {
            for (size_t j = i + 1; j < order.size() && lead_hubs.size() < 4; ++j) {
                u64 g = std::gcd(order[i], order[j]);
                if (g > 1 && g < std::min(order[i], order[j]) && !start_set.count(g)) {
                    lead_hubs.push_back(g);
                }
            }
        }
        // Append lead hubs as temporary targets so they are built early, then DCE cleans unused ones
        trial.targets = order;
        for (u64 h : lead_hubs) trial.targets.push_back(h);
        bool use_loose = (r % 2 == 1);
        bool use_cf = (r % 4 >= 2);
        auto cand = eliminate_dead_dag_nodes(puz, synthesize_factor_dag(trial, use_loose, use_cf));
        if (cand.size() < best.size()) {
            best = std::move(cand);
        }
    }
    return best;
}


// Return top-K diverse DAG candidates across all 4 tracks (tight/loose x no-CF/CF)
// so DiverseSolutionPool can immediately perform U-Union crossover among genuinely different structures!
inline std::vector<std::vector<DagNode>> synthesize_factor_portfolio(
    const Puzzle& puz, int restarts = 24, uint64_t seed = 42, size_t keep_k = 8) {
    std::vector<std::vector<DagNode>> cands;
    auto push_cand = [&](std::vector<DagNode> vp) {
        vp = global_peephole_collapse(puz, std::move(vp));
        if (!vp.empty()) cands.push_back(std::move(vp));
    };

    for (bool qh : {false, true}) {
        for (auto [loose, cf] : {std::pair<bool,bool>{false, false}, {true, false}, {false, true}, {true, true}}) {
            push_cand(synthesize_factor_dag(puz, loose, cf, qh));
        }
    }

    std::mt19937_64 rng(seed);
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::vector<u64> sorted_t = puz.targets;
    std::sort(sorted_t.begin(), sorted_t.end());

    // Build canonical hint ordering (if provided in puzzle spec) covering all targets
    std::vector<u64> hint_t;
    if (!puz.hint_order.empty()) {
        std::unordered_set<u64> seen;
        std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
        for (u64 v : puz.hint_order) {
            if (tset.count(v) && seen.insert(v).second) hint_t.push_back(v);
        }
        for (u64 v : sorted_t) {
            if (seen.insert(v).second) hint_t.push_back(v);
        }
        // Directly evaluate exact hint ordering across all 4 core tracks
        Puzzle hint_puz = puz;
        hint_puz.targets = hint_t;
        for (bool qh : {true, false}) {
            for (auto [loose, cf] : {std::pair<bool,bool>{false, false}, {true, false}, {false, true}, {true, true}}) {
                push_cand(eliminate_dead_dag_nodes(puz, synthesize_factor_dag(hint_puz, loose, cf, qh)));
            }
        }
    }

    // Detect if quadratic/multiplier hubs exist for this puzzle to bias restarts adaptively
    bool has_qh = !detail::discover_quadratic_hubs(sorted_t, puz.limit).empty() ||
                  !detail::discover_multiplier_hubs(sorted_t, puz.limit, 4).empty();

    for (int r = 0; r < restarts; ++r) {
        Puzzle trial = puz;
        std::vector<u64> order;
        if (!hint_t.empty() && (r % 3 == 0)) {
            // Local swap perturbation around hint_order for diverse near-optimal schedules
            order = hint_t;
            int swaps = 2 + static_cast<int>(rng() % std::max<size_t>(2, order.size() / 4));
            for (int s = 0; s < swaps && order.size() >= 2; ++s) {
                size_t idx = rng() % (order.size() - 1);
                std::swap(order[idx], order[idx + 1]);
            }
        } else if (r % 5 == 1) {
            // Descending order (largest targets first -> builds big hubs early)
            order = sorted_t;
            std::reverse(order.begin(), order.end());
            if (r > 5) {
                int swaps = 3 + static_cast<int>(rng() % std::max<size_t>(2, order.size() / 3));
                for (int s = 0; s < swaps && order.size() >= 2; ++s) {
                    std::swap(order[rng() % order.size()], order[rng() % order.size()]);
                }
            }
        } else {
            order = sorted_t;
            if (r > 0) std::shuffle(order.begin(), order.end(), rng);
        }
        trial.targets = order;
        std::vector<u64> lead_hubs;
        for (size_t i = 0; i < order.size() && lead_hubs.size() < 4; ++i) {
            for (size_t j = i + 1; j < order.size() && lead_hubs.size() < 4; ++j) {
                u64 g = std::gcd(order[i], order[j]);
                if (g > 1 && g < std::min(order[i], order[j]) && !start_set.count(g)) {
                    lead_hubs.push_back(g);
                }
            }
        }
        for (u64 h : lead_hubs) trial.targets.push_back(h);
        bool use_loose = (r % 2 == 1);
        bool use_cf = ((r / 2) % 2 == 1);
        bool use_qh = has_qh ? ((r % 4) != 3) : ((r / 4) % 2 == 1);
        push_cand(eliminate_dead_dag_nodes(puz, synthesize_factor_dag(trial, use_loose, use_cf, use_qh)));
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return a.size() < b.size();
    });

    // Keep top_k unique-size/diverse DAGs
    std::vector<std::vector<DagNode>> out;
    std::vector<std::unordered_set<u64>> mids;
    for (auto& vp : cands) {
        auto mid = intermediate_values(puz, vp);
        bool dup = false;
        for (const auto& pm : mids) {
            if (jaccard_similarity(mid, pm) >= 0.88) { dup = true; break; }
        }
        if (!dup) {
            mids.push_back(std::move(mid));
            out.push_back(std::move(vp));
            if (out.size() >= keep_k) break;
        }
    }
    return out;
}

} // namespace tumbleweed