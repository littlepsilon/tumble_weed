#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

// V9: Fast deterministic 64-bit Miller-Rabin + Brent Pollard-Rho exact integer factorization
// (adapted from santa_factor64.h for Santa 2026 Elf Calculator).
namespace tumbleweed::factor64 {

using u64 = uint64_t;
using u128 = unsigned __int128;

inline u64 mul_mod(u64 x, u64 y, u64 m) {
    return (u64)(((u128)x * y) % m);
}

inline u64 pow_mod(u64 a, u64 n, u64 m) {
    u64 out = 1;
    a %= m;
    while (n) {
        if (n & 1ULL) out = mul_mod(out, a, m);
        a = mul_mod(a, a, m);
        n >>= 1;
    }
    return out;
}

inline u64 splitmix64(u64& state) {
    state += 0x9e3779b97f4a7c15ULL;
    u64 x = state;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline bool is_prime(u64 x) {
    if (x < 2) return false;
    for (u64 d : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (x % d == 0) return x == d;
    }
    u64 exp = x - 1;
    int s = 0;
    while (!(exp & 1ULL)) { exp >>= 1; ++s; }
    // Deterministic bases for all 64-bit unsigned integers
    for (u64 a : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL}) {
        if (a % x == 0) continue;
        u64 z = pow_mod(a % x, exp, x);
        if (z == 1 || z == x - 1) continue;
        bool composite = true;
        for (int i = 1; i < s; ++i) {
            z = mul_mod(z, z, x);
            if (z == x - 1) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

inline u64 brent_rho(u64 n, int effort = 65536) {
    if ((n & 1ULL) == 0ULL) return 2;
    u64 state = n ^ 0x9e3779b97f4a7c15ULL;
    for (int trial = 0; trial < 3; ++trial) {
        u64 y = splitmix64(state) % (n - 1) + 1;
        u64 c = splitmix64(state) % (n - 1) + 1;
        u64 g = 1, x = 0, saved = 0, span = 1;
        auto step = [&](u64 v) {
            u64 s = mul_mod(v, v, n);
            return (s >= n - c) ? (s - (n - c)) : (s + c);
        };
        int rem = effort;
        while (g == 1 && rem > 0) {
            x = y;
            for (u64 i = 0; i < span && rem-- > 0; ++i) y = step(y);
            for (u64 k = 0; k < span && g == 1 && rem > 0; k += 64) {
                saved = y;
                u64 prod = 1;
                u64 batch = std::min<u64>(64, span - k);
                for (u64 i = 0; i < batch && rem-- > 0; ++i) {
                    y = step(y);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    if (diff) prod = mul_mod(prod, diff, n);
                }
                g = std::gcd(prod, n);
            }
            span <<= 1;
        }
        if (g == n) {
            g = 1;
            for (int i = 0; i < 64 && g == 1; ++i) {
                saved = step(saved);
                g = std::gcd((x > saved) ? (x - saved) : (saved - x), n);
            }
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

inline void factor_rec(u64 n, std::vector<u64>& out, int effort) {
    if (n <= 1) return;
    if (is_prime(n)) { out.push_back(n); return; }
    u64 d = brent_rho(n, effort);
    if (!d) {
        // Bounded effort exhausted on hard semiprime; keep composite cofactor cleanly.
        out.push_back(n);
        return;
    }
    factor_rec(d, out, effort);
    factor_rec(n / d, out, effort);
}

inline std::vector<std::pair<u64, int>> factorize(u64 n, int effort = 65536) {
    std::vector<u64> raw;
    if (n <= 1) return {};
    static constexpr u64 SMALL_P[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
        59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
    };
    for (u64 p : SMALL_P) {
        if (p * p > n) break;
        while (n % p == 0) {
            raw.push_back(p);
            n /= p;
        }
    }
    if (n > 1) factor_rec(n, raw, effort);
    std::sort(raw.begin(), raw.end());
    std::vector<std::pair<u64, int>> pe;
    for (u64 p : raw) {
        if (!pe.empty() && pe.back().first == p) ++pe.back().second;
        else pe.emplace_back(p, 1);
    }
    return pe;
}

// Enumerate up to `max_divs` divisors of `n` (sorted, excluding 1 and n).
inline std::vector<u64> nontrivial_divisors(u64 n, int max_divs = 256, int effort = 65536) {
    if (n < 4) return {};
    auto pe = factorize(n, effort);
    std::vector<u64> divs = {1ULL};
    divs.reserve(std::min(max_divs + 2, 512));
    for (auto [p, e] : pe) {
        size_t cur_sz = divs.size();
        u64 mult = 1;
        for (int k = 1; k <= e; ++k) {
            mult *= p;
            for (size_t i = 0; i < cur_sz; ++i) {
                if ((int)divs.size() >= max_divs + 2) break;
                divs.push_back(divs[i] * mult);
            }
            if ((int)divs.size() >= max_divs + 2) break;
        }
        if ((int)divs.size() >= max_divs + 2) break;
    }
    std::vector<u64> out;
    out.reserve(divs.size());
    for (u64 d : divs) {
        if (d > 1 && d < n) out.push_back(d);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if ((int)out.size() > max_divs) out.resize(max_divs);
    return out;
}

} // namespace tumbleweed::factor64
