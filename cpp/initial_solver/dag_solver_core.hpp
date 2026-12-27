#pragma once
// cpp_solver/elf_fast.cpp
// Ultra-Fast C++20 / OpenMP 3-Stage Hybrid Optimizer for Santa 2026: The Elf Calculator
//   Stage 01: Multi-Target Backward Beam Search + Meet-in-the-Middle + Number-Theoretic Heuristics
//             (Exact C++128 Pollard-Rho factorization, squaring/overshoot, affine divmod, shared-divisor spines)
//   Stage 02: High-Speed Multi-Threaded LNS Destroy & Rebuild + f1-Helper Compression + Triwalk Sideways SA
//   Stage 03: DFS Live-Range Topological Scheduling + Dead Register Recycling (48-Reg) + Frontier Merge
//
// Build:
//   g++ -O3 -march=native -std=c++20 -fopenmp cpp_solver/elf_fast.cpp -o cpp_solver/elf_fast

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using u64 = uint64_t;
using u128 = __uint128_t;
using i64 = int64_t;

static constexpr int MAX_REGS = 48;
static constexpr int MAX_PROG_LEN = 4096;

enum Op : uint8_t { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static inline char op_char(uint8_t op) {
    static constexpr char C[4] = {'+', '-', '*', '/'};
    return C[op & 3];
}
static inline uint8_t char_op(char c) {
    if (c == '+') return OP_ADD;
    if (c == '-') return OP_SUB;
    if (c == '*') return OP_MUL;
    return OP_DIV;
}

static inline u64 eval_op(uint8_t op, u64 a, u64 b, u64 lim) {
    switch (op) {
        case OP_ADD: return (a <= lim - b) ? (a + b) : 0;
        case OP_SUB: return (a > b) ? (a - b) : 0;
        case OP_MUL: return ((u128)a * (u128)b <= (u128)lim) ? (a * b) : 0;
        case OP_DIV: return (b > 0 && a % b == 0) ? (a / b) : 0;
        default: return 0;
    }
}

static inline int bit_len(u64 x) { return x ? (64 - __builtin_clzll(x)) : 0; }

static inline u64 isqrt_u64(u64 x) {
    if (x < 2) return x;
    u64 r = (u64)std::sqrt((long double)x);
    while ((u128)(r + 1) * (r + 1) <= (u128)x) ++r;
    while ((u128)r * r > (u128)x) --r;
    return r;
}

static inline u64 gcd_u64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

static inline u64 mix64(u64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 2026) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int randint(int lo, int hi) { return lo + (int)(next() % (u64)(hi - lo + 1)); }
    inline double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// ============================================================================
// Fast Flat Open-Addressing Hash Table (Pre-allocated Storage)
// ============================================================================
struct FlatMap64 {
    std::vector<u64> keys;
    std::vector<u64> vals;
    size_t mask = 0;
    size_t count = 0;

    void init(size_t pow2_cap) {
        size_t cap = 64;
        while (cap < pow2_cap) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, 0ULL);
        mask = cap - 1;
        count = 0;
    }
    void clear() {
        std::fill(keys.begin(), keys.end(), 0ULL);
        count = 0;
    }
    inline bool insert_if_absent(u64 k, u64 v) {
        if (k == 0) return false;
        size_t slot = (size_t)mix64(k) & mask;
        for (int p = 0; p < 64; ++p) {
            u64 cur = keys[slot];
            if (cur == 0ULL) {
                keys[slot] = k;
                vals[slot] = v;
                ++count;
                return true;
            }
            if (cur == k) return false;
            slot = (slot + 1) & mask;
        }
        return false;
    }
    inline bool find(u64 k, u64& out_v) const {
        if (k == 0 || keys.empty()) return false;
        size_t slot = (size_t)mix64(k) & mask;
        for (int p = 0; p < 64; ++p) {
            u64 cur = keys[slot];
            if (cur == k) { out_v = vals[slot]; return true; }
            if (cur == 0ULL) return false;
            slot = (slot + 1) & mask;
        }
        return false;
    }
};

// Pack (op, idx_a, idx_b) into u64
static inline u64 pack_f1(uint8_t op, uint32_t ia, uint32_t ib) {
    return ((u64)(op & 3u) << 40) | ((u64)(ia & 0xFFFFFu) << 20) | (u64)(ib & 0xFFFFFu);
}
static inline void unpack_f1(u64 p, uint8_t& op, uint32_t& ia, uint32_t& ib) {
    op = (uint8_t)((p >> 40) & 3u);
    ia = (uint32_t)((p >> 20) & 0xFFFFFu);
    ib = (uint32_t)(p & 0xFFFFFu);
}

// ============================================================================
// Exact 64-bit Deterministic Miller-Rabin + Brent-Pollard Rho Factorization
// ============================================================================
static inline u64 mul_mod(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static inline u64 pow_mod(u64 a, u64 e, u64 m) {
    u64 r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return r;
}

static bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 SMALL[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : SMALL) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    static constexpr u64 BASES[7] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : BASES) {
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

static u64 pollard_rho(u64 n) {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;
    for (u64 c = 1; c < 64; ++c) {
        u64 x = 2, y = 2, d = 1, q = 1, ys = 2;
        int m = 128;
        auto f = [&](u64 v) { return (mul_mod(v, v, n) + c) % n; };
        for (int r = 1; d == 1 && r <= 65536; r <<= 1) {
            x = y;
            for (int i = 0; i < r; ++i) y = f(y);
            int k = 0;
            while (k < r && d == 1) {
                ys = y;
                int lim = std::min(m, r - k);
                for (int i = 0; i < lim; ++i) {
                    y = f(y);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod(q, diff ? diff : 1, n);
                }
                d = gcd_u64(q, n);
                k += lim;
            }
        }
        if (d == n) {
            do {
                ys = f(ys);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                d = gcd_u64(diff, n);
            } while (d == 1);
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

static void factor_rec(u64 n, std::vector<u64>& out) {
    if (n <= 1) return;
    if (is_prime_u64(n)) { out.push_back(n); return; }
    u64 d = pollard_rho(n);
    if (d == n) { out.push_back(n); return; }
    factor_rec(d, out);
    factor_rec(n / d, out);
}

static std::vector<u64> get_balanced_divisors(u64 n, int max_divs = 24) {
    if (n <= 3) return {};
    std::vector<u64> pf;
    static constexpr u64 SP[16] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53};
    u64 rem = n;
    for (u64 p : SP) {
        while (rem % p == 0) { pf.push_back(p); rem /= p; }
    }
    if (rem > 1) factor_rec(rem, pf);
    std::sort(pf.begin(), pf.end());

    std::vector<std::pair<u64, int>> pe;
    for (u64 p : pf) {
        if (pe.empty() || pe.back().first != p) pe.push_back({p, 1});
        else pe.back().second++;
    }
    std::vector<u64> divs = {1};
    for (auto [p, e] : pe) {
        size_t sz = divs.size();
        u64 mult = 1;
        for (int k = 1; k <= e; ++k) {
            mult *= p;
            for (size_t i = 0; i < sz && divs.size() < 4096; ++i) {
                divs.push_back(divs[i] * mult);
            }
        }
    }
    u64 sq = isqrt_u64(n);
    std::vector<std::pair<int, u64>> scored;
    scored.reserve(divs.size());
    for (u64 d : divs) {
        if (d > 1 && d <= sq) {
            u64 q = n / d;
            int bal = std::abs(bit_len(q) - bit_len(d));
            scored.push_back({bal, d});
        }
    }
    std::sort(scored.begin(), scored.end());
    std::vector<u64> res;
    res.reserve(std::min((int)scored.size(), max_divs));
    for (int i = 0; i < (int)scored.size() && i < max_divs; ++i) res.push_back(scored[i].second);
    return res;
}

// ============================================================================
// Puzzle, Recipe DAG, and Register Program Data Structures
// ============================================================================
struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
    std::vector<u64> needed_targets;
    u64 limit = 0;
    int registers = MAX_REGS;
};

struct Recipe {
    uint8_t op;
    u64 a, b, out;
};

struct Instruction {
    uint8_t op;
    uint8_t ra, rb, dst;
};

static bool verify_program(const Puzzle& p, const std::vector<Instruction>& prog) {
    if ((int)prog.size() > MAX_PROG_LEN) return false;
    u64 regs[MAX_REGS];
    bool valid[MAX_REGS];
    std::memset(regs, 0, sizeof(regs));
    std::memset(valid, 0, sizeof(valid));
    std::unordered_set<u64> seen;
    seen.reserve(prog.size() + p.starts.size() + 16);
    for (size_t i = 0; i < p.starts.size(); ++i) {
        if (i >= MAX_REGS) return false;
        regs[i] = p.starts[i];
        valid[i] = true;
        seen.insert(p.starts[i]);
    }
    for (const auto& ins : prog) {
        if (ins.ra >= MAX_REGS || ins.rb >= MAX_REGS || ins.dst >= MAX_REGS) return false;
        if (!valid[ins.ra] || !valid[ins.rb]) return false;
        u64 out = eval_op(ins.op, regs[ins.ra], regs[ins.rb], p.limit);
        if (out == 0) return false;
        regs[ins.dst] = out;
        valid[ins.dst] = true;
        seen.insert(out);
    }
    for (u64 t : p.targets) {
        if (!seen.count(t)) return false;
    }
    return true;
}

static std::vector<Recipe> replay_to_recipes(const Puzzle& p, const std::vector<Instruction>& prog) {
    u64 regs[MAX_REGS];
    std::memset(regs, 0, sizeof(regs));
    std::unordered_set<u64> seen;
    for (size_t i = 0; i < p.starts.size(); ++i) {
        regs[i] = p.starts[i];
        seen.insert(p.starts[i]);
    }
    std::vector<Recipe> recs;
    recs.reserve(prog.size());
    for (const auto& ins : prog) {
        u64 a = regs[ins.ra], b = regs[ins.rb];
        u64 out = eval_op(ins.op, a, b, p.limit);
        regs[ins.dst] = out;
        if (!seen.count(out)) {
            seen.insert(out);
            recs.push_back({ins.op, a, b, out});
        }
    }
    return recs;
}

static std::vector<Recipe> prune_recipes(const Puzzle& p, const std::vector<Recipe>& recs) {
    std::unordered_set<u64> starts_set(p.starts.begin(), p.starts.end());
    std::unordered_map<u64, int> first_idx;
    first_idx.reserve(recs.size() * 2 + 16);
    for (int i = 0; i < (int)recs.size(); ++i) {
        if (!starts_set.count(recs[i].out) && !first_idx.count(recs[i].out)) {
            first_idx[recs[i].out] = i;
        }
    }
    std::vector<uint8_t> keep(recs.size(), 0);
    std::vector<u64> stk;
    for (u64 t : p.needed_targets) {
        if (!starts_set.count(t)) stk.push_back(t);
    }
    while (!stk.empty()) {
        u64 v = stk.back(); stk.pop_back();
        if (starts_set.count(v)) continue;
        auto it = first_idx.find(v);
        if (it == first_idx.end()) return {}; // invalid missing target/operand!
        int idx = it->second;
        if (keep[idx]) continue;
        keep[idx] = 1;
        stk.push_back(recs[idx].a);
        stk.push_back(recs[idx].b);
    }
    std::vector<Recipe> out;
    out.reserve(recs.size());
    std::unordered_set<u64> built(starts_set.begin(), starts_set.end());
    for (int i = 0; i < (int)recs.size(); ++i) {
        if (!keep[i]) continue;
        if (!built.count(recs[i].a) || !built.count(recs[i].b)) return {};
        if (eval_op(recs[i].op, recs[i].a, recs[i].b, p.limit) != recs[i].out) return {};
        out.push_back(recs[i]);
        built.insert(recs[i].out);
    }
    for (u64 t : p.needed_targets) {
        if (!built.count(t)) return {};
    }
    return out;
}

static std::vector<Recipe> prune_to_subset(
    const std::vector<u64>& starts,
    const std::vector<Recipe>& recs,
    const std::vector<u64>& keep_targets
) {
    std::unordered_set<u64> starts_set(starts.begin(), starts.end());
    std::unordered_map<u64, int> first_idx;
    first_idx.reserve(recs.size() * 2 + 16);
    for (int i = 0; i < (int)recs.size(); ++i) {
        if (!starts_set.count(recs[i].out) && !first_idx.count(recs[i].out)) {
            first_idx[recs[i].out] = i;
        }
    }
    std::vector<uint8_t> keep(recs.size(), 0);
    std::vector<u64> stk;
    for (u64 t : keep_targets) if (!starts_set.count(t)) stk.push_back(t);
    while (!stk.empty()) {
        u64 v = stk.back(); stk.pop_back();
        if (starts_set.count(v)) continue;
        auto it = first_idx.find(v);
        if (it == first_idx.end()) continue;
        int idx = it->second;
        if (keep[idx]) continue;
        keep[idx] = 1;
        stk.push_back(recs[idx].a);
        stk.push_back(recs[idx].b);
    }
    std::vector<Recipe> out;
    out.reserve(recs.size());
    for (int i = 0; i < (int)recs.size(); ++i) if (keep[i]) out.push_back(recs[i]);
    return out;
}

// ============================================================================
// Stage 03: DFS Live-Range Topological Scheduling + Dead Register Recycling (48-Reg)
// ============================================================================
struct DagGraph {
    int n_starts = 0;
    int n_nodes = 0; // 0..n_starts-1 = starts, n_starts..n_nodes-1 = recipes
    std::vector<u64> val;
    std::vector<int> left_id, right_id;
    std::vector<uint8_t> op;
    std::vector<uint8_t> is_target;
    std::vector<std::vector<int>> consumers;
};

static bool build_dag_graph(const Puzzle& p, const std::vector<Recipe>& recs, DagGraph& g) {
    g.n_starts = (int)p.starts.size();
    g.n_nodes = g.n_starts + (int)recs.size();
    g.val.resize(g.n_nodes);
    g.left_id.assign(g.n_nodes, -1);
    g.right_id.assign(g.n_nodes, -1);
    g.op.assign(g.n_nodes, 0);
    g.is_target.assign(g.n_nodes, 0);
    g.consumers.assign(g.n_nodes, {});

    std::unordered_map<u64, int> id_of;
    id_of.reserve(g.n_nodes * 2 + 16);
    std::unordered_set<u64> tset(p.needed_targets.begin(), p.needed_targets.end());
    for (int i = 0; i < g.n_starts; ++i) {
        g.val[i] = p.starts[i];
        id_of[p.starts[i]] = i;
    }
    for (int i = 0; i < (int)recs.size(); ++i) {
        int u = g.n_starts + i;
        auto ita = id_of.find(recs[i].a);
        auto itb = id_of.find(recs[i].b);
        if (ita == id_of.end() || itb == id_of.end()) return false;
        int la = ita->second, lb = itb->second;
        g.val[u] = recs[i].out;
        g.left_id[u] = la;
        g.right_id[u] = lb;
        g.op[u] = recs[i].op;
        if (tset.count(recs[i].out)) g.is_target[u] = 1;
        g.consumers[la].push_back(u);
        if (lb != la) g.consumers[lb].push_back(u);
        if (!id_of.count(recs[i].out)) id_of[recs[i].out] = u;
    }
    return true;
}

static bool try_schedule_once(
    const Puzzle& p,
    const DagGraph& g,
    int mode,
    Rng& rng,
    std::vector<Instruction>& out_prog,
    int& out_peak
) {
    int N = g.n_nodes;
    int S = g.n_starts;
    std::vector<int> indeg(N, 0);
    std::vector<int> rem_uses(N, 0);
    std::vector<int> sethi(N, 1);

    for (int u = 0; u < N; ++u) rem_uses[u] = (int)g.consumers[u].size();
    for (int u = S; u < N; ++u) {
        int la = g.left_id[u], lb = g.right_id[u];
        indeg[u] = (la >= S ? 1 : 0) + (lb >= S && lb != la ? 1 : 0);
        int sa = sethi[la], sb = sethi[lb];
        sethi[u] = (sa == sb) ? (sa + 1) : std::max(sa, sb);
    }

    // DFS branch affinity: depth to nearest target / min consumer index
    std::vector<int> min_cons(N, N);
    for (int u = 0; u < N; ++u) {
        if (!g.consumers[u].empty()) min_cons[u] = g.consumers[u][0];
    }

    // Register state
    int nregs = std::min(p.registers, MAX_REGS);
    std::vector<int> reg_of(N, -1);
    int slot_owner[MAX_REGS];
    std::fill(slot_owner, slot_owner + MAX_REGS, -1);
    int live = 0;
    for (int i = 0; i < S; ++i) {
        if (rem_uses[i] > 0) {
            reg_of[i] = i;
            slot_owner[i] = i;
            ++live;
        } else {
            // unused start still occupies slot i initially, can be overwritten immediately!
            reg_of[i] = i;
            slot_owner[i] = -1;
        }
    }
    out_peak = live;

    std::vector<int> ready;
    ready.reserve(N);
    for (int u = S; u < N; ++u) if (indeg[u] == 0) ready.push_back(u);

    out_prog.clear();
    out_prog.reserve(N - S);

    int done = 0;
    int total = N - S;
    int last_emitted = -1;

    while (done < total) {
        if (ready.empty()) return false;
        int best_pos = 0;
        double best_sc = 1e18;

        for (int idx = 0; idx < (int)ready.size(); ++idx) {
            int u = ready[idx];
            int la = g.left_id[u], lb = g.right_id[u];
            int freed = 0;
            if (rem_uses[la] == 1) ++freed;
            if (lb != la && rem_uses[lb] == 1) ++freed;
            int need_new = (rem_uses[u] > 0) ? 1 : 0; // dead-on-birth target frees its own slot immediately!
            int delta_live = need_new - freed;

            // DFS affinity: bonus if u directly consumes `last_emitted` (finish open branch!)
            int dfs_bonus = (la == last_emitted || lb == last_emitted) ? -2 : 0;
            // Bonus if u is a leaf target (completes a branch!)
            int leaf_t = (g.is_target[u] && rem_uses[u] == 0) ? -3 : 0;

            double sc = 0.0;
            if (mode == 0) {
                // Pure Greedy Live-Range + DFS Branch Completion
                sc = delta_live * 12.0 + leaf_t * 3.0 + dfs_bonus * 2.5 - 0.15 * sethi[u] + 0.001 * min_cons[u];
            } else if (mode == 1) {
                // Sethi-Ullman Heavy-Branch First + Free-First
                sc = delta_live * 10.0 + leaf_t * 2.0 + dfs_bonus * 1.5 - 0.8 * sethi[u] + rng.uniform() * 1.2;
            } else if (mode == 2) {
                // Strict DFS LIFO + Dead-Register Recycling
                sc = delta_live * 8.0 + leaf_t * 4.0 + dfs_bonus * 5.0 - 0.01 * u + rng.uniform() * 1.8;
            } else {
                // Randomized Live-Range Tie-Breaker
                sc = delta_live * 11.0 + leaf_t * 2.5 + dfs_bonus * 2.0 + rng.uniform() * 3.5;
            }
            if (sc < best_sc) { best_sc = sc; best_pos = idx; }
        }

        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();

        int la = g.left_id[u], lb = g.right_id[u];
        int ra = reg_of[la], rb = reg_of[lb];
        if (ra < 0 || rb < 0) return false;

        // Decrement consumer counts BEFORE choosing dst -> Dead Register Recycling!
        --rem_uses[la];
        if (lb != la) --rem_uses[lb];

        int dst = -1;
        if (rem_uses[la] == 0) {
            slot_owner[ra] = -1;
            reg_of[la] = -1;
            --live;
            dst = ra;
        }
        if (lb != la && rem_uses[lb] == 0) {
            slot_owner[rb] = -1;
            reg_of[lb] = -1;
            --live;
            if (dst < 0) dst = rb;
        }
        if (dst < 0) {
            for (int r = 0; r < nregs; ++r) {
                if (slot_owner[r] < 0) { dst = r; break; }
            }
        }
        if (dst < 0) return false; // Peak Live > 48!

        out_prog.push_back({g.op[u], (uint8_t)ra, (uint8_t)rb, (uint8_t)dst});
        if (rem_uses[u] > 0) {
            slot_owner[dst] = u;
            reg_of[u] = dst;
            ++live;
            if (live > out_peak) out_peak = live;
        }
        last_emitted = u;
        ++done;

        for (int c : g.consumers[u]) {
            if (--indeg[c] == 0) ready.push_back(c);
        }
    }
    return true;
}

// Target-Cone-Serialized DFS Topological Order: finishes one target's exclusive cone before starting the next!
static std::vector<int> build_target_dfs_order(const DagGraph& g, Rng& rng, bool randomized) {
    int N = g.n_nodes, S = g.n_starts;
    std::vector<int> sethi(N, 1);
    for (int u = S; u < N; ++u) {
        int sa = sethi[g.left_id[u]], sb = sethi[g.right_id[u]];
        sethi[u] = (sa == sb) ? (sa + 1) : std::max(sa, sb);
    }
    std::vector<int> targets;
    for (int u = S; u < N; ++u) if (g.is_target[u]) targets.push_back(u);
    std::vector<uint8_t> done(N, 0);
    for (int i = 0; i < S; ++i) done[i] = 1;

    std::vector<int> order;
    order.reserve(N - S);
    std::function<void(int)> emit_dfs = [&](int u) {
        if (done[u]) return;
        int la = g.left_id[u], lb = g.right_id[u];
        // Sethi-Ullman: evaluate heavier subtree first!
        if (sethi[la] >= sethi[lb]) {
            emit_dfs(la);
            emit_dfs(lb);
        } else {
            emit_dfs(lb);
            emit_dfs(la);
        }
        done[u] = 1;
        order.push_back(u);
    };

    // Repeatedly pick target with smallest remaining unscheduled cone!
    std::vector<uint8_t> t_done(targets.size(), 0);
    std::vector<int> mark(N, 0);
    int tok = 0;
    for (size_t step = 0; step < targets.size(); ++step) {
        int best_ti = -1;
        double best_cost = 1e18;
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            if (t_done[ti]) continue;
            if (done[targets[ti]]) { t_done[ti] = 1; best_ti = (int)ti; break; }
            ++tok;
            int cnt = 0;
            std::vector<int> stk = {targets[ti]};
            while (!stk.empty()) {
                int x = stk.back(); stk.pop_back();
                if (done[x] || mark[x] == tok) continue;
                mark[x] = tok;
                ++cnt;
                stk.push_back(g.left_id[x]);
                stk.push_back(g.right_id[x]);
            }
            double sc = (double)cnt + (randomized ? rng.uniform() * 4.0 : 0.0);
            if (sc < best_cost) { best_cost = sc; best_ti = (int)ti; }
        }
        if (best_ti < 0) break;
        t_done[best_ti] = 1;
        emit_dfs(targets[best_ti]);
    }
    for (int u = S; u < N; ++u) if (!done[u]) emit_dfs(u);
    return order;
}

// Allocate registers along a fixed topological order with Belady Farthest-Next-Use Rematerialization!
static bool allocate_order_with_remat(
    const Puzzle& p,
    const DagGraph& g,
    const std::vector<int>& order,
    std::vector<Instruction>& out_prog,
    bool allow_remat
) {
    int N = g.n_nodes, S = g.n_starts;
    int nregs = std::min(p.registers, MAX_REGS);
    int M = (int)order.size();
    std::vector<int> pos_of(N, M + 1);
    for (int i = 0; i < M; ++i) pos_of[order[i]] = i;

    // Precompute sorted consumer positions for each node
    std::vector<std::vector<int>> use_pos(N);
    for (int i = 0; i < M; ++i) {
        int u = order[i];
        use_pos[g.left_id[u]].push_back(i);
        if (g.right_id[u] != g.left_id[u]) use_pos[g.right_id[u]].push_back(i);
    }
    std::vector<int> use_ptr(N, 0);

    // Compute topological depth (proxy for rematerialization cost) for each node
    std::vector<int> depth_of(N, 0);
    for (int u = S; u < N; ++u) {
        depth_of[u] = 1 + std::max(depth_of[g.left_id[u]], depth_of[g.right_id[u]]);
    }

    std::vector<int> reg_of(N, -1);
    int slot_owner[MAX_REGS];
    std::fill(slot_owner, slot_owner + MAX_REGS, -1);
    for (int i = 0; i < S; ++i) {
        reg_of[i] = i;
        if (allow_remat || !use_pos[i].empty()) slot_owner[i] = i;
    }

    auto next_use_after = [&](int u, int cur_step) -> int {
        auto& up = use_pos[u];
        int& ptr = use_ptr[u];
        while (ptr < (int)up.size() && up[ptr] <= cur_step) ++ptr;
        return (ptr < (int)up.size()) ? up[ptr] : (M + 1000);
    };

    out_prog.clear();
    out_prog.reserve(M + 32);
    int cur_step = 0;
    int remat_ops = 0;

    std::vector<int> pinned(N, 0);
    auto pick_dst = [&](int pref1, int pref2) -> int {
        if (pref1 >= 0 && slot_owner[pref1] < 0) return pref1;
        if (pref2 >= 0 && slot_owner[pref2] < 0) return pref2;
        for (int r = 0; r < nregs; ++r) if (slot_owner[r] < 0) return r;
        if (!allow_remat) return -1;
        // Evict non-start, non-pinned live node maximizing (next_use - shallow remat cost)!
        // Prefer evicting nodes whose parents are already in registers (1-op remat!) or dead-soon!
        int best_r = -1;
        double best_sc = -1e18;
        for (int r = 0; r < nregs; ++r) {
            int own = slot_owner[r];
            if (own < S || pinned[own] > 0) continue;
            int nu = next_use_after(own, cur_step);
            bool both_live = (reg_of[g.left_id[own]] >= 0 && reg_of[g.right_id[own]] >= 0);
            double sc = (double)nu + (both_live ? 60.0 : 0.0) - 4.0 * (double)depth_of[own];
            if (sc > best_sc) { best_sc = sc; best_r = r; }
        }
        if (best_r >= 0) {
            int old = slot_owner[best_r];
            reg_of[old] = -1;
            slot_owner[best_r] = -1;
        }
        return best_r;
    };

    std::function<bool(int, bool)> ensure_node = [&](int u, bool is_remat) -> bool {
        if (reg_of[u] >= 0) return true;
        if (u < S) return false;
        if ((int)out_prog.size() >= 4090 || remat_ops > 600) return false;
        int la = g.left_id[u], lb = g.right_id[u];
        if (reg_of[la] < 0 && !ensure_node(la, true)) return false;
        ++pinned[la];
        if (lb != la) {
            if (reg_of[lb] < 0 && !ensure_node(lb, true)) { --pinned[la]; return false; }
            ++pinned[lb];
        }
        int ra = reg_of[la], rb = reg_of[lb];
        if (ra < 0 || rb < 0) {
            --pinned[la];
            if (lb != la) --pinned[lb];
            return false;
        }

        int pref1 = -1, pref2 = -1;
        // Free non-start operands whose last primary use is at cur_step!
        if (!is_remat) {
            if ((!allow_remat || la >= S) && pinned[la] == 1 && next_use_after(la, cur_step) > M) {
                slot_owner[ra] = -1; reg_of[la] = -1; pref1 = ra;
            }
            if (lb != la && (!allow_remat || lb >= S) && pinned[lb] == 1 && next_use_after(lb, cur_step) > M) {
                slot_owner[rb] = -1; reg_of[lb] = -1; pref2 = rb;
            }
        }
        int dst = pick_dst(pref1, pref2);
        --pinned[la];
        if (lb != la) --pinned[lb];
        if (dst < 0) return false;
        out_prog.push_back({g.op[u], (uint8_t)ra, (uint8_t)rb, (uint8_t)dst});
        if (is_remat) ++remat_ops;
        bool still_needed = is_remat || (next_use_after(u, cur_step) <= M);
        if (still_needed) {
            slot_owner[dst] = u;
            reg_of[u] = dst;
        }
        return true;
    };

    for (cur_step = 0; cur_step < M; ++cur_step) {
        int u = order[cur_step];
        if (!ensure_node(u, false)) return false;
    }
    return true;
}

static bool schedule_and_allocate(
    const Puzzle& p,
    const std::vector<Recipe>& recs_in,
    std::vector<Instruction>& out_prog,
    int tries = 32,
    u64 seed = 2026
) {
    if (recs_in.empty()) {
        out_prog.clear();
        return verify_program(p, out_prog);
    }
    DagGraph g;
    if (!build_dag_graph(p, recs_in, g)) return false;
    Rng rng(seed);
    int peak = 99;
    // 1) Try remat-free live-range topological schedules
    for (int t = 0; t < tries; ++t) {
        int mode = (t < 3) ? t : (1 + (t % 3));
        if (try_schedule_once(p, g, mode, rng, out_prog, peak)) {
            return true;
        }
    }
    // 2) Try Target-Cone-Serialized DFS (remat-free first, then pick SHORTEST Belady Rematerialization!)
    for (int t = 0; t < 10; ++t) {
        auto ord = build_target_dfs_order(g, rng, t > 0);
        if (allocate_order_with_remat(p, g, ord, out_prog, false)) return true;
    }
    std::vector<Instruction> best_remat;
    for (int t = 0; t < 10; ++t) {
        auto ord = build_target_dfs_order(g, rng, t > 0);
        std::vector<Instruction> cand;
        if (allocate_order_with_remat(p, g, ord, cand, true)) {
            if (best_remat.empty() || cand.size() < best_remat.size()) {
                best_remat = std::move(cand);
            }
        }
    }
    if (!best_remat.empty()) {
        out_prog = std::move(best_remat);
        return true;
    }
    return false;
}

// ============================================================================
// Stage 01: Fast Forward Table + Backward Beam Search + Meet-in-the-Middle
// ============================================================================
struct ApproxSplit {
    Recipe r_pre[2];     // 0, 1, or 2 prefix ops from av -> produces `anchor`
    int n_pre = 0;
    u64 anchor = 0;
    uint8_t comb_op = OP_ADD; // goal = anchor + rem, anchor - rem, or rem - anchor (if anchor_is_subtrahend)
    bool anchor_is_rhs = false;
    u64 rem = 0;
    double score = 1e18;
};

struct ForwardMITM {
    std::vector<u64> av;
    FlatMap64 av_map;
    FlatMap64 f1;
    std::vector<u64> sorted_f1;
    mutable bool is_sorted = false;
    u64 lim = 0;

    inline bool av_has(u64 v) const {
        u64 d;
        return av_map.find(v, d);
    }

    void build(const std::vector<u64>& avail, u64 limit, int cap = 260) {
        lim = limit;
        av.clear();
        sorted_f1.clear();
        is_sorted = false;
        int n = (int)avail.size();
        if (av_map.keys.size() != 1024) av_map.init(1024);
        else av_map.clear();

        av.reserve(std::min(n, cap) + 16);
        // Always include starts / smallest anchors + evenly strided mid + newest large values!
        for (int i = 0; i < std::min(n, 24); ++i) {
            if (av_map.insert_if_absent(avail[i], (u64)av.size())) av.push_back(avail[i]);
        }
        int start_i = std::max(0, n - (cap - (int)av.size()));
        for (int i = n - 1; i >= start_i && (int)av.size() < cap; --i) {
            if (av_map.insert_if_absent(avail[i], (u64)av.size())) av.push_back(avail[i]);
        }
        int m = (int)av.size();
        size_t need = (size_t)m * (m + 1) * 4;
        size_t ht_cap = 1024;
        while (ht_cap < need * 2 && ht_cap < (1u << 19)) ht_cap <<= 1;
        if (f1.keys.size() != ht_cap) f1.init(ht_cap);
        else f1.clear();
        sorted_f1.reserve(std::min<size_t>(need, 120000));

        for (int i = 0; i < m; ++i) {
            u64 a = av[i];
            for (int j = i; j < m; ++j) {
                u64 b = av[j];
                u64 big = (a >= b) ? a : b;
                u64 sml = (a >= b) ? b : a;
                uint32_t bi = (a >= b) ? (uint32_t)i : (uint32_t)j;
                uint32_t si = (a >= b) ? (uint32_t)j : (uint32_t)i;

                if (big <= lim - sml) {
                    u64 v = big + sml;
                    if (!av_has(v) && f1.insert_if_absent(v, pack_f1(OP_ADD, si, bi))) sorted_f1.push_back(v);
                }
                if (big > sml) {
                    u64 v = big - sml;
                    if (!av_has(v) && f1.insert_if_absent(v, pack_f1(OP_SUB, bi, si))) sorted_f1.push_back(v);
                }
                if ((u128)big * sml <= (u128)lim) {
                    u64 v = big * sml;
                    if (!av_has(v) && f1.insert_if_absent(v, pack_f1(OP_MUL, si, bi))) sorted_f1.push_back(v);
                }
                if (sml > 0 && big % sml == 0) {
                    u64 v = big / sml;
                    if (!av_has(v) && f1.insert_if_absent(v, pack_f1(OP_DIV, bi, si))) sorted_f1.push_back(v);
                }
            }
        }
    }

    void ensure_sorted() const {
        if (!is_sorted) {
            auto& sv = const_cast<std::vector<u64>&>(sorted_f1);
            std::sort(sv.begin(), sv.end());
            is_sorted = true;
        }
    }

    // Emit 1-op F1 recipe if v is in F1
    inline bool get_f1_recipe(u64 v, Recipe& r) const {
        u64 pk = 0;
        if (!f1.find(v, pk)) return false;
        uint8_t op; uint32_t ia, ib;
        unpack_f1(pk, op, ia, ib);
        r = {op, av[ia], av[ib], v};
        return true;
    }

    // Exact 1..2-op MITM lookup: returns 0 (in av), 1 (in F1), 2 (bridge a op F1), or 99 (miss)
    int mitm_1_or_2(u64 goal, std::vector<Recipe>& out) const {
        out.clear();
        if (av_has(goal)) return 0;
        Recipe r1;
        if (get_f1_recipe(goal, r1)) {
            out.push_back(r1);
            return 1;
        }
        // Check 2-op bridge: goal = a op m  (where a in av, m in F1!)
        for (u64 a : av) {
            if (goal > a && get_f1_recipe(goal - a, r1)) {
                out.push_back(r1); out.push_back({OP_ADD, a, goal - a, goal}); return 2;
            }
            if (goal <= lim - a && get_f1_recipe(goal + a, r1)) {
                out.push_back(r1); out.push_back({OP_SUB, goal + a, a, goal}); return 2;
            }
            if (a > goal && get_f1_recipe(a - goal, r1)) {
                out.push_back(r1); out.push_back({OP_SUB, a, a - goal, goal}); return 2;
            }
            if (a > 1 && goal % a == 0 && get_f1_recipe(goal / a, r1)) {
                out.push_back(r1); out.push_back({OP_MUL, a, goal / a, goal}); return 2;
            }
            if (a > 1 && (u128)goal * a <= (u128)lim && get_f1_recipe(goal * a, r1)) {
                out.push_back(r1); out.push_back({OP_DIV, goal * a, a, goal}); return 2;
            }
            if (a > goal && a % goal == 0 && get_f1_recipe(a / goal, r1)) {
                out.push_back(r1); out.push_back({OP_DIV, a, a / goal, goal}); return 2;
            }
        }
        u64 sq = isqrt_u64(goal);
        if ((u128)sq * sq == (u128)goal && get_f1_recipe(sq, r1)) {
            out.push_back(r1); out.push_back({OP_MUL, sq, sq, goal}); return 2;
        }
        if ((goal & 1ULL) == 0 && get_f1_recipe(goal >> 1, r1)) {
            out.push_back(r1); out.push_back({OP_ADD, goal >> 1, goal >> 1, goal}); return 2;
        }
        return 99;
    }

    // Ultra-fast O(|av| * log |F1|) Bit-Shredding Approximator!
    // Finds top-K 1..3-op decompositions `goal = anchor +/- rem` where `anchor` is in av, F1, q_F1*a, or s_F1^2!
    void find_best_approx_splits(u64 goal, std::vector<ApproxSplit>& out, int top_k = 6) const {
        out.clear();
        ensure_sorted();
        int gb = bit_len(goal);
        std::vector<ApproxSplit> cands;
        cands.reserve(64);

        auto score_rem = [&](u64 r, int base_ops) -> double {
            if (r == 0) return (double)base_ops - 1.0; // exact hit without comb_op!
            if (av_has(r)) return (double)base_ops;
            u64 pk;
            if (f1.find(r, pk)) return (double)base_ops + 1.0;
            int rb = bit_len(r);
            return (double)base_ops + std::max(1.5, (double)rb / 6.2);
        };

        auto add_cand_f1 = [&](u64 m) {
            if (m == 0 || m == goal) return;
            u64 r = (goal > m) ? (goal - m) : (m - goal);
            if (bit_len(r) + 2 >= gb && !av_has(r)) return;
            Recipe r1;
            if (!get_f1_recipe(m, r1)) return;
            ApproxSplit sp;
            sp.r_pre[0] = r1;
            sp.n_pre = 1;
            sp.anchor = m;
            sp.comb_op = (goal > m) ? OP_ADD : OP_SUB;
            sp.anchor_is_rhs = false;
            sp.rem = r;
            sp.score = score_rem(r, 2);
            cands.push_back(sp);
        };

        // 1) Direct nearest F1 value: `goal = m +/- r` (2 ops + solve r)
        if (!sorted_f1.empty()) {
            auto it = std::lower_bound(sorted_f1.begin(), sorted_f1.end(), goal);
            if (it != sorted_f1.end()) add_cand_f1(*it);
            if (it != sorted_f1.begin()) add_cand_f1(*(it - 1));
        }

        // 2) Nearest `q_near * a` with `a in av`, `q_near in F1` (3 ops + solve r -> shreds ~20-26 bits!)
        if (sorted_f1.size() >= 8) {
            for (u64 a : av) {
                if (a < 2 || a > goal) continue;
                u64 q_ex = goal / a;
                if (q_ex < 2) continue;
                auto it = std::lower_bound(sorted_f1.begin(), sorted_f1.end(), q_ex);
                for (int step = -1; step <= 0; ++step) {
                    if (step == -1 && it == sorted_f1.begin()) continue;
                    if (step == 0 && it == sorted_f1.end()) continue;
                    u64 q = (step == -1) ? *(it - 1) : *it;
                    if ((u128)q * a > (u128)lim) continue;
                    u64 prod = q * a;
                    u64 r = (goal >= prod) ? (goal - prod) : (prod - goal);
                    if (r > 0 && bit_len(r) + 5 >= gb && !av_has(r)) continue;
                    Recipe r1;
                    if (!get_f1_recipe(q, r1)) continue;
                    ApproxSplit sp;
                    sp.r_pre[0] = r1;
                    sp.r_pre[1] = {OP_MUL, q, a, prod};
                    sp.n_pre = 2;
                    sp.anchor = prod;
                    sp.comb_op = (goal >= prod) ? OP_ADD : OP_SUB;
                    sp.anchor_is_rhs = false;
                    sp.rem = r;
                    sp.score = score_rem(r, 3);
                    cands.push_back(sp);
                }
            }
        }

        // 3) Nearest `s_near^2` with `s_near in F1` (3 ops + solve r)
        if (goal >= 256 && !sorted_f1.empty()) {
            u64 sq = isqrt_u64(goal);
            auto it = std::lower_bound(sorted_f1.begin(), sorted_f1.end(), sq);
            for (int step = -1; step <= 0; ++step) {
                if (step == -1 && it == sorted_f1.begin()) continue;
                if (step == 0 && it == sorted_f1.end()) continue;
                u64 s = (step == -1) ? *(it - 1) : *it;
                if ((u128)s * s > (u128)lim) continue;
                u64 prod = s * s;
                u64 r = (goal >= prod) ? (goal - prod) : (prod - goal);
                if (r > 0 && bit_len(r) + 5 >= gb && !av_has(r)) continue;
                Recipe r1;
                if (!get_f1_recipe(s, r1)) continue;
                ApproxSplit sp;
                sp.r_pre[0] = r1;
                sp.r_pre[1] = {OP_MUL, s, s, prod};
                sp.n_pre = 2;
                sp.anchor = prod;
                sp.comb_op = (goal >= prod) ? OP_ADD : OP_SUB;
                sp.anchor_is_rhs = false;
                sp.rem = r;
                sp.score = score_rem(r, 3);
                cands.push_back(sp);
            }
        }

        // 4) Direct nearest `av` value: `goal = a +/- r` (1 op + solve r)
        for (u64 a : av) {
            if (a == goal) continue;
            u64 r = (goal > a) ? (goal - a) : (a - goal);
            if (bit_len(r) + 2 >= gb && !av_has(r)) continue;
            ApproxSplit sp;
            sp.n_pre = 0;
            sp.anchor = a;
            sp.comb_op = (goal > a) ? OP_ADD : OP_SUB;
            sp.anchor_is_rhs = false;
            sp.rem = r;
            sp.score = score_rem(r, 1);
            cands.push_back(sp);
        }

        std::sort(cands.begin(), cands.end(), [](const ApproxSplit& x, const ApproxSplit& y) {
            return x.score < y.score;
        });
        std::unordered_set<u64> seen_rem;
        for (const auto& c : cands) {
            if (seen_rem.insert(c.rem).second) {
                out.push_back(c);
                if ((int)out.size() >= top_k) break;
            }
        }
    }
};

// Backward Beam State: reverse operations from `goal` down to unresolved subgoals
struct BeamState {
    std::vector<u64> rem;      // unresolved subgoals (> 0, not in av)
    std::vector<Recipe> rev;   // reverse order recipes (last emitted is closest to goal)
    double score = 0.0;
};

static inline double est_subgoal_cost(u64 v, const ForwardMITM& mitm) {
    if (v == 0 || mitm.av_has(v)) return 0.0;
    u64 pk;
    if (mitm.f1.find(v, pk)) return 1.0;
    // Exact power of 2 or perfect square discount (fixes squaring-overshoot paths like 252 = 256 - 4!)
    if (v >= 4 && (v & (v - 1)) == 0) {
        int e = __builtin_ctzll(v);
        int ops = 0;
        while (e > 1) { ops += 1 + (e & 1); e >>= 1; }
        return std::max(1.2, (double)ops * 0.85);
    }
    if (v >= 16) {
        u64 sq = isqrt_u64(v);
        if ((u128)sq * sq == (u128)v) {
            return 1.0 + 0.85 * est_subgoal_cost(sq, mitm);
        }
    }
    int bl = bit_len(v);
    if (bl <= 4) return 1.5;
    return std::max(1.8, (double)bl / 6.2);
}

// Assemble a completed backward state into valid forward topological recipes
static bool finalize_bstate(const BeamState& st, const ForwardMITM& mitm, std::vector<Recipe>& out) {
    out.clear();
    std::unordered_set<u64> built(mitm.av.begin(), mitm.av.end());
    for (u64 v : st.rem) {
        if (built.count(v)) continue;
        Recipe r1;
        if (!mitm.get_f1_recipe(v, r1)) return false;
        out.push_back(r1);
        built.insert(v);
    }
    for (int i = (int)st.rev.size() - 1; i >= 0; --i) {
        const Recipe& r = st.rev[i];
        if (built.count(r.out)) continue;
        if (!built.count(r.a) || !built.count(r.b)) return false;
        if (eval_op(r.op, r.a, r.b, mitm.lim) != r.out) return false;
        out.push_back(r);
        built.insert(r.out);
    }
    return true;
}

// Fast fallback binary/radix builder (last resort only!)
static void build_fallback_chain(
    u64 goal, u64 lim, const std::vector<u64>& starts,
    std::unordered_set<u64>& seen, std::vector<u64>& avail, std::vector<Recipe>& out
) {
    if (seen.count(goal) || goal == 0) return;
    if (!seen.count(1)) {
        u64 s0 = starts[0];
        out.push_back({OP_DIV, s0, s0, 1});
        seen.insert(1);
        avail.push_back(1);
    }
    if (goal == 1) return;
    u64 pref = 1;
    int bl = bit_len(goal);
    for (int sh = bl - 2; sh >= 0; --sh) {
        int odd = (int)((goal >> sh) & 1ULL);
        u64 tw = pref << 1;
        if (!seen.count(tw) && tw <= lim) {
            out.push_back({OP_ADD, pref, pref, tw});
            seen.insert(tw);
            avail.push_back(tw);
        }
        u64 nxt = tw | (u64)odd;
        if (odd && !seen.count(nxt) && nxt <= lim) {
            out.push_back({OP_ADD, tw, 1, nxt});
            seen.insert(nxt);
            avail.push_back(nxt);
        }
        pref = nxt;
    }
}

// Stage 01 Core: Backward Beam Search + Meet-in-the-Middle + F1 Bit-Shredder
static bool backward_beam_mitm(
    u64 goal,
    const ForwardMITM& mitm,
    int beam_k,
    int max_ops,
    std::vector<Recipe>& best_out,
    Rng* rng = nullptr,
    double jitter = 0.0
) {
    // 0) Instant exact 0..2-op MITM check!
    std::vector<Recipe> quick;
    int qcost = mitm.mitm_1_or_2(goal, quick);
    if (qcost <= 2 && qcost <= max_ops) {
        best_out = std::move(quick);
        return true;
    }

    std::vector<u64> sav = mitm.av;
    std::sort(sav.begin(), sav.end());

    std::vector<BeamState> beam;
    BeamState init;
    init.rem = {goal};
    init.score = est_subgoal_cost(goal, mitm);
    beam.push_back(std::move(init));

    int best_len = max_ops + 1;
    best_out.clear();

    int max_plies = std::min(max_ops, 9);

    for (int ply = 0; ply < max_plies && !beam.empty(); ++ply) {
        std::vector<BeamState> nxt;
        nxt.reserve(beam.size() * 28);
        std::unordered_set<u64> sig_seen;
        sig_seen.reserve(beam.size() * 40);

        for (const BeamState& st : beam) {
            int f1_need = 0;
            bool all_closed = true;
            for (u64 v : st.rem) {
                if (mitm.av_has(v)) continue;
                u64 pk;
                if (mitm.f1.find(v, pk)) ++f1_need;
                else { all_closed = false; break; }
            }
            if (all_closed) {
                int tot = (int)st.rev.size() + f1_need;
                if (tot < best_len) {
                    std::vector<Recipe> cand;
                    if (finalize_bstate(st, mitm, cand) && (int)cand.size() < best_len) {
                        best_len = (int)cand.size();
                        best_out = std::move(cand);
                    }
                }
                continue;
            }
            if ((int)st.rev.size() + 1 >= best_len) continue;

            int pick_i = -1;
            u64 u = 0;
            for (int i = 0; i < (int)st.rem.size(); ++i) {
                u64 v = st.rem[i];
                u64 pk;
                if (!mitm.av_has(v) && !mitm.f1.find(v, pk)) {
                    if (v > u) { u = v; pick_i = i; }
                }
            }
            if (pick_i < 0) continue;

            auto finalize_or_push = [&](BeamState&& ns) {
                int f1_c = 0;
                bool closed = true;
                double h = 0.0;
                for (u64 x : ns.rem) {
                    u64 pk;
                    if (mitm.av_has(x)) continue;
                    if (mitm.f1.find(x, pk)) { ++f1_c; h += 1.0; }
                    else { closed = false; h += est_subgoal_cost(x, mitm); }
                }
                if (closed) {
                    int tot = (int)ns.rev.size() + f1_c;
                    if (tot < best_len) {
                        std::vector<Recipe> cand;
                        if (finalize_bstate(ns, mitm, cand) && (int)cand.size() < best_len) {
                            best_len = (int)cand.size();
                            best_out = std::move(cand);
                        }
                    }
                    return;
                }
                if ((int)ns.rem.size() > 4) return;
                if ((int)ns.rev.size() + (int)ns.rem.size() >= best_len) return;

                std::vector<u64> sr = ns.rem;
                std::sort(sr.begin(), sr.end());
                u64 sig = (u64)ns.rev.size() * 0x9e3779b97f4a7c15ULL;
                for (u64 x : sr) sig = mix64(sig ^ mix64(x));
                if (!sig_seen.insert(sig).second) return;

                ns.score = (double)ns.rev.size() + h + (rng && jitter > 0.0 ? (rng->uniform() - 0.5) * jitter : 0.0);
                nxt.push_back(std::move(ns));
            };

            auto push_move = [&](uint8_t op, u64 a, u64 b) {
                if (a == 0 || b == 0 || a > mitm.lim || b > mitm.lim) return;
                if (eval_op(op, a, b, mitm.lim) != u) return;
                if (a == u || b == u) return;

                BeamState ns;
                ns.rev = st.rev;
                ns.rev.push_back({op, a, b, u});
                ns.rem.reserve(st.rem.size() + 1);
                for (int i = 0; i < (int)st.rem.size(); ++i) {
                    if (i != pick_i) ns.rem.push_back(st.rem[i]);
                }
                auto add_sg = [&](u64 x) {
                    if (mitm.av_has(x)) return;
                    for (u64 e : ns.rem) if (e == x) return;
                    ns.rem.push_back(x);
                };
                add_sg(a);
                add_sg(b);
                finalize_or_push(std::move(ns));
            };

            // ---- Heuristic 1: Direct 2-op MITM bridge for `u` ----
            {
                std::vector<Recipe> m2;
                if (mitm.mitm_1_or_2(u, m2) == 2) {
                    push_move(m2[1].op, m2[1].a, m2[1].b);
                }
            }

            // ---- Heuristic 2: Squaring & Overshoot-Subtract (`u = s^2 + r` or `(s+1)^2 - r`) ----
            if (u >= 16) {
                u64 sq = isqrt_u64(u);
                if ((u128)sq * sq == (u128)u) {
                    push_move(OP_MUL, sq, sq);
                } else {
                    u64 lo2 = sq * sq;
                    if (lo2 > 0 && u > lo2) push_move(OP_ADD, lo2, u - lo2);
                    u128 hi2 = (u128)(sq + 1) * (sq + 1);
                    if (hi2 <= (u128)mitm.lim) push_move(OP_SUB, (u64)hi2, (u64)hi2 - u);
                }
            }

            // ---- Heuristic 3: Exact Halving (`u/2 + u/2`) & Small Overshoot (`u +/- 1`) ----
            if ((u & 1ULL) == 0 && u >= 4) push_move(OP_ADD, u >> 1, u >> 1);
            if (u > 2 && mitm.av_has(1)) {
                push_move(OP_ADD, u - 1, 1);
                if (u < mitm.lim) push_move(OP_SUB, u + 1, 1);
            }

            // ---- Heuristic 4: Exact Balanced Factorization (C++128 Pollard-Rho!) ----
            if (u >= 12) {
                auto divs = get_balanced_divisors(u, 10);
                for (int di = 0; di < (int)divs.size() && di < 6; ++di) {
                    u64 d = divs[di];
                    push_move(OP_MUL, d, u / d);
                }
            }

            // ---- Heuristic 5: Nearest Anchor +/- Residual (`u = a +/- |u - a|`) ----
            {
                auto it = std::lower_bound(sav.begin(), sav.end(), u);
                int pos = (int)(it - sav.begin());
                for (int j = std::max(0, pos - 2); j < std::min((int)sav.size(), pos + 2); ++j) {
                    u64 a = sav[j];
                    if (a == u) continue;
                    if (u > a) {
                        u64 d = u - a;
                        if (bit_len(d) + 3 <= bit_len(u)) push_move(OP_ADD, a, d);
                    } else {
                        u64 d = a - u;
                        if (bit_len(d) + 3 <= bit_len(u)) push_move(OP_SUB, a, d);
                    }
                }
            }

            // ---- Heuristic 6: Division-with-Remainder & Overshoot against `av` (`u = q*a +/- r`) ----
            {
                struct DivCand { int drop; u64 a, q, prod, r; bool add; };
                std::vector<DivCand> dc;
                dc.reserve(24);
                int ub = bit_len(u);
                for (u64 a : sav) {
                    if (a < 2 || a >= u) continue;
                    u64 q = u / a;
                    u64 r = u % a;
                    if (r == 0) {
                        dc.push_back({ub, a, q, u, 0, true});
                    } else {
                        u64 r2 = a - r;
                        if (r <= r2) {
                            u64 pr = q * a;
                            int dr = ub - bit_len(q) - bit_len(r);
                            if (dr >= 4) dc.push_back({dr, a, q, pr, r, true});
                        } else if ((u128)(q + 1) * a <= (u128)mitm.lim) {
                            u64 pr = (q + 1) * a;
                            int dr = ub - bit_len(q + 1) - bit_len(r2);
                            if (dr >= 4) dc.push_back({dr, a, q + 1, pr, r2, false});
                        }
                    }
                }
                for (u64 a : sav) {
                    if (a >= 2 && a <= 64 && (u128)u * a <= (u128)mitm.lim) {
                        u64 pr = u * a;
                        if (mitm.av_has(pr)) push_move(OP_DIV, pr, a);
                    }
                }
                std::sort(dc.begin(), dc.end(), [](const DivCand& x, const DivCand& y) { return x.drop > y.drop; });
                for (int i = 0; i < (int)dc.size() && i < 6; ++i) {
                    if (dc[i].r == 0) push_move(OP_MUL, dc[i].q, dc[i].a);
                    else if (dc[i].add) push_move(OP_ADD, dc[i].prod, dc[i].r);
                    else push_move(OP_SUB, dc[i].prod, dc[i].r);
                }
            }

            // ---- Heuristic 7: F1 Bit-Shredding Macro-Step (`u = (q_F1 * a) +/- r` or `f1 +/- r`) ----
            // Shreds ~20-26 bits in ONE beam transition!
            if (bit_len(u) >= 18 && mitm.sorted_f1.size() >= 16) {
                std::vector<ApproxSplit> sps;
                mitm.find_best_approx_splits(u, sps, 4);
                for (const auto& sp : sps) {
                    if (sp.n_pre == 0) continue; // already covered by H5
                    BeamState ns;
                    ns.rev = st.rev;
                    if (sp.rem == 0) {
                        // Exact 2-op hit: u = q_F1 * a (or s_F1^2)!
                        for (int k = sp.n_pre - 1; k >= 0; --k) ns.rev.push_back(sp.r_pre[k]);
                    } else {
                        if (eval_op(sp.comb_op, sp.anchor, sp.rem, mitm.lim) != u) continue;
                        ns.rev.push_back({sp.comb_op, sp.anchor, sp.rem, u});
                        // Emit prefix ops in reverse order! (r_pre[0] is in F1, so skip pushing r_pre[0] or emit all!)
                        for (int k = sp.n_pre - 1; k >= 0; --k) ns.rev.push_back(sp.r_pre[k]);
                    }
                    ns.rem.reserve(st.rem.size() + 1);
                    for (int i = 0; i < (int)st.rem.size(); ++i) {
                        if (i != pick_i) ns.rem.push_back(st.rem[i]);
                    }
                    if (sp.rem > 0 && !mitm.av_has(sp.rem)) {
                        bool dup = false;
                        for (u64 e : ns.rem) if (e == sp.rem) { dup = true; break; }
                        if (!dup) ns.rem.push_back(sp.rem);
                    }
                    finalize_or_push(std::move(ns));
                }
            }
        }

        if (nxt.empty()) break;
        std::sort(nxt.begin(), nxt.end(), [](const BeamState& x, const BeamState& y) { return x.score < y.score; });
        if ((int)nxt.size() > beam_k) nxt.resize(beam_k);
        beam = std::move(nxt);
    }

    return !best_out.empty() && (int)best_out.size() <= max_ops;
}

// ============================================================================
// Recursive Bit-Shredding Synthesizer for Arbitrary 40..60-bit Targets!
// Never dumps 90-op 1-bit binary chains! Recursively splits via F1 products /
// nearest-square / balanced factoring / anchor-divmod and updates `avail` on the fly!
// ============================================================================
static bool solve_goal_smart(
    u64 goal,
    u64 lim,
    const std::vector<u64>& starts,
    std::vector<u64>& avail,
    std::unordered_set<u64>& seen,
    std::vector<Recipe>& code,
    int beam_k,
    int max_ops_budget,
    int depth,
    Rng* rng = nullptr,
    double jitter = 0.0
) {
    if (seen.count(goal)) return true;
    if (max_ops_budget <= 0 || depth > 7) return false;

    auto emit = [&](uint8_t op, u64 a, u64 b) -> u64 {
        u64 out = eval_op(op, a, b, lim);
        if (out == 0) return 0;
        if (seen.insert(out).second) {
            code.push_back({op, a, b, out});
            avail.push_back(out);
        }
        return out;
    };

    ForwardMITM mitm;
    mitm.build(avail, lim, 256);

    // 1) Try direct Backward Beam + MITM (handles <= 9 ops cleanly, including 60-bit F1 bit-shredding!)
    std::vector<Recipe> direct;
    int direct_cap = std::min(max_ops_budget, (bit_len(goal) >= 42) ? 10 : 8);
    if (backward_beam_mitm(goal, mitm, beam_k, direct_cap, direct, rng, jitter)) {
        for (const auto& r : direct) emit(r.op, r.a, r.b);
        return seen.count(goal) > 0;
    }

    // 2) Recursive Bit-Shredding Split! Pick the best move among:
    //    (A) F1-approx split `goal = anchor +/- rem` (shreds 18-26 bits in 2-3 ops!)
    //    (B) Exact square split `goal = s^2 +/- rem` (halves bit-length: 60b -> 30b + 30b!)
    //    (C) Balanced Pollard-Rho factor `goal = d * (goal/d)`
    //    (D) Anchor divmod `goal = q * a +/- r` for `a` near `isqrt(goal)`
    int gb = bit_len(goal);
    std::vector<ApproxSplit> sps;
    if (mitm.sorted_f1.size() >= 16) mitm.find_best_approx_splits(goal, sps, 3);

    // Check if an F1-approx split cuts >= 10 bits cleanly!
    if (!sps.empty() && (sps[0].rem == 0 || bit_len(sps[0].rem) + 8 <= gb)) {
        const auto& sp = sps[0];
        for (int k = 0; k < sp.n_pre; ++k) emit(sp.r_pre[k].op, sp.r_pre[k].a, sp.r_pre[k].b);
        if (sp.rem == 0) return seen.count(goal) > 0;
        if (solve_goal_smart(sp.rem, lim, starts, avail, seen, code, beam_k, max_ops_budget - sp.n_pre - 1, depth + 1, rng, jitter)) {
            if (seen.count(sp.anchor) && seen.count(sp.rem)) {
                emit(sp.comb_op, sp.anchor, sp.rem);
                if (seen.count(goal)) return true;
            }
        }
    }

    // Try Balanced Pollard-Rho Factoring (`goal = d * (goal/d)` with both factors meaningfully smaller)
    if (gb >= 16) {
        auto divs = get_balanced_divisors(goal, 6);
        if (!divs.empty()) {
            u64 d = divs[0];
            u64 q = goal / d;
            if (bit_len(d) >= 5 && bit_len(q) + 5 <= gb) {
                if (solve_goal_smart(d, lim, starts, avail, seen, code, beam_k, max_ops_budget - 2, depth + 1, rng, jitter) &&
                    solve_goal_smart(q, lim, starts, avail, seen, code, beam_k, max_ops_budget - 1, depth + 1, rng, jitter)) {
                    emit(OP_MUL, d, q);
                    if (seen.count(goal)) return true;
                }
            }
        }
    }

    // Try Exact Square Split (`goal = s^2 + r` or `(s+1)^2 - r`, halves bits: 60b -> 30b + 30b!)
    if (gb >= 14) {
        u64 sq = isqrt_u64(goal);
        u64 lo2 = sq * sq;
        u64 r_lo = goal - lo2;
        u128 hi2 = (u128)(sq + 1) * (sq + 1);
        bool use_hi = (hi2 <= (u128)lim) && ((u64)(hi2 - goal) < r_lo);
        u64 base_s = use_hi ? (sq + 1) : sq;
        u64 rem = use_hi ? (u64)(hi2 - goal) : r_lo;
        uint8_t cop = use_hi ? OP_SUB : OP_ADD;

        if (solve_goal_smart(base_s, lim, starts, avail, seen, code, beam_k, max_ops_budget - 2, depth + 1, rng, jitter)) {
            u64 s2 = emit(OP_MUL, base_s, base_s);
            if (rem == 0 && s2 == goal) return true;
            if (s2 > 0 && rem > 0) {
                if (solve_goal_smart(rem, lim, starts, avail, seen, code, beam_k, max_ops_budget - 1, depth + 1, rng, jitter)) {
                    emit(cop, s2, rem);
                    if (seen.count(goal)) return true;
                }
            }
        }
    }

    // Last resort: binary chain (guaranteed valid!)
    if (depth == 0) {
        build_fallback_chain(goal, lim, starts, seen, avail, code);
        return seen.count(goal) > 0;
    }
    return false;
}

// ============================================================================
// Stage 01: Multi-Target Complete DAG Constructor (Portfolio Trajectories)
// ============================================================================
static std::vector<Recipe> construct_full_dag_stage1(
    const Puzzle& p,
    int beam_k,
    int order_mode,
    u64 seed
) {
    Rng rng(seed);
    std::vector<u64> ts = p.needed_targets;
    std::sort(ts.begin(), ts.end());

    std::vector<Recipe> code;
    std::vector<u64> avail = p.starts;
    std::unordered_set<u64> seen(p.starts.begin(), p.starts.end());

    auto emit = [&](uint8_t op, u64 a, u64 b) -> u64 {
        u64 out = eval_op(op, a, b, p.limit);
        if (out == 0) return 0;
        if (seen.insert(out).second) {
            code.push_back({op, a, b, out});
            avail.push_back(out);
        }
        return out;
    };

    // Build shared small power spine (1, 2, 4, 8, 16, 32, ...) on selected modes
    int max_tb = ts.empty() ? 0 : bit_len(ts.back());
    if (order_mode % 3 != 2 && max_tb >= 8) {
        if (!seen.count(1)) emit(OP_DIV, p.starts[0], p.starts[0]);
        u64 v = 1;
        for (int k = 0; k < 5 && v * 2 <= p.limit; ++k) {
            v = emit(OP_ADD, v, v);
        }
        if (max_tb >= 24 && seen.count(32) && 1024ULL <= p.limit) emit(OP_MUL, 32, 32);
        if (max_tb >= 42 && seen.count(1024) && 1048576ULL <= p.limit) emit(OP_MUL, 1024, 1048576ULL > p.limit ? 32 : 1024);
    }

    // Extract exact shared divisors among targets (`gcd(T_i, T_j) >= 16`) and inject top shared hubs!
    if (order_mode % 2 == 1 && ts.size() >= 4) {
        std::unordered_map<u64, int> gcnt;
        for (size_t i = 0; i < ts.size(); ++i) {
            for (size_t j = i + 1; j < ts.size(); ++j) {
                u64 g = gcd_u64(ts[i], ts[j]);
                if (g >= 16 && g <= p.limit) gcnt[g]++;
            }
        }
        std::vector<std::pair<double, u64>> gscored;
        for (auto [g, c] : gcnt) {
            if (c >= 2) gscored.push_back({(double)c * std::pow((double)bit_len(g), 1.4), g});
        }
        std::sort(gscored.begin(), gscored.end(), [](auto& x, auto& y) { return x.first > y.first; });
        ForwardMITM mitm;
        for (int i = 0; i < (int)gscored.size() && i < 3; ++i) {
            u64 h = gscored[i].second;
            if (seen.count(h)) continue;
            mitm.build(avail, p.limit, 220);
            std::vector<Recipe> hr;
            if (backward_beam_mitm(h, mitm, beam_k, 8, hr)) {
                for (const auto& r : hr) emit(r.op, r.a, r.b);
            }
        }
    }

    std::vector<u64> rem;
    for (u64 t : ts) if (!seen.count(t)) rem.push_back(t);

    ForwardMITM mitm;
    while (!rem.empty()) {
        mitm.build(avail, p.limit, 240);

        int best_idx = -1;
        double best_sc = 1e18;
        std::vector<Recipe> best_recs;

        // First scan ALL remaining targets for cheap 0..2-op MITM hits (< 0.1 ms!)
        for (int i = 0; i < (int)rem.size(); ++i) {
            std::vector<Recipe> qr;
            int qc = mitm.mitm_1_or_2(rem[i], qr);
            if (qc <= 2) {
                double sc = (double)qc - (order_mode == 1 ? 0.08 * bit_len(rem[i]) : 0.0);
                if (sc < best_sc) { best_sc = sc; best_idx = i; best_recs = std::move(qr); }
            }
        }

        if (best_idx < 0) {
            std::vector<int> probe_idxs;
            if (order_mode == 0) {
                for (int i = 0; i < std::min((int)rem.size(), 6); ++i) probe_idxs.push_back(i);
            } else if (order_mode == 1) {
                for (int i = 0; i < std::min((int)rem.size(), 4); ++i) probe_idxs.push_back(i);
                for (int i = std::max(4, (int)rem.size() - 3); i < (int)rem.size(); ++i) probe_idxs.push_back(i);
            } else {
                std::vector<int> perm(rem.size());
                std::iota(perm.begin(), perm.end(), 0);
                for (int i = 0; i < std::min((int)rem.size(), 6); ++i) {
                    int j = rng.randint(i, (int)rem.size() - 1);
                    std::swap(perm[i], perm[j]);
                    probe_idxs.push_back(perm[i]);
                }
            }

            for (int idx : probe_idxs) {
                std::vector<Recipe> br;
                int max_op = (bit_len(rem[idx]) >= 42) ? 10 : 8;
                if (backward_beam_mitm(rem[idx], mitm, beam_k, max_op, br, &rng, 0.25)) {
                    double sc = (double)br.size() - (double)bit_len(rem[idx]) / 7.5;
                    if (sc < best_sc) { best_sc = sc; best_idx = idx; best_recs = std::move(br); }
                }
            }
        }

        if (best_idx >= 0) {
            for (const auto& r : best_recs) emit(r.op, r.a, r.b);
            if (!seen.count(rem[best_idx])) {
                solve_goal_smart(rem[best_idx], p.limit, p.starts, avail, seen, code, beam_k, 28, 0, &rng, 0.2);
            }
        } else {
            // Recursive Bit-Shredding Synthesizer on best remaining target (NEVER 90-op binary!)
            u64 tgt = (order_mode % 2 == 0) ? rem[0] : rem[rng.randint(0, std::min((int)rem.size() - 1, 4))];
            solve_goal_smart(tgt, p.limit, p.starts, avail, seen, code, beam_k, 32, 0, &rng, 0.2);
        }

        std::vector<u64> nrem;
        for (u64 t : rem) if (!seen.count(t)) nrem.push_back(t);
        rem = std::move(nrem);
    }

    return prune_recipes(p, code);
}

// ============================================================================
// Stage 02: High-Speed LNS Destroy & Rebuild + f1-Helper Compression + Triwalk SA
// ============================================================================
struct DagMetrics {
    int len = 0;
    int f1_cnt = 0;
    double f1_ratio = 0.0;
    double energy = 0.0;
    std::vector<int> refs;
    std::vector<uint8_t> is_target;
};

static DagMetrics analyze_metrics(const Puzzle& p, const std::vector<Recipe>& recs) {
    DagMetrics m;
    int n = (int)recs.size();
    m.len = n;
    m.refs.assign(n, 0);
    m.is_target.assign(n, 0);
    std::unordered_set<u64> tset(p.needed_targets.begin(), p.needed_targets.end());
    std::unordered_map<u64, int> idx_of;
    idx_of.reserve(n * 2 + 16);
    for (int i = 0; i < n; ++i) {
        idx_of[recs[i].out] = i;
        if (tset.count(recs[i].out)) m.is_target[i] = 1;
    }
    for (int i = 0; i < n; ++i) {
        auto ita = idx_of.find(recs[i].a);
        if (ita != idx_of.end()) m.refs[ita->second]++;
        if (recs[i].b != recs[i].a) {
            auto itb = idx_of.find(recs[i].b);
            if (itb != idx_of.end()) m.refs[itb->second]++;
        }
    }
    int helpers = 0;
    for (int i = 0; i < n; ++i) {
        if (!m.is_target[i]) {
            ++helpers;
            if (m.refs[i] <= 1) ++m.f1_cnt;
        }
    }
    m.f1_ratio = helpers ? ((double)m.f1_cnt / (double)helpers) : 0.0;
    m.energy = (double)n + 0.85 * m.f1_ratio;
    return m;
}

// Compute dependent closure of a set of values in `recs`
static std::unordered_set<u64> dependent_closure(const std::vector<Recipe>& recs, const std::unordered_set<u64>& seed_vals) {
    std::unordered_set<u64> cl = seed_vals;
    for (const auto& r : recs) {
        if (cl.count(r.a) || cl.count(r.b)) cl.insert(r.out);
    }
    return cl;
}

// Fast exact MITM peephole helper compression on leaf targets (and optionally internal hubs!)
static std::vector<Recipe> compress_helpers_mitm(
    const Puzzle& p,
    const std::vector<Recipe>& recs_in,
    bool include_internal = true
) {
    std::vector<Recipe> cur = recs_in;
    std::unordered_set<u64> tset(p.needed_targets.begin(), p.needed_targets.end());
    ForwardMITM mitm;

    int max_passes = include_internal ? 4 : 2;
    for (int pass = 0; pass < max_passes; ++pass) {
        bool improved = false;
        auto m = analyze_metrics(p, cur);
        int n = (int)cur.size();

        for (int i = n - 1; i >= 0; --i) {
            u64 v = cur[i].out;
            // Case A: Leaf target (refs == 0) -> prune to all other targets, test 1..2-op MITM!
            if (m.is_target[i] && m.refs[i] == 0) {
                std::vector<u64> keep_ts;
                for (u64 t : p.needed_targets) if (t != v) keep_ts.push_back(t);
                auto kept = prune_to_subset(p.starts, cur, keep_ts);
                int freed = n - (int)kept.size();
                if (freed < 2) continue;

                std::vector<u64> av = p.starts;
                for (const auto& r : kept) av.push_back(r.out);
                mitm.build(av, p.limit, 260);

                std::vector<Recipe> patch;
                int mc = mitm.mitm_1_or_2(v, patch);
                if (mc < freed) {
                    for (const auto& r : patch) kept.push_back(r);
                    auto pr = prune_recipes(p, kept);
                    if (!pr.empty() && (int)pr.size() < n) {
                        cur = std::move(pr);
                        improved = true;
                        break;
                    }
                }
            }
            // Case B: Internal node/hub (`refs >= 1`) -> in-place exclusive-ancestor shortcutting!
            else if (include_internal && m.refs[i] >= 1) {
                // Find all nodes strictly dependent on v (including v)
                auto dep = dependent_closure(cur, {v});
                // All nodes NOT in dep that are needed for (other targets + external inputs to dep\{v})
                std::vector<Recipe> pre_pool;
                pre_pool.reserve(n);
                std::unordered_set<u64> req_roots(p.needed_targets.begin(), p.needed_targets.end());
                for (u64 d : dep) req_roots.erase(d);
                for (const auto& r : cur) {
                    if (!dep.count(r.out)) {
                        pre_pool.push_back(r);
                    } else if (r.out != v) {
                        if (!dep.count(r.a)) req_roots.insert(r.a);
                        if (!dep.count(r.b)) req_roots.insert(r.b);
                    }
                }
                std::vector<u64> keep_vec(req_roots.begin(), req_roots.end());
                auto kept_pre = prune_to_subset(p.starts, pre_pool, keep_vec);
                int downstream_cnt = (int)dep.size() - 1;
                int freed = n - ((int)kept_pre.size() + downstream_cnt);
                if (freed < 2) continue;

                std::vector<u64> av = p.starts;
                for (const auto& r : kept_pre) av.push_back(r.out);
                mitm.build(av, p.limit, 256);

                std::vector<Recipe> patch;
                int mc = mitm.mitm_1_or_2(v, patch);
                if (mc < freed) {
                    std::vector<Recipe> spliced = kept_pre;
                    for (const auto& r : patch) spliced.push_back(r);
                    for (const auto& r : cur) {
                        if (dep.count(r.out) && r.out != v) spliced.push_back(r);
                    }
                    auto pr = prune_recipes(p, spliced);
                    if (!pr.empty() && (int)pr.size() < n) {
                        cur = std::move(pr);
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (!improved) break;
    }
    return cur;
}

// Rebuild a small set of missing targets from `kept` using Backward Beam + MITM + Bit-Shredder
static bool rebuild_missing_targets(
    const Puzzle& p,
    const std::vector<Recipe>& kept,
    const std::vector<u64>& missing_in,
    int beam_k,
    int max_total_ops,
    Rng& rng,
    double jitter,
    std::vector<Recipe>& out_recs
) {
    std::vector<Recipe> recs = kept;
    std::vector<u64> avail = p.starts;
    std::unordered_set<u64> seen(p.starts.begin(), p.starts.end());
    for (const auto& r : recs) {
        if (seen.insert(r.out).second) avail.push_back(r.out);
    }
    std::vector<u64> rem;
    for (u64 t : missing_in) if (!seen.count(t)) rem.push_back(t);
    if (rem.empty()) {
        out_recs = prune_recipes(p, recs);
        return !out_recs.empty();
    }

    ForwardMITM mitm;
    while (!rem.empty()) {
        if ((int)recs.size() >= max_total_ops) return false;
        mitm.build(avail, p.limit, 256);

        int best_i = -1;
        double best_sc = 1e18;
        std::vector<Recipe> best_r;

        for (int i = 0; i < (int)rem.size(); ++i) {
            std::vector<Recipe> qr;
            int qc = mitm.mitm_1_or_2(rem[i], qr);
            if (qc <= 2) {
                double sc = (double)qc + (rng.uniform() - 0.5) * jitter;
                if (sc < best_sc) { best_sc = sc; best_i = i; best_r = std::move(qr); }
            }
        }
        if (best_i < 0) {
            int budget_rem = max_total_ops - (int)recs.size();
            int cap_op = std::min(10, std::max(3, budget_rem));
            for (int i = 0; i < (int)rem.size(); ++i) {
                std::vector<Recipe> br;
                if (backward_beam_mitm(rem[i], mitm, beam_k, cap_op, br, &rng, jitter)) {
                    double sc = (double)br.size() - 0.04 * bit_len(rem[i]) + (rng.uniform() - 0.5) * jitter;
                    if (sc < best_sc) { best_sc = sc; best_i = i; best_r = std::move(br); }
                }
            }
        }
        if (best_i >= 0) {
            for (const auto& r : best_r) {
                if (!seen.count(r.out) && seen.count(r.a) && seen.count(r.b) && eval_op(r.op, r.a, r.b, p.limit) == r.out) {
                    recs.push_back(r);
                    avail.push_back(r.out);
                    seen.insert(r.out);
                }
            }
            if (!seen.count(rem[best_i])) return false;
        } else {
            // Try recursive bit-shredding solver on smallest remaining missing target!
            int budget_rem = max_total_ops - (int)recs.size();
            if (budget_rem < 4) return false;
            u64 tgt = rem[0];
            for (u64 t : rem) if (t < tgt) tgt = t;
            if (!solve_goal_smart(tgt, p.limit, p.starts, avail, seen, recs, beam_k, budget_rem, 1, &rng, jitter)) {
                return false;
            }
        }
        std::vector<u64> nrem;
        for (u64 t : rem) if (!seen.count(t)) nrem.push_back(t);
        rem = std::move(nrem);
    }

    out_recs = prune_recipes(p, recs);
    return !out_recs.empty() && (int)out_recs.size() <= max_total_ops;
}

struct SolveReport {
    int stage1_len = 0;
    int stage2_len = 0;
    int final_len = 0;
    int lns_iters = 0;
    int lns_accepts = 0;
    double sec = 0.0;
};

// Complete 3-Stage Hybrid Solver for One Puzzle
static std::vector<Instruction> solve_puzzle_3stage(
    const Puzzle& p,
    const std::vector<Instruction>* init_prog_opt,
    int beam_k,
    double lns_seconds,
    u64 seed,
    SolveReport& rep
) {
    auto t0 = std::chrono::steady_clock::now();
    std::unordered_set<u64> tset(p.needed_targets.begin(), p.needed_targets.end());

    // ---- Stage 01: Multi-Trajectory Backward Beam + MITM Portfolio ----
    std::vector<Recipe> best_recs;
    std::vector<Instruction> best_prog;

    if (init_prog_opt != nullptr && !init_prog_opt->empty() && verify_program(p, *init_prog_opt)) {
        best_prog = *init_prog_opt;
        best_recs = prune_recipes(p, replay_to_recipes(p, best_prog));
        if (!best_recs.empty()) {
            auto comp = compress_helpers_mitm(p, best_recs, true);
            if (!comp.empty() && comp.size() < best_recs.size()) {
                std::vector<Instruction> alloc;
                if (schedule_and_allocate(p, comp, alloc, 32, seed + 7) && verify_program(p, alloc) && alloc.size() < best_prog.size()) {
                    best_prog = std::move(alloc);
                    best_recs = std::move(comp);
                }
            }
        }
    }

    int n_trajs = (init_prog_opt != nullptr && !best_prog.empty()) ? 0 : 6;
    for (int tr = 0; tr < n_trajs; ++tr) {
        auto cand = construct_full_dag_stage1(p, beam_k, tr, seed + (u64)tr * 977);
        if (cand.empty()) continue;
        auto comp = compress_helpers_mitm(p, cand, true);
        if (!comp.empty()) cand = std::move(comp);
        std::vector<Instruction> alloc;
        if (schedule_and_allocate(p, cand, alloc, 24, seed + (u64)tr * 31) && verify_program(p, alloc)) {
            if (best_prog.empty() || alloc.size() < best_prog.size()) {
                best_prog = std::move(alloc);
                best_recs = std::move(cand);
            }
        }
    }
    rep.stage1_len = (int)best_prog.size();
    if (best_recs.empty() || best_prog.size() <= p.needed_targets.size()) {
        rep.stage2_len = rep.final_len = rep.stage1_len;
        rep.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return best_prog;
    }

    // ---- Stage 02: High-Speed LNS Destroy & Rebuild + f1 Compression + Triwalk Sideways SA ----
    Rng rng(seed ^ 0x517cc1b727220a95ULL);
    std::vector<Recipe> cur = best_recs;
    auto cur_m = analyze_metrics(p, cur);
    int best_len = (int)best_prog.size();
    int iters = 0, accepts = 0;

    auto t_lns0 = std::chrono::steady_clock::now();
    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lns0).count();
        if (el >= lns_seconds) break;
        ++iters;

        double cyc = std::fmod(el, std::max(0.5, lns_seconds * 0.35)) / std::max(0.5, lns_seconds * 0.35);
        double temp = 1.2 * std::pow(0.08 / 1.2, cyc);

        if ((int)cur.size() > best_len + 4) {
            cur = best_recs;
            cur_m = analyze_metrics(p, cur);
        }

        int n = (int)cur.size();
        double roll = rng.uniform();
        std::unordered_set<u64> drop_ts;

        if (roll < 0.45) {
            // Destroy 1: 1..3 f1-heavy targets (single-use helper targeting!)
            std::vector<std::pair<int, u64>> t_rank;
            for (int i = 0; i < n; ++i) {
                if (cur_m.is_target[i]) {
                    int w = 1 + (cur_m.refs[i] == 0 ? 3 : 0);
                    t_rank.push_back({w, cur[i].out});
                }
            }
            int k = rng.randint(1, std::min(3, (int)t_rank.size()));
            std::unordered_set<u64> seeds;
            for (int j = 0; j < k; ++j) {
                seeds.insert(t_rank[rng.randint(0, (int)t_rank.size() - 1)].second);
            }
            auto cl = dependent_closure(cur, seeds);
            for (u64 v : cl) if (tset.count(v)) drop_ts.insert(v);
        } else if (roll < 0.78) {
            // Destroy 2: Out-degree-1 (f1) helper OR shared internal hub kill!
            std::vector<u64> cands;
            for (int i = 0; i < n; ++i) {
                if (!cur_m.is_target[i] && cur_m.refs[i] >= 1) cands.push_back(cur[i].out);
            }
            if (!cands.empty()) {
                u64 hv = cands[rng.randint(0, (int)cands.size() - 1)];
                auto cl = dependent_closure(cur, {hv});
                for (u64 v : cl) if (tset.count(v)) drop_ts.insert(v);
            }
        } else {
            // Destroy 3: Pair of close-magnitude targets (cross-target synergy discovery!)
            std::vector<u64> st = p.needed_targets;
            std::sort(st.begin(), st.end());
            if (st.size() >= 2) {
                int idx = rng.randint(0, (int)st.size() - 2);
                auto cl = dependent_closure(cur, {st[idx], st[idx + 1]});
                for (u64 v : cl) if (tset.count(v)) drop_ts.insert(v);
            }
        }

        if (drop_ts.empty() || (int)drop_ts.size() > std::min(8, (int)p.needed_targets.size())) continue;

        std::vector<u64> keep_ts, miss_ts;
        for (u64 t : p.needed_targets) {
            if (drop_ts.count(t)) miss_ts.push_back(t);
            else keep_ts.push_back(t);
        }
        auto kept = prune_to_subset(p.starts, cur, keep_ts);
        std::vector<Recipe> prop;
        int max_ops = (int)cur.size() + 2;
        if (!rebuild_missing_targets(p, kept, miss_ts, std::max(3, beam_k - 1), max_ops, rng, 0.35, prop)) {
            continue;
        }
        if ((int)prop.size() < best_len) {
            prop = compress_helpers_mitm(p, prop, true);
        } else if ((int)prop.size() <= (int)cur.size()) {
            prop = compress_helpers_mitm(p, prop, (iters % 25 == 0));
        }
        auto prop_m = analyze_metrics(p, prop);
        double dE = prop_m.energy - cur_m.energy;

        // Triwalk Sideways Annealing: accept strictly better OR sideways (delta_len == 0) OR uphill!
        bool acc = false;
        if (dE < -1e-6) acc = true;
        else if (prop_m.len == cur_m.len && prop_m.f1_cnt <= cur_m.f1_cnt) acc = true; // Triwalk sideways!
        else if (dE > 0.0 && rng.uniform() < std::exp(-dE / std::max(0.05, temp))) acc = true;

        if (!acc) continue;

        // Stage 03 check whenever new best is found!
        if (prop_m.len < best_len) {
            std::vector<Instruction> alloc;
            if (schedule_and_allocate(p, prop, alloc, 40, seed + (u64)iters * 13) && verify_program(p, alloc)) {
                if ((int)alloc.size() < best_len) {
                    best_len = (int)alloc.size();
                    best_prog = std::move(alloc);
                    best_recs = prop;
                    cur = std::move(prop);
                    cur_m = prop_m;
                    ++accepts;
                    continue;
                }
            } else {
                continue; // couldn't fit in 48 regs
            }
        }
        cur = std::move(prop);
        cur_m = prop_m;
        ++accepts;
    }

    rep.stage2_len = best_len;
    rep.final_len = (int)best_prog.size();
    rep.lns_iters = iters;
    rep.lns_accepts = accepts;
    rep.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return best_prog;
}

// ============================================================================
// CSV I/O (Reads data/puzzles.csv & optional init CSV, writes official CSV)
// ============================================================================
static std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> out;
    u64 cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (u64)(c - '0');
            in_num = true;
        } else if (in_num) {
            out.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) out.push_back(cur);
    return out;
}

static std::vector<std::string> split_csv_row(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\r') continue;
        if (c == '"') {
            if (in_q && i + 1 < line.size() && line[i + 1] == '"') { cur.push_back('"'); ++i; }
            else in_q = !in_q;
        } else if (c == ',' && !in_q) {
            cols.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    cols.push_back(cur);
    return cols;
}

static std::vector<Puzzle> read_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    std::vector<Puzzle> out;
    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (cols.size() < 5) continue;
        Puzzle p;
        p.id = cols[0];
        p.starts = parse_u64_list(cols[1]);
        p.targets = parse_u64_list(cols[2]);
        p.limit = std::stoull(cols[3]);
        p.registers = std::stoi(cols[4]);
        std::unordered_set<u64> sset(p.starts.begin(), p.starts.end());
        std::unordered_set<u64> tseen;
        for (u64 t : p.targets) {
            if (!sset.count(t) && tseen.insert(t).second) p.needed_targets.push_back(t);
        }
        out.push_back(std::move(p));
    }
    return out;
}

static std::vector<Instruction> parse_program_json(const std::string& s) {
    std::vector<Instruction> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] == '"' && i + 2 < n && s[i + 2] == '"') {
            char opc = s[i + 1];
            if (opc == '+' || opc == '-' || opc == '*' || opc == '/') {
                uint8_t op = char_op(opc);
                i += 3;
                int nums[3] = {0, 0, 0};
                int ni = 0;
                while (i < n && ni < 3) {
                    if (s[i] >= '0' && s[i] <= '9') {
                        int v = 0;
                        while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
                        nums[ni++] = v;
                    } else ++i;
                }
                if (ni == 3) out.push_back({op, (uint8_t)nums[0], (uint8_t)nums[1], (uint8_t)nums[2]});
                continue;
            }
        }
        ++i;
    }
    return out;
}

static std::unordered_map<std::string, std::vector<Instruction>> read_programs_csv(const std::string& path) {
    std::unordered_map<std::string, std::vector<Instruction>> mp;
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_row(line);
        if (cols.size() >= 2) mp[cols[0]] = parse_program_json(cols[1]);
    }
    return mp;
}

static std::string serialize_program_json(const std::vector<Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 4);
    s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) s.push_back(',');
        s += "[\"";
        s.push_back(op_char(prog[i].op));
        s += "\",";
        s += std::to_string((int)prog[i].ra);
        s.push_back(',');
        s += std::to_string((int)prog[i].rb);
        s.push_back(',');
        s += std::to_string((int)prog[i].dst);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

static std::string csv_escape_field(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 32);
    out.push_back('"');
    for (char c : raw) {
        if (c == '"') out += "\"\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

