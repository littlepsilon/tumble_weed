#pragma once

#include "optimizer_core.hpp"
#include "factor_synth.hpp"
#include "optimizer_profile.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace tumbleweed {

// Fast 1-cycle trailing-zero & magnitude pre-filter before 64-bit integer division.
// Exact semantic equivalent of (b > 0 && a % b == 0) for all positive u64 a >= 1.
inline bool fast_divides(u64 a, u64 b) {
    if (b == 0 || a < b) return false;
#if defined(__GNUC__) || defined(__clang__)
    if (__builtin_ctzll(a) < __builtin_ctzll(b)) return false;
#endif
    return (a % b) == 0;
}

inline uint64_t mix_hash_u64(u64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// SwissTable-style 16-way SIMD open-addressing hash map (SSE2/AVX2 accelerated, scalar fallback).
struct OneOpRecipe {
    Op op;
    u64 a;
    u64 b;
};

class SimdFrontierMap {
public:
    static constexpr uint8_t kEmpty = 0x80;

    explicit SimdFrontierMap(size_t pow2_cap = 65536)
        : cap_(pow2_cap < 16 ? 16 : pow2_cap),
          mask_(cap_ - 1),
          ctrl_(cap_ + 16, kEmpty),
          keys_(cap_, 0),
          vals_(cap_) {}

    void clear() {
        std::memset(ctrl_.data(), kEmpty, cap_ + 16);
        size_ = 0;
    }

    size_t size() const { return size_; }

    bool insert(u64 k, const OneOpRecipe& v) {
        if (size_ * 10 >= cap_ * 7) return false;
        const uint64_t h = mix_hash_u64(k);
        size_t pos = static_cast<size_t>(h) & mask_;
        const uint8_t tag = static_cast<uint8_t>((h >> 57) & 0x7F);
#if defined(__SSE2__)
        const __m128i match_tag = _mm_set1_epi8(static_cast<char>(tag));
        for (;;) {
            const __m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_.data() + pos));
            uint32_t eq_mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, match_tag)));
            while (eq_mask) {
                const int bit = __builtin_ctz(eq_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                if (keys_[idx] == k) return false;
                eq_mask &= (eq_mask - 1);
            }
            const uint32_t empty_mask = static_cast<uint32_t>(_mm_movemask_epi8(ctrl));
            if (empty_mask) {
                const int bit = __builtin_ctz(empty_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                ctrl_[idx] = tag;
                if (idx < 16) ctrl_[cap_ + idx] = tag;
                keys_[idx] = k;
                vals_[idx] = v;
                ++size_;
                return true;
            }
            pos = (pos + 16) & mask_;
        }
#else
        for (;;) {
            const uint8_t c = ctrl_[pos];
            if (c == kEmpty) {
                ctrl_[pos] = tag;
                keys_[pos] = k;
                vals_[pos] = v;
                ++size_;
                return true;
            }
            if (c == tag && keys_[pos] == k) return false;
            pos = (pos + 1) & mask_;
        }
#endif
    }

    const OneOpRecipe* find(u64 k) const {
        const uint64_t h = mix_hash_u64(k);
        size_t pos = static_cast<size_t>(h) & mask_;
        const uint8_t tag = static_cast<uint8_t>((h >> 57) & 0x7F);
#if defined(__SSE2__)
        const __m128i match_tag = _mm_set1_epi8(static_cast<char>(tag));
        for (;;) {
            const __m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_.data() + pos));
            uint32_t eq_mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, match_tag)));
            while (eq_mask) {
                const int bit = __builtin_ctz(eq_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                if (keys_[idx] == k) return &vals_[idx];
                eq_mask &= (eq_mask - 1);
            }
            if (_mm_movemask_epi8(ctrl) != 0) return nullptr;
            pos = (pos + 16) & mask_;
        }
#else
        for (;;) {
            const uint8_t c = ctrl_[pos];
            if (c == kEmpty) return nullptr;
            if (c == tag && keys_[pos] == k) return &vals_[pos];
            pos = (pos + 1) & mask_;
        }
#endif
    }

private:
    size_t cap_;
    size_t mask_;
    std::vector<uint8_t> ctrl_;
    std::vector<u64> keys_;
    std::vector<OneOpRecipe> vals_;
    size_t size_ = 0;
};

// L1-cache-resident SwissTable 16-way SIMD hash set for fast avail membership checks.
class SimdValueSet {
public:
    static constexpr uint8_t kEmpty = 0x80;

    explicit SimdValueSet(size_t expected_items = 256) {
        size_t c = 64;
        while (c * 7 < expected_items * 10) c <<= 1;
        cap_ = c;
        mask_ = c - 1;
        ctrl_.assign(cap_ + 16, kEmpty);
        keys_.assign(cap_, 0);
    }

    explicit SimdValueSet(const std::vector<u64>& vals)
        : SimdValueSet(vals.size() + 16) {
        for (u64 v : vals) insert(v);
    }

    void reset(const std::vector<u64>& vals) {
        const size_t need = vals.size() + 16;
        if (cap_ * 7 < need * 10) {
            size_t c = 64;
            while (c * 7 < need * 10) c <<= 1;
            cap_ = c;
            mask_ = c - 1;
            ctrl_.assign(cap_ + 16, kEmpty);
            keys_.assign(cap_, 0);
        } else {
            std::memset(ctrl_.data(), kEmpty, cap_ + 16);
        }
        for (u64 v : vals) insert(v);
    }

    bool insert(u64 k) {
        const uint64_t h = mix_hash_u64(k);
        size_t pos = static_cast<size_t>(h) & mask_;
        const uint8_t tag = static_cast<uint8_t>((h >> 57) & 0x7F);
#if defined(__SSE2__)
        const __m128i match_tag = _mm_set1_epi8(static_cast<char>(tag));
        for (;;) {
            const __m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_.data() + pos));
            uint32_t eq_mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, match_tag)));
            while (eq_mask) {
                const int bit = __builtin_ctz(eq_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                if (keys_[idx] == k) return false;
                eq_mask &= (eq_mask - 1);
            }
            const uint32_t empty_mask = static_cast<uint32_t>(_mm_movemask_epi8(ctrl));
            if (empty_mask) {
                const int bit = __builtin_ctz(empty_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                ctrl_[idx] = tag;
                if (idx < 16) ctrl_[cap_ + idx] = tag;
                keys_[idx] = k;
                return true;
            }
            pos = (pos + 16) & mask_;
        }
#else
        for (;;) {
            const uint8_t c = ctrl_[pos];
            if (c == kEmpty) {
                ctrl_[pos] = tag;
                keys_[pos] = k;
                return true;
            }
            if (c == tag && keys_[pos] == k) return false;
            pos = (pos + 1) & mask_;
        }
#endif
    }

    bool contains(u64 k) const {
        const uint64_t h = mix_hash_u64(k);
        size_t pos = static_cast<size_t>(h) & mask_;
        const uint8_t tag = static_cast<uint8_t>((h >> 57) & 0x7F);
#if defined(__SSE2__)
        const __m128i match_tag = _mm_set1_epi8(static_cast<char>(tag));
        for (;;) {
            const __m128i ctrl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctrl_.data() + pos));
            uint32_t eq_mask = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(ctrl, match_tag)));
            while (eq_mask) {
                const int bit = __builtin_ctz(eq_mask);
                const size_t idx = (pos + static_cast<size_t>(bit)) & mask_;
                if (keys_[idx] == k) return true;
                eq_mask &= (eq_mask - 1);
            }
            if (_mm_movemask_epi8(ctrl) != 0) return false;
            pos = (pos + 16) & mask_;
        }
#else
        for (;;) {
            const uint8_t c = ctrl_[pos];
            if (c == kEmpty) return false;
            if (c == tag && keys_[pos] == k) return true;
            pos = (pos + 1) & mask_;
        }
#endif
    }

private:
    size_t cap_;
    size_t mask_;
    std::vector<uint8_t> ctrl_;
    std::vector<u64> keys_;
};

// Reusable per-worker scratchpad eliminating repeated heap allocations in hot loops.
struct FrontierScratchpad {
    SimdFrontierMap f1;
    SimdFrontierMap f2;
    SimdValueSet avail_fast;
    std::vector<u64> core;
    std::vector<u64> small_core;
    std::vector<u64> f1_vals;

    FrontierScratchpad() : f1(65536), f2(131072), avail_fast(512) {
        core.reserve(256);
        small_core.reserve(64);
        f1_vals.reserve(512);
    }
};

inline FrontierScratchpad& thread_scratchpad() {
    thread_local FrontierScratchpad pad;
    return pad;
}

struct AlnsConfig {
    int iterations = 1600;
    int max_destroy_k = 5;
    double temp_start = 1.6;
    double temp_end = 0.08;
    int reheat_patience = 260;
    uint64_t seed = 42;
    double time_budget_sec = 0.0; // 0.0 = unlimited
    ScalingParams scaling;
};

namespace alns_detail {

// Prune a Value-DAG so only ancestors of `keep_targets` survive.
inline std::vector<DagNode> prune_dag_to_subset(
    const Puzzle& puz,
    const std::vector<DagNode>& dag,
    const std::unordered_set<u64>& keep_targets) {
    std::unordered_set<u64> needed = keep_targets;
    std::vector<uint8_t> keep(dag.size(), 0);
    for (int i = static_cast<int>(dag.size()) - 1; i >= 0; --i) {
        if (needed.count(dag[i].out)) {
            keep[i] = 1;
            needed.insert(dag[i].va);
            needed.insert(dag[i].vb);
        }
    }
    std::vector<DagNode> out;
    out.reserve(dag.size());
    std::unordered_set<u64> avail(puz.starts.begin(), puz.starts.end());
    for (size_t i = 0; i < dag.size(); ++i) {
        if (!keep[i]) continue;
        if (avail.count(dag[i].out)) continue;
        if (!avail.count(dag[i].va) || !avail.count(dag[i].vb)) continue;
        out.push_back(dag[i]);
        avail.insert(dag[i].out);
    }
    return out;
}

// Compute exclusive marginal ops freed if each individual target is removed.
inline std::vector<int> compute_target_marginal_costs(
    const Puzzle& /*puz*/,
    const std::vector<DagNode>& dag,
    const std::vector<u64>& targets) {
    std::vector<int> costs(targets.size(), 1);
    std::unordered_map<u64, int> def_idx;
    def_idx.reserve(dag.size() * 2 + 8);
    for (int i = 0; i < static_cast<int>(dag.size()); ++i) {
        def_idx[dag[i].out] = i;
    }
    // Count how many targets depend on each instruction i
    std::vector<int> dep_cnt(dag.size(), 0);
    std::vector<int> owner(dag.size(), -1);
    std::vector<uint8_t> vis(dag.size(), 0);
    std::vector<int> stack;
    for (int ti = 0; ti < static_cast<int>(targets.size()); ++ti) {
        auto it = def_idx.find(targets[ti]);
        if (it == def_idx.end()) continue;
        stack.clear();
        stack.push_back(it->second);
        std::vector<int> touched;
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            if (vis[u]) continue;
            vis[u] = 1;
            touched.push_back(u);
            auto ita = def_idx.find(dag[u].va);
            if (ita != def_idx.end() && !vis[ita->second]) stack.push_back(ita->second);
            auto itb = def_idx.find(dag[u].vb);
            if (itb != def_idx.end() && !vis[itb->second]) stack.push_back(itb->second);
        }
        for (int u : touched) {
            vis[u] = 0;
            dep_cnt[u]++;
            owner[u] = ti;
        }
    }
    for (size_t i = 0; i < dag.size(); ++i) {
        if (dep_cnt[i] == 1 && owner[i] >= 0) {
            costs[owner[i]]++;
        }
    }
    return costs;
}

// Build 1-op forward frontier F1 from a curated subset of `avail` (capped for O(0.2ms) speed).
inline void build_one_op_frontier(
    const Puzzle& puz,
    const std::vector<u64>& avail,
    const std::unordered_set<u64>& avail_set,
    SimdFrontierMap& f1,
    std::mt19937_64& rng,
    int core_cap = 135) {
    f1.clear();
    auto& pad = thread_scratchpad();
    auto& core = pad.core;
    core.clear();
    const size_t u_cap = static_cast<size_t>(std::max(16, core_cap));
    if (avail.size() <= u_cap) {
        core.assign(avail.begin(), avail.end());
    } else {
        core.reserve(u_cap);
        std::unordered_set<u64> picked;
        auto add_v = [&](u64 v) {
            if (picked.insert(v).second) core.push_back(v);
        };
        for (u64 s : puz.starts) add_v(s);
        for (u64 v : avail) {
            if (v <= 4096 && core.size() < 75) add_v(v);
        }
        std::vector<u64> rest;
        for (u64 v : avail) if (!picked.count(v)) rest.push_back(v);
        std::shuffle(rest.begin(), rest.end(), rng);
        for (u64 v : rest) {
            if (core.size() >= u_cap) break;
            add_v(v);
        }
    }

    (void)avail_set;
    auto& avail_fast = pad.avail_fast;
    avail_fast.reset(avail);
    const size_t n = core.size();
    for (size_t i = 0; i < n; ++i) {
        const u64 a = core[i];
        for (size_t j = i; j < n; ++j) {
            const u64 b = core[j];
            // Add
            if (a <= puz.limit - b) {
                const u64 v = a + b;
                if (!avail_fast.contains(v)) f1.insert(v, {Op::Add, a, b});
            }
            // Sub
            if (a != b) {
                const u64 hi = a > b ? a : b;
                const u64 lo = a > b ? b : a;
                const u64 v = hi - lo;
                if (!avail_fast.contains(v)) f1.insert(v, {Op::Sub, hi, lo});
            }
            // Mul
            const u128 prod = static_cast<u128>(a) * b;
            if (prod <= puz.limit) {
                const u64 v = static_cast<u64>(prod);
                if (!avail_fast.contains(v)) f1.insert(v, {Op::Mul, a, b});
            }
            // Div (ctz + magnitude pre-filtered)
            if (fast_divides(a, b)) {
                const u64 v = a / b;
                if (v >= 1 && !avail_fast.contains(v)) f1.insert(v, {Op::Div, a, b});
            }
            if (a != b && fast_divides(b, a)) {
                const u64 v = b / a;
                if (v >= 1 && !avail_fast.contains(v)) f1.insert(v, {Op::Div, b, a});
            }
        }
    }
}

// Incrementally add 1-op combinations involving a newly created value `x` into `f1`.
inline void extend_one_op_frontier(
    const Puzzle& puz,
    u64 x,
    const std::vector<u64>& avail,
    const std::unordered_set<u64>& avail_set,
    SimdFrontierMap& f1) {
    (void)avail_set;
    auto& avail_fast = thread_scratchpad().avail_fast;
    avail_fast.reset(avail);
    size_t step = avail.size() > 160 ? 2 : 1;
    for (size_t i = 0; i < avail.size(); i += step) {
        const u64 b = avail[i];
        if (x <= puz.limit - b) {
            const u64 v = x + b;
            if (!avail_fast.contains(v)) f1.insert(v, {Op::Add, x, b});
        }
        if (x != b) {
            const u64 hi = x > b ? x : b;
            const u64 lo = x > b ? b : x;
            const u64 v = hi - lo;
            if (!avail_fast.contains(v)) f1.insert(v, {Op::Sub, hi, lo});
        }
        const u128 prod = static_cast<u128>(x) * b;
        if (prod <= puz.limit) {
            const u64 v = static_cast<u64>(prod);
            if (!avail_fast.contains(v)) f1.insert(v, {Op::Mul, x, b});
        }
        if (fast_divides(x, b)) {
            const u64 v = x / b;
            if (v >= 1 && !avail_fast.contains(v)) f1.insert(v, {Op::Div, x, b});
        }
        if (fast_divides(b, x)) {
            const u64 v = b / x;
            if (v >= 1 && !avail_fast.contains(v)) f1.insert(v, {Op::Div, b, x});
        }
    }
}

// Curated 2-step forward frontier F2: stores {op2, a2, b2} where one operand is in F1_core
// and the other is in `avail_core` (enabling exact 3..5 op bridges in O(1) hash lookup!).
inline void build_two_op_frontier(
    const Puzzle& puz,
    const std::vector<u64>& avail,
    const std::unordered_set<u64>& avail_set,
    const SimdFrontierMap& f1,
    SimdFrontierMap& f2,
    std::mt19937_64& rng,
    int small_core_cap = 28,
    int f1_vals_cap = 260) {
    f2.clear();
    auto& pad = thread_scratchpad();
    const size_t sc_cap = static_cast<size_t>(std::max(8, small_core_cap));
    const size_t fv_cap = static_cast<size_t>(std::max(32, f1_vals_cap));
    auto& small_core = pad.small_core;
    small_core.clear();
    small_core.reserve(sc_cap);
    std::unordered_set<u64> seen;
    auto push_core = [&](u64 v) {
        if (seen.insert(v).second) small_core.push_back(v);
    };
    for (u64 s : puz.starts) push_core(s);
    for (u64 v : avail) {
        if (v <= 512 && small_core.size() < 22) push_core(v);
    }
    for (u64 v : avail) {
        if (v <= 10000 && small_core.size() < sc_cap) push_core(v);
    }

    // Generate ~350 curated F1 values (guaranteed present in f1)
    auto& f1_vals = pad.f1_vals;
    f1_vals.clear();
    std::unordered_set<u64> f1_seen;
    auto add_f1_val = [&](u64 v) {
        if (v >= 1 && v <= puz.limit && !avail_set.count(v) && f1.find(v) != nullptr) {
            if (f1_seen.insert(v).second) f1_vals.push_back(v);
        }
    };
    for (size_t i = 0; i < small_core.size() && f1_vals.size() < 360; ++i) {
        u64 a = small_core[i];
        for (size_t j = i; j < small_core.size() && f1_vals.size() < 360; ++j) {
            u64 b = small_core[j];
            if (a <= puz.limit - b) add_f1_val(a + b);
            if (a != b) add_f1_val(a > b ? a - b : b - a);
            u128 prod = static_cast<u128>(a) * b;
            if (prod <= puz.limit) add_f1_val(static_cast<u64>(prod));
            if (b > 0 && a % b == 0) add_f1_val(a / b);
            if (a != b && a > 0 && b % a == 0) add_f1_val(b / a);
        }
    }
    if (f1_vals.size() > fv_cap) {
        std::shuffle(f1_vals.begin(), f1_vals.end(), rng);
        f1_vals.resize(fv_cap);
    }

    // Expand F1_vals x small_core -> F2 (up to ~35,000 exact 2-step values!)
    auto& avail_fast = pad.avail_fast;
    avail_fast.reset(avail);
    for (const u64 m : f1_vals) {
        for (const u64 c : small_core) {
            if (m <= puz.limit - c) {
                const u64 v = m + c;
                if (!avail_fast.contains(v) && !f1.find(v)) f2.insert(v, {Op::Add, m, c});
            }
            if (m != c) {
                const u64 hi = m > c ? m : c;
                const u64 lo = m > c ? c : m;
                const u64 v = hi - lo;
                if (!avail_fast.contains(v) && !f1.find(v)) f2.insert(v, {Op::Sub, hi, lo});
            }
            const u128 prod = static_cast<u128>(m) * c;
            if (prod <= puz.limit) {
                const u64 v = static_cast<u64>(prod);
                if (!avail_fast.contains(v) && !f1.find(v)) f2.insert(v, {Op::Mul, m, c});
            }
            if (fast_divides(m, c)) {
                const u64 v = m / c;
                if (v >= 1 && !avail_fast.contains(v) && !f1.find(v)) f2.insert(v, {Op::Div, m, c});
            }
            if (fast_divides(c, m)) {
                const u64 v = c / m;
                if (v >= 1 && !avail_fast.contains(v) && !f1.find(v)) f2.insert(v, {Op::Div, c, m});
            }
        }
    }
}

// Helper to emit a 2-step F2 value into a BridgePlan step list
inline bool append_two_op_recipe(
    u64 v,
    const SimdFrontierMap& f1,
    const SimdFrontierMap& f2,
    const std::unordered_set<u64>& avail_set,
    std::vector<DagNode>& out) {
    const OneOpRecipe* s2 = f2.find(v);
    if (!s2) return false;
    if (!avail_set.count(s2->a)) {
        const OneOpRecipe* s1 = f1.find(s2->a);
        if (!s1) return false;
        out.push_back({s1->op, s1->a, s1->b, s2->a});
    }
    if (!avail_set.count(s2->b) && s2->b != s2->a) {
        const OneOpRecipe* s1 = f1.find(s2->b);
        if (!s1) return false;
        out.push_back({s1->op, s1->a, s1->b, s2->b});
    }
    out.push_back({s2->op, s2->a, s2->b, v});
    return true;
}

struct BridgePlan {
    std::vector<DagNode> steps;
};

// Bidirectional 1..4 Op Hash-Bridge Search between `avail` (+ F1) and a single target `t`.
inline std::optional<BridgePlan> find_bidirectional_hash_bridge(
    const Puzzle& puz,
    u64 t,
    const std::vector<u64>& avail,
    const std::unordered_set<u64>& avail_set,
    const SimdFrontierMap& f1,
    std::mt19937_64& rng,
    const SimdFrontierMap* f2 = nullptr) {
    if (avail_set.count(t)) return BridgePlan{{}};

    // 1) Exact 1-op bridge (avail x avail -> t)
    if (const OneOpRecipe* s1 = f1.find(t)) {
        return BridgePlan{{{s1->op, s1->a, s1->b, t}}};
    }
    for (u64 a : avail) {
        if (t > a && avail_set.count(t - a)) return BridgePlan{{{Op::Add, a, t - a, t}}};
        if (a > t && avail_set.count(a - t)) return BridgePlan{{{Op::Sub, a, a - t, t}}};
        if (a > 0 && t % a == 0 && avail_set.count(t / a)) return BridgePlan{{{Op::Mul, a, t / a, t}}};
        if (t > 0 && a % t == 0 && avail_set.count(a / t)) return BridgePlan{{{Op::Div, a, a / t, t}}};
    }

    // 2a) Direct 2-op hit in F2!
    if (f2 && f2->find(t)) {
        std::vector<DagNode> st;
        if (append_two_op_recipe(t, f1, *f2, avail_set, st)) return BridgePlan{std::move(st)};
    }

    // 2) Exact 2-op bridge: B1(t) intersect F1 (and 3-op bridge: B1(t) intersect F2)
    std::vector<BridgePlan> hits2;
    std::vector<BridgePlan> hits3_f2;
    struct B1Node {
        u64 m;
        Op op;
        u64 a;
        bool m_is_lhs; // true: m op a = t, false: a op m = t
    };
    std::vector<B1Node> b1_promising;
    b1_promising.reserve(256);

    auto check_b1 = [&](u64 m, Op op, u64 a, bool m_lhs, bool keep_for_b2) {
        if (m == 0 || m > puz.limit || m == t) return;
        if (const OneOpRecipe* s = f1.find(m)) {
            DagNode st2 = m_lhs ? DagNode{op, m, a, t} : DagNode{op, a, m, t};
            hits2.push_back({{{s->op, s->a, s->b, m}, st2}});
        } else {
            if (f2 && hits3_f2.size() < 4 && f2->find(m)) {
                std::vector<DagNode> st;
                if (append_two_op_recipe(m, f1, *f2, avail_set, st)) {
                    st.push_back(m_lhs ? DagNode{op, m, a, t} : DagNode{op, a, m, t});
                    hits3_f2.push_back({std::move(st)});
                }
            }
            if (keep_for_b2 && b1_promising.size() < 220) {
                b1_promising.push_back({m, op, a, m_lhs});
            }
        }
    };

    for (u64 a : avail) {
        if (a == 0) continue;
        bool close_add = (a <= 20000ULL) || (t > a && (t - a) <= std::max<u64>(50000ULL, t / 64));
        if (t > a) check_b1(t - a, Op::Add, a, true, close_add);
        if (t <= puz.limit - a) {
            bool close_sub = (a <= 20000ULL) || (a <= t / 64);
            check_b1(t + a, Op::Sub, a, true, close_sub);
        }
        if (a > t) {
            bool close_rsub = (a - t) <= std::max<u64>(50000ULL, t / 64);
            check_b1(a - t, Op::Sub, a, false, close_rsub);
        }
        if (a > 1 && t % a == 0) {
            check_b1(t / a, Op::Mul, a, true, true);
        }
        if (a > 1 && static_cast<u128>(t) * a <= puz.limit) {
            check_b1(t * a, Op::Div, a, true, a <= 64);
        }
        if (t > 0 && a > t && a % t == 0) {
            check_b1(a / t, Op::Div, a, false, true);
        }
        if (hits2.size() >= 6) break;
    }
    if (!hits2.empty()) {
        return hits2[rng() % hits2.size()];
    }

    // 3) Exact 3-op bridge: (a) B2(t) intersect F1, and (b) near-multiple a*q +/- r with 1 F1 lookup
    std::vector<BridgePlan> hits3;
    std::vector<BridgePlan> hits4;

    // 3a) Near-multiple & distributive pre-shift 3-op and 4-op bridges directly against `avail` + `F1`
    for (u64 a : avail) {
        if (a < 2 || a > puz.limit) continue;
        if (t < a / 2) continue;
        u64 q0 = t / a;
        for (u64 q : {q0, q0 + 1}) {
            if (q < 2 || q > 2000000ULL) continue;
            u128 aq128 = static_cast<u128>(a) * q;
            if (aq128 == 0 || aq128 > puz.limit) continue;
            u64 aq = static_cast<u64>(aq128);
            if (aq == t) continue;
            u64 r = (t > aq) ? (t - aq) : (aq - t);
            Op rop = (t > aq) ? Op::Add : Op::Sub;
            bool q_in = avail_set.count(q) > 0;
            bool r_in = avail_set.count(r) > 0;
            const OneOpRecipe* fq = q_in ? nullptr : f1.find(q);
            const OneOpRecipe* fr = r_in ? nullptr : f1.find(r);

            if (q_in && r_in) {
                // 2-op bridge!
                return BridgePlan{{{Op::Mul, a, q, aq}, {rop, aq, r, t}}};
            } else if (q_in && fr) {
                hits3.push_back({{{fr->op, fr->a, fr->b, r}, {Op::Mul, a, q, aq}, {rop, aq, r, t}}});
            } else if (r_in && fq) {
                hits3.push_back({{{fq->op, fq->a, fq->b, q}, {Op::Mul, a, q, aq}, {rop, aq, r, t}}});
            } else if (fq && fr && hits4.size() < 6) {
                hits4.push_back({{{fq->op, fq->a, fq->b, q}, {fr->op, fr->a, fr->b, r}, {Op::Mul, a, q, aq}, {rop, aq, r, t}}});
            }

            // Distributive Pre-Shift: t = (a +/- k) * q +/- r'
            if (r >= q && q >= 2 && hits3.size() < 6) {
                u64 k = (r + q / 2) / q;
                if (k >= 1 && k <= 20000ULL) {
                    bool add_k = (t > aq);
                    if ((add_k && a <= puz.limit - k) || (!add_k && a > k)) {
                        u64 ap = add_k ? (a + k) : (a - k);
                        u128 apq128 = static_cast<u128>(ap) * q;
                        if (apq128 >= 1 && apq128 <= puz.limit) {
                            u64 apq = static_cast<u64>(apq128);
                            if (apq == t) {
                                bool k_in = avail_set.count(k) > 0;
                                const OneOpRecipe* fk = k_in ? nullptr : f1.find(k);
                                if (k_in && q_in) {
                                    return BridgePlan{{{add_k ? Op::Add : Op::Sub, a, k, ap}, {Op::Mul, ap, q, t}}};
                                } else if (k_in && fq) {
                                    hits3.push_back({{{fq->op, fq->a, fq->b, q}, {add_k ? Op::Add : Op::Sub, a, k, ap}, {Op::Mul, ap, q, t}}});
                                } else if (fk && q_in) {
                                    hits3.push_back({{{fk->op, fk->a, fk->b, k}, {add_k ? Op::Add : Op::Sub, a, k, ap}, {Op::Mul, ap, q, t}}});
                                }
                            } else {
                                u64 rp = (t > apq) ? (t - apq) : (apq - t);
                                Op rpop = (t > apq) ? Op::Add : Op::Sub;
                                bool k_in = avail_set.count(k) > 0;
                                bool rp_in = avail_set.count(rp) > 0;
                                const OneOpRecipe* fk = k_in ? nullptr : f1.find(k);
                                const OneOpRecipe* frp = rp_in ? nullptr : f1.find(rp);
                                int miss = (!k_in) + (!q_in) + (!rp_in);
                                if (miss == 0) {
                                    hits3.push_back({{{add_k ? Op::Add : Op::Sub, a, k, ap}, {Op::Mul, ap, q, apq}, {rpop, apq, rp, t}}});
                                } else if (miss == 1 && hits4.size() < 6) {
                                    std::vector<DagNode> st;
                                    if (!k_in && fk) st.push_back({fk->op, fk->a, fk->b, k});
                                    else if (!q_in && fq) st.push_back({fq->op, fq->a, fq->b, q});
                                    else if (!rp_in && frp) st.push_back({frp->op, frp->a, frp->b, rp});
                                    if (!st.empty()) {
                                        st.push_back({add_k ? Op::Add : Op::Sub, a, k, ap});
                                        st.push_back({Op::Mul, ap, q, apq});
                                        st.push_back({rpop, apq, rp, t});
                                        hits4.push_back({std::move(st)});
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (hits3.size() >= 6) break;
    }

    // 3b) Backward-2 expansion B2(t) intersect F1 (only if hits3 is still empty)
    if (hits3.empty() && !b1_promising.empty()) {
        // Curate a small pool of `avail` operands for fast B2
        std::vector<u64> b2_ops;
        b2_ops.reserve(48);
        for (u64 a : avail) {
            if (a <= 4096 || (t > 0 && a >= t / 64 && a <= t * 4)) {
                b2_ops.push_back(a);
                if (b2_ops.size() >= 48) break;
            }
        }
        size_t lim_b1 = std::min<size_t>(b1_promising.size(), 48);
        for (size_t i = 0; i < lim_b1 && hits3.size() < 4; ++i) {
            const auto& bn = b1_promising[i];
            u64 m = bn.m;
            DagNode last_st = bn.m_is_lhs ? DagNode{bn.op, m, bn.a, t} : DagNode{bn.op, bn.a, m, t};
            auto try_m2 = [&](u64 m2, Op op2, u64 b, bool m2_lhs) {
                if (m2 == 0 || m2 > puz.limit || m2 == m || m2 == t) return;
                if (const OneOpRecipe* s = f1.find(m2)) {
                    DagNode st2 = m2_lhs ? DagNode{op2, m2, b, m} : DagNode{op2, b, m2, m};
                    hits3.push_back({{{s->op, s->a, s->b, m2}, st2, last_st}});
                }
            };
            for (u64 b : b2_ops) {
                if (b == 0) continue;
                if (m > b) try_m2(m - b, Op::Add, b, true);
                if (m <= puz.limit - b) try_m2(m + b, Op::Sub, b, true);
                if (b > m) try_m2(b - m, Op::Sub, b, false);
                if (b > 1 && m % b == 0) try_m2(m / b, Op::Mul, b, true);
                if (b > 1 && b <= 32 && static_cast<u128>(m) * b <= puz.limit) try_m2(m * b, Op::Div, b, true);
                if (hits3.size() >= 4) break;
            }
        }
    }

    for (auto& p : hits3_f2) hits3.push_back(std::move(p));
    if (!hits3.empty()) return hits3[rng() % hits3.size()];
    if (f2 && hits4.empty() && !b1_promising.empty()) {
        // Exact 4-op bridge: B2(t) intersect F2
        std::vector<u64> b2_ops;
        for (u64 a : avail) {
            if (a <= 2048 || (t > 0 && a >= t / 64 && a <= t * 4)) {
                b2_ops.push_back(a);
                if (b2_ops.size() >= 32) break;
            }
        }
        size_t lim_b1 = std::min<size_t>(b1_promising.size(), 32);
        for (size_t i = 0; i < lim_b1 && hits4.size() < 3; ++i) {
            const auto& bn = b1_promising[i];
            u64 m = bn.m;
            DagNode last_st = bn.m_is_lhs ? DagNode{bn.op, m, bn.a, t} : DagNode{bn.op, bn.a, m, t};
            auto try_m2_f2 = [&](u64 m2, Op op2, u64 b, bool m2_lhs) {
                if (m2 == 0 || m2 > puz.limit || m2 == m || m2 == t) return;
                if (f2->find(m2)) {
                    std::vector<DagNode> st;
                    if (append_two_op_recipe(m2, f1, *f2, avail_set, st)) {
                        st.push_back(m2_lhs ? DagNode{op2, m2, b, m} : DagNode{op2, b, m2, m});
                        st.push_back(last_st);
                        hits4.push_back({std::move(st)});
                    }
                }
            };
            for (u64 b : b2_ops) {
                if (b == 0) continue;
                if (m > b) try_m2_f2(m - b, Op::Add, b, true);
                if (m <= puz.limit - b) try_m2_f2(m + b, Op::Sub, b, true);
                if (b > m) try_m2_f2(b - m, Op::Sub, b, false);
                if (b > 1 && m % b == 0) try_m2_f2(m / b, Op::Mul, b, true);
                if (hits4.size() >= 3) break;
            }
        }
    }
    if (!hits4.empty()) return hits4[rng() % hits4.size()];
    return std::nullopt;
}

// Fast randomized single-target synthesizer fallback when no 1..4 op hash-bridge exists.
inline bool synthesize_single_target_randomized(
    const Puzzle& puz,
    u64 root_t,
    std::vector<DagNode>& dag,
    std::vector<u64>& avail,
    std::unordered_set<u64>& avail_set,
    SimdFrontierMap& f1,
    std::mt19937_64& rng,
    const SimdFrontierMap* f2 = nullptr,
    const std::unordered_set<u64>* tabu = nullptr) {
    auto emit_val = [&](Op op, u64 a, u64 b, u64 out) -> bool {
        if (avail_set.count(out)) return true;
        if (tabu && tabu->count(out)) return false;
        if (!avail_set.count(a) || !avail_set.count(b)) return false;
        auto chk = eval_op(op, a, b, puz.limit);
        if (!chk || *chk != out) return false;
        dag.push_back({op, a, b, out});
        avail_set.insert(out);
        avail.push_back(out);
        extend_one_op_frontier(puz, out, avail, avail_set, f1);
        return true;
    };

    std::unordered_map<u64, std::vector<u64>> pfac_cache;
    auto get_pfacs = [&](u64 n) -> const std::vector<u64>& {
        auto it = pfac_cache.find(n);
        if (it != pfac_cache.end()) return it->second;
        return pfac_cache.emplace(n, detail::factor_u64(n)).first->second;
    };

    std::function<bool(u64, int)> build = [&](u64 t, int depth) -> bool {
        if (avail_set.count(t)) return true;
        if (t == 0 || t > puz.limit || depth > 28) return false;
        if (tabu && tabu->count(t)) return false;

        // Try exact 1..4 op hash-bridge first (at top levels)
        if (depth <= 2) {
            if (auto br = find_bidirectional_hash_bridge(puz, t, avail, avail_set, f1, rng, f2)) {
                size_t snap = dag.size();
                size_t asnap = avail.size();
                bool ok = true;
                for (const auto& st : br->steps) {
                    if (!emit_val(st.op, st.va, st.vb, st.out)) { ok = false; break; }
                }
                if (ok && avail_set.count(t)) return true;
                while (avail.size() > asnap) {
                    avail_set.erase(avail.back());
                    avail.pop_back();
                }
                dag.resize(snap);
            }
        } else {
            // Fast 1-op check at deeper recursion
            if (const OneOpRecipe* s1 = f1.find(t)) {
                if (emit_val(s1->op, s1->a, s1->b, t)) return true;
            }
            for (u64 a : avail) {
                if (t > a && avail_set.count(t - a)) return emit_val(Op::Add, a, t - a, t);
                if (a > t && avail_set.count(a - t)) return emit_val(Op::Sub, a, a - t, t);
                if (a > 0 && t % a == 0 && avail_set.count(t / a)) return emit_val(Op::Mul, a, t / a, t);
            }
        }

        struct Plan { double est; Op op; u64 a; u64 b; };
        std::vector<Plan> plans;

        // Near-multiple against existing avail
        for (u64 a : avail) {
            if (a < 2 || t < a / 2) continue;
            u64 q0 = t / a;
            for (u64 q : {q0, q0 + 1}) {
                if (q < 2 || q > 2000000ULL) continue;
                u128 aq128 = static_cast<u128>(a) * q;
                if (aq128 == 0 || aq128 > puz.limit) continue;
                u64 aq = static_cast<u64>(aq128);
                if (aq == t) {
                    plans.push_back({1.0 + detail::estimate_value_synthesis_cost(q, avail_set), Op::Mul, a, q});
                } else {
                    u64 r = (t > aq) ? (t - aq) : (aq - t);
                    if (r <= 20000ULL || (static_cast<u128>(r) * 10000ULL <= t && r < a)) {
                        double e = 1.8 + detail::estimate_value_synthesis_cost(q, avail_set) + detail::estimate_value_synthesis_cost(r, avail_set);
                        if (r <= 128) e -= 8.0;
                        plans.push_back({e, (t > aq) ? Op::Add : Op::Sub, aq, r});
                    }
                }
            }
        }
        // Offset from existing avail
        for (u64 a : avail) {
            if (a == 0) continue;
            u64 d = (t > a) ? (t - a) : (a - t);
            if (d == 0 || d == t) continue;
            if (d < t / 2 || d <= 2000) {
                double e = 1.0 + detail::estimate_value_synthesis_cost(d, avail_set);
                plans.push_back({e, (t > a) ? Op::Add : Op::Sub, a, d});
            }
        }
        // Prime factorization splits
        if (t >= 6) {
            const auto& pf = get_pfacs(t);
            if (pf.size() >= 2) {
                u64 p_hi = pf.back();
                plans.push_back({1.0 + detail::estimate_value_synthesis_cost(p_hi, avail_set) + detail::estimate_value_synthesis_cost(t / p_hi, avail_set),
                                 Op::Mul, t / p_hi, p_hi});
                u64 p_lo = pf.front();
                if (p_lo != p_hi) {
                    plans.push_back({1.0 + detail::estimate_value_synthesis_cost(p_lo, avail_set) + detail::estimate_value_synthesis_cost(t / p_lo, avail_set),
                                     Op::Mul, p_lo, t / p_lo});
                }
            }
        }
        // Near-square
        if (t >= 16) {
            u64 s = static_cast<u64>(std::llround(std::sqrt(static_cast<long double>(t))));
            if (s >= 2 && static_cast<u128>(s) * s <= puz.limit) {
                u64 sq = s * s;
                if (sq == t) plans.push_back({1.0 + detail::estimate_value_synthesis_cost(s, avail_set), Op::Mul, s, s});
                else {
                    u64 d = t > sq ? t - sq : sq - t;
                    if (d <= s) plans.push_back({2.0 + detail::estimate_value_synthesis_cost(s, avail_set) + detail::estimate_value_synthesis_cost(d, avail_set),
                                                 t > sq ? Op::Add : Op::Sub, sq, d});
                }
            }
        }
        // Binary/doubling fallback
        if (t % 2 == 0) {
            plans.push_back({1.5 + detail::estimate_value_synthesis_cost(t / 2, avail_set), Op::Add, t / 2, t / 2});
        } else if (t >= 3) {
            plans.push_back({2.0 + detail::estimate_value_synthesis_cost(t - 1, avail_set), Op::Add, t - 1, 1});
            if (t <= puz.limit - 1) plans.push_back({2.0 + detail::estimate_value_synthesis_cost(t + 1, avail_set), Op::Sub, t + 1, 1});
        } else {
            plans.push_back({1.0, Op::Div, puz.starts[0], puz.starts[0]});
        }

        // Randomized tie-breaking noise for high-throughput LNS diversity
        std::uniform_real_distribution<double> jitter(0.0, 1.35);
        for (auto& pl : plans) pl.est += jitter(rng);
        std::sort(plans.begin(), plans.end(), [](const Plan& x, const Plan& y) { return x.est < y.est; });

        for (const auto& pl : plans) {
            if (pl.a == t || pl.b == t) continue;
            if (pl.a == 1 && !avail_set.count(1)) emit_val(Op::Div, puz.starts[0], puz.starts[0], 1);
            if (pl.b == 1 && !avail_set.count(1)) emit_val(Op::Div, puz.starts[0], puz.starts[0], 1);
            size_t snap = dag.size();
            size_t asnap = avail.size();
            if (build(pl.a, depth + 1) && build(pl.b, depth + 1) && emit_val(pl.op, pl.a, pl.b, t)) {
                return true;
            }
            while (avail.size() > asnap) {
                avail_set.erase(avail.back());
                avail.pop_back();
            }
            dag.resize(snap);
        }
        return false;
    };

    return build(root_t, 0);
}


// ============================================================================
// v25: Joint Multi-Target Backward Intersection (Part A: Exact 1-Op Inverse + Part B: Shifted-GCD & Near-Quotient)
// Discovers a single shared hub `m` bridging >= 2 removed targets simultaneously!
// ============================================================================

} // namespace alns_detail

} // namespace tumbleweed
