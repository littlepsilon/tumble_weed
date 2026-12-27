#pragma once
#include "dag_solver_core.hpp"
#include <array>
#include <bit>
#include <stdexcept>
#include <random>

namespace tumbleweed {
using namespace std;
using Dag = vector<Recipe>;
using Program = vector<Instruction>;
using Clock = chrono::steady_clock;

// Granlund-Montgomery / Lemire exact 64-bit divisibility test (avoids hardware divq).
// Valid for all positive integers y >= 1.
struct FastDiv64 {
    u64 inv;
    u64 max_q;
    u64 tz_mask;
    uint8_t tz;
    static inline FastDiv64 make(u64 y) {
        uint8_t t = (uint8_t)std::countr_zero(y);
        u64 odd = y >> t;
        u64 inv = odd;
        inv *= 2ULL - odd * inv;
        inv *= 2ULL - odd * inv;
        inv *= 2ULL - odd * inv;
        inv *= 2ULL - odd * inv;
        inv *= 2ULL - odd * inv;
        return {inv, (~0ULL) / odd, (t ? ((1ULL << t) - 1ULL) : 0ULL), t};
    }
    inline bool divides(u64 x, u64& q) const {
        if (x & tz_mask) return false;
        q = (x >> tz) * inv;
        return q <= max_q;
    }
};

// L1-cache-resident open-addressed hash map for positive u64 keys (0 = empty sentinel).
// Drop-in replacement for std::unordered_map<u64, int> without heap nodes or modulo-prime division.
struct FlatMap64 {
    struct Slot {
        u64 first;
        int second;
        uint32_t gen;
    };
    vector<Slot> tab;
    size_t mask = 0;
    size_t cnt = 0;
    int shift = 64;
    uint32_t cur_gen = 1;

    FlatMap64() { init(64); }
    explicit FlatMap64(size_t cap) { init(cap); }
    void init(size_t cap) {
        size_t sz = 16;
        while (sz < cap) sz <<= 1;
        tab.assign(sz, {0ULL, 0, 0U});
        mask = sz - 1;
        shift = 64 - (int)std::countr_zero(sz);
        cur_gen = 1;
        cnt = 0;
    }
    inline void clear() {
        if (++cur_gen == 0U) {
            for (auto& s : tab) s.gen = 0U;
            cur_gen = 1U;
        }
        cnt = 0;
    }
    void reserve(size_t n) {
        size_t need = n * 2 + 16;
        if (need > tab.size()) grow(need);
    }
    void grow(size_t min_cap) {
        size_t sz = max<size_t>(16, tab.size() * 2);
        while (sz < min_cap) sz <<= 1;
        vector<Slot> old = move(tab);
        const uint32_t old_g = cur_gen;
        tab.assign(sz, {0ULL, 0, 0U});
        mask = sz - 1;
        shift = 64 - (int)std::countr_zero(sz);
        cur_gen = 1U;
        cnt = 0;
        for (const auto& s : old) {
            if (s.gen == old_g) emplace(s.first, s.second);
        }
    }
    inline size_t slot_of(u64 k) const {
        return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> shift);
    }
    inline const Slot* end() const { return nullptr; }
    inline Slot* end() { return nullptr; }
    inline const Slot* find(u64 k) const {
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) return nullptr;
            if (tab[i].first == k) return &tab[i];
            i = (i + 1) & mask;
        }
    }
    inline Slot* find(u64 k) {
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) return nullptr;
            if (tab[i].first == k) return &tab[i];
            i = (i + 1) & mask;
        }
    }
    inline size_t count(u64 k) const { return find(k) != nullptr ? 1 : 0; }
    inline int at(u64 k) const {
        const Slot* p = find(k);
        if (!p) throw out_of_range("FlatMap64::at");
        return p->second;
    }
    inline pair<Slot*, bool> emplace(u64 k, int v) {
        if ((cnt + 1) * 10 >= tab.size() * 6) grow(tab.size() * 2);
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) {
                tab[i] = {k, v, g};
                ++cnt;
                return {&tab[i], true};
            }
            if (tab[i].first == k) return {&tab[i], false};
            i = (i + 1) & mask;
        }
    }
    inline int& operator[](u64 k) {
        auto [ptr, ins] = emplace(k, 0);
        return ptr->second;
    }
};


// V8: L1-cache-resident open-addressed hash set for positive u64 keys (O(1) generation clear).
struct FlatSet64 {
    struct Slot {
        u64 key;
        uint32_t gen;
    };
    vector<Slot> tab;
    size_t mask = 0;
    size_t cnt = 0;
    int shift = 64;
    uint32_t cur_gen = 1;

    FlatSet64() { init(64); }
    explicit FlatSet64(size_t cap) { init(cap); }
    void init(size_t cap) {
        size_t sz = 16;
        while (sz < cap) sz <<= 1;
        tab.assign(sz, {0ULL, 0U});
        mask = sz - 1;
        shift = 64 - (int)std::countr_zero(sz);
        cur_gen = 1;
        cnt = 0;
    }
    inline void clear() {
        if (++cur_gen == 0U) {
            for (auto& s : tab) s.gen = 0U;
            cur_gen = 1U;
        }
        cnt = 0;
    }
    void reserve(size_t n) {
        size_t need = n * 2 + 16;
        if (need > tab.size()) grow(need);
    }
    void grow(size_t min_cap) {
        size_t sz = max<size_t>(16, tab.size() * 2);
        while (sz < min_cap) sz <<= 1;
        vector<Slot> old = move(tab);
        const uint32_t old_g = cur_gen;
        tab.assign(sz, {0ULL, 0U});
        mask = sz - 1;
        shift = 64 - (int)std::countr_zero(sz);
        cur_gen = 1U;
        cnt = 0;
        for (const auto& s : old) {
            if (s.gen == old_g) insert(s.key);
        }
    }
    inline size_t slot_of(u64 k) const {
        return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> shift);
    }
    inline bool count(u64 k) const {
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) return false;
            if (tab[i].key == k) return true;
            i = (i + 1) & mask;
        }
    }
    inline bool insert(u64 k) {
        if ((cnt + 1) * 10 >= tab.size() * 6) grow(tab.size() * 2);
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) {
                tab[i] = {k, g};
                ++cnt;
                return true;
            }
            if (tab[i].key == k) return false;
            i = (i + 1) & mask;
        }
    }
    inline bool erase(u64 k) {
        size_t i = slot_of(k);
        const uint32_t g = cur_gen;
        while (true) {
            if (tab[i].gen != g) return false;
            if (tab[i].key == k) break;
            i = (i + 1) & mask;
        }
        --cnt;
        // Backward-shift deletion preserves linear probing invariant.
        size_t hole = i;
        size_t cur = (hole + 1) & mask;
        while (tab[cur].gen == g) {
            size_t home = slot_of(tab[cur].key);
            if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                tab[hole] = tab[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        tab[hole].gen = 0U;
        return true;
    }
    inline size_t size() const { return cnt; }
};

// V8: Adaptive 8-bit LSD radix sort for u64 (skips zero high bytes; 4x-6x faster than std::sort).
inline void radix_sort_u64(vector<u64>& v) {
    const size_t n = v.size();
    if (n < 512) {
        sort(v.begin(), v.end());
        return;
    }
    u64 or_all = 0;
    const u64* vp = v.data();
    for (size_t i = 0; i < n; ++i) or_all |= vp[i];
    if (or_all == 0) return;

    static thread_local vector<u64> scratch;
    if (scratch.size() < n) scratch.resize(n);
    u64* src = v.data();
    u64* dst = scratch.data();
    for (int shift = 0; shift < 64; shift += 8) {
        if (((or_all >> shift) & 0xFFULL) == 0ULL) continue;
        uint32_t cnt[256] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> shift) & 0xFFu];
        // Skip pass if all elements share the same byte value.
        bool trivial = false;
        for (int b = 0; b < 256; ++b) {
            if (cnt[b] == n) { trivial = true; break; }
        }
        if (trivial) continue;
        uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            u64 val = src[i];
            dst[cnt[(val >> shift) & 0xFFu]++] = val;
        }
        swap(src, dst);
    }
    if (src != v.data()) {
        memcpy(v.data(), src, n * sizeof(u64));
    }
}

struct Stats {
    int initial=0, epochs=0, neutral=0, uphill=0, mixes=0, failures=0, records=0;
    long long probes=0, trials=0, bridges=0;
    int v3_groups=0,v3_shared=0,v3_candidates=0,v3_saved=0;
    int six_cuts=0, six_candidates=0, six_saved=0, six_neutral=0;
    double cold=0, search=0;
};

// Every target is computed independently using 1, an accumulator and binary digits.
// 1 + 32 * (59 doublings + 59 additions) <= 4096 on this dataset.
Program binary(const Puzzle& p) {
    if (p.needed_targets.empty()) return {};
    Program pr{{OP_DIV,0,0,0}};
    for (u64 t : p.needed_targets) {
        uint8_t r = 0;
        for (int i=bit_len(t)-2;i>=0;--i) {
            pr.push_back({OP_ADD,r,r,1});
            if ((t>>i)&1) pr.push_back({OP_ADD,1,0,1});
            r = 1;
        }
    }
    if (!verify_program(p,pr)) throw runtime_error("binary fallback failed");
    return pr;
}

Program generate(const Puzzle& p, int k, u64 seed) {
    if (p.needed_targets.empty()) return {};
    auto dag=construct_full_dag_stage1(p, 6, k, seed);
    Program pr;
    if (!dag.empty() && schedule_and_allocate(p,dag,pr,12,seed) && verify_program(p,pr))
        return pr;
    return binary(p);
}

struct Job {
    Puzzle p;
    vector<Program> seeds;
    Stats st;
    Program out;
    vector<Program> pool;
    string error;
};
}
