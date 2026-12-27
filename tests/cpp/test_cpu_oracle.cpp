// tests/test_cpu_oracle.cpp
// Self-contained verification & benchmark for CpuCandidateOracle and cpu_packer_fallback.hpp
// Run via: make test  (or pass optional puzzles.csv & submission.txt paths)

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using u64 = uint64_t;

struct Hit {
    int kind;
    int info;
    u64 a, b, c;
};

struct DeepQuery {
    std::vector<u64> Xs;
    u64 X = 0;
    u64 L = 0;
    int lim = 4;
    std::vector<u64> K;
    std::vector<uint8_t> KC;
    std::vector<u64> S1;
    std::vector<uint8_t> SC;
    std::vector<u64> Y;
    std::vector<int> Yextra;
    std::vector<int> Ybase;
    bool split2 = true;
    bool horner3 = true;
    bool horner3full = false;
};

struct CandidateOracle {
    virtual bool isThreadSafe() const = 0;
    virtual int  maxSlots() const = 0;
    virtual ~CandidateOracle() = default;
    virtual void query(const DeepQuery& q, std::vector<Hit>& hits, double& gpuMs) = 0;
};

#define CPU_ORACLE_STANDALONE_TYPES
#include "cpu_oracle.hpp"
#include "cpu_packer_fallback.hpp"

static bool is_1step(u64 a, u64 b, u64 out, u64 L) {
    if (a <= L - b && a + b == out) return true;
    if (a > b && a - b == out) return true;
    if (b > a && b - a == out) return true;
    if (a > 0 && b > 0 && a <= L / b && a * b == out) return true;
    if (b > 0 && a % b == 0 && a / b == out) return true;
    if (a > 0 && b % a == 0 && b / a == out) return true;
    return false;
}

static bool verify_hit(const Hit& h, const DeepQuery& q, const std::unordered_set<u64>& ht) {
    const u64 L = q.L;
    if (h.kind == 1 || h.kind == 2) {
        if (h.info < 0 || h.info >= (int)q.Y.size()) return false;
        return ht.count(h.a) && ht.count(h.b) && is_1step(h.a, h.b, q.Y[h.info], L);
    }
    if (h.kind == 3 || h.kind == 4 || h.kind == 7) {
        if (h.info < 0 || h.info >= (int)q.Y.size()) return false;
        if (!ht.count(h.a) || !ht.count(h.b)) return false;
        if (h.a == 0 || h.b > L / h.a) return false;
        u64 p = h.a * h.b;
        u64 Y = q.Y[h.info];
        if (h.c == 0) return p == Y;
        return ht.count(h.c) && (p + h.c == Y || (p > h.c && p - h.c == Y) || (h.c > p && h.c - p == Y));
    }
    if (h.kind == 9 || h.kind == 10) {
        if (h.info < 0 || h.info >= (int)q.Y.size()) return false;
        if (!ht.count(h.a) || !ht.count(h.b) || !ht.count(h.c)) return false;
        if (h.b == 0 || h.c > L / h.b) return false;
        u64 p = h.b * h.c;
        u64 Y = q.Y[h.info];
        return (h.a + p == Y) || (p > h.a && p - h.a == Y) || (h.a > p && h.a - p == Y);
    }
    if (h.kind == 8) {
        if (h.info < 0 || h.info >= (int)q.Xs.size()) return false;
        if (!ht.count(h.a)) return false;
        for (u64 k : q.K) if (is_1step(h.a, k, q.Xs[h.info], L)) return true;
        return false;
    }
    if (h.kind == 5) {
        if (h.info < 0 || h.info >= (int)q.Xs.size()) return false;
        if (!ht.count(h.b)) return false;
        bool ok1 = false, ok2 = false;
        for (u64 k : q.K) {
            if (is_1step(h.b, k, h.a, L)) ok1 = true;
            if (is_1step(h.a, k, q.Xs[h.info], L)) ok2 = true;
        }
        return ok1 && ok2;
    }
    if (h.kind == 6) {
        if (h.info < 0 || h.info >= (int)q.Xs.size()) return false;
        if (!ht.count(h.c)) return false;
        bool ok1 = false, ok2 = false, ok3 = false;
        for (u64 k : q.K) {
            if (is_1step(h.c, k, h.b, L)) ok1 = true;
            if (is_1step(h.b, k, h.a, L)) ok2 = true;
            if (is_1step(h.a, k, q.Xs[h.info], L)) ok3 = true;
        }
        return ok1 && ok2 && ok3;
    }
    return false;
}

int main() {
    // Test 1: Synthetic real-scale query modeled after scored_0373 (hub = 250215)
    CpuCandidateOracle oracle("balanced");
    DeepQuery q;
    q.L = 949277779972839274ULL;
    q.lim = 4;
    q.K = {4, 7, 8, 17, 9, 81, 289, 208, 32, 39, 1521, 14, 238, 157, 149, 163,
           247923, 11, 2592, 2581, 2292, 250215, 4113, 670419, 670415, 578, 5811, 795453};
    q.KC.assign(q.K.size(), 0);
    q.S1 = {167747889225ULL, 199034272395ULL, 62607546225ULL};
    q.SC.assign(q.S1.size(), 1);
    // Real targets from scored_0373:
    //   167747889433 = 250215 * 670415 + 208
    //   167747889803 = 250215 * 670415 + 578
    //   199034272434 = 250215 * 795453 + 39
    q.Y = {167747889433ULL, 167747889803ULL, 199034272434ULL};
    q.Yextra = {0, 0, 0};
    q.Ybase = {0, 1, 2};
    q.Xs = q.Y;
    q.X = q.Y[0];
    q.split2 = true;
    q.horner3 = true;

    std::unordered_set<u64> ht(q.K.begin(), q.K.end());
    ht.insert(q.S1.begin(), q.S1.end());
    for (size_t i = 0; i < q.K.size(); ++i)
        for (size_t j = i; j < q.K.size(); ++j) {
            u64 a = q.K[i], b = q.K[j];
            if (a <= q.L - b) ht.insert(a + b);
            if (a > b) ht.insert(a - b); else if (b > a) ht.insert(b - a);
            if (a >= 2 && b >= 2 && a <= q.L / b) ht.insert(a * b);
        }

    std::vector<Hit> hits;
    double ms = 0.0;
    oracle.query(q, hits, ms);

    int bad = 0;
    int kind_cnt[12] = {};
    for (const auto& h : hits) {
        if (h.kind >= 0 && h.kind < 12) kind_cnt[h.kind]++;
        if (!verify_hit(h, q, ht)) bad++;
    }
    printf("[Test 1: CpuCandidateOracle on scored_0373 hubs] hits=%zu, bad=%d, time=%.3f ms\n", hits.size(), bad, ms);
    printf("  Hit breakdown: nearall(1,2)=%d, split2(3,4,7)=%d, splitk2(9,10)=%d, horner1(8)=%d, horner2(5)=%d, horner3(6)=%d\n",
           kind_cnt[1] + kind_cnt[2], kind_cnt[3] + kind_cnt[4] + kind_cnt[7],
           kind_cnt[9] + kind_cnt[10], kind_cnt[8], kind_cnt[5], kind_cnt[6]);
    assert(bad == 0);
    assert(hits.size() > 0);

    // Test 2: Throughput benchmark (500 consecutive queries, simulating real cooling loop)
    double tot_ms = 0.0;
    size_t tot_hits = 0;
    for (int it = 0; it < 500; ++it) {
        oracle.query(q, hits, ms);
        tot_ms += ms;
        tot_hits += hits.size();
    }
    printf("[Test 2: Throughput] 500 queries in %.2f ms (%.3f ms/query, %.0f queries/sec, avg %.1f hits)\n",
           tot_ms, tot_ms / 500.0, 500000.0 / tot_ms, double(tot_hits) / 500.0);

    // Test 3: Pure-CPU 48-register packer test
    std::vector<u64> starts = {4, 7, 8, 17};
    std::vector<uint8_t> ops = {1, 2, 2, 1, 2, 0}; // -, *, *, -, *, +
    std::vector<u64> va = {17, 9, 17, 289, 4, 7};
    std::vector<u64> vb = {8, 9, 17, 81, 8, 32};
    std::vector<u64> vo = {9, 81, 289, 208, 32, 39};
    std::vector<u64> targets = {208, 39};
    std::vector<uint8_t> oo(16), oa(16), ob(16), od(16);
    int res = cpu_schedule_and_allocate(
        starts.data(), (int)starts.size(), targets.data(), (int)targets.size(), q.L,
        ops.data(), va.data(), vb.data(), vo.data(), (int)ops.size(),
        16, 16, 42ULL, oo.data(), oa.data(), ob.data(), od.data()
    );
    printf("[Test 3: Pure-CPU 48-Reg Packer] packed len=%d (expected 6)\n", res);
    assert(res == 6);
    // Simulate packed program
    u64 regs[48] = {};
    for (size_t i = 0; i < starts.size(); ++i) regs[i] = starts[i];
    std::unordered_set<u64> seen;
    for (int i = 0; i < res; ++i) {
        u64 x = regs[oa[i]], y = regs[ob[i]], v = 0;
        if (oo[i] == 0) v = x + y;
        else if (oo[i] == 1) v = x - y;
        else if (oo[i] == 2) v = x * y;
        else v = x / y;
        regs[od[i]] = v;
        seen.insert(v);
    }
    assert(seen.count(208) && seen.count(39));
    printf("[ALL TESTS PASSED]\n");
    return 0;
}
