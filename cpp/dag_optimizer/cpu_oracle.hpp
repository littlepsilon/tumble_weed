#pragma once
// cpu_oracle.hpp
// Lock-free, thread-local, L2/L3-cache-resident CPU Deep-Oracle implementing CandidateOracle
// Pure-CPU Deep-Oracle implementation for v3_tunnel_cpu.
//
// Implements exact Hit.kind contract expected by Walker::hitPlan():
//   kind = 1, 2  : Y[yi] = a op b               (nearall: direct 1-op meet in HT)
//   kind = 3,4,7 : Y[yi] = a * b (+|-|0) c      (split2: FMA / quotient-remainder meet)
//   kind = 9, 10 : Y[yi] = a (+|-) b * c        (splitk2: 3-way product-offset meet)
//   kind = 8     : Xs[ti] <- a                  (horner1: 1-step peel to HT)
//   kind = 5     : Xs[ti] <- a <- b             (horner2: 2-step peel to HT)
//   kind = 6     : Xs[ti] <- a <- b <- c        (horner3: 3-step peel to HT)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#ifndef CPU_ORACLE_STANDALONE_TYPES
// Assumes walk.h already defines u64, DeepQuery, Hit, CandidateOracle.
#endif

namespace cpu_oracle {

static inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Generation-stamped open-addressed flat hash table: O(1) clear with pre-allocated storage per query.
struct FlatHT {
    struct Slot {
        uint64_t key;
        uint32_t gen;
        uint8_t  cost;
        uint8_t  pad[3];
    };

    std::vector<Slot> tab;
    uint32_t mask = 0;
    uint32_t cur_gen = 1;
    uint32_t count = 0;
    uint32_t max_load = 0;

    void init(int bits) {
        if (bits < 12) bits = 12;
        if (bits > 21) bits = 21;
        size_t cap = size_t(1) << bits;
        if (tab.size() != cap) {
            tab.assign(cap, Slot{0, 0, 255, {0, 0, 0}});
            mask = uint32_t(cap - 1);
            max_load = uint32_t((cap * 7) / 10);
            cur_gen = 1;
        }
    }

    inline void clear() noexcept {
        cur_gen++;
        if (cur_gen == 0) {
            for (auto& s : tab) s.gen = 0;
            cur_gen = 1;
        }
        count = 0;
    }

    inline bool insert(uint64_t k, uint8_t cost) noexcept {
        if (k == 0 || count >= max_load) return false;
        uint32_t idx = uint32_t(mix64(k)) & mask;
        for (uint32_t probe = 0; probe < 24; ++probe) {
            Slot& s = tab[idx];
            if (s.gen != cur_gen) {
                s.key = k;
                s.gen = cur_gen;
                s.cost = cost;
                count++;
                return true;
            }
            if (s.key == k) {
                if (cost < s.cost) s.cost = cost;
                return false;
            }
            idx = (idx + 1) & mask;
        }
        return false;
    }

    inline int lookup(uint64_t k) const noexcept {
        if (k == 0) return -1;
        uint32_t idx = uint32_t(mix64(k)) & mask;
        for (uint32_t probe = 0; probe < 24; ++probe) {
            const Slot& s = tab[idx];
            if (s.gen != cur_gen) return -1;
            if (s.key == k) return int(s.cost);
            idx = (idx + 1) & mask;
        }
        return -1;
    }
};

struct ScoredHit {
    int score; // lower is better
    Hit hit;
};

struct ThreadArena {
    FlatHT ht;
    std::vector<ScoredHit> buf;
    std::vector<uint32_t> k_small_idx;
    std::vector<uint32_t> k_med_idx;
    std::vector<uint64_t> horner_l1_vals;
    std::vector<uint8_t>  horner_l1_cost;
    int configured_bits = 0;

    void ensure(int bits) {
        if (configured_bits != bits) {
            ht.init(bits);
            configured_bits = bits;
        }
    }
};

} // namespace cpu_oracle

struct CpuCandidateOracle : CandidateOracle {
    int ht_bits = 16;      // 65,536 slots (~1 MB L2-resident per thread)
    int use_s2 = 1;        // build bounded S2 pair table in HT
    int s2_k_cap = 72;     // max K elements used for S2 expansion
    int max_hits = 1024;   // max hits returned per query
    int splitk2_cap = 48;  // max small K elements for 3-way splitk2
    int horner_k_cap = 56; // max K elements for Horner backward peels
    int horner_l1_cap = 64;// max Level-1 intermediates expanded to Level 2/3
    int horner_l3_cap = 20;// max Level-1 intermediates expanded to Level 3
    int n_slots = 64;      // lock-free thread-local: virtually unlimited concurrency

    explicit CpuCandidateOracle(const std::string& spec) {
        unsigned hc = std::thread::hardware_concurrency();
        n_slots = hc ? int(hc) * 2 : 16;
        if (n_slots < 8) n_slots = 8;

        if (spec == "fast") {
            ht_bits = 15; use_s2 = 0; s2_k_cap = 40; splitk2_cap = 32;
            horner_k_cap = 40; horner_l1_cap = 32; horner_l3_cap = 0; max_hits = 512;
        } else if (spec == "deep") {
            ht_bits = 18; use_s2 = 1; s2_k_cap = 112; splitk2_cap = 72;
            horner_k_cap = 80; horner_l1_cap = 96; horner_l3_cap = 32; max_hits = 2048;
        } else if (spec == "balanced" || spec.empty()) {
            ht_bits = 16; use_s2 = 1; s2_k_cap = 72; splitk2_cap = 48;
            horner_k_cap = 56; horner_l1_cap = 64; horner_l3_cap = 20; max_hits = 1024;
        } else {
            if (spec.find("nos2") != std::string::npos) use_s2 = 0;
            size_t col = spec.find(':');
            if (col != std::string::npos) {
                int b = std::atoi(spec.substr(0, col).c_str());
                int s = std::atoi(spec.substr(col + 1).c_str());
                // Map oracle profile specs into cache-friendly CPU HT sizes
                if (b >= 22) ht_bits = std::min(19, b - 7);
                else if (b >= 14 && b <= 20) ht_bits = b;
                if (s == 0) use_s2 = 0;
            } else {
                int b = std::atoi(spec.c_str());
                if (b >= 22) ht_bits = std::min(19, b - 7);
                else if (b >= 14 && b <= 20) ht_bits = b;
            }
        }
    }

    bool isThreadSafe() const override { return true; }
    int  maxSlots() const override { return n_slots; }
    ~CpuCandidateOracle() override = default;
    void bindThread() {} // no-op on CPU

    void query(const DeepQuery& q, std::vector<Hit>& hits, double& gpuMs) override {
        hits.clear();
        gpuMs = 0.0;
        if (q.K.empty() || (q.Y.empty() && q.Xs.empty())) return;

        auto t0 = std::chrono::steady_clock::now();

        thread_local cpu_oracle::ThreadArena arena;
        arena.ensure(ht_bits);
        auto& ht = arena.ht;
        auto& buf = arena.buf;
        ht.clear();
        buf.clear();
        if ((int)buf.capacity() < max_hits * 2) buf.reserve(max_hits * 2);

        const uint64_t L = q.L;
        const int lim = std::max(1, q.lim);
        const int nK = (int)q.K.size();
        const int nS1 = (int)q.S1.size();
        const int nY = (int)q.Y.size();
        const int nXs = (int)q.Xs.size();

        auto getKC = [&](int i) -> uint8_t {
            return (i < (int)q.KC.size()) ? q.KC[i] : uint8_t(0);
        };
        auto getSC = [&](int i) -> uint8_t {
            return (i < (int)q.SC.size()) ? q.SC[i] : uint8_t(1);
        };

        // 1) Populate L2-resident FlatHT with K (cost KC) and S1 (cost SC)
        arena.k_small_idx.clear();
        arena.k_med_idx.clear();
        for (int i = 0; i < nK; ++i) {
            uint64_t kv = q.K[i];
            if (kv == 0 || kv > L) continue;
            uint8_t kc = getKC(i);
            ht.insert(kv, kc);
            if (kv <= 1000000ULL && (int)arena.k_small_idx.size() < std::max(s2_k_cap, horner_k_cap)) {
                arena.k_small_idx.push_back(uint32_t(i));
            }
            if ((int)arena.k_med_idx.size() < s2_k_cap) {
                arena.k_med_idx.push_back(uint32_t(i));
            }
        }
        if (nK > s2_k_cap && !arena.k_med_idx.empty()) {
            int step = std::max(1, nK / s2_k_cap);
            arena.k_med_idx.clear();
            for (int i = 0; i < nK && (int)arena.k_med_idx.size() < s2_k_cap; i += step) {
                arena.k_med_idx.push_back(uint32_t(i));
            }
        }

        for (int i = 0; i < nS1; ++i) {
            uint64_t sv = q.S1[i];
            if (sv == 0 || sv > L) continue;
            uint8_t sc = getSC(i);
            if (sc <= lim) ht.insert(sv, sc);
        }

        // Optional bounded S2 insertion (cost = kc_i + kc_j + 1 <= lim - 1)
        if (use_s2 && lim >= 3) {
            const int cap2 = std::min((int)arena.k_med_idx.size(), s2_k_cap);
            for (int ii = 0; ii < cap2; ++ii) {
                int i = (int)arena.k_med_idx[ii];
                uint64_t a = q.K[i];
                uint8_t ca = getKC(i);
                if (a == 0 || ca + 2 > lim) continue;
                for (int jj = ii; jj < cap2; ++jj) {
                    int j = (int)arena.k_med_idx[jj];
                    uint64_t b = q.K[j];
                    uint8_t cb = getKC(j);
                    uint8_t c2 = uint8_t(ca + cb + 1);
                    if (b == 0 || c2 >= lim) continue;
                    if (a <= L - b) ht.insert(a + b, c2);
                    if (a > b) ht.insert(a - b, c2);
                    else if (b > a) ht.insert(b - a, c2);
                    if (a >= 2 && b >= 2 && a <= L / b) ht.insert(a * b, c2);
                }
            }
        }

        const int buf_cap = max_hits * 2;
        auto pushHit = [&](int kind, int info, uint64_t a, uint64_t b, uint64_t c, int est_cost, bool is_mul) {
            if ((int)buf.size() >= buf_cap) return;
            // Prioritize lower cost, large shared anchors (>1e8), and fewer multiplications
            int bonus = 0;
            if (a > 100000000ULL || b > 100000000ULL) bonus -= 2;
            if (is_mul) bonus += 1;
            int sc = est_cost * 16 + bonus;
            buf.push_back({sc, Hit{(uint32_t)kind, (uint32_t)info, a, b, c}});
        };

        // 2) nearall (kind 1, 2): Y[yi] = k op m  (k in K, m in HT)
        for (int yi = 0; yi < nY; ++yi) {
            uint64_t Y = q.Y[yi];
            int yex = (yi < (int)q.Yextra.size()) ? q.Yextra[yi] : 0;
            int rem = lim - yex;
            if (rem < 1 || Y == 0) continue;

            for (int i = 0; i < nK; ++i) {
                uint64_t k = q.K[i];
                uint8_t kc = getKC(i);
                if (k == 0 || kc >= rem) continue;
                int allow = rem - kc - 1;

                if (Y > k) {
                    int mc = ht.lookup(Y - k);
                    if (mc >= 0 && mc <= allow) pushHit(1, yi, k, Y - k, 0, yex + kc + mc + 1, false);
                }
                if (k > Y) {
                    int mc = ht.lookup(k - Y);
                    if (mc >= 0 && mc <= allow) pushHit(1, yi, k, k - Y, 0, yex + kc + mc + 1, false);
                }
                if (k <= L - Y) {
                    int mc = ht.lookup(Y + k);
                    if (mc >= 0 && mc <= allow) pushHit(1, yi, k, Y + k, 0, yex + kc + mc + 1, false);
                }
                if (k >= 2 && Y > k && (Y % k) == 0) {
                    uint64_t m = Y / k;
                    int mc = ht.lookup(m);
                    if (mc >= 0 && mc <= allow) pushHit(2, yi, k, m, 0, yex + kc + mc + 1, true);
                }
                if (k >= 2 && Y <= L / k) {
                    uint64_t m = Y * k;
                    int mc = ht.lookup(m);
                    if (mc >= 0 && mc <= allow) pushHit(2, yi, k, m, 0, yex + kc + mc + 1, false);
                }
                if (Y >= 2 && k > Y && (k % Y) == 0) {
                    uint64_t m = k / Y;
                    int mc = ht.lookup(m);
                    if (mc >= 0 && mc <= allow) pushHit(2, yi, k, m, 0, yex + kc + mc + 1, false);
                }
            }
        }

        // 3) split2 (kind 3, 4, 7): Y[yi] = a * b (+|-|0) c  (FMA / quotient-remainder meet!)
        if (q.split2) {
            for (int yi = 0; yi < nY; ++yi) {
                uint64_t Y = q.Y[yi];
                int yex = (yi < (int)q.Yextra.size()) ? q.Yextra[yi] : 0;
                int rem = lim - yex;
                if (rem < 2 || Y < 2) continue;

                // 3a) Quotient-remainder around Y / a for every a in K
                for (int i = 0; i < nK; ++i) {
                    uint64_t a = q.K[i];
                    uint8_t ca = getKC(i);
                    if (a < 2 || ca + 2 > rem) continue;

                    uint64_t q0 = Y / a;
                    uint64_t r0 = Y - q0 * a; // Y = a * q0 + r0
                    if (q0 >= 2) {
                        int cq = ht.lookup(q0);
                        if (cq >= 0 && ca + cq + 2 <= rem) {
                            if (r0 == 0) {
                                pushHit(3, yi, a, q0, 0, yex + ca + cq + 1, true);
                            } else {
                                int cr = ht.lookup(r0);
                                if (cr >= 0 && ca + cq + cr + 2 <= rem) {
                                    pushHit(3, yi, a, q0, r0, yex + ca + cq + cr + 2, true);
                                }
                            }
                        }
                    }
                    if (r0 > 0) {
                        uint64_t q1 = q0 + 1;
                        if (q1 <= L / a) {
                            int cq = ht.lookup(q1);
                            if (cq >= 0 && ca + cq + 2 <= rem) {
                                uint64_t r1 = a - r0;
                                int cr = ht.lookup(r1);
                                if (cr >= 0 && ca + cq + cr + 2 <= rem) {
                                    pushHit(4, yi, a, q1, r1, yex + ca + cq + cr + 2, true);
                                }
                            }
                        }
                    }
                }

                // 3b) Direct K x K product-offset meet: Y = (a * b) +- c  (splitk2 kind 9/10)
                if (rem >= 2 && !arena.k_small_idx.empty()) {
                    const int sc = std::min((int)arena.k_small_idx.size(), splitk2_cap);
                    for (int ii = 0; ii < sc; ++ii) {
                        int i = (int)arena.k_small_idx[ii];
                        uint64_t a = q.K[i];
                        uint8_t ca = getKC(i);
                        if (a < 2 || ca + 2 > rem) continue;
                        for (int jj = ii; jj < sc; ++jj) {
                            int j = (int)arena.k_small_idx[jj];
                            uint64_t b = q.K[j];
                            uint8_t cb = getKC(j);
                            if (b < 2 || a > L / b || ca + cb + 2 > rem) continue;
                            uint64_t p = a * b;
                            if (p == Y) {
                                pushHit(7, yi, a, b, 0, yex + ca + cb + 1, true);
                            } else if (Y > p) {
                                uint64_t d = Y - p;
                                int cd = ht.lookup(d);
                                if (cd >= 0 && ca + cb + cd + 2 <= rem) {
                                    pushHit(9, yi, d, a, b, yex + ca + cb + cd + 2, true);
                                }
                            } else {
                                uint64_t d = p - Y;
                                int cd = ht.lookup(d);
                                if (cd >= 0 && ca + cb + cd + 2 <= rem) {
                                    pushHit(10, yi, d, a, b, yex + ca + cb + cd + 2, true);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4) Horner backward peels (kind 8: 1-step, kind 5: 2-step, kind 6: 3-step) on Xs[]
        if (q.horner3 && nXs > 0 && lim >= 2) {
            const int hk = std::min(nK, horner_k_cap);
            const bool do_l3 = (q.horner3full && lim >= 4 && horner_l3_cap > 0);
            for (int ti = 0; ti < nXs; ++ti) {
                uint64_t X = q.Xs[ti];
                if (X == 0) continue;

                arena.horner_l1_vals.clear();
                arena.horner_l1_cost.clear();

                // Level 1: X <- a (via k1 in K)
                for (int i = 0; i < hk; ++i) {
                    uint64_t k1 = q.K[i];
                    uint8_t c1 = getKC(i);
                    if (k1 == 0 || c1 + 1 > lim) continue;

                    uint64_t cands[6];
                    int nc = 0;
                    if (X > k1) cands[nc++] = X - k1;
                    if (k1 <= L - X) cands[nc++] = X + k1;
                    if (k1 > X) cands[nc++] = k1 - X;
                    if (k1 >= 2 && X > k1 && (X % k1) == 0) cands[nc++] = X / k1;
                    if (k1 >= 2 && X <= L / k1) cands[nc++] = X * k1;
                    if (X >= 2 && k1 > X && (k1 % X) == 0) cands[nc++] = k1 / X;

                    for (int m = 0; m < nc; ++m) {
                        uint64_t a = cands[m];
                        int ca = ht.lookup(a);
                        if (ca >= 0 && ca + c1 + 1 <= lim) {
                            pushHit(8, ti, a, 0, 0, ca + c1 + 1, false);
                        } else if (c1 + 2 <= lim && (int)arena.horner_l1_vals.size() < horner_l1_cap) {
                            arena.horner_l1_vals.push_back(a);
                            arena.horner_l1_cost.push_back(uint8_t(c1 + 1));
                        }
                    }
                }

                // Level 2 (& gated Level 3): X <- a <- b (<- c)
                const int hk2 = std::min(hk, 32);
                const int hk3 = std::min((int)arena.k_small_idx.size(), 16);
                for (size_t li = 0; li < arena.horner_l1_vals.size(); ++li) {
                    uint64_t a = arena.horner_l1_vals[li];
                    uint8_t base_c = arena.horner_l1_cost[li];
                    if (base_c + 1 > lim) continue;
                    bool allow_l3 = do_l3 && ((int)li < horner_l3_cap);

                    for (int j = 0; j < hk2; ++j) {
                        uint64_t k2 = q.K[j];
                        uint8_t c2 = getKC(j);
                        if (k2 == 0 || base_c + c2 + 1 > lim) continue;

                        uint64_t bcands[5];
                        int nb = 0;
                        if (a > k2) bcands[nb++] = a - k2;
                        if (k2 <= L - a) bcands[nb++] = a + k2;
                        if (k2 > a) bcands[nb++] = k2 - a;
                        if (k2 >= 2 && k2 <= 65536ULL && a > k2 && (a % k2) == 0) bcands[nb++] = a / k2;
                        if (k2 >= 2 && a <= L / k2) bcands[nb++] = a * k2;

                        for (int m = 0; m < nb; ++m) {
                            uint64_t b = bcands[m];
                            int cb = ht.lookup(b);
                            if (cb >= 0 && base_c + c2 + cb + 1 <= lim) {
                                pushHit(5, ti, a, b, 0, base_c + c2 + cb + 1, false);
                            } else if (allow_l3 && base_c + c2 + 2 <= lim && m < 3 && (int)buf.size() < buf_cap) {
                                for (int r = 0; r < hk3; ++r) {
                                    int idx3 = (int)arena.k_small_idx[r];
                                    uint64_t k3 = q.K[idx3];
                                    uint8_t c3 = getKC(idx3);
                                    if (k3 < 2 || base_c + c2 + c3 + 2 > lim) continue;
                                    if (b > k3) {
                                        int cc = ht.lookup(b - k3);
                                        if (cc >= 0 && base_c + c2 + c3 + cc + 2 <= lim)
                                            pushHit(6, ti, a, b, b - k3, base_c + c2 + c3 + cc + 2, false);
                                    }
                                    if (k3 <= L - b) {
                                        int cc = ht.lookup(b + k3);
                                        if (cc >= 0 && base_c + c2 + c3 + cc + 2 <= lim)
                                            pushHit(6, ti, a, b, b + k3, base_c + c2 + c3 + cc + 2, false);
                                    }
                                    if (k3 <= 4096ULL && b > k3 && (b % k3) == 0) {
                                        int cc = ht.lookup(b / k3);
                                        if (cc >= 0 && base_c + c2 + c3 + cc + 2 <= lim)
                                            pushHit(6, ti, a, b, b / k3, base_c + c2 + c3 + cc + 2, true);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5) Sort best-first and trim to max_hits
        if ((int)buf.size() > max_hits) {
            std::nth_element(buf.begin(), buf.begin() + max_hits, buf.end(),
                             [](const cpu_oracle::ScoredHit& x, const cpu_oracle::ScoredHit& y) { return x.score < y.score; });
            buf.resize(max_hits);
        }
        std::sort(buf.begin(), buf.end(),
                  [](const cpu_oracle::ScoredHit& x, const cpu_oracle::ScoredHit& y) { return x.score < y.score; });

        hits.reserve(buf.size());
        for (const auto& sh : buf) hits.push_back(sh.hit);

        auto t1 = std::chrono::steady_clock::now();
        gpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};
