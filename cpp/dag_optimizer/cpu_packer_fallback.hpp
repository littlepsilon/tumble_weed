#pragma once
// cpu_packer_fallback.hpp
// Pure-CPU 48-register DAG scheduler + simulated-annealing register packer.
// Used when compiled with -DNO_EXT_PACKER for standalone pure-CPU builds.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cpu_packer_internal {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() noexcept {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t x = s;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    inline double u01() noexcept { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static inline int compute_peak_live(
    int n_starts, int n_recs,
    const int* a_idx, const int* b_idx,
    const std::vector<int>& ord
) {
    const int tot = n_starts + n_recs;
    std::vector<int> last_use(tot, -1);
    for (int t = 0; t < n_recs; ++t) {
        int u = ord[t];
        last_use[a_idx[u]] = t;
        last_use[b_idx[u]] = t;
    }
    int live = 0;
    for (int i = 0; i < n_starts; ++i) {
        if (last_use[i] >= 0) live++;
    }
    int peak = live;
    for (int t = 0; t < n_recs; ++t) {
        int u = ord[t];
        int a = a_idx[u], b = b_idx[u];
        bool free_a = (last_use[a] == t);
        bool free_b = (b != a && last_use[b] == t);
        bool keep_u = (last_use[n_starts + u] > t);
        // Destination can overwrite a dead operand in-place; peak during step is max(live, live+1 if no dead operand)
        int step_peak = live + ((!free_a && !free_b) ? 1 : 0);
        if (step_peak > peak) peak = step_peak;
        if (free_a) live--;
        if (free_b) live--;
        if (keep_u) live++;
        if (live > peak) peak = live;
    }
    return peak;
}

static inline std::vector<int> list_schedule_minlive(
    int n_starts, int n_recs,
    const int* a_idx, const int* b_idx,
    SplitMix64& rng, bool randomized
) {
    const int tot = n_starts + n_recs;
    std::vector<int> indeg(n_recs, 0);
    std::vector<std::vector<int>> children(tot);
    std::vector<int> rem_uses(tot, 0);

    for (int i = 0; i < n_recs; ++i) {
        int a = a_idx[i], b = b_idx[i];
        children[a].push_back(i);
        rem_uses[a]++;
        if (b != a) {
            children[b].push_back(i);
            rem_uses[b]++;
        }
        if (a >= n_starts) indeg[i]++;
        if (b >= n_starts && b != a) indeg[i]++;
    }

    std::vector<int> ready;
    ready.reserve(n_recs);
    for (int i = 0; i < n_recs; ++i) {
        if (indeg[i] == 0) ready.push_back(i);
    }

    std::vector<int> ord;
    ord.reserve(n_recs);
    while (!ready.empty()) {
        int best_pos = 0;
        double best_sc = -1e18;
        for (int p = 0; p < (int)ready.size(); ++p) {
            int u = ready[p];
            int a = a_idx[u], b = b_idx[u];
            // Net register change: freeing operands is strongly rewarded!
            int freed = (rem_uses[a] == 1 ? 1 : 0) + ((b != a && rem_uses[b] == 1) ? 1 : 0);
            int creates = (rem_uses[n_starts + u] > 0) ? 1 : 0;
            double sc = double(freed - creates) * 10.0 - double(rem_uses[n_starts + u]) * 0.25;
            if (randomized) sc += (rng.u01() - 0.5) * 6.0;
            if (sc > best_sc) {
                best_sc = sc;
                best_pos = p;
            }
        }
        int u = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();
        ord.push_back(u);

        int a = a_idx[u], b = b_idx[u];
        rem_uses[a]--;
        if (b != a) rem_uses[b]--;
        for (int ch : children[n_starts + u]) {
            if (--indeg[ch] == 0) ready.push_back(ch);
        }
    }
    return ord;
}

} // namespace cpu_packer_internal

extern "C" {

#ifdef USE_REAL_PACK_SA48
extern "C" int pack_sa_48_solve(
    int n_starts, int n_recs,
    const int* a_idx, const int* b_idx,
    int max_iters, int num_threads, uint64_t seed, int target_regs,
    int* out_order
);
#else
inline int pack_sa_48_solve(
    int n_starts, int n_recs,
    const int* a_idx, const int* b_idx,
    int max_iters, int /*num_threads*/, uint64_t seed, int target_regs,
    int* out_order
) {
    using namespace cpu_packer_internal;
    if (n_recs <= 0) return 0;

    SplitMix64 rng(seed);
    std::vector<int> best_ord = list_schedule_minlive(n_starts, n_recs, a_idx, b_idx, rng, false);
    if ((int)best_ord.size() != n_recs) return 999;
    int best_pk = compute_peak_live(n_starts, n_recs, a_idx, b_idx, best_ord);

    // Multi-start randomized min-live list scheduling
    int restarts = std::min(24, std::max(6, max_iters / 8000));
    for (int r = 0; r < restarts && best_pk > target_regs; ++r) {
        auto cand = list_schedule_minlive(n_starts, n_recs, a_idx, b_idx, rng, true);
        if ((int)cand.size() == n_recs) {
            int pk = compute_peak_live(n_starts, n_recs, a_idx, b_idx, cand);
            if (pk < best_pk) {
                best_pk = pk;
                best_ord.swap(cand);
            }
        }
    }

    // Fast adjacent-swap topological SA if still above target_regs
    if (best_pk > target_regs) {
        std::vector<int> cur = best_ord;
        int cur_pk = best_pk;
        int steps = std::min(max_iters, 60000);
        for (int it = 0; it < steps && best_pk > target_regs; ++it) {
            int p = int(rng.next() % uint64_t(std::max(1, n_recs - 1)));
            int u = cur[p], v = cur[p + 1];
            // Check dependency: v cannot depend on u
            if (a_idx[v] == n_starts + u || b_idx[v] == n_starts + u) continue;
            std::swap(cur[p], cur[p + 1]);
            int npk = compute_peak_live(n_starts, n_recs, a_idx, b_idx, cur);
            double temp = 1.5 * (1.0 - double(it) / double(steps)) + 0.05;
            if (npk <= cur_pk || rng.u01() < std::exp(double(cur_pk - npk) / temp)) {
                cur_pk = npk;
                if (cur_pk < best_pk) {
                    best_pk = cur_pk;
                    best_ord = cur;
                }
            } else {
                std::swap(cur[p], cur[p + 1]);
            }
        }
    }

    for (int i = 0; i < n_recs; ++i) out_order[i] = best_ord[i];
    return best_pk;
}

#endif

inline int cpu_schedule_and_allocate(
    const uint64_t* starts, int n_starts,
    const uint64_t* /*targets*/, int /*n_targets*/,
    uint64_t /*limit*/,
    const uint8_t* in_ops, const uint64_t* in_a, const uint64_t* in_b, const uint64_t* in_out, int n_recs,
    int tries, int /*beam_width*/, uint64_t seed,
    uint8_t* out_ops, uint8_t* out_a, uint8_t* out_b, uint8_t* out_dst
) {
    using namespace cpu_packer_internal;
    if (n_recs <= 0) return 0;

    std::unordered_map<uint64_t, int> vid;
    vid.reserve(size_t(n_starts + n_recs) * 2);
    for (int i = 0; i < n_starts; ++i) vid[starts[i]] = i;

    std::vector<int> a_idx(n_recs), b_idx(n_recs);
    for (int i = 0; i < n_recs; ++i) {
        auto ia = vid.find(in_a[i]);
        auto ib = vid.find(in_b[i]);
        if (ia == vid.end() || ib == vid.end()) return -1;
        a_idx[i] = ia->second;
        b_idx[i] = ib->second;
        vid[in_out[i]] = n_starts + i;
    }

    std::vector<int> ord(n_recs);
    int pk = pack_sa_48_solve(n_starts, n_recs, a_idx.data(), b_idx.data(), tries * 1500, 1, seed, 48, ord.data());
    if (pk > 48) return -1;

    // Linear-scan 48-register allocation along ord
    const int tot = n_starts + n_recs;
    std::vector<int> last_use(tot, -1);
    for (int t = 0; t < n_recs; ++t) {
        int u = ord[t];
        last_use[a_idx[u]] = t;
        last_use[b_idx[u]] = t;
    }

    int reg_of[4096];
    for (int i = 0; i < tot && i < 4096; ++i) reg_of[i] = -1;
    bool used[48] = {};
    for (int i = 0; i < n_starts && i < 48; ++i) {
        reg_of[i] = i;
        used[i] = (last_use[i] >= 0);
    }

    for (int t = 0; t < n_recs; ++t) {
        int u = ord[t];
        int ra = reg_of[a_idx[u]];
        int rb = reg_of[b_idx[u]];
        if (ra < 0 || rb < 0) return -1;

        int dst = -1;
        if (last_use[a_idx[u]] == t) {
            dst = ra;
            used[ra] = false;
        }
        if (b_idx[u] != a_idx[u] && last_use[b_idx[u]] == t) {
            used[rb] = false;
            if (dst < 0) dst = rb;
        }
        if (dst < 0) {
            for (int r = 0; r < 48; ++r) {
                if (!used[r]) { dst = r; break; }
            }
        }
        if (dst < 0) return -1;

        out_ops[t] = in_ops[u];
        out_a[t]   = uint8_t(ra);
        out_b[t]   = uint8_t(rb);
        out_dst[t] = uint8_t(dst);

        if (last_use[n_starts + u] > t) {
            reg_of[n_starts + u] = dst;
            used[dst] = true;
        } else {
            used[dst] = false;
        }
    }
    return n_recs;
}

} // extern "C"
