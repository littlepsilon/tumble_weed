// cpp/cli/optimize_dag_search.cpp
// Pure-CPU Multi-Threaded DAG Search & Rewriting Engine:
//   - Lock-free Thread-Local Cache-Resident CPU Deep-Oracle (CpuCandidateOracle : CandidateOracle)
//   - Recursive Deep IDDFS (depth 1..7) + Multi-Target Shared-Hub Coupled IDDFS + Partial Graver Gauge
//   - Structural Potential Phi(V) + Decoupled RegisterScheduler + Cube48Repair v5 + Persistent-e0 Barrier Tunneling
//   - Optional Pure-CPU 48-Reg Packer Fallback (-DNO_EXT_PACKER) for standalone builds
//
// Usage:
//   v3_tunnel_cpu --jobs jobs.txt --puzzles data/puzzles.csv --cpu-oracle balanced --secs 60 --threads 12
//                 --cfg v3.cfg --out results.txt [--repair 15] [--tunnel] [--emit-raw-best]

#include <numeric>
#include <condition_variable>
#include <unordered_map>
#include <unordered_set>
#include "dag_walk.hpp"
#include "repair.hpp"
#include "register_overflow_repair.hpp"
#include "adaptive_fit.hpp"
#include "cpu_oracle.hpp"
#ifdef NO_EXT_PACKER
#include "cpu_packer_fallback.hpp"
#else
extern "C" {
int cpu_schedule_and_allocate(
    const uint64_t* starts, int n_starts,
    const uint64_t* targets, int n_targets,
    uint64_t limit,
    const uint8_t* in_ops, const uint64_t* in_a, const uint64_t* in_b, const uint64_t* in_out, int n_recs,
    int tries, int beam_width, uint64_t seed,
    uint8_t* out_ops, uint8_t* out_a, uint8_t* out_b, uint8_t* out_dst
);
int pack_sa_48_solve(
    int n_starts, int n_recs,
    const int* a_idx, const int* b_idx,
    int max_iters, int num_threads, uint64_t seed, int target_regs,
    int* out_order
);
}
#endif

// ---- Lossless Exact Value-Set -> Recent-First 3-DAG -> 48-Reg `pack_sa_48` Cascade ----
struct V3DagRec {
    char op;
    uint8_t op_code;
    u64 a, b, out;
};

static bool v3_extract_dag_exact(const Puzzle& P, const std::vector<u64>& vset, std::vector<V3DagRec>& out_dag, uint64_t order_seed = 0) {
    out_dag.clear();
    std::unordered_set<u64> have(P.start.begin(), P.start.end());
    std::vector<u64> rem;
    rem.reserve(vset.size());
    for (u64 v : vset) if (!have.count(v)) rem.push_back(v);

    std::vector<u64> have_list(P.start.begin(), P.start.end());
    bool ch = true;
    uint64_t rng_s = order_seed;
    auto next_r = [&]() {
        rng_s += 0x9e3779b97f4a7c15ULL;
        uint64_t x = rng_s;
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    while (ch && !rem.empty()) {
        ch = false;
        std::vector<u64> next_rem;
        for (u64 v : rem) {
            if (have.count(v)) continue;
            bool ok = false;
            V3DagRec rec{};
            if (v == 1ULL && !have_list.empty()) {
                rec = {'/', 3, have_list.back(), have_list.back(), 1ULL};
                ok = true;
            }
            int hl_n = (int)have_list.size();
            int start_i = (order_seed == 0) ? (hl_n - 1) : (int)(next_r() % (uint64_t)std::max(1, hl_n));
            for (int step = 0; step < hl_n && !ok; ++step) {
                int i = (order_seed == 0) ? (hl_n - 1 - step) : ((start_i + step) % hl_n);
                u64 a = have_list[i];
                if (v > a && have.count(v - a)) { rec = {'+', 0, a, v - a, v}; ok = true; }
                else if (a > v && have.count(a - v)) { rec = {'-', 1, a, a - v, v}; ok = true; }
                else if (a <= P.L - v && have.count(v + a)) { rec = {'-', 1, v + a, a, v}; ok = true; }
                else if (a >= 2 && v > a && (v % a) == 0 && have.count(v / a)) { rec = {'*', 2, a, v / a, v}; ok = true; }
                else if (a >= 2 && v <= P.L / a && have.count(v * a)) { rec = {'/', 3, v * a, a, v}; ok = true; }
                else if (v >= 2 && a > v && (a % v) == 0 && have.count(a / v)) { rec = {'/', 3, a, a / v, v}; ok = true; }
            }
            if (ok) {
                have.insert(v);
                have_list.push_back(v);
                out_dag.push_back(rec);
                ch = true;
            } else {
                next_rem.push_back(v);
            }
        }
        rem.swap(next_rem);
    }
    for (u64 t : P.targets) if (!have.count(t)) return false;

    std::unordered_map<u64, int> prod;
    for (int i = 0; i < (int)out_dag.size(); ++i) prod[out_dag[i].out] = i;
    std::unordered_set<u64> sset(P.start.begin(), P.start.end());
    std::vector<uint8_t> live(out_dag.size(), 0);
    std::vector<int> stk;
    for (u64 t : P.targets) if (!sset.count(t) && prod.count(t)) stk.push_back(prod[t]);
    while (!stk.empty()) {
        int idx = stk.back(); stk.pop_back();
        if (live[idx]) continue;
        live[idx] = 1;
        const auto& r = out_dag[idx];
        if (!sset.count(r.a) && prod.count(r.a) && !live[prod[r.a]]) stk.push_back(prod[r.a]);
        if (!sset.count(r.b) && prod.count(r.b) && !live[prod[r.b]]) stk.push_back(prod[r.b]);
    }
    std::vector<V3DagRec> pruned;
    pruned.reserve(out_dag.size());
    for (int i = 0; i < (int)out_dag.size(); ++i) if (live[i]) pruned.push_back(out_dag[i]);
    out_dag.swap(pruned);
    return true;
}

static bool v3_alloc_along_order_48(const Puzzle& P, const std::vector<V3DagRec>& dag, const std::vector<int>& ord, std::vector<Instruction>& out) {
    int n = (int)ord.size();
    std::unordered_map<u64, int> last_use;
    for (int t = 0; t < n; ++t) {
        const auto& r = dag[ord[t]];
        last_use[r.a] = t;
        last_use[r.b] = t;
    }
    std::unordered_map<u64, int> live;
    std::vector<uint8_t> used_reg(48, 0);
    for (int i = 0; i < (int)P.start.size(); ++i) {
        if (last_use.count(P.start[i])) {
            live[P.start[i]] = i;
            used_reg[i] = 1;
        }
    }
    std::vector<int> free_regs;
    for (int r = 47; r >= 0; --r) if (!used_reg[r]) free_regs.push_back(r);

    out.clear();
    out.reserve(n);
    for (int t = 0; t < n; ++t) {
        const auto& r = dag[ord[t]];
        auto ita = live.find(r.a), itb = live.find(r.b);
        if (ita == live.end() || itb == live.end()) return false;
        int ia = ita->second, ib = itb->second;
        if (last_use[r.a] == t) { free_regs.push_back(ia); live.erase(r.a); }
        if (r.b != r.a && last_use[r.b] == t) { free_regs.push_back(ib); live.erase(r.b); }
        if (free_regs.empty()) return false;
        int dst = free_regs.back();
        free_regs.pop_back();
        out.push_back({r.op, ia, ib, dst});
        if (last_use.count(r.out) && last_use[r.out] > t) {
            live[r.out] = dst;
        } else {
            free_regs.push_back(dst);
        }
    }
    return validateProg(P, out) == n;
}

static bool v3_pack_vset_sa48(
    const Puzzle& P, const std::vector<u64>& vset, int max_len,
    uint64_t seed, int sa_iters, int sa_thr, std::vector<Instruction>& out
) {
    for (int dtry = 0; dtry < 3; ++dtry) {
        std::vector<V3DagRec> dag;
        if (!v3_extract_dag_exact(P, vset, dag, dtry == 0 ? 0ULL : (seed + (uint64_t)dtry * 0x517cc1b727220a95ULL))) continue;
        int n = (int)dag.size();
        if (n == 0 || n > max_len) continue;

        std::vector<uint8_t> ops(n), oo(n + 32), oa(n + 32), ob(n + 32), od(n + 32);
        std::vector<uint64_t> va(n), vb(n), vo(n);
        for (int i = 0; i < n; ++i) { ops[i] = dag[i].op_code; va[i] = dag[i].a; vb[i] = dag[i].b; vo[i] = dag[i].out; }
        static const char OPCH[4] = {'+', '-', '*', '/'};
        int res = cpu_schedule_and_allocate(
            reinterpret_cast<const uint64_t*>(P.start.data()), (int)P.start.size(),
            reinterpret_cast<const uint64_t*>(P.targets.data()), (int)P.targets.size(), P.L,
            ops.data(), va.data(), vb.data(), vo.data(), n,
            24, 24, seed + dtry * 131ULL, oo.data(), oa.data(), ob.data(), od.data()
        );
        if (res > 0 && res <= max_len) {
            std::vector<Instruction> cand(res);
            for (int i = 0; i < res; ++i) cand[i] = {OPCH[oo[i] & 3], (int)oa[i], (int)ob[i], (int)od[i]};
            if (validateProg(P, cand) == res) { out.swap(cand); return true; }
        }

        int s = (int)P.start.size();
        std::unordered_map<u64, int> vid;
        for (int i = 0; i < s; ++i) vid[P.start[i]] = i;
        std::vector<int> a_idx(n), b_idx(n);
        bool ok_idx = true;
        for (int i = 0; i < n; ++i) {
            if (!vid.count(dag[i].a) || !vid.count(dag[i].b)) { ok_idx = false; break; }
            a_idx[i] = vid[dag[i].a];
            b_idx[i] = vid[dag[i].b];
            vid[dag[i].out] = s + i;
        }
        if (!ok_idx) continue;
        std::vector<int> ord(n);
        int pk = pack_sa_48_solve(s, n, a_idx.data(), b_idx.data(), sa_iters, sa_thr, seed + dtry * 9973ULL, 48, ord.data());
        if (pk <= 48) {
            std::vector<Instruction> cand;
            if (v3_alloc_along_order_48(P, dag, ord, cand)) {
                out.swap(cand);
                return true;
            }
        }
    }
    return false;
}

static double v3_jaccard(const std::vector<u64>& a, const std::vector<u64>& b) {
    if (a.empty() && b.empty()) return 1.0;
    std::unordered_set<u64> sa(a.begin(), a.end());
    size_t inter = 0;
    for (u64 v : b) if (sa.count(v)) inter++;
    size_t uni = sa.size() + b.size() - inter;
    return uni ? (double)inter / (double)uni : 1.0;
}

static map<string, Puzzle> loadPuzzles(const string& path) {
    ifstream f(path);
    string line;
    map<string, Puzzle> out;
    getline(f, line);
    while (getline(f, line)) {
        if (line.empty()) continue;
        size_t c1 = line.find(',');
        string id = line.substr(0, c1);
        size_t a1 = line.find('[', c1), b1 = line.find(']', a1);
        size_t a2 = line.find('[', b1), b2 = line.find(']', a2);
        Puzzle p;
        p.id = id;
        p.start = parseList(line.substr(a1, b1 - a1 + 1));
        p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1);
        p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1));
        out[id] = p;
    }
    return out;
}

struct Job {
    string id;
    double secs = 30.0;
    u64 seed = 1;
    vector<Instruction> prog;
    int cfg = 0;
    bool isUnion = false;
    bool isTunnel = false;
    bool isMultiSeed = false;
    bool isScreen = false;
    int targetBest = 0;
    vector<u64> initVals;
    vector<vector<u64>> seedVals;
};

struct Cfg {
    string name = "-";
    map<string, double> kv;
    double get(const string& k, double d) const {
        auto it = kv.find(k);
        return it == kv.end() ? d : it->second;
    }
};

struct HyperGC : Walker {
    double shi = 3.0, slo = 0.015, cycT = 20.0, rbShare = 0.78;
    bool keepBest = true;
    double deepEvery = 0.025;
    bool gcm = true;
    bool evMode = true;
    bool chkMode = getenv("HYPER_CHK") != nullptr;
    atomic<int>* gpuGate = nullptr;
    int oracle_max_slots = 4;
    ll nDeep = 0, nAdd = 0, nRem = 0, nTry = 0, nRb = 0, nBad = 0;
    ll nBasinHops = 0, nSa48Try = 0, nSa48Win = 0;
    double upMax = 0.0, upRefS = 0.0;
    int bestPeak = 999;
    ll bestArea = (1LL << 60);
    int cyc = 0;
    vector<int> ends;

    HyperGC(const Puzzle& p, u64 s) : Walker(p, s) {}
    ~HyperGC() { delete qz; }

    void evRemove() {
        int u = pickM();
        nTry++;
        if (!tryRemove(u)) { nBad++; touchR(); return; }
        recZeroed = false;
        commitRemove(u);
        recZeroed = true;
        rRemoved(u);
        nRem++;
    }

    // Potential-guided addOne(): tournament over pt.cand biased by Phi(w) on sub-220 graphs
    // (on >=220-node graphs near the 48-reg wall, keep uniform to avoid long-span register blowup).
    bool addOne() {
        syncPairs();
        if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())];
        if (phiWeight > 0.0 && nal < 220 && pt.cand.size() > 8) {
            double bestSc = phiValueScore(w);
            int kTourn = (wSel > 0) ? abs(wSel) : 3;
            for (int q = 0; q < kTourn; ++q) {
                u64 w2 = pt.cand[rng(pt.cand.size())];
                double sc2 = phiValueScore(w2);
                if (sc2 > bestSc) { w = w2; bestSc = sc2; }
            }
        } else if (wSel) {
            for (int q = 0; q < abs(wSel); q++) {
                u64 w2 = pt.cand[rng(pt.cand.size())];
                bool more = pt.count(w2) > pt.count(w);
                if (wSel > 0 ? more : w2 > w) w = w2;
            }
        }
        if (w > L || look(w) >= 0) return false;
        enumerate(w);
        bool der = (w == 1);
        for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        if (gNow < 1 && (w >> 14) && !(w >> 28) && (!gPriv || rel.size() == 2) && rng.u() >= gNow) {
            nGate++;
            return false;
        }
        int s = addFull(w);
        double pm = -1, um = 1e18;
        int t = sup[s];
        if (t >= 0) {
            int m3[3] = {ta[t], tb[t], tc[t]};
            for (int y : m3) if (y != s) pm = max(pm, posv[y]);
        }
        for (int t2 : inc[s]) {
            int n3[3] = {ta[t2], tb[t2], tc[t2]};
            for (int y : n3) if (y != s && posv[y] > pm) um = min(um, posv[y]);
        }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        nAdd++;
        rAdded(s);
        return true;
    }

    void remOne() {
        int u = al[rng(nal)];
        if (!removable(u) || u == one) return;
        nTry++;
        if (tryRemove(u)) { commitRemove(u); zeroed.clear(); rRemoved(u); nRem++; }
    }

    string ckpt;
    double lastCk = 0;
    bool resumed = false;
    void saveCk(double el) { (void)el; }
    double loadCk() { return 0; }

    // Include our orthogonal Deep IDDFS + Joint Shared-Hub IDDFS + Partial Graver Basis Gauge Transforms!
#include "iddfs_walk.hpp"
#include "graver_gauge.hpp"

    // Main cooling loop combining:
    //  1) SIMD event-driven GC addOne/evRemove + rebuildMove (deepNear + Horner + bridge)
    //  2) Lock-free CPU Deep-Oracle (CpuCandidateOracle) deepMove (single + multi group + K_kept)
    //  3) Deep Recursive IDDFS (depth 1..7 + Dist-2 PDB + F1xF1 residual + TT)
    //  4) Multi-Target Shared-Hub Coupled IDDFS (k=2)
    //  5) Adaptive stagnation boost: when plateaued, double IDDFS + Joint + GPU multi frequency!
    void coolLoop(double c0, double T, double hi, double lo) {
        double shrT0 = clk(), shrU0 = shrT;
        double s = hi;
        double lastDeep = c0, lastIddfs = c0, lastJoint = c0, lastGrav = c0;
        gcMode = gcm;
        bool did = false;
        int minSeenC = cost();
        double lastImpT = c0;

        u64 tc0 = __rdtsc();
        double tEv = 0, tRb = 0, pRb = pRbL > 0 ? pRbL : min(1.0, rbShare);
        const ll nRb0 = nRb;
        u64 tl = tc0;
        ll evs = 0;

        for (ll it = 0;; it++) {
            if ((it & 31) == 0 || did) {
                double tn = clk();
                double fr = (tn - c0) / max(0.05, T);
                if (fr >= 1.0) break;

                int curC = cost();
                if (curC < minSeenC) { minSeenC = curC; lastImpT = tn; }
                else if (earlyStopSecs > 0.0 && fr >= 0.45 && (tn - lastImpT) >= earlyStopSecs) break;

                bool stagnant = (tn - lastImpT) > max(1.5, T * 0.18);
                double effDeepEvery = stagnant ? deepEvery * 0.65 : deepEvery;
                double effIddfsEvery = stagnant ? iddfsEvery * 0.55 : iddfsEvery;
                double effJointEvery = stagnant ? jointEvery * 0.55 : jointEvery;
                double effGravEvery = stagnant ? graverEvery * 0.50 : graverEvery;
                double effMultiP = stagnant ? min(0.65, multiP + 0.18) : multiP;

                did = false;
                if (nucMode && hi > nucS && nucS > lo) {
                    // 3-Segment Phase-Transition Schedule:
                    //   [0.00, 0.16]: Fast Liquid Melt (hi -> nucS) to dissolve old scaffold to J<5%
                    //   [0.16, 0.82]: Ultra-Slow Crystal Nucleation (nucS -> 0.08) — 3x longer nucleation window!
                    //   [0.82, 1.00]: Crisp Final Freeze (0.08 -> lo)
                    const double sMid = max(lo * 2.0, 0.08);
                    if (fr < 0.16) {
                        double u = fr / 0.16;
                        s = hi * pow(nucS / hi, u);
                    } else if (fr < 0.82) {
                        double u = (fr - 0.16) / 0.66;
                        s = nucS * pow(sMid / nucS, u);
                    } else {
                        double u = (fr - 0.82) / 0.18;
                        s = sMid * pow(lo / sMid, u);
                    }
                } else {
                    s = hi * pow(lo / hi, schP == 1 ? fr : pow(fr, schP));
                }
                sNow = s;
                double gcUpBase = min(0.5, s / max((size_t)50, pt.cand.size()));
                double refHi = (upRefS > 0.0) ? upRefS : max(1e-6, hi);
                gcUp = (upMax > 0.0) ? max(gcUpBase, min(0.45, upMax * (s / refHi))) : gcUpBase;
                gNow = gHot >= 1 || s <= 0.5 ? 1 : s >= 1 ? gHot : gHot + (1 - gHot) * (1 - s) * 2;

                if (shrShare > 0) {
                    if (s >= shrS) shrT0 = tn;
                    else if (shrT - shrU0 < shrShare * (tn - shrT0)) { shrinkCopy(); tl = __rdtsc(); }
                }

                // 1) Lock-free CPU Deep-Oracle (CpuCandidateOracle) (single & multi-target K_kept) — temperature-gated by s <= sDeep!
                // Acquire slot BEFORE entering deepMove() so walk.h's internal CAS can NEVER fail after computeRmMulti()!
                if (gpu && s <= sDeep && tn - lastDeep > effDeepEvery) {
                    int r = -1;
                    bool gotSlot = false;
                    if (gpuGate) {
                        int cur = gpuGate->load(memory_order_relaxed);
                        while (cur < oracle_max_slots && !gpuGate->compare_exchange_weak(cur, cur + 1, memory_order_acquire)) {}
                        gotSlot = (cur < oracle_max_slots);
                    } else {
                        gotSlot = true;
                    }
                    if (gotSlot) {
                        r = deepMove(rng.u() < effMultiP);
                        if (gpuGate) gpuGate->fetch_sub(1, memory_order_release);
                    }
                    if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after deepMove cost=%d\n", cost()); abort(); }
                    lastDeep = r < 0 ? tn - effDeepEvery + 0.003 : clk();
                    if (r >= 0) {
                        nDeep++;
                        did = true;
                        if (r > 0 && cost() < min(best, shrBest)) shrinkCopy();
                    }
                    tl = __rdtsc();
                }

                // 2) Deep Recursive IDDFS (depth 1..7 on heavy cones f >= iddfsMinF) — temperature-gated by s <= sIddfs!
                tn = clk();
                if (iddfsEvery > 0.0 && s <= sIddfs && tn - lastIddfs > effIddfsEvery) {
                    int r = iddfsHeavyConeMove();
                    if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after iddfsHeavyConeMove cost=%d\n", cost()); abort(); }
                    lastIddfs = clk();
                    if (r > 0) {
                        did = true;
                        if (r >= 2 && cost() < min(best, shrBest)) shrinkCopy();
                    }
                    tl = __rdtsc();
                }

                // 3) Multi-Target Shared-Hub Coupled IDDFS (k = 2) — temperature-gated by s <= sIddfs!
                tn = clk();
                if (jointEvery > 0.0 && s <= sIddfs && tn - lastJoint > effJointEvery) {
                    int r = jointHubIddfsMove();
                    if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after jointHubIddfsMove cost=%d\n", cost()); abort(); }
                    lastJoint = clk();
                    if (r > 0) {
                        did = true;
                        if (r >= 2 && cost() < min(best, shrBest)) shrinkCopy();
                    }
                    tl = __rdtsc();
                }

                // 4) Partial Graver Basis Multi-Consumer Hub Gauge Transform (Ag = 0!) — temperature-gated by s <= sGrav!
                tn = clk();
                if (graverEvery > 0.0 && s <= sGrav && tn - lastGrav > effGravEvery) {
                    int r = graverGaugeMove();
                    if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after graverGaugeMove cost=%d\n", cost()); abort(); }
                    lastGrav = clk();
                    if (r > 0) {
                        did = true;
                        if (r >= 2 && cost() < min(best, shrBest)) shrinkCopy();
                    }
                    tl = __rdtsc();
                }

                if (rbShare > 0 && rbShare < 1 && nRb - nRb0 > 20 && tEv > 0) {
                    double ce = tEv / max<ll>(1, evs), cr = tRb / (nRb - nRb0);
                    pRb = min(1.0, rbShare / (1 - rbShare) * ce / cr * (tRb < rbShare / (1 - rbShare) * tEv ? 1.25 : 0.8));
                }
            }

            if (evMode) {
                ensureR();
                double tot = s + nM;
                if (!nM || rng.u() * tot < s) { addOne(); if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after addOne cost=%d\n", cost()); abort(); } }
                else { evRemove(); if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after evRemove cost=%d\n", cost()); abort(); } }
            } else {
                double tot = s + nal;
                if (rng.u() * tot < s) addOne();
                else remOne();
            }
            evs++;

            if (rbShare > 0 && rng.u() < pRb) {
                u64 t1 = __rdtsc();
                tEv += (double)(t1 - tl);
                rebuildMove();
                if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN after rebuildMove cost=%d\n", cost()); abort(); }
                nRb++;
                tl = __rdtsc();
                tRb += (double)(tl - t1);
            }
        }
        pRbL = pRb;
    }

    // ---- Decoupled RegisterScheduler (libpack_sa_48 + Belady remat) + Stage 3 Low-Pressure Filter Gate + Cube48 v5 ----
    struct RawEntry {
        double e0;
        vector<u64> S;
        vector<u64> sortedKey;
    };
    double repSecs = 20.0;
    map<int, vector<RawEntry>> raw;
    int rawMin = 1 << 30, repLen = 0, repTry = 0;
    double repT = 0;
    ll nUnfit = 0;
    bool tunnelMode = false;
    double maxRawE0 = 1e9;
    int bestRawLen = 1 << 30;
    double bestRawE0 = 1e18;
    vector<u64> bestRawSet;

    bool place(vector<Instruction>& out, double secs, int tries, int rematCap = 0, double* outBCur = nullptr) {
        RegisterScheduler z(*this);
        bool ok = z.run(out, secs, tries, rematCap);
        if (outBCur) {
            *outBCur = z.bCur;
            // Export the best low-overflow topological order discovered during place() directly into posv[]!
            if (!ok && !z.bSeq.empty()) {
                z.restoreBest();
                z.exportOrder();
            }
        }
        return ok;
    }

    // Stage 3 Low-Pressure Elite Reservoir: keeps top-16 LOWEST-e0 distinct sets per size `c`
    // (never randomly overwrites low-overflow gems with tangled high-e0 sets!)
    void noteRaw(int c, const vector<u64>& S, int lim, double estE0 = 1e18) {
        nUnfit++;
        rawMin = min(rawMin, c);
        if (c < lim && estE0 <= maxRawE0) {
            if (c < bestRawLen || (c == bestRawLen && estE0 < bestRawE0)) {
                bestRawLen = c;
                bestRawE0 = estE0;
                bestRawSet = S;
            }
        }
        if (c >= lim) return;
        auto& v = raw[c];
        vector<u64> q = S;
        sort(q.begin(), q.end());
        for (auto& e : v) {
            if (e.sortedKey == q) {
                if (estE0 < e.e0) { e.e0 = estE0; e.S = S; }
                return;
            }
        }
        static constexpr size_t RAW_CAP = 16;
        if (v.size() < RAW_CAP) {
            v.push_back({estE0, S, move(q)});
        } else {
            // Replace strictly the WORST (highest e0) entry if new candidate has lower overflow!
            size_t worstIdx = 0;
            for (size_t i = 1; i < v.size(); i++) {
                if (v[i].e0 > v[worstIdx].e0) worstIdx = i;
            }
            if (estE0 < v[worstIdx].e0) {
                v[worstIdx] = {estE0, S, move(q)};
            }
        }
        while (!raw.empty() && raw.rbegin()->first >= lim) raw.erase(prev(raw.end()));
    }

    void finish(double secs) {
        double t0 = clk();
        int lim = min(best, shrBest);
        struct RawCand { int sz; double e0; vector<u64> S; };
        vector<RawCand> cands;

        // Stage 3 Gate: raw[sz] ALREADY stores exact RegisterScheduler bCur from place()!
        // Sort each size bucket by e0 ascending, run a fast instant-win check only on top-6 lowest-e0 sets!
        for (auto& kv : raw) {
            if (kv.first >= lim) break;
            auto& bucket = kv.second;
            sort(bucket.begin(), bucket.end(), [](const RawEntry& a, const RawEntry& b) { return a.e0 < b.e0; });
            size_t takeN = min<size_t>(bucket.size(), 6);
            for (size_t bi = 0; bi < takeN; bi++) {
                const auto& entry = bucket[bi];
                if (entry.e0 >= 1e17) continue;
                cands.push_back({kv.first, entry.e0, entry.S});
            }
        }
        if (cands.empty()) { repT = clk() - t0; return; }

        // Remat-Advantage + Online Bayesian AdaptiveFitModel Prioritization:
        // Sets with sz <= lim - 2 get -85 per explicit remat-split slot, plus continuous P_fit(sz) preference!
        auto& fitModel = halfwidth_fit::global_fit_model(48);
        sort(cands.begin(), cands.end(), [&](const RawCand& a, const RawCand& b) {
            double sa = a.e0 - 85.0 * max(0, (lim - 1) - a.sz) - 20.0 * fitModel.fit_prob(a.sz);
            double sb = b.e0 - 85.0 * max(0, (lim - 1) - b.sz) - 20.0 * fitModel.fit_prob(b.sz);
            return sa < sb;
        });

        // Build diverse top-3 repair slate: #1 best overall, plus guarantee the best raw<=lim-2 AND best lowest-e0!
        vector<RawCand> slate;
        slate.push_back(cands[0]);
        auto addUnique = [&](const RawCand& rc) {
            if (slate.size() >= 3) return;
            for (const auto& ex : slate) if (ex.sz == rc.sz && ex.S == rc.S) return;
            slate.push_back(rc);
        };
        // Ensure lowest-e0 candidate overall is included
        size_t minE0Idx = 0;
        for (size_t i = 1; i < cands.size(); i++) if (cands[i].e0 < cands[minE0Idx].e0) minE0Idx = i;
        addUnique(cands[minE0Idx]);
        // Ensure lowest-e0 candidate among minSz (remat-capable!) is included
        for (const auto& rc : cands) {
            if (rc.sz <= lim - 2) { addUnique(rc); break; }
        }
        for (const auto& rc : cands) addUnique(rc);
        cands.swap(slate);

        int minSz = cands[0].sz;
        for (auto& c : cands) minSz = min(minSz, c.sz);

        // Stage 0 (Lossless Fast Cascade): try recent-first 3-DAG `pack_sa_48` on top low-e0 candidates!
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (cands[ci].sz >= lim) continue;
            if (clk() - t0 > secs * 0.25) break;
            nSa48Try++;
            vector<Instruction> out;
            if (v3_pack_vset_sa48(P, cands[ci].S, lim - 1, jobSeed * 131ULL + nSa48Try * 37ULL, 220000, 8, out)) {
                nSa48Win++;
                fitModel.observe(cands[ci].sz, true);
                repLen = (int)out.size();
                best = repLen;
                bestProg = out;
                bestSet = cands[ci].S;
                lim = min(best, shrBest);
                if (repLen <= minSz) { repT = clk() - t0; return; }
            }
        }

        // Allocate concentrated budget: 55% to #1, 30% to #2, 15% to #3 modulated by AdaptiveFitModel
        const double weights[3] = {0.55, 0.30, 0.15};
        double remTot = max(0.1, secs - (clk() - t0));
        double effW[3] = {0.0, 0.0, 0.0};
        double wSum = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            double bScale = (i == 0) ? 1.0 : (0.45 + 0.55 * fitModel.budget_scale(cands[i].sz));
            effW[i] = weights[i] * bScale;
            wSum += effW[i];
        }

        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (cands[ci].sz >= lim) continue;
            // Skip hopeless high-overflow secondary candidates to eliminate wasted repair wall time!
            if (ci > 0 && cands[ci].e0 > 180.0 && cands[ci].sz >= lim - 1) continue;
            double rest = secs - (clk() - t0);
            if (rest < 0.10) break;
            double bud = min(rest, remTot * (effW[ci] / max(1e-9, wSum)));
            if (!loadSet(cands[ci].S)) continue;
            repTry++;
            vector<Instruction> out;
            // Stage A: fast libpack_sa_48 + Belady remat multi-derivation rescue
            {
                RegisterScheduler z(*this);
                if (z.packRescue(out, min(0.55, bud * 0.25), 140000, 5, lim) &&
                    (int)out.size() < lim && validateProg(P, out) == (int)out.size()) {
                    fitModel.observe(cands[ci].sz, true);
                    repLen = (int)out.size();
                    best = repLen;
                    bestProg = out;
                    bestSet = curSetOrdered();
                    lim = min(best, shrBest);
                    if (repLen <= minSz) break;
                }
            }
            double budLeft = min(secs - (clk() - t0), bud - 0.5);
            if (budLeft < 0.15 || cands[ci].sz >= lim) continue;
            // Stage B: Cube48 v5 Pinpoint Bottleneck-Cut Surgery + Ring Span Surgery + GPU Surgery + Explicit Remat-Split!
            Cube48Repair r(*this, lim, gpuGate, oracle_max_slots);
            const int b0 = best;
            const auto s0 = bestSet;
            const int cp = cap;
            const double ru = rbUpP;
            bool fit = r.run(out, budLeft, min(0.60, budLeft * 0.20));
            best = b0; bestSet = s0; cap = cp; rbUpP = ru;
            fitModel.observe(cands[ci].sz, fit && (int)out.size() < lim);
            if (fit && (int)out.size() < lim && validateProg(P, out) == (int)out.size()) {
                repLen = (int)out.size();
                best = repLen;
                bestProg = out;
                bestSet = curSetOrdered();
                lim = min(best, shrBest);
                if (getenv("HYPER_DBG_REP")) {
                    fprintf(stderr, "  [CUBE48 WIN!] %s raw=%d -> packed=%d (lim=%d) | gateE0=%.1f nUnfit=%lld | steps=%lld surg=%lld/%lld ring=%lld/%lld gpuSurg=%lld/%lld\n",
                            P.id.c_str(), cands[ci].sz, repLen, lim, cands[ci].e0, nUnfit, r.steps, r.surgAcc, r.surgCalls, r.ringSurgAcc, r.ringSurgCalls, r.oracle_surgery_accepted, r.oracle_surgery_calls);
                }
                if (repLen <= minSz) break;
            } else {
                // Persistent e0 Carry-Over: preserve Cube48's overflow-reduced graph back into raw[] for next tunnel wave!
                if (!r.bestESet.empty() && r.bestECost < lim && r.bestECur < cands[ci].e0 - 1.0) {
                    noteRaw(r.bestECost, r.bestESet, lim, r.bestECur);
                }
                if (getenv("HYPER_DBG_REP")) {
                    fprintf(stderr, "  [CUBE48_FAIL] %s raw=%d lim=%d gateE0=%.1f nUnfit=%lld e0=%.1f eBest=%.1f bestECur=%.1f(sz=%d) steps=%lld surg=%lld/%lld ring=%lld/%lld gpuSurg=%lld/%lld\n",
                            P.id.c_str(), cands[ci].sz, lim, cands[ci].e0, nUnfit, r.e0, r.eBest, r.bestECur, r.bestECost, r.steps, r.surgAcc, r.surgCalls, r.ringSurgAcc, r.ringSurgCalls, r.oracle_surgery_accepted, r.oracle_surgery_calls);
                }
            }
        }
        repT = clk() - t0;
    }

    // Measure (peak, area) of current value set after Cube48 exact compaction (Last-Read Sub + 7-Window DP).
    // Returns true if feasible (<= 48 regs) and fills outProg, outPeak, outArea, updating posv[] to compacted order!
    bool compactProfile(vector<Instruction>& outProg, int& outPeak, ll& outArea, double quickSecs = 0.08) {
        Cube48Repair cr(*this, cost() + 1, gpuGate, oracle_max_slots);
        vector<Instruction> tmp;
        bool ok = cr.s.run(tmp, quickSecs, 2, cost() + 1);
        if (!ok) cr.s.restoreBest();
        cr.substituteLastReads();
        cr.scheduleWindowsDP(7);
        cr.substituteLastReads();
        int pk = 0;
        ll ar = 0;
        for (int i = 0; i < cr.s.n; i++) {
            int lv = cr.s.c[i] + 1;
            if (lv > pk) pk = lv;
            ar += lv;
        }
        outPeak = pk;
        outArea = ar;
        if (cr.s.ov == 0 && cr.emitIf(outProg) && validateProg(P, outProg) == (int)outProg.size()) {
            cr.remember(); // align posv[] with compacted low-pressure schedule!
            return true;
        }
        if (ok && (int)tmp.size() == cost() && validateProg(P, tmp) == (int)tmp.size()) {
            outProg = move(tmp);
            return true;
        }
        return false;
    }

    void endCycle(bool fastPlace = false) {
        gcMode = false;
        pruneAll(-1);
        ends.push_back(cost());
        cyc++;
        int c = cost();
        int lim = min(best, shrBest);
        if (c < best) {
            vector<Instruction> out;
            double pSec = fastPlace ? 0.08 : 0.45;
            int pTry = fastPlace ? 2 : (1 << 30);
            double bCur = 1e18;
            if (place(out, pSec, pTry, lim, &bCur) && (int)out.size() < best) {
                halfwidth_fit::global_fit_model(48).observe(c, true);
                best = (int)out.size();
                bestProg = out;
                bestSet = curSetOrdered();
                bestPeak = 48;
                bestArea = (1LL << 60);
                // Immediately compact newly found shorter solution to open register headroom for next cycle!
                vector<Instruction> comp; int pk = 999; ll ar = (1LL << 60);
                if (compactProfile(comp, pk, ar, 0.06) && (int)comp.size() == best) {
                    bestProg = move(comp);
                    bestSet = curSetOrdered();
                    bestPeak = pk;
                    bestArea = ar;
                }
                if ((int)out.size() > c) noteRaw(c, curSetOrdered(), min(best, shrBest), bCur);
            } else {
                // Fast 3-DAG recent-first `pack_sa_48` rescue before declaring unfit!
                vector<u64> curS = curSetOrdered();
                nSa48Try++;
                if (v3_pack_vset_sa48(P, curS, best - 1, jobSeed * 97ULL + (u64)cyc * 31ULL + (u64)nSa48Try * 17ULL, fastPlace ? 90000 : 160000, fastPlace ? 4 : 6, out)) {
                    nSa48Win++;
                    halfwidth_fit::global_fit_model(48).observe(c, true);
                    best = (int)out.size();
                    bestProg = out;
                    bestSet = curS;
                    bestPeak = 48;
                    bestArea = (1LL << 60);
                } else {
                    halfwidth_fit::global_fit_model(48).observe(c, false);
                    stUnsched++;
                    noteRaw(c, curS, min(best, shrBest), bCur);
                }
            }
        } else if (c == best && !valOnly) {
            // Equal-length Basin-Escape Hop: compact via Cube48 (Last-Read Sub + 7-Window Exact DP)
            // and accept if strictly lower (peak, area) OR safe low-pressure (pk <= 46) neutral hop!
            vector<Instruction> comp;
            int pk = 999;
            ll ar = (1LL << 60);
            if (compactProfile(comp, pk, ar, 0.06) && (int)comp.size() == best) {
                bool strictBetter = (pk < bestPeak) || (pk == bestPeak && ar < bestArea);
                bool safeNeutralHop = (pk <= 46 && rng.u() < 0.45);
                if (strictBetter || safeNeutralHop) {
                    bestSet = curSetOrdered();
                    bestProg = move(comp);
                    if (strictBetter) { bestPeak = pk; bestArea = ar; }
                    nBasinHops++;
                }
            }
        }
    }

    double gHot = 1, gNow = 1;
    int gPriv = 1;
    ll nGate = 0;
    double shrShare = 0.03, shrS = 1.0, shrT = 0.0;
    int shrBest = 1 << 30;
    vector<Instruction> shrProg;
    vector<u64> shrSet;
    ll nShr = 0;
    HyperGC* qz = nullptr;

    void shrinkCopy() {
        double t = clk();
        if (!qz) qz = new HyperGC(P, jobSeed * 31 + 5);
        nShr++;
        if (qz->loadSet(curSetOrdered())) {
            qz->pruneAll(-1);
            int c = qz->cost();
            int lim = min(best, shrBest);
            if (c < lim) {
                vector<Instruction> out;
                double bCur = 1e18;
                if (qz->place(out, 0.08, 2, lim, &bCur) && (int)out.size() < shrBest) {
                    shrBest = (int)out.size();
                    shrProg = out;
                    shrSet = qz->curSetOrdered();
                    if ((int)out.size() > c) noteRaw(c, qz->curSetOrdered(), min(best, shrBest), bCur);
                } else {
                    noteRaw(c, qz->curSetOrdered(), min(best, shrBest), bCur);
                }
            }
        }
        shrT += clk() - t;
    }

    double pRbL = 0;
    double schP = 1.25;
    double shiRel = 0.0;
    double sIddfs = 1e9;
    double sGrav = 1e9;
    int ptN = 6;
    double ptSl = 0.45;
    double ptQuenchFrac = 0.16;
    int ptUnionEvery = 8;
    ll nPtSwaps = 0, nPtSwapTries = 0, nPtUnions = 0, nPtUnionWins = 0;
    ll nFunnelJumps = 0, nFunnelDistinct = 0;
    double funnelMinJac = 1.0;
    int funnelBestRaw = 1 << 30;
    double fnMelt = 1.2, fnQuench = 3.5, fnJacMax = 0.78;
    int nucMode = 0;
    double nucS = 5.0;
    int wSel = 0;
    int endBest = 0;
    int plan = 2, shN = 4;
    double rhS = 0.8, chFirst = 0.45, chLen = 0.14;
    bool valOnly = false;
    double earlyStopSecs = 0.0;
    u64 jobSeed = 0;

    // True Multi-Threaded Parallel Tempering (plan == 3):
    //   ptN concurrent replicas on a geometric temperature ladder [slo .. effShi].
    //   Hot replicas (s > sd) run at 100% pure SIMD melt speed; cold/warm replicas use Deep-Oracle+IDDFS+Graver.
    //   Exact Metropolis replica exchanges every ptSl seconds + periodic Cross-Replica Union on cold replicas!
    void runPT(double secs, const Cfg& C, u64 seed, const vector<vector<u64>>& extraSeeds) {
        double t0 = clk();
        if (best <= 0 || best > (1 << 29)) best = cost();
        if (bestSet.empty()) bestSet = curSetOrdered();
        startLen = best;

        const int R = max(2, ptN);
        double effShi = (shiRel > 0.0) ? min(140.0, max(shi, shiRel * (double)cost())) : shi;
        vector<double> sv(R);
        for (int i = 0; i < R; i++) sv[i] = slo * pow(effShi / max(1e-6, slo), (double)i / (R - 1));

        vector<HyperGC*> reps(R, nullptr);
        vector<int> at(R);
        for (int i = 0; i < R; i++) {
            HyperGC* w = new HyperGC(P, seed * 104729ULL + 31ULL * i + 7ULL);
            w->shi = shi; w->slo = slo; w->rbShare = rbShare; w->evMode = evMode;
            w->cap = cap; w->rbUpP = rbUpP; w->gpu = gpu; w->gpuMtx = gpuMtx;
            w->gpuGate = gpuGate; w->oracle_max_slots = oracle_max_slots;
            w->reuseRm = reuseRm; w->split2P = split2P; w->multiP = multiP;
            w->iddfsEvery = iddfsEvery; w->jointEvery = jointEvery; w->graverEvery = graverEvery;
            w->phiWeight = phiWeight; w->upMax = upMax; w->valOnly = true; // coordinator owns endCycle/packing!
            w->setCfg(C);
            w->upRefS = effShi; // scale uphill slack against full PT hot ceiling, NOT local slice temp!
            w->shrShare = 0.0; // coordinator harvests cold replicas centrally
            // Seed replicas: cold slot 0 always gets incumbent bestSet; warmer slots get orthogonal extraSeeds if provided!
            const vector<u64>* initS = &bestSet;
            if (i > 0 && !extraSeeds.empty()) {
                initS = &extraSeeds[(i - 1) % extraSeeds.size()];
            }
            if (!w->loadSet(*initS)) w->loadSet(bestSet);
            w->pruneAll(-1);
            w->best = best;
            w->bestSet = bestSet;
            w->startLen = best;
            reps[i] = w;
            at[i] = i;
        }

        // Persistent worker pool (reuse thread-local state per worker)
        mutex bMtx;
        condition_variable bCv;
        int epoch = 0;
        int doneCnt = 0;
        bool stopFlag = false;
        double sliceDur = ptSl;
        vector<double> curS(R, 0.01);
        vector<thread> pool;
        pool.reserve(R);
        for (int wi = 0; wi < R; wi++) {
            pool.emplace_back([&, wi]() {
                int myEpoch = 0;
                for (;;) {
                    {
                        unique_lock<mutex> lk(bMtx);
                        bCv.wait(lk, [&]() { return stopFlag || epoch > myEpoch; });
                        if (stopFlag) break;
                        myEpoch = epoch;
                    }
                    double myS = curS[wi];
                    double dur = sliceDur;
                    // Run fixed-s slice (or final quench when dur < 0 -> |dur| from myS to slo!)
                    if (dur > 0.0) {
                        reps[wi]->coolLoop(clk(), dur, myS, myS);
                    } else {
                        reps[wi]->coolLoop(clk(), -dur, myS, slo);
                        reps[wi]->gcMode = false;
                        reps[wi]->pruneAll(-1);
                    }
                    {
                        lock_guard<mutex> lk(bMtx);
                        doneCnt++;
                        if (doneCnt == R) bCv.notify_all();
                    }
                }
            });
        }

        auto runSliceAll = [&](double dur) {
            {
                lock_guard<mutex> lk(bMtx);
                sliceDur = dur;
                for (int t = 0; t < R; t++) curS[at[t]] = sv[t];
                doneCnt = 0;
                epoch++;
            }
            bCv.notify_all();
            unique_lock<mutex> lk(bMtx);
            bCv.wait(lk, [&]() { return doneCnt == R; });
        };

        double ptBudget = secs * (1.0 - max(0.05, min(0.35, ptQuenchFrac)));
        int sl = 0;
        while (clk() - t0 < ptBudget) {
            double rem = ptBudget - (clk() - t0);
            double d = min(ptSl, rem);
            if (d < 0.05) break;
            runSliceAll(d);
            sl++;

            // 1) Exact Metropolis Replica Exchange on alternating parity pairs
            for (int t = (sl & 1); t + 1 < R; t += 2) {
                int cLo = reps[at[t]]->cost();
                int cHi = reps[at[t + 1]]->cost();
                double delta = (log(sv[t + 1]) - log(sv[t])) * (double)(cLo - cHi);
                nPtSwapTries++;
                if (delta >= 0.0 || rng.u() < exp(delta)) {
                    swap(at[t], at[t + 1]);
                    nPtSwaps++;
                }
            }

            // 2) Harvest cold replicas (slots 0..min(3,R)-1) every 2 slices
            if ((sl & 1) == 0) {
                for (int t = 0; t < min(3, R); t++) {
                    HyperGC* w = reps[at[t]];
                    if (w->cost() <= best + 4) {
                        if (loadSet(w->curSetOrdered())) {
                            pruneAll(-1);
                            if (cost() < best) endCycle(true);
                        }
                    }
                }
            }

            // 3) Periodic Cross-Replica & Incumbent-Basin Union:
            //    Alternates splicing (cold0 U warm_k) and (cold0 U bestSet) so orthogonal valleys fuse immediately!
            if (ptUnionEvery > 0 && (sl % ptUnionEvery) == 0 && R >= 3) {
                int uStep = sl / ptUnionEvery;
                HyperGC* w0 = reps[at[0]];
                vector<u64> S0 = w0->curSetOrdered();
                vector<u64> S1;
                int c1Limit = best + 28;
                int c1Cost = 0;
                if ((uStep % 3) == 0 && !bestSet.empty()) {
                    S1 = bestSet;
                    c1Cost = best;
                } else {
                    int partnerSlot = 1 + (uStep % min(4, R - 1));
                    HyperGC* w1 = reps[at[partnerSlot]];
                    S1 = w1->curSetOrdered();
                    c1Cost = w1->cost();
                }
                if (w0->cost() <= best + 18 && c1Cost <= c1Limit) {
                    nPtUnions++;
                    vector<u64> U = S0;
                    U.insert(U.end(), S1.begin(), S1.end());
                    sort(U.begin(), U.end());
                    U.erase(unique(U.begin(), U.end()), U.end());
                    if ((int)U.size() + (int)P.start.size() < MV - 16) {
                        int bestColC = 1 << 30;
                        vector<u64> bestCol;
                        for (int ct = 0; ct < 8; ct++) {
                            if (!loadSet(U)) break;
                            pruneAll(-1);
                            int cc = cost();
                            if (cc < bestColC) { bestColC = cc; bestCol = curSetOrdered(); }
                        }
                        if (!bestCol.empty() && bestColC < min(w0->cost(), c1Cost)) {
                            nPtUnionWins++;
                            w0->loadSet(bestCol);
                            if (bestColC < best && loadSet(bestCol)) endCycle(true);
                        }
                    }
                }
            }
        }

        // 4) Final crisp parallel quench on ALL replicas from capped warm-cool temp -> slo!
        double qDur = max(1.0, secs - (clk() - t0));
        for (int t = 0; t < R; t++) {
            double capS = (t < 3) ? 0.50 : ((t < R / 2) ? 1.50 : 3.00);
            sv[t] = min(sv[t], capS);
        }
        runSliceAll(-qDur);

        {
            lock_guard<mutex> lk(bMtx);
            stopFlag = true;
        }
        bCv.notify_all();
        for (auto& th : pool) th.join();

        // Aggregate stats + harvest all quenched replicas + collect top-4 shortest quenched crystals
        vector<pair<int, vector<u64>>> quenched;
        for (int i = 0; i < R; i++) {
            HyperGC* w = reps[at[i]];
            nAdd += w->nAdd; nRem += w->nRem; nTry += w->nTry; nRb += w->nRb;
            nDeep += w->nDeep; stDeepGain += w->stDeepGain;
            stIddfsCalls += w->stIddfsCalls; stIddfsGain += w->stIddfsGain;
            stGravCalls += w->stGravCalls; stGravHits += w->stGravHits;
            stGravAcc += w->stGravAcc; stGravGain += w->stGravGain; stGravHops += w->stGravHops;
            if (loadSet(w->curSetOrdered())) {
                pruneAll(-1);
                int c = cost();
                quenched.push_back({c, curSetOrdered()});
                if (!valOnly) endCycle(false);
            }
            delete w;
        }
        sort(quenched.begin(), quenched.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // Post-Quench Cross-Crystal Pairwise Union among top-4 quenched crystals + incumbent bestSet!
        if (!valOnly && !quenched.empty()) {
            vector<vector<u64>> poolC;
            if (!bestSet.empty()) poolC.push_back(bestSet);
            for (const auto& q : quenched) {
                if (poolC.size() >= 5) break;
                bool dup = false;
                for (const auto& ex : poolC) if (v3_jaccard(ex, q.second) > 0.96) { dup = true; break; }
                if (!dup) poolC.push_back(q.second);
            }
            int cooledUnions = 0;
            for (size_t a = 0; a < poolC.size(); a++) {
                for (size_t b = a + 1; b < poolC.size(); b++) {
                    double jac = v3_jaccard(poolC[a], poolC[b]);
                    vector<u64> U = poolC[a];
                    U.insert(U.end(), poolC[b].begin(), poolC[b].end());
                    sort(U.begin(), U.end());
                    U.erase(unique(U.begin(), U.end()), U.end());
                    if ((int)U.size() + (int)P.start.size() >= MV - 16) continue;
                    nPtUnions++;
                    int bestColC = 1 << 30;
                    vector<u64> bestCol;
                    for (int ct = 0; ct < 12; ct++) {
                        if (!loadSet(U)) break;
                        pruneAll(-1);
                        int cc = cost();
                        if (cc < bestColC) { bestColC = cc; bestCol = curSetOrdered(); }
                    }
                    if (!bestCol.empty() && bestColC < best && loadSet(bestCol)) {
                        nPtUnionWins++;
                        endCycle(false);
                    } else if (!bestCol.empty() && jac < 0.85 && bestColC <= best + 4 && cooledUnions < 2 && loadSet(bestCol)) {
                        // Cooled U-Union micro-anneal (2.0s from 0.8 -> slo) to fuse cross-valley bridges!
                        cooledUnions++;
                        double oldRef = upRefS;
                        upRefS = 0.8;
                        coolLoop(clk(), 2.0, 0.8, slo);
                        upRefS = oldRef;
                        gcMode = false;
                        pruneAll(-1);
                        if (cost() < best) {
                            nPtUnionWins++;
                            endCycle(false);
                        }
                    }
                }
            }
        }
        if (!quenched.empty()) loadSet(quenched[0].second);
        cyc++;
    }

    // Plan 4: Funnel-Hopper (Coarse Basin Jump -> Ultra-Fast Funnel Quench Screening -> Parallel Cooled U-Union)
    // Exploits the funnel landscape: shallow melting snaps back to the same basin, so instead of slow single-basin
    // cooling, we run parallel threads doing rapid (1.2s pure-SIMD liquid melt -> 3.5s Deep-Oracle funnel quench)
    // probes to measure 25-40 distinct basin bottoms in ~18s, then fuse top diverse winners via parallel Cooled U-Union!
    void runFunnel(double secs, const Cfg& C, u64 seed) {
        double t0 = clk();
        if (best <= 0 || best > (1 << 29)) best = cost();
        if (bestSet.empty()) bestSet = curSetOrdered();
        startLen = best;

        const int R = max(2, ptN);
        double effShi = (shiRel > 0.0) ? min(140.0, max(shi, shiRel * (double)cost())) : shi;
        const double stage1Budget = secs * 0.72;

        struct BasinRec {
            int c;
            double jac;
            vector<u64> S;
        };
        mutex archMtx;
        vector<BasinRec> archive;
        archive.push_back({best, 1.0, bestSet});

        vector<HyperGC*> reps(R, nullptr);
        for (int i = 0; i < R; i++) {
            HyperGC* w = new HyperGC(P, seed * 104729ULL + 53ULL * i + 17ULL);
            w->shi = shi; w->slo = slo; w->rbShare = rbShare; w->evMode = evMode;
            w->cap = cap; w->rbUpP = rbUpP; w->gpu = gpu; w->gpuMtx = gpuMtx;
            w->gpuGate = gpuGate; w->oracle_max_slots = oracle_max_slots;
            w->reuseRm = false; w->split2P = split2P; w->multiP = multiP;
            w->iddfsEvery = iddfsEvery; w->jointEvery = jointEvery; w->graverEvery = graverEvery;
            w->phiWeight = phiWeight; w->upMax = upMax; w->valOnly = true;
            w->setCfg(C);
            w->shrShare = 0.0;
            w->loadSet(bestSet);
            w->pruneAll(-1);
            w->best = best;
            w->bestSet = bestSet;
            w->startLen = best;
            reps[i] = w;
        }

        // Stage 1+2: Concurrent Coarse Basin Jumps + Fast Funnel Quench Screening
        vector<thread> workers;
        workers.reserve(R);
        for (int wi = 0; wi < R; wi++) {
            workers.emplace_back([&, wi]() {
                HyperGC* w = reps[wi];
                // Diverse melt temperatures across workers: moderate-hot to super-hot liquid melt!
                const double tMult = 0.65 + 1.85 * ((double)wi / max(1, R - 1));
                const double jumpS = max(14.0, min(140.0, effShi * tMult));
                const double qStartS = min(4.0, max(2.2, sDeep));
                int round = 0;
                while (clk() - t0 < stage1Budget) {
                    double rem = stage1Budget - (clk() - t0);
                    double mDur = min(fnMelt * (0.85 + 0.35 * ((round + wi) % 3)), rem * 0.30);
                    double qDur = min(fnQuench, rem - mDur);
                    if (mDur < 0.20 || qDur < 0.80) break;

                    // Pick starting basin: round 0 from bestSet; later rounds alternate bestSet & diverse archive elite!
                    vector<u64> baseS = bestSet;
                    if (round > 0 && ((round + wi) & 1)) {
                        lock_guard<mutex> lk(archMtx);
                        if (archive.size() > 1) {
                            size_t pick = 1 + (size_t)w->rng(min<size_t>(archive.size() - 1, 8));
                            baseS = archive[pick].S;
                        }
                    }
                    if (!w->loadSet(baseS)) { round++; continue; }
                    w->gcMode = false;
                    w->pruneAll(-1);

                    // 1A: Coarse Liquid Melt (pure SIMD since jumpS >> sDeep/sIddfs/sGrav)
                    w->upRefS = jumpS;
                    w->coolLoop(clk(), mDur, jumpS, jumpS);

                    // 1B: Fast Funnel Quench (snaps rapidly to the new basin bottom!)
                    w->upRefS = qStartS;
                    w->coolLoop(clk(), qDur, qStartS, slo);
                    w->gcMode = false;
                    w->pruneAll(-1);

                    int c = w->cost();
                    vector<u64> candS = w->curSetOrdered();
                    double jac = v3_jaccard(candS, bestSet);

                    {
                        lock_guard<mutex> lk(archMtx);
                        nFunnelJumps++;
                        if (c < funnelBestRaw) funnelBestRaw = c;
                        if (c <= best + 6 && jac < funnelMinJac) funnelMinJac = jac;
                        if (jac < fnJacMax) nFunnelDistinct++;

                        // Retain genuinely distinct competitive basins (or any c < best!)
                        if (c <= best + 8) {
                            bool merged = false;
                            for (auto& ex : archive) {
                                if (v3_jaccard(ex.S, candS) > 0.92) {
                                    if (c < ex.c) { ex.c = c; ex.jac = jac; ex.S = move(candS); }
                                    merged = true;
                                    break;
                                }
                            }
                            if (!merged) {
                                archive.push_back({c, jac, move(candS)});
                                sort(archive.begin(), archive.end(), [](const BasinRec& a, const BasinRec& b) {
                                    if (a.c != b.c) return a.c < b.c;
                                    return a.jac < b.jac;
                                });
                                if (archive.size() > 24) archive.resize(24);
                            }
                        }
                    }
                    round++;
                }
            });
        }
        for (auto& th : workers) th.join();

        // Select top-6 genuinely diverse funnel bottoms (slot 0 = incumbent bestSet)
        sort(archive.begin(), archive.end(), [](const BasinRec& a, const BasinRec& b) {
            if (a.c != b.c) return a.c < b.c;
            return a.jac < b.jac;
        });

        // Direct harvest of any funnel bottom already < best!
        for (const auto& rec : archive) {
            if (rec.c < best && loadSet(rec.S)) {
                pruneAll(-1);
                if (!valOnly && cost() < best) endCycle(false);
            }
        }

        vector<vector<u64>> elite;
        elite.push_back(bestSet);
        for (const auto& rec : archive) {
            if (elite.size() >= 6) break;
            bool dup = false;
            for (const auto& ex : elite) if (v3_jaccard(ex, rec.S) > 0.90) { dup = true; break; }
            if (!dup) elite.push_back(rec.S);
        }

        // Stage 3: Parallel Cross-Basin Cooled U-Union among top diverse funnel winners!
        vector<pair<vector<u64>, vector<u64>>> uPairs;
        for (size_t a = 0; a < elite.size(); a++) {
            for (size_t b = a + 1; b < elite.size(); b++) {
                uPairs.push_back({elite[a], elite[b]});
            }
        }
        int nPairs = min<int>((int)uPairs.size(), R);
        double uBudget = max(1.5, secs - (clk() - t0));
        vector<pair<int, vector<u64>>> uResults(nPairs, {1 << 30, {}});
        if (nPairs > 0 && !valOnly) {
            vector<thread> uThreads;
            uThreads.reserve(nPairs);
            for (int ui = 0; ui < nPairs; ui++) {
                uThreads.emplace_back([&, ui]() {
                    HyperGC* w = reps[ui];
                    vector<u64> U = uPairs[ui].first;
                    U.insert(U.end(), uPairs[ui].second.begin(), uPairs[ui].second.end());
                    sort(U.begin(), U.end());
                    U.erase(unique(U.begin(), U.end()), U.end());
                    if ((int)U.size() + (int)P.start.size() >= MV - 16) return;

                    int bestColC = 1 << 30;
                    vector<u64> bestCol;
                    for (int ct = 0; ct < 12; ct++) {
                        if (!w->loadSet(U)) break;
                        w->gcMode = false;
                        w->pruneAll(-1);
                        int cc = w->cost();
                        if (cc < bestColC) { bestColC = cc; bestCol = w->curSetOrdered(); }
                    }
                    if (bestCol.empty() || !w->loadSet(bestCol)) return;
                    double cDur = max(1.0, min(4.0, uBudget * 0.85));
                    w->upRefS = 1.2;
                    w->coolLoop(clk(), cDur, 1.2, slo);
                    w->gcMode = false;
                    w->pruneAll(-1);
                    int fc = w->cost();
                    if (fc < bestColC) { bestColC = fc; bestCol = w->curSetOrdered(); }
                    uResults[ui] = {bestColC, move(bestCol)};
                });
            }
            for (auto& th : uThreads) th.join();

            for (int ui = 0; ui < nPairs; ui++) {
                if (uResults[ui].second.empty()) continue;
                nPtUnions++;
                if (uResults[ui].first < best && loadSet(uResults[ui].second)) {
                    nPtUnionWins++;
                    endCycle(false);
                }
            }
        }

        // Aggregate stats and free workers
        for (int i = 0; i < R; i++) {
            HyperGC* w = reps[i];
            nAdd += w->nAdd; nRem += w->nRem; nTry += w->nTry; nRb += w->nRb;
            nDeep += w->nDeep; stDeepGain += w->stDeepGain;
            stIddfsCalls += w->stIddfsCalls; stIddfsGain += w->stIddfsGain;
            stGravCalls += w->stGravCalls; stGravHits += w->stGravHits;
            stGravAcc += w->stGravAcc; stGravGain += w->stGravGain; stGravHops += w->stGravHops;
            delete w;
        }
        if (!archive.empty()) loadSet(archive[0].S);
        cyc++;
    }

    // Plan 5: Unified Funnel-Radar (35% time) -> PT8 Precision-Cool + Cooled U-Union (65% time) -> sa48/Cube48Repair
    void runFunnelPT(double secs, const Cfg& C, u64 seed) {
        double t0 = clk();
        if (best <= 0 || best > (1 << 29)) best = cost();
        if (bestSet.empty()) bestSet = curSetOrdered();
        startLen = best;

        const int R = max(2, ptN);
        double effShi = (shiRel > 0.0) ? min(140.0, max(shi, shiRel * (double)cost())) : shi;
        const double radarBudget = max(4.5, secs * 0.35);

        struct BasinRec { int c; double jac; vector<u64> S; };
        mutex archMtx;
        vector<BasinRec> archive;
        archive.push_back({best, 1.0, bestSet});

        vector<HyperGC*> reps(R, nullptr);
        for (int i = 0; i < R; i++) {
            HyperGC* w = new HyperGC(P, seed * 104729ULL + 67ULL * i + 23ULL);
            w->shi = shi; w->slo = slo; w->rbShare = rbShare; w->evMode = evMode;
            w->cap = cap; w->rbUpP = rbUpP; w->gpu = gpu; w->gpuMtx = gpuMtx;
            w->gpuGate = gpuGate; w->oracle_max_slots = oracle_max_slots;
            w->reuseRm = false; w->split2P = split2P; w->multiP = multiP;
            w->iddfsEvery = iddfsEvery; w->jointEvery = jointEvery; w->graverEvery = graverEvery;
            w->phiWeight = phiWeight; w->upMax = upMax; w->valOnly = true;
            w->setCfg(C);
            w->shrShare = 0.0;
            w->loadSet(bestSet);
            w->pruneAll(-1);
            w->best = best; w->bestSet = bestSet; w->startLen = best;
            reps[i] = w;
        }

        vector<thread> workers;
        workers.reserve(R);
        for (int wi = 0; wi < R; wi++) {
            workers.emplace_back([&, wi]() {
                HyperGC* w = reps[wi];
                const double tMult = 0.65 + 1.85 * ((double)wi / max(1, R - 1));
                const double jumpS = max(14.0, min(140.0, effShi * tMult));
                const double qStartS = min(4.0, max(2.2, sDeep));
                int round = 0;
                while (clk() - t0 < radarBudget) {
                    double rem = radarBudget - (clk() - t0);
                    double mDur = min(fnMelt * (0.85 + 0.35 * ((round + wi) % 3)), rem * 0.30);
                    double qDur = min(fnQuench, rem - mDur);
                    if (mDur < 0.20 || qDur < 0.80) break;

                    vector<u64> baseS = bestSet;
                    if (round > 0 && ((round + wi) & 1)) {
                        lock_guard<mutex> lk(archMtx);
                        if (archive.size() > 1) {
                            size_t pick = 1 + (size_t)w->rng(min<size_t>(archive.size() - 1, 8));
                            baseS = archive[pick].S;
                        }
                    }
                    if (!w->loadSet(baseS)) { round++; continue; }
                    w->gcMode = false; w->pruneAll(-1);

                    w->upRefS = jumpS;
                    w->coolLoop(clk(), mDur, jumpS, jumpS);

                    w->upRefS = qStartS;
                    w->coolLoop(clk(), qDur, qStartS, slo);
                    w->gcMode = false; w->pruneAll(-1);

                    int c = w->cost();
                    vector<u64> candS = w->curSetOrdered();
                    double jac = v3_jaccard(candS, bestSet);

                    lock_guard<mutex> lk(archMtx);
                    nFunnelJumps++;
                    if (c < funnelBestRaw) funnelBestRaw = c;
                    if (c <= best + 6 && jac < funnelMinJac) funnelMinJac = jac;
                    if (jac < fnJacMax) nFunnelDistinct++;
                    if (c <= best + 10) {
                        bool merged = false;
                        for (auto& ex : archive) {
                            if (v3_jaccard(ex.S, candS) > 0.90) {
                                if (c < ex.c) { ex.c = c; ex.jac = jac; ex.S = move(candS); }
                                merged = true; break;
                            }
                        }
                        if (!merged) {
                            archive.push_back({c, jac, move(candS)});
                            sort(archive.begin(), archive.end(), [](const BasinRec& a, const BasinRec& b) {
                                return a.c != b.c ? a.c < b.c : a.jac < b.jac;
                            });
                            if (archive.size() > 24) archive.resize(24);
                        }
                    }
                    round++;
                }
            });
        }
        for (auto& th : workers) th.join();
        for (int i = 0; i < R; i++) {
            HyperGC* w = reps[i];
            nAdd += w->nAdd; nRem += w->nRem; nTry += w->nTry; nRb += w->nRb;
            nDeep += w->nDeep; stDeepGain += w->stDeepGain;
            delete w;
        }

        sort(archive.begin(), archive.end(), [](const BasinRec& a, const BasinRec& b) {
            return a.c != b.c ? a.c < b.c : a.jac < b.jac;
        });

        // Harvest any direct < best radar hits immediately!
        for (const auto& rec : archive) {
            if (rec.c < best && loadSet(rec.S)) {
                pruneAll(-1);
                if (!valOnly && cost() < best) endCycle(true);
            }
        }

        // Feed up to R-1 genuinely orthogonal radar basins directly into PT8 replicas 1..R-1!
        vector<vector<u64>> extraSeeds;
        for (const auto& rec : archive) {
            if ((int)extraSeeds.size() >= R - 1) break;
            if (v3_jaccard(rec.S, bestSet) > 0.92) continue;
            bool dup = false;
            for (const auto& ex : extraSeeds) if (v3_jaccard(ex, rec.S) > 0.88) { dup = true; break; }
            if (!dup) extraSeeds.push_back(rec.S);
        }

        double remPT = max(5.0, secs - (clk() - t0));
        runPT(remPT, C, seed + 77777ULL, extraSeeds);
    }

    void runPlan(double secs) {
        if (best <= 0 || best > (1 << 29)) best = cost();
        if (bestSet.empty()) bestSet = curSetOrdered();
        startLen = best;
        vector<u64> S0 = curSetOrdered();
        if (plan == 1) {
            int stages = 1;
            for (int n = shN; n > 1; n /= 2) stages++;
            vector<pair<int, vector<u64>>> pop(shN, {cost(), S0});
            for (int st = 0, n = shN; st < stages; st++, n = max(1, n / 2)) {
                double T = secs / stages / n;
                bool isMid = (st < stages - 1);
                for (int i = 0; i < n; i++) {
                    loadSet(pop[i].second);
                    int bBefore = min(best, shrBest);
                    coolLoop(clk(), T, st ? rhS : shi, slo);
                    endCycle(isMid);
                    int cNow = cost();
                    vector<u64> sNowV = curSetOrdered();
                    if (best < cNow && best < bBefore && !bestSet.empty()) { cNow = best; sNowV = bestSet; }
                    if (shrBest < cNow && shrBest < bBefore && !shrSet.empty()) { cNow = shrBest; sNowV = shrSet; }
                    if (cNow <= pop[i].first || st == 0) pop[i] = {cNow, move(sNowV)};
                }
                stable_sort(pop.begin(), pop.begin() + n, [](auto& x, auto& y) { return x.first < y.first; });
            }
        } else {
            auto syncBest = [&](int& cc, vector<u64>& C) {
                if (cost() <= cc) { cc = cost(); C = curSetOrdered(); }
                if (best < cc && !bestSet.empty()) { cc = best; C = bestSet; }
                if (shrBest < cc && !shrSet.empty()) { cc = shrBest; C = shrSet; }
                if (tunnelMode && bestRawLen < cc && !bestRawSet.empty()) { cc = bestRawLen; C = bestRawSet; }
            };
            // Phase 0: Immediate Deep IDDFS + Joint-Hub greedy sweep before heating!
            // On already-strong solutions (like submission_1.txt), this catches deep cones immediately!
            {
                gcMode = false;
                for (int q = 0; q < 8; ++q) {
                    int r1 = iddfsHeavyConeMove();
                    if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN in Phase0 iddfs cost=%d\n", cost()); abort(); }
                    if (r1 >= 2 && cost() < min(best, shrBest)) shrinkCopy();
                    if (q % 2 == 0) {
                        int r2 = jointHubIddfsMove();
                        if (chkMode && !closureFull()) { fprintf(stderr, "BROKEN in Phase0 joint cost=%d\n", cost()); abort(); }
                        if (r2 >= 2 && cost() < min(best, shrBest)) shrinkCopy();
                    }
                }
                if (cost() < best) endCycle(true);
            }
            coolLoop(clk(), secs * chFirst, shi, slo);
            endCycle(true);
            int cc = cost();
            vector<u64> C = curSetOrdered();
            syncBest(cc, C);
            int k = max(1, (int)lround((1.0 - chFirst) / chLen));
            for (int i = 0; i < k; i++) {
                loadSet(C);
                coolLoop(clk(), secs * (1.0 - chFirst) / k, rhS, slo);
                endCycle(i + 1 < k);
                syncBest(cc, C);
            }
        }
    }

    void runGC(double secs) {
        if (plan) { runPlan(secs); return; }
        double t0 = clk();
        if (best <= 0 || best > (1 << 29)) best = cost();
        if (bestSet.empty()) bestSet = curSetOrdered();
        startLen = best;
        while (clk() - t0 < secs) {
            double c0 = clk();
            double T = min(cycT, secs - (c0 - t0));
            if (T < 0.3 * cycT && cyc > 0) break;
            if (tunnelMode && bestRawLen < cost() && !bestRawSet.empty()) loadSet(bestRawSet);
            else if (keepBest && cost() != best && !bestSet.empty()) loadSet(bestSet);
            double effShi = (shiRel > 0.0) ? min(140.0, max(shi, shiRel * (double)cost())) : shi;
            coolLoop(c0, T, effShi, slo);
            if (!valOnly) endCycle();
            else { gcMode = false; pruneAll(-1); cyc++; }
        }
    }

    void setCfg(const Cfg& c) {
        shi = c.get("shi", shi);
        shiRel = c.get("shirel", shiRel);
        upMax = c.get("upmax", upMax);
        sIddfs = c.get("siddfs", sIddfs);
        sGrav = c.get("sgrav", sGrav);
        ptN = (int)c.get("ptn", ptN);
        ptSl = c.get("ptsl", ptSl);
        ptQuenchFrac = c.get("ptq", ptQuenchFrac);
        ptUnionEvery = (int)c.get("ptunion", ptUnionEvery);
        fnMelt = c.get("fnmelt", fnMelt);
        fnQuench = c.get("fnquench", fnQuench);
        fnJacMax = c.get("fnjac", fnJacMax);
        nucMode = (int)c.get("nuc", nucMode);
        nucS = c.get("nucs", nucS);
        slo = c.get("slo", slo);
        rbShare = c.get("rb", rbShare);
        schP = c.get("pw", schP);
        wSel = (int)c.get("wsel", wSel);
        gHot = c.get("g", gHot);
        gPriv = (int)c.get("gpriv", gPriv);
        shrShare = c.get("shr", shrShare);
        shrS = c.get("shrs", shrS);
        plan = (int)c.get("plan", plan);
        shN = (int)c.get("n", shN);
        rhS = c.get("rhs", rhS);
        chFirst = c.get("cf", chFirst);
        chLen = c.get("cl", chLen);
        bridgeRate = c.get("bridge", 0.04);
        bridgeTop = (int)c.get("top", 12);
        bridgeShifts = (int)c.get("shifts", 2);
        oDeep = (int)c.get("deep", 1);
        oDeepMin = (int)c.get("dmin", 3);
        oRmCap = (int)c.get("rmcap", 12);
        oM = (int)c.get("M", 200);
        oT3 = (int)c.get("t3", 0);
        oNA = (int)c.get("na", 16);
        oPref = (int)c.get("pref", 1);
        oH = (int)c.get("h", 1);
        oR1 = (int)c.get("r1", 1);
        oNeu = c.get("dneu", 1);
        oDup = c.get("dup", 1);
        sDeep = c.get("sd", 1e9);
        oDp = c.get("dp", 1);
        deepEvery = c.get("de", deepEvery);
        heavyJoint = (c.get("hj", 1) != 0);
        batchM = (int)c.get("bm", batchM);
        iddfsEvery = c.get("iddfs", iddfsEvery);
        jointEvery = c.get("joint", jointEvery);
        graverEvery = c.get("grav", graverEvery);
        phiWeight = c.get("phi", phiWeight);
        iddfsMinF = (int)c.get("iminf", iddfsMinF);
        iddfsMaxDepth = (int)c.get("imaxd", iddfsMaxDepth);
        iddfsNodeCap = (int)c.get("incap", iddfsNodeCap);
        if (c.kv.find("rrm") != c.kv.end()) reuseRm = (c.get("rrm", 0) != 0);
    }
};

int main(int argc, char** argv) {
    double repS = 15.0;
    double earlyStop = 0.0;
    string cfP, mod = "balanced", jobPath, bestPath, outPath, puzPath = "data/puzzles.csv";
    double sp2 = 0.30, mp = 0.35, secs = 30.0, shi = 2.5, slo = 0.015, cyc = 15.0, rb = 0.80;
    double iddfsEv = 0.08, jointEv = 0.0, phiW = 1.0;
    int threads = 12;
    bool keep = true;
    bool emitVals = false;
    bool emitEndProg = false;
    bool valOnlyFlag = false;
    bool tunnelMode = false;
    bool emitRawBest = false;
    double maxRawE0 = 1e9;
    int maxJ = 1 << 30;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto nx = [&]() { return string(argv[++i]); };
        if (a == "--jobs") jobPath = nx();
        else if (a == "--best") bestPath = nx();
        else if (a == "--secs") secs = stod(nx());
        else if (a == "--threads") threads = stoi(nx());
        else if (a == "--shi") shi = stod(nx());
        else if (a == "--slo") slo = stod(nx());
        else if (a == "--cyc") cyc = stod(nx());
        else if (a == "--rb") rb = stod(nx());
        else if (a == "--cfg") cfP = nx();
        else if (a == "--repair") repS = stod(nx());
        else if (a == "--gpu" || a == "--cpu-oracle") mod = nx();
        else if (a == "--split2p") sp2 = stod(nx());
        else if (a == "--multip") mp = stod(nx());
        else if (a == "--keep") keep = nx() == "best";
        else if (a == "--max") maxJ = stoi(nx());
        else if (a == "--puzzles") puzPath = nx();
        else if (a == "--out") outPath = nx();
        else if (a == "--early-stop") earlyStop = stod(nx());
        else if (a == "--iddfs") iddfsEv = stod(nx());
        else if (a == "--joint") jointEv = stod(nx());
        else if (a == "--phi") phiW = stod(nx());
        else if (a == "--emit-vals") emitVals = true;
        else if (a == "--emit-end-prog") emitEndProg = true;
        else if (a == "--val-only") valOnlyFlag = true;
        else if (a == "--tunnel") tunnelMode = true;
        else if (a == "--emit-raw-best") emitRawBest = true;
        else if (a == "--max-raw-e0") maxRawE0 = stod(nx());
    }

    auto P = loadPuzzles(puzPath);
    tscHz();

    CandidateOracle* gpuP = nullptr;
    mutex gm;
    atomic<int> gpuGate{0};
    int oracle_max_slots = max(8, threads * 2);
    if (!mod.empty() && mod != "off" && mod != "none") {
        gpuP = new CpuCandidateOracle(mod);
        if (gpuP) oracle_max_slots = max(oracle_max_slots, gpuP->maxSlots());
    }

    vector<Job> jobs;
    {
        ifstream f(jobPath);
        string tag;
        while (f >> tag) {
            if (tag == "J") {
                Job j; int n;
                f >> j.id >> j.secs >> j.seed >> n;
                j.prog.resize(n);
                for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; }
                jobs.push_back(move(j));
            } else if (tag == "U") {
                Job j; int n;
                j.isUnion = true;
                f >> j.id >> j.secs >> j.seed >> j.targetBest >> n;
                j.initVals.resize(n);
                for (auto& v : j.initVals) f >> v;
                jobs.push_back(move(j));
            } else if (tag == "T") {
                Job j; int n;
                j.isTunnel = true;
                f >> j.id >> j.secs >> j.seed >> j.targetBest >> n;
                j.initVals.resize(n);
                for (auto& v : j.initVals) f >> v;
                jobs.push_back(move(j));
            } else if (tag == "M") {
                Job j; int kSeeds;
                j.isMultiSeed = true;
                f >> j.id >> j.secs >> j.seed >> j.targetBest >> kSeeds;
                j.seedVals.resize(kSeeds);
                for (int si = 0; si < kSeeds; si++) {
                    int n; f >> n;
                    j.seedVals[si].resize(n);
                    for (auto& v : j.seedVals[si]) f >> v;
                }
                jobs.push_back(move(j));
            } else break;
        }
    }
    if ((int)jobs.size() > maxJ) jobs.resize(maxJ);

    vector<Cfg> cfgs;
    if (!cfP.empty()) {
        ifstream f(cfP);
        string l;
        while (getline(f, l)) {
            if (l.empty() || l[0] == '#') continue;
            stringstream ss(l);
            Cfg c;
            ss >> c.name;
            string t;
            while (ss >> t) {
                size_t e = t.find('=');
                if (e != string::npos) c.kv[t.substr(0, e)] = stod(t.substr(e + 1));
            }
            cfgs.push_back(c);
        }
    }
    if (cfgs.empty()) cfgs.push_back(Cfg());

    atomic<int> next(0);
    mutex m;
    ll totStart = 0, totEnd = 0;
    int totImp = 0, totDone = 0;
    FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "w");

    auto work = [&]() {
        for (;;) {
            int ji = next++;
            if (ji >= (int)jobs.size()) break;
            Job& J = jobs[ji];
            const Puzzle& p = P[J.id];
            const Cfg& C = cfgs[J.cfg];

            HyperGC* w = new HyperGC(p, J.seed * 7919 + 13);
            w->shi = shi;
            w->slo = slo;
            w->cycT = cyc;
            w->rbShare = rb;
            w->gpu = gpuP;
            w->gpuMtx = &gm;
            w->gpuGate = &gpuGate;
            w->oracle_max_slots = oracle_max_slots;
            w->reuseRm = false;
            w->split2P = sp2;
            w->multiP = mp;
            w->keepBest = keep;
            w->earlyStopSecs = earlyStop;
            w->iddfsEvery = iddfsEv;
            w->jointEvery = jointEv;
            w->phiWeight = phiW;
            w->valOnly = valOnlyFlag;
            w->tunnelMode = tunnelMode;
            w->maxRawE0 = maxRawE0;
            w->setCfg(C);
            w->jobSeed = J.seed;

            int initRefLen = (int)J.prog.size();
            int unionColC = 0;
            vector<u64> S;
            if (J.isMultiSeed) {
                initRefLen = J.targetBest;
                if (J.seedVals.empty()) { delete w; continue; }
                S = J.seedVals[0];
                if (!w->loadSet(S)) { delete w; continue; }
                w->pruneAll(-1);
                unionColC = w->cost();
                w->best = initRefLen;
                w->bestSet = w->curSetOrdered();
            } else if (J.isTunnel) {
                initRefLen = J.targetBest;
                S = J.initVals;
                if (!w->loadSet(S)) { delete w; continue; }
                w->pruneAll(-1);
                unionColC = w->cost();
                w->best = initRefLen;
                w->bestSet = w->curSetOrdered();
                if (w->cost() < initRefLen) {
                    vector<Instruction> tOut;
                    double bCur = 1e18;
                    if (w->place(tOut, 0.20, 4, initRefLen, &bCur) &&
                        (int)tOut.size() < initRefLen && validateProg(p, tOut) == (int)tOut.size()) {
                        w->best = (int)tOut.size();
                        w->bestProg = tOut;
                        w->bestSet = w->curSetOrdered();
                    } else {
                        w->noteRaw(w->cost(), w->curSetOrdered(), initRefLen, bCur);
                    }
                }
            } else if (J.isUnion) {
                initRefLen = J.targetBest;
                S = J.initVals;
                if (!w->loadSet(S)) { delete w; continue; }
                // Collapse V1 U V2 via 12 randomized prunes, keeping the shortest collapsed subset!
                vector<u64> bestCol;
                int bestColC = 1 << 30;
                for (int ct = 0; ct < 12; ct++) {
                    if (ct > 0 && !w->loadSet(S)) break;
                    w->pruneAll(-1);
                    int cc = w->cost();
                    if (cc < bestColC) { bestColC = cc; bestCol = w->curSetOrdered(); }
                }
                if (bestCol.empty() || !w->loadSet(bestCol)) { delete w; continue; }
                unionColC = bestColC;
                w->best = initRefLen;
                w->bestSet = bestCol;
                // Instant harvest if collapsed union ALREADY beats targetBest!
                if (w->cost() < initRefLen) {
                    vector<Instruction> uOut;
                    if (w->place(uOut, 0.35, 1 << 30, initRefLen) &&
                        (int)uOut.size() < initRefLen && validateProg(p, uOut) == (int)uOut.size()) {
                        w->best = (int)uOut.size();
                        w->bestProg = uOut;
                        w->bestSet = w->curSetOrdered();
                    } else {
                        w->noteRaw(w->cost(), w->curSetOrdered(), initRefLen);
                    }
                }
            } else {
                {
                    vector<u64> R(48, 0);
                    for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
                    for (auto& I : J.prog) {
                        u64 x = R[I.a], y = R[I.b];
                        R[I.d] = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y;
                        S.push_back(R[I.d]);
                    }
                }
                if (!w->loadSet(S)) { delete w; continue; }
                w->best = initRefLen;
                w->bestProg = J.prog;
                w->bestSet = w->curSetOrdered();
                // Pre-compact initial solution with Cube48 (Last-Read Sub + 7-Window Exact DP) to open register headroom!
                {
                    vector<Instruction> initComp; int pk = 999; ll ar = (1LL << 60);
                    if (w->compactProfile(initComp, pk, ar, 0.08) && (int)initComp.size() == initRefLen) {
                        w->bestPeak = pk;
                        w->bestArea = ar;
                        w->bestSet = w->curSetOrdered();
                    }
                }
            }
            w->cap = 3;
            w->rbUpP = 0.12;
            w->repSecs = repS;

            double jobSecs = (J.secs > 0.0) ? J.secs : secs;
            if (w->plan == 5) {
                w->runFunnelPT(jobSecs * C.get("tmul", 1.0), C, J.seed);
            } else if (w->plan == 4) {
                w->runFunnel(jobSecs * C.get("tmul", 1.0), C, J.seed);
            } else if (w->plan == 3) {
                vector<vector<u64>> extras;
                if (J.isMultiSeed && J.seedVals.size() > 1) {
                    extras.assign(J.seedVals.begin() + 1, J.seedVals.end());
                }
                w->runPT(jobSecs * C.get("tmul", 1.0), C, J.seed, extras);
            } else {
                w->runGC(jobSecs * C.get("tmul", 1.0));
            }
            w->endBest = w->best;

            if (repS > 0.05 && !w->raw.empty() && w->raw.begin()->first < min(w->best, w->shrBest)) {
                w->finish(repS);
            }
            if (w->best < initRefLen && !w->bestProg.empty() && validateProg(p, w->bestProg) != w->best) {
                w->best = initRefLen;
                w->bestProg.clear();
            }
            if (w->shrBest < w->best && !w->shrProg.empty() && validateProg(p, w->shrProg) == w->shrBest) {
                w->best = w->shrBest;
                w->bestProg = w->shrProg;
            }

            vector<Instruction> endProg = (w->best < initRefLen || (w->best == initRefLen && w->nBasinHops > 0)) ? w->bestProg : vector<Instruction>();
            if (!endProg.empty() && validateProg(p, endProg) != (int)endProg.size()) {
                endProg.clear();
                w->best = initRefLen;
            }

            lock_guard<mutex> g(m);
            totStart += initRefLen;
            totEnd += w->best;
            totDone++;
            if (w->best < initRefLen) totImp++;

            if (w->plan == 5) {
                printf("H:%s %d -> %d (d=%+d) | radar %lld(dist %lld minJ %.2f bestJ %d) | ptSw %.0f%% u %lld/%lld | gpu %lld(g %lld) | sa48 %lld/%lld | rawMin %d(e0=%.1f) rep %d\n",
                       J.id.c_str(), initRefLen, w->best, w->best - initRefLen,
                       w->nFunnelJumps, w->nFunnelDistinct, w->funnelMinJac,
                       w->funnelBestRaw < (1 << 29) ? w->funnelBestRaw : 0,
                       100.0 * (double)w->nPtSwaps / max(1LL, w->nPtSwapTries),
                       w->nPtUnionWins, w->nPtUnions,
                       w->nDeep, w->stDeepGain,
                       w->nSa48Win, w->nSa48Try,
                       w->rawMin < (1 << 29) ? w->rawMin : 0,
                       w->bestRawE0 < 1e17 ? w->bestRawE0 : -1.0,
                       w->repLen);
            } else if (w->plan == 4) {
                printf("F:%s %d -> %d (d=%+d) | jumps %lld(dist %lld minJ %.2f bestJ %d) | gpu %lld(g %lld) | u %lld/%lld | sa48 %lld/%lld | rawMin %d(e0=%.1f) rep %d\n",
                       J.id.c_str(), initRefLen, w->best, w->best - initRefLen,
                       w->nFunnelJumps, w->nFunnelDistinct, w->funnelMinJac,
                       w->funnelBestRaw < (1 << 29) ? w->funnelBestRaw : 0,
                       w->nDeep, w->stDeepGain,
                       w->nPtUnionWins, w->nPtUnions,
                       w->nSa48Win, w->nSa48Try,
                       w->rawMin < (1 << 29) ? w->rawMin : 0,
                       w->bestRawE0 < 1e17 ? w->bestRawE0 : -1.0,
                       w->repLen);
            } else if (J.isUnion || J.isTunnel || J.isMultiSeed) {
                printf("%c:%s %d(in=%d) -> %d (d=%+d) | add %lld rb %lld gpu %lld(g %lld) | iddfs %lld(g %lld) | grav %lld(g %lld) | ptSw %.0f%% u %lld/%lld | sa48 %lld/%lld | rawMin %d(e0=%.1f) rep %d\n",
                       J.isMultiSeed ? 'M' : (J.isTunnel ? 'T' : 'U'), J.id.c_str(), initRefLen, unionColC, w->best, w->best - initRefLen,
                       w->nAdd, w->nRb, w->nDeep, w->stDeepGain,
                       w->stIddfsCalls, w->stIddfsGain,
                       w->stGravCalls, w->stGravGain,
                       100.0 * (double)w->nPtSwaps / max(1LL, w->nPtSwapTries),
                       w->nPtUnionWins, w->nPtUnions,
                       w->nSa48Win, w->nSa48Try,
                       w->rawMin < (1 << 29) ? w->rawMin : 0,
                       w->bestRawE0 < 1e17 ? w->bestRawE0 : -1.0,
                       w->repLen);
            } else {
                printf("%s %d -> %d (d=%+d) | add %lld rb %lld gpu %lld(g %lld) | iddfs %lld(g %lld) | grav %lld(h %lld a %lld g %lld hop %lld [%lld/%lld/%lld/%lld/%lld]) | ptSw %.0f%% u %lld/%lld | hops %lld pk %d | sa48 %lld/%lld | rawMin %d(e0=%.1f) rep %d\n",
                       J.id.c_str(), initRefLen, w->best, w->best - initRefLen,
                       w->nAdd, w->nRb,
                       w->nDeep, w->stDeepGain,
                       w->stIddfsCalls, w->stIddfsGain,
                       w->stGravCalls, w->stGravHits, w->stGravAcc, w->stGravGain, w->stGravHops,
                       w->stGravAdd, w->stGravMul, w->stGravRot, w->stGravRing, w->stGravPiv,
                       100.0 * (double)w->nPtSwaps / max(1LL, w->nPtSwapTries),
                       w->nPtUnionWins, w->nPtUnions,
                       w->nBasinHops, w->bestPeak < 999 ? w->bestPeak : 0,
                       w->nSa48Win, w->nSa48Try,
                       w->rawMin < (1 << 29) ? w->rawMin : 0,
                       w->bestRawE0 < 1e17 ? w->bestRawE0 : -1.0,
                       w->repLen);
            }
            fflush(stdout);

            if (fo && !endProg.empty()) {
                fprintf(fo, "R %s %d %d\n", J.id.c_str(), initRefLen, (int)endProg.size());
                for (auto& I : endProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                fflush(fo);
            } else if (fo && emitEndProg && w->cost() <= initRefLen + 6) {
                vector<Instruction> ep;
                if (w->place(ep, 0.08, 2, w->cost() + 1) && validateProg(p, ep) == (int)ep.size()) {
                    fprintf(fo, "E %s %d %d\n", J.id.c_str(), initRefLen, (int)ep.size());
                    for (auto& I : ep) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d);
                    fflush(fo);
                }
            }
            if (fo && emitRawBest && !w->raw.empty()) {
                // Emit shortest lowest-e0 unfit raw set (< w->best) AND overall lowest-e0 unfit raw set (< w->best)
                int bestL = w->best;
                const HyperGC::RawEntry* shortBest = nullptr;
                int shortSz = 1 << 30;
                const HyperGC::RawEntry* lowE0Best = nullptr;
                int lowE0Sz = 1 << 30;
                double lowE0Val = 1e18;
                for (const auto& kv : w->raw) {
                    if (kv.first >= bestL) break;
                    for (const auto& e : kv.second) {
                        if (kv.first < shortSz || (kv.first == shortSz && (!shortBest || e.e0 < shortBest->e0))) {
                            shortSz = kv.first;
                            shortBest = &e;
                        }
                        if (e.e0 < lowE0Val) {
                            lowE0Val = e.e0;
                            lowE0Sz = kv.first;
                            lowE0Best = &e;
                        }
                    }
                }
                if (shortBest && !shortBest->S.empty()) {
                    fprintf(fo, "RAW %s %d %.2f %zu", J.id.c_str(), shortSz, shortBest->e0 < 1e17 ? shortBest->e0 : 9999.0, shortBest->S.size());
                    for (u64 v : shortBest->S) fprintf(fo, " %llu", (unsigned long long)v);
                    fprintf(fo, "\n");
                }
                if (lowE0Best && lowE0Best != shortBest && !lowE0Best->S.empty()) {
                    fprintf(fo, "RAWLO %s %d %.2f %zu", J.id.c_str(), lowE0Sz, lowE0Best->e0 < 1e17 ? lowE0Best->e0 : 9999.0, lowE0Best->S.size());
                    for (u64 v : lowE0Best->S) fprintf(fo, " %llu", (unsigned long long)v);
                    fprintf(fo, "\n");
                }
                fflush(fo);
            }
            if (fo && emitVals) {
                auto S2 = w->curSetOrdered();
                fprintf(fo, "V %s %llu %d", J.id.c_str(), (unsigned long long)J.seed, (int)S2.size());
                for (u64 v : S2) fprintf(fo, " %llu", (unsigned long long)v);
                fprintf(fo, "\n");
                fflush(fo);
            }
            delete w;
        }
    };

    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(work);
    for (auto& t : th) t.join();
    if (fo) fclose(fo);

    printf("HYPER_TOTAL n=%d start=%lld end=%lld delta=%+lld improved=%d\n",
           totDone, totStart, totEnd, totEnd - totStart, totImp);
    fflush(stdout);

    delete gpuP;
    return 0;
}
