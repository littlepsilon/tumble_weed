// Included inside struct HyperGC : Walker
// Orthogonal Deep IDDFS (depth 1..7 + Dist-2 SIMD PDB + Recursive F1xF1 Residual + 2-Step Horner + TT)
// + Multi-Target Shared-Hub Coupled IDDFS (k = 2)
// + Structural Potential Phi(V) Guided Selection
// Designed to complement SIMD GC + Deep-Oracle (which stops at lim <= 4 templates).

double iddfsEvery = 0.025;
double jointEvery = 0.060;
double phiWeight = 1.0;
int iddfsMinF = 4;
int iddfsMaxDepth = 7;
int iddfsNodeCap = 220;

ll stIddfsCalls = 0, stIddfsHits = 0, stIddfsAcc = 0, stIddfsGain = 0, stIddfsNodes = 0;
ll stJointCalls = 0, stJointHits = 0, stJointAcc = 0, stJointGain = 0;
double tIddfs = 0.0, tJoint = 0.0;

// Ported from v1/slow_cooling/engine/walk.h: Bayesian target priority + exponential failure cooldown
struct TargetStat {
    uint32_t asks = 0, hits = 0, failStreak = 0;
    uint64_t cooldownUntil = 0;
};
unordered_map<u64, TargetStat> targetStats;
uint64_t targetTick = 0;

inline u64 targetStatKey(u64 v, int tier) const {
    return (v * 0x9E3779B97F4A7C15ULL) ^ ((u64)(tier & 7) << 61);
}

inline double targetPriority(u64 v, int tier) const {
    auto it = targetStats.find(targetStatKey(v, tier));
    if (it == targetStats.end()) return 1.0;
    const TargetStat& s = it->second;
    if (s.failStreak >= 3 && targetTick < s.cooldownUntil) return 0.0;
    double p = ((double)s.hits + 0.75) / ((double)s.asks + 3.0);
    double pen = s.failStreak ? exp(-0.45 * (double)min<uint32_t>(s.failStreak, 10u)) : 1.0;
    return max(0.02, p * pen);
}

inline void recordTargetOutcome(u64 v, int tier, bool improved) {
    targetTick++;
    if (targetStats.size() > 4096) targetStats.clear();
    TargetStat& s = targetStats[targetStatKey(v, tier)];
    s.asks++;
    if (improved) {
        s.hits++;
        s.failStreak = 0;
        s.cooldownUntil = 0;
    } else {
        s.failStreak++;
        if (s.failStreak >= 3) {
            uint32_t sh = min<uint32_t>(s.failStreak - 3, 4u);
            s.cooldownUntil = targetTick + (16ULL << sh);
        }
    }
}

static inline int iddfsBitLen(u64 v) {
    return v ? (64 - __builtin_clzll(v)) : 0;
}

// DNA-aligned Structural Potential score (informed by Exp 0 & 1A forensics):
// Rewards shared multi-consumer support (pt.count >= 2) AND high-bit (33..60b) shared intermediates
// instead of biasing against 33..64b helpers.
inline double phiValueScore(u64 w) const {
    u32 cnt = pt.count(w);
    double sc = (double)min<u32>(cnt, 8u);
    int bl = iddfsBitLen(w);
    if (cnt >= 2 && bl >= 33 && bl <= 60) sc += 1.25;
    else if (cnt >= 2 && bl >= 14 && bl <= 32) sc += 0.5;
    return sc;
}

inline double phiPlanScore(const vector<u64>& pl, double targetPos = -1.0) const {
    double sc = 0.0;
    for (u64 w : pl) {
        int sl = look(w);
        if (sl < 0) {
            if (nal < 220) sc += phiValueScore(w);
        } else if (targetPos >= 0.0 && !isS[sl]) {
            // Span-aware locality: strongly prefer reusing values defined RECENTLY before targetPos!
            double gap = fabs(targetPos - posv[sl]);
            sc -= 0.05 * gap;
        }
    }
    return sc;
}

struct IddfsBranch {
    u64 sub;
    u64 ex[3];
    int nEx;
    int cost;
    u64 prio;
};

// Verify that `plan` (ordered) can derive `target` from current K (inKv) and return deduplicated new values.
bool iddfsVerifyAndCompact(const vector<u64>& rawPlan, u64 target, vector<u64>& clean) {
    clean.clear();
    vector<u64> avail;
    avail.reserve(rawPlan.size() + 2);
    auto hasVal = [&](u64 v) -> bool {
        if (inKv(v)) return true;
        for (u64 u : avail) if (u == v) return true;
        return false;
    };
    auto canDeriveNow = [&](u64 v) -> bool {
        if (v == 0 || v > L) return false;
        if (v == 1) return true;
        if (inKv(v) || inS1x(v)) return true;
        // Check if v = a o b with a in avail and b in (K u avail)
        for (size_t i = 0; i < avail.size(); ++i) {
            u64 a = avail[i];
            bool ok = false;
            invOps(v, a, L, [&](u64 w, int) {
                if (!ok && hasVal(w)) ok = true;
            });
            if (ok) return true;
        }
        return false;
    };
    for (u64 v : rawPlan) {
        if (v == 0 || v > L || v == target || hasVal(v)) continue;
        if (!canDeriveNow(v)) return false;
        avail.push_back(v);
        clean.push_back(v);
    }
    return canDeriveNow(target);
}

// Recursive Top-Down IDDFS using Walker's ALREADY-BUILT SIMD K, S1 filter, s2of(), and sorted nl.v!
// Returns true if `target` can be derived using at most `rem` NEW values (excluding K and excluding rootX).
bool iddfsSolveRec(u64 target, int rem, bool isRoot, int depth,
                   vector<u64>& outPlan, int& nodes, int nodeCap,
                   unordered_set<u64>& ttFail, u64 rootX) {
    if (target == 0 || target > L || rem < 0) return false;
    if (inKv(target)) return true;
    if (++nodes > nodeCap) return false;

    const u64 ttKey = (target * 0x9E3779B97F4A7C15ULL) ^ ((u64)rem << 3) ^ (isRoot ? 1ULL : 0ULL);
    if (ttFail.count(ttKey)) return false;

    const int selfCost = isRoot ? 0 : 1;
    // Base Dist-0/1 (PDB): target in S1(K)
    if (inS1x(target)) {
        if (rem >= selfCost) {
            if (!isRoot) outPlan.push_back(target);
            return true;
        }
        ttFail.insert(ttKey);
        return false;
    }

    const int need = rem - selfCost;
    if (need <= 0) {
        ttFail.insert(ttKey);
        return false;
    }

    // Base Dist-2 (SIMD O(nk/8) PDB): target = w o k with w in S1(K)
    {
        u64 w = s2of(target);
        if (w && w != rootX && !inKv(w)) {
            outPlan.push_back(w);
            if (!isRoot) outPlan.push_back(target);
            return true;
        }
    }

    // If only 1 new intermediate allowed below target, we already checked Dist-1 and Dist-2!
    // Check one extra 1-op exact K-factorization / divisor shortcut just in case:
    if (need == 1) {
        // target = w1 o w2? Needs 2 new values unless one is in K (already covered by s2of).
        ttFail.insert(ttKey);
        return false;
    }

    if (depth >= 5) {
        ttFail.insert(ttKey);
        return false;
    }

    // Collect candidate recursive decompositions (Horner-1, Horner-2, K*S1 near-product, S1*S1 near-product)
    vector<IddfsBranch> brs;
    brs.reserve(96);
    const vector<u64>& S = nl.v;
    const size_t ns = S.size();

    auto fastFinishResidual = [&](u64 R, const u64* ex, int nEx, int costP) -> bool {
        if (R == 0) {
            if (costP <= need) {
                for (int i = 0; i < nEx; ++i) if (ex[i] && ex[i] != rootX && !inKv(ex[i])) outPlan.push_back(ex[i]);
                if (!isRoot) outPlan.push_back(target);
                return true;
            }
            return false;
        }
        if (inKv(R)) {
            if (costP <= need) {
                for (int i = 0; i < nEx; ++i) if (ex[i] && ex[i] != rootX && !inKv(ex[i])) outPlan.push_back(ex[i]);
                if (!isRoot) outPlan.push_back(target);
                return true;
            }
            return false;
        }
        if (R != rootX && costP + 1 <= need && inS1x(R)) {
            for (int i = 0; i < nEx; ++i) if (ex[i] && ex[i] != rootX && !inKv(ex[i])) outPlan.push_back(ex[i]);
            outPlan.push_back(R);
            if (!isRoot) outPlan.push_back(target);
            return true;
        }
        if (R != rootX && costP + 2 <= need) {
            u64 w = s2of(R);
            if (w && w != rootX && !inKv(w)) {
                for (int i = 0; i < nEx; ++i) if (ex[i] && ex[i] != rootX && !inKv(ex[i])) outPlan.push_back(ex[i]);
                outPlan.push_back(w);
                outPlan.push_back(R);
                if (!isRoot) outPlan.push_back(target);
                return true;
            }
        }
        return false;
    };

    // --- Branch 1: Exact Horner-1 (target = k * y or target = y / k) ---
    for (int i = 0; i < nk; ++i) {
        u64 k = kv[i];
        if (k < 2) continue;
        if (target % k == 0) {
            u64 y = target / k;
            if (y >= 2 && y != rootX && !inKv(y)) {
                brs.push_back({y, {0, 0, 0}, 0, 1, y});
            }
        }
        if (k <= 64 && target <= L / k) {
            u64 y = target * k;
            if (y != rootX && !inKv(y)) {
                brs.push_back({y, {0, 0, 0}, 0, 1, y});
            }
        }
    }

    // --- Branch 2: 2-Step Horner (target = k2 * y +- k1) ---
    if (need >= 3 && iddfsBitLen(target) >= 20) {
        int k1Step = max(1, nk / 28);
        int k2Lim = min(nk, 48);
        for (int i1 = 0; i1 < nk; i1 += k1Step) {
            u64 k1 = kv[i1];
            u64 zs[2] = { target > k1 + 1 ? target - k1 : 0, target <= L - k1 ? target + k1 : 0 };
            for (u64 z : zs) {
                if (!z || z == rootX || inKv(z)) continue;
                for (int i2 = 0; i2 < k2Lim; ++i2) {
                    u64 k2 = kv[i2];
                    if (k2 < 2 || k2 * 2 > z) continue;
                    if (z % k2 == 0) {
                        u64 y = z / k2;
                        if (y >= 2 && y != rootX && !inKv(y)) {
                            // Quick Dist-1/2 check on y
                            if (inS1x(y)) {
                                outPlan.push_back(y);
                                outPlan.push_back(z);
                                if (!isRoot) outPlan.push_back(target);
                                return true;
                            }
                            if (need >= 3) {
                                u64 w = s2of(y);
                                if (w && w != rootX && !inKv(w)) {
                                    outPlan.push_back(w);
                                    outPlan.push_back(y);
                                    outPlan.push_back(z);
                                    if (!isRoot) outPlan.push_back(target);
                                    return true;
                                }
                            }
                            if (need >= 4) {
                                brs.push_back({y, {z, 0, 0}, 1, 2, y});
                            }
                        }
                    }
                }
            }
        }
    }

    // --- Branch 3: K x (S1 u K) Near-Product Residual (target = k * b +- R) ---
    if (ns >= 32 && need >= 2) {
        int kStep = (depth == 0) ? 1 : max(1, nk / 48);
        for (int i = 0; i < nk; i += kStep) {
            u64 k = kv[i];
            if (k < 2 || target / k < 2) continue;
            u64 q = target / k;
            u64 Lk = L / k;
            size_t j = nl.lb(q);
            for (int d = -1; d <= 1; ++d) {
                if (d == -1 && j == 0) continue;
                size_t idx = (d == -1) ? (j - 1) : (j + (size_t)d);
                if (idx >= ns) continue;
                u64 b = S[idx];
                if (b < 2 || b > Lk || b == rootX || b == target) continue;
                bool bInK = inKv(b);
                if (!bInK && !inS1x(b)) continue;
                u64 P = k * b;
                if (P == target) {
                    // Exact product!
                    if (fastFinishResidual(0, &b, 1, bInK ? 0 : 1)) return true;
                    continue;
                }
                if (P == rootX) continue;
                u64 R = P > target ? P - target : target - P;
                if (R >= target) continue;
                bool pInK = inKv(P);
                int costP = (!bInK) + (!pInK);
                if (costP > need) continue;
                u64 ex[3] = { bInK ? 0 : b, pInK ? 0 : P, 0 };
                int nEx = 0;
                if (!bInK) ex[nEx++] = b;
                if (!pInK) ex[nEx++] = P;
                if (fastFinishResidual(R, ex, nEx, costP)) return true;
                // Push recursive residual branch when R is substantially smaller than target!
                if (need - costP >= 3 && (R <= (target >> 6) || iddfsBitLen(R) <= iddfsBitLen(target) - 6)) {
                    brs.push_back({R, {ex[0], ex[1], 0}, nEx, costP, R});
                }
            }
        }
    }

    // --- Branch 4: S1 x S1 Near-Product Residual (target = A * B +- R, recursive on R!) ---
    if (ns >= 64 && need >= 4 && depth <= 1 && iddfsBitLen(target) >= 28) {
        size_t lo = nl.lb(2);
        u64 rt = (u64)sqrtl((long double)target) + 2;
        size_t hi = min(nl.lb(rt), ns);
        if (hi > lo + 4) {
            size_t span = hi - lo;
            size_t step = max<size_t>(1, span / (depth == 0 ? 1400 : 350));
            struct ProdCand { u64 R, A, B, P; int costP; };
            vector<ProdCand> pcs;
            pcs.reserve(64);
            u64 bestR = target >> 5;
            size_t j = min(nl.lb(target / max<u64>(2, S[lo]) + 1), ns - 1);
            for (size_t i = lo; i < hi; i += step) {
                u64 A = S[i];
                if (A < 2 || A == rootX || A == target) continue;
                u64 q = target / A;
                while (j > 0 && S[j] > q) --j;
                auto tryB = [&](u64 B) {
                    if (B < 2 || B > L / A || B == rootX || B == target) return;
                    u64 P = A * B;
                    if (P == rootX) return;
                    u64 R = P > target ? P - target : target - P;
                    if (R >= bestR && pcs.size() >= 24) return;
                    if (!inKv(A) && !flt1(sf, fw, A * HC)) return;
                    if (!inKv(B) && !flt1(sf, fw, B * HC)) return;
                    pcs.push_back({R, A, B, P, 0});
                };
                if (S[j] <= q && S[j] > 1) tryB(S[j]);
                if (j + 1 < ns && S[j + 1] <= L / A) tryB(S[j + 1]);
            }
            if (pcs.size() > 24) {
                nth_element(pcs.begin(), pcs.begin() + 24, pcs.end(),
                            [](const ProdCand& x, const ProdCand& y) { return x.R < y.R; });
                pcs.resize(24);
            }
            sort(pcs.begin(), pcs.end(), [](const ProdCand& x, const ProdCand& y) { return x.R < y.R; });
            for (const auto& pc : pcs) {
                bool aInK = inKv(pc.A), bInK = inKv(pc.B);
                if (!aInK && !inS1x(pc.A)) continue;
                if (!bInK && !inS1x(pc.B)) continue;
                bool pInK = inKv(pc.P);
                u64 ex[3] = {0, 0, 0};
                int nEx = 0;
                if (!aInK) ex[nEx++] = pc.A;
                if (!bInK && pc.B != pc.A) ex[nEx++] = pc.B;
                if (!pInK && pc.P != target) ex[nEx++] = pc.P;
                int costP = nEx;
                if (costP > need) continue;
                if (fastFinishResidual(pc.R, ex, nEx, costP)) return true;
                if (pc.R > 0 && need - costP >= 3) {
                    brs.push_back({pc.R, {ex[0], ex[1], ex[2]}, nEx, costP, pc.R});
                }
            }
        }
    }

    if (brs.empty()) {
        ttFail.insert(ttKey);
        return false;
    }

    sort(brs.begin(), brs.end(), [](const IddfsBranch& a, const IddfsBranch& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        return a.cost < b.cost;
    });

    const int maxTry = (depth == 0) ? 18 : 8;
    int tried = 0;
    unordered_set<u64> seenSub;
    for (const auto& br : brs) {
        if (tried >= maxTry || nodes >= nodeCap) break;
        if (!seenSub.insert(br.sub).second) continue;
        int subRem = need - br.cost;
        if (subRem < 1) continue;
        tried++;

        vector<u64> subPlan;
        subPlan.reserve(8);
        if (iddfsSolveRec(br.sub, subRem, false, depth + 1, subPlan, nodes, nodeCap, ttFail, rootX)) {
            // Order: subPlan (derives br.sub) -> br.ex (derives P/z) -> target (if !isRoot)
            // Note: for Horner-2 (z = target +- k1, y = z/k2), subPlan derives y, then z = y*k2, then target = z +- k1.
            // For near-product (target = P +- R), subPlan derives R, br.ex derives A, B, P, then target = P +- R.
            for (u64 v : subPlan) outPlan.push_back(v);
            for (int i = 0; i < br.nEx; ++i) {
                if (br.ex[i] && br.ex[i] != rootX && !inKv(br.ex[i])) outPlan.push_back(br.ex[i]);
            }
            if (!isRoot) outPlan.push_back(target);
            return true;
        }
    }

    ttFail.insert(ttKey);
    return false;
}

// Heavy-Cone Deep IDDFS Move (targets f >= iddfsMinF, depths up to iddfsMaxDepth = 7)
int iddfsHeavyConeMove() {
    double t0 = nowSec();
    stIddfsCalls++;

    // Sample up to 28 nodes with anyRm(x) weighted by f^2 * Bayesian targetPriority (skipping cooled-down dead targets)
    vector<pair<int, double>> cands;
    vector<pair<int, double>> cooledFallback;
    cands.reserve(28);
    double totW = 0.0, totCoolW = 0.0;
    int off = (int)rng(nal);
    int checked = 0;
    for (int step = 0; step < nal && checked < 28; ++step) {
        int i = (off + step * 17) % nal;
        int x = al[i];
        if (fre(x) || !anyRm(x)) continue;
        checked++;
        int f = computeRm(x, max(oRmCap, 12));
        releaseRm();
        if (f >= iddfsMinF) {
            double pr = targetPriority(val[x], 0);
            if (pr > 0.0) {
                double w = (double)(f * f) * pr;
                cands.push_back({x, w});
                totW += w;
            } else {
                double w = (double)(f * f);
                cooledFallback.push_back({x, w});
                totCoolW += w;
            }
        }
    }
    if (cands.empty()) {
        if (cooledFallback.empty()) { tIddfs += nowSec() - t0; return -1; }
        cands.swap(cooledFallback);
        totW = totCoolW;
    }

    double pick = rng.u() * totW;
    int x = cands.back().first;
    for (auto& pr : cands) {
        pick -= pr.second;
        if (pick <= 0.0) { x = pr.first; break; }
    }

    int f = computeRm(x, max(oRmCap, 12));
    if (f < iddfsMinF) { releaseRm(); tIddfs += nowSec() - t0; return -1; }
    syncPairs();
    closureK();
    loadK();
    const u64 X = rb.X;
    genS1(X);
    if (nlAge++ >= oNA) genNear();

    bool allowUp = gcMode ? (rng.u() < gcUp * 0.5) : false;
    int maxLim = min(iddfsMaxDepth, f + (allowUp ? 1 : 0));

    vector<u64> bestClean;
    int bestNet = 99;
    double bestPhi = -1e9;
    int nodes = 0;
    unordered_set<u64> ttFail;
    ttFail.reserve(512);

    // Iterative Deepening from d = 1 .. maxLim!
    for (int d = 1; d <= maxLim && nodes < iddfsNodeCap; ++d) {
        if (bestNet < 0 && d > f + bestNet) break; // Already found a strictly shorter depth
        vector<u64> rawPlan;
        rawPlan.reserve(10);
        if (iddfsSolveRec(X, d, true, 0, rawPlan, nodes, iddfsNodeCap, ttFail, X)) {
            vector<u64> clean;
            if (iddfsVerifyAndCompact(rawPlan, X, clean)) {
                int c = 0, kept = 0;
                for (u64 v : clean) {
                    int s = look(v);
                    if (s < 0) c++;
                    else if (gone[s]) kept++;
                }
                int net = c - (f - kept);
                if (net <= (allowUp ? 1 : 0) && !(kept == (int)clean.size() && (int)clean.size() >= f)) {
                    double phi = phiWeight > 0 ? phiPlanScore(clean, posv[x]) : 0.0;
                    if (net < bestNet || (net == bestNet && phi > bestPhi)) {
                        bestNet = net;
                        bestPhi = phi;
                        bestClean = move(clean);
                    }
                    if (bestNet < 0) break; // Strict improvement found at minimum IDDFS depth!
                }
            }
        }
    }

    stIddfsNodes += nodes;
    vector<int> Rm = rb.Rm;
    releaseRm();

    if (bestClean.empty() || bestNet > (allowUp ? 1 : 0)) {
        recordTargetOutcome(X, 0, false);
        tIddfs += nowSec() - t0;
        return 0;
    }

    stIddfsHits++;
    int c0 = cost();
    bool ok = applyPlan(x, Rm, bestClean, allowUp ? 1 : 0);
    recordTargetOutcome(X, 0, ok);
    tIddfs += nowSec() - t0;
    if (ok) {
        stIddfsAcc++;
        if (cost() < c0) stIddfsGain += (c0 - cost());
        return (cost() < c0) ? 2 : 1;
    }
    return 0;
}

// Multi-Target Coupled Shared-Hub IDDFS Move (k = 2 targets):
// Proposes candidate shared hubs H linking (X1, X2) and jointly rebuilds both via IDDFS.
int jointHubIddfsMove() {
    double t0 = nowSec();
    stJointCalls++;

    vector<int> grp;
    if (!pickDeepGroup(grp) || grp.size() != 2) {
        tJoint += nowSec() - t0;
        return -1;
    }
    int fg = computeRmMulti(grp, 2 * max(oRmCap, 10));
    if (fg < 4) { releaseRm(); tJoint += nowSec() - t0; return -1; }

    syncPairs();
    closureK();
    loadK();
    const u64 X1 = val[grp[0]], X2 = val[grp[1]];
    genS1(X1);
    if (nlAge++ >= oNA) genNear();

    vector<int> Rm = rb.Rm;
    unordered_set<u64> rmVals;
    for (int r : Rm) rmVals.insert(val[r]);

    // Propose shared hubs H linking X1 and X2:
    // 1. Direct difference / sum D = |X1 - X2|, S = X1 + X2 (if derivable in <= 2 ops from K!)
    // 2. Common quotient hubs: H = X1 / k1 when |X2 - k2 * H| is small or X2 % H == 0
    // 3. Direct sequential IDDFS: solve X1 in <= c1, then check if X2 is 1..2 ops from K u {X1, plan1}
    vector<u64> bestPlan;
    int bestNet = 99;
    double bestPhi = -1e9;

    auto evalJointPlan = [&](const vector<u64>& rawPlan) {
        // Compute net cost against fg (exact verification happens via loadSet below)
        vector<u64> uniq;
        uniq.reserve(rawPlan.size());
        for (u64 v : rawPlan) {
            if (v == 0 || v > L || v == X1 || v == X2 || inKv(v)) continue;
            if (find(uniq.begin(), uniq.end(), v) == uniq.end()) uniq.push_back(v);
        }
        int kept = 0, added = 0;
        for (u64 v : uniq) {
            if (rmVals.count(v)) kept++;
            else if (look(v) < 0) added++;
        }
        int net = added - (fg - kept);
        if (net > 0) return;
        double phi = phiWeight > 0 ? phiPlanScore(uniq) : 0.0;
        if (net < bestNet || (net == bestNet && phi > bestPhi)) {
            bestNet = net;
            bestPhi = phi;
            bestPlan = move(uniq);
        }
    };

    // Strategy A: Direct Difference/Sum bridge (X2 = X1 +- D, or X2 = S - X1)
    {
        u64 D = X1 > X2 ? X1 - X2 : X2 - X1;
        vector<u64> dPlan;
        int dCost = 99;
        if (inKv(D)) dCost = 0;
        else if (inS1x(D)) { dCost = 1; dPlan.push_back(D); }
        else {
            u64 w = s2of(D);
            if (w && w != X1 && w != X2 && !inKv(w)) { dCost = 2; dPlan.push_back(w); dPlan.push_back(D); }
        }
        if (dCost <= 2 && fg - dCost >= 1) {
            int rem1 = min(iddfsMaxDepth, fg - dCost);
            int nodes = 0;
            unordered_set<u64> ttFail;
            for (u64 anchor : {X1, X2}) {
                for (int d = 1; d <= rem1 && nodes < 120; ++d) {
                    vector<u64> p1;
                    if (iddfsSolveRec(anchor, d, true, 0, p1, nodes, 120, ttFail, anchor)) {
                        vector<u64> clean1;
                        if (iddfsVerifyAndCompact(p1, anchor, clean1)) {
                            vector<u64> comb = clean1;
                            for (u64 v : dPlan) comb.push_back(v);
                            evalJointPlan(comb);
                            break;
                        }
                    }
                }
                if (bestNet < 0) break;
            }
        }
    }

    // Strategy B: Shared Quotient/Scale Hub H (X1 = a * H +- r1, X2 = b * H +- r2)
    if (bestNet >= 0) {
        u64 hiX = max(X1, X2), loX = min(X1, X2);
        // Check if hiX = k * loX +- R (direct reuse of loX to make hiX!)
        for (int i = 0; i < nk && bestNet >= 0; ++i) {
            u64 k = kv[i];
            if (k < 2 || loX > L / k) continue;
            u64 P = k * loX;
            u64 R = P > hiX ? P - hiX : hiX - P;
            if (R == hiX || R == loX) continue;
            vector<u64> rPlan;
            int rCost = 99;
            if (R == 0) rCost = 0;
            else if (inKv(R)) { rCost = 1; rPlan.push_back(P); }
            else if (inS1x(R)) { rCost = 2; rPlan.push_back(P); rPlan.push_back(R); }
            else if (fg >= 5) {
                u64 w = s2of(R);
                if (w && w != hiX && w != loX && !inKv(w)) {
                    rCost = 3; rPlan.push_back(P); rPlan.push_back(w); rPlan.push_back(R);
                }
            }
            if (rCost <= 3 && fg - rCost >= 1) {
                int rem1 = min(iddfsMaxDepth, fg - rCost);
                int nodes = 0;
                unordered_set<u64> ttFail;
                for (int d = 1; d <= rem1 && nodes < 100; ++d) {
                    vector<u64> p1;
                    if (iddfsSolveRec(loX, d, true, 0, p1, nodes, 100, ttFail, loX)) {
                        vector<u64> clean1;
                        if (iddfsVerifyAndCompact(p1, loX, clean1)) {
                            vector<u64> comb = clean1;
                            for (u64 v : rPlan) comb.push_back(v);
                            evalJointPlan(comb);
                            break;
                        }
                    }
                }
            }
        }
    }

    // Strategy C: Sequential IDDFS with K1 = K u {X1, plan1} -> 1..2 op bridge to X2
    if (bestNet >= 0 && fg >= 5) {
        int nodes = 0;
        unordered_set<u64> ttFail;
        vector<u64> p1, clean1;
        int lim1 = min(5, fg - 1);
        for (int d = 1; d <= lim1 && nodes < 110; ++d) {
            p1.clear();
            if (iddfsSolveRec(X1, d, true, 0, p1, nodes, 110, ttFail, X1)) {
                if (iddfsVerifyAndCompact(p1, X1, clean1)) break;
                clean1.clear();
            }
        }
        if (!clean1.empty()) {
            // Check if X2 is derivable using 1..2 ops leveraging (clean1 u {X1})!
            vector<u64> ext = clean1;
            ext.push_back(X1);
            int rem2 = fg - (int)clean1.size();
            if (rem2 >= 1) {
                for (u64 h : ext) {
                    bool found = false;
                    invOps(X2, h, L, [&](u64 w, int) {
                        if (found || w == X2 || w == 0 || w > L) return;
                        if (inKv(w) || find(ext.begin(), ext.end(), w) != ext.end()) {
                            evalJointPlan(clean1);
                            found = true;
                        } else if (rem2 >= 1 && inS1x(w)) {
                            vector<u64> comb = clean1;
                            comb.push_back(w);
                            evalJointPlan(comb);
                            found = true;
                        } else if (rem2 >= 2) {
                            u64 w0 = s2of(w);
                            if (w0 && w0 != X1 && w0 != X2 && !inKv(w0)) {
                                vector<u64> comb = clean1;
                                comb.push_back(w0);
                                comb.push_back(w);
                                evalJointPlan(comb);
                                found = true;
                            }
                        }
                    });
                    if (bestNet < 0) break;
                }
            }
        }
    }

    releaseRm();

    if (bestPlan.empty() || bestNet > 0) {
        tJoint += nowSec() - t0;
        return 0;
    }

    stJointHits++;
    // Verify full closure via loadSet + pruneAll (just like deepMove)
    vector<u64> snap = curSetOrdered();
    int c0 = cost();
    double px = min(posv[grp[0]], posv[grp[1]]);
    vector<pair<double, u64>> ord;
    ord.reserve(nal + bestPlan.size());
    for (int i = 0; i < nal; ++i) {
        if (!isS[al[i]] && !rmVals.count(av[i])) ord.push_back({posv[al[i]], av[i]});
    }
    for (size_t i = 0; i < bestPlan.size(); ++i) {
        u64 v = bestPlan[i];
        if (look(v) < 0 || rmVals.count(v)) {
            ord.push_back({px - 1e-3 * (bestPlan.size() - i), v});
        }
    }
    sort(ord.begin(), ord.end());
    vector<u64> nv;
    nv.reserve(ord.size());
    for (auto& pr : ord) {
        if (nv.empty() || nv.back() != pr.second) nv.push_back(pr.second);
    }

    bool accepted = false;
    if (loadSet(nv)) {
        if (!gcMode) pruneAll(-1);
        int cc = cost();
        if (cc < c0 || (cc == c0 && rng.u() < 0.35)) {
            accepted = true;
            stJointAcc++;
            if (cc < c0) stJointGain += (c0 - cc);
            movesSinceFail += 50;
            onState();
        } else {
            loadSet(snap);
        }
    } else {
        loadSet(snap);
    }

    tJoint += nowSec() - t0;
    return accepted ? (cost() < c0 ? 2 : 1) : 0;
}
