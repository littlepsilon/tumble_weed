// Included inside struct HyperGC : Walker
// Partial Graver Basis / Algebraic Ring Augmentation Operators (Ag = 0):
//   1) Ring Automorphisms (Distributive Factor/Expand a*b +- a*c <-> a*(b+-c) & Associative Commutator (a op b) op c <-> (a op c) op b)
//   2) Consumer-Pivot Binomial Elimination (Grobner reduction: eliminate internal hub H by chaining y_j off pivot consumer y_p)
//   3) Covariant Additive Hub Gauge Shift:   H -> H' = H +- delta (with S2(K) + plan-chaining + midpoint/partner anchors)
//   4) Covariant Multiplicative Gauge Scale: H -> c*H or H/c (including exact division consumers + gcd(Y0, Y1) anchors)
//   5) Unimodular 2-Hub Rotation in SL_2(Z): (H1, H2) -> (H1 +- H2, H2)

double graverEvery = 0.050;
ll stGravCalls = 0, stGravHits = 0, stGravAcc = 0, stGravGain = 0, stGravHops = 0;
ll stGravAdd = 0, stGravMul = 0, stGravRot = 0, stGravRing = 0, stGravPiv = 0;

struct HubConsumer {
    int ySlot;      // consumer slot (target or downstream node to keep invariant)
    int midSlot;    // -1 for direct 1-level consumer; >=0 for 2-level affine z = (m*h) +- r where mid = m*h
    u64 mVal;       // multiplier/divisor on h (1 for additive)
    u64 rVal;       // additive partner (0 for pure mul/div)
    int mode;       // 0: additive (y = h+-r / r-h), 1: pure mul (y = m*h), 2: 2-level affine (y = m*h +- r), 3: exact div (y = h/m or m/h)
};

// Helper: extract operands (u, v) and op-kind of slot z from its supporting triple t.
// kind: 0: z = u + v, 1: z = u - v, 2: z = u * v, 3: z = u / v. Returns false if invalid.
inline bool gravDecodeTriple(int z, int t, int& u, int& v, int& kind) const {
    if (t < 0) return false;
    int a = ta[t], b = tb[t], c = tc[t];
    bool isM = (tm[t] != 0);
    if (c == z) {
        u = a; v = b;
        kind = isM ? 2 : 0;
        return true;
    }
    if (a == z) {
        u = c; v = b;
        kind = isM ? 3 : 1;
        return true;
    }
    if (b == z) {
        u = c; v = a;
        kind = isM ? 3 : 1;
        return true;
    }
    return false;
}

// Check if value v is derivable in 1 op from (plan x K) or (plan x plan).
inline bool gravDerivableFromPlan(u64 v, const vector<u64>& plan) const {
    for (size_t i = 0; i < plan.size(); i++) {
        u64 u = plan[i];
        if (u == 0) continue;
        if (u + u == v) return true;
        if (u > 1 && u <= L / u && u * u == v) return true;
        if (v > u && inKv(v - u)) return true;
        if (u > v && inKv(u - v)) return true;
        if (v <= L - u && inKv(v + u)) return true;
        if (u > 1 && v % u == 0 && inKv(v / u)) return true;
        if (v > 1 && u % v == 0 && inKv(u / v)) return true;
        if (u > 1 && v > 1 && u <= L / v && inKv(u * v)) return true;
        for (size_t j = 0; j < i; j++) {
            u64 w = plan[j];
            if (u <= L - w && u + w == v) return true;
            if ((u > w ? u - w : w - u) == v) return true;
            if (u > 1 && w > 1 && u <= L / w && u * w == v) return true;
            if (w > 1 && u % w == 0 && u / w == v) return true;
            if (u > 1 && w % u == 0 && w / u == v) return true;
        }
    }
    return false;
}

// Plan-aware minimal cost (0, 1, or 2) to synthesize v from K u plan, appending new values in topological order.
inline int gravSynthVal(u64 v, int maxC, vector<u64>& plan, const unordered_set<u64>& forbid) {
    if (v == 0 || v > L || forbid.count(v)) return 99;
    if (inKv(v)) return 0;
    for (u64 u : plan) if (u == v) return 0;
    if (maxC >= 1 && (inS1x(v) || gravDerivableFromPlan(v, plan))) {
        plan.push_back(v);
        return 1;
    }
    if (maxC >= 2) {
        u64 w = s2of(v);
        if (w && w <= L && !forbid.count(w) && !inKv(w)) {
            bool wHave = false;
            for (u64 u : plan) if (u == w) { wHave = true; break; }
            if (!wHave) plan.push_back(w);
            plan.push_back(v);
            return wHave ? 1 : 2;
        }
    }
    return 99;
}

// Atomically apply a verified Graver candidate replacing RmSlots with `newPlan` at `placePos`.
// Guarantees strict change (rejects no-ops). Returns: 2 = strict cost drop, 1 = verified neutral hop, 0 = rejected.
int gravCommitGauge(const vector<int>& RmSlots, const vector<u64>& newPlan,
                    double placePos, bool allowNeutralHop) {
    unordered_set<u64> rmVals;
    rmVals.reserve(RmSlots.size() * 2 + 4);
    for (int r : RmSlots) rmVals.insert(val[r]);

    vector<pair<double, u64>> ord;
    ord.reserve(nal + newPlan.size());
    for (int i = 0; i < nal; i++) {
        int sl = al[i];
        if (!isS[sl] && !rmVals.count(av[i])) ord.push_back({posv[sl], av[i]});
    }
    bool hasNovel = false;
    for (size_t i = 0; i < newPlan.size(); i++) {
        u64 v = newPlan[i];
        if (v == 0 || v > L) continue;
        int sl = look(v);
        if (sl < 0) {
            hasNovel = true;
            ord.push_back({placePos - 1e-3 * (double)(newPlan.size() - i), v});
        } else if (rmVals.count(v)) {
            ord.push_back({placePos - 1e-3 * (double)(newPlan.size() - i), v});
        }
    }
    sort(ord.begin(), ord.end());
    vector<u64> nv;
    nv.reserve(ord.size());
    for (auto& pr : ord) {
        if (nv.empty() || nv.back() != pr.second) nv.push_back(pr.second);
    }

    int c0 = cost();
    // Reject no-ops (same size and no novel values)
    if ((int)nv.size() >= c0 && !hasNovel) return 0;

    vector<u64> snap = curSetOrdered();
    if (!loadSet(nv)) {
        loadSet(snap);
        return 0;
    }
    if (!gcMode) pruneAll(-1);
    int c1 = cost();
    if (c1 < c0) {
        stGravAcc++;
        stGravGain += (c0 - c1);
        movesSinceFail += 50;
        onState();
        return 2;
    }
    if (c1 == c0 && allowNeutralHop && hasNovel) {
        stGravAcc++;
        stGravHops++;
        movesSinceFail += 20;
        onState();
        return 1;
    }
    loadSet(snap);
    return 0;
}

// =================================================================================================
// Generator 1: Exact Ring Automorphisms (Ag = 0 in Z[+, -, *, /])
//   A1) Distributive Expansion:  x * (p +- q)  ->  (x*p) +- (x*q)
//   A2) Distributive Factoring:  u +- v        ->  d * ((u/d) +- (v/d))  for d | gcd(u, v)
//   A3) Associative Commutator:  (a op b) op c ->  (a op c) op b  (with 48-reg span-shrinking bias!)
// =================================================================================================
int graverRingMove() {
    int off = (int)rng(nal);
    // Scan up to 24 nodes; prioritize strict wins (net < 0), else span-shrinking / distributive flips
    struct RingCand {
        int zSlot;
        vector<int> rmSlots;
        vector<u64> plan;
        double placePos;
        int net;
        bool spanBetter;
    };
    bool foundBest = false;
    RingCand bestC{};
    bestC.net = 99;

    for (int step = 0; step < nal && step < 28; step++) {
        int z = al[(off + step * 17) % nal];
        if (isS[z] || fre(z) || sup[z] < 0) continue;
        int u, v, zKind;
        if (!gravDecodeTriple(z, sup[z], u, v, zKind)) continue;
        if (u == v) continue;
        u64 vz = val[z], vu = val[u], vv = val[v];

        // --- A1: Distributive Expansion z = x * s, s = p +- q ---
        if (zKind == 2) {
            int pairs[2][2] = {{u, v}, {v, u}};
            for (int pi = 0; pi < 2; pi++) {
                int x = pairs[pi][0], s = pairs[pi][1];
                if (isS[s] || isT[s] || fre(s) || sup[s] < 0 || tm[sup[s]] != 0) continue;
                int p, q, sKind;
                if (!gravDecodeTriple(s, sup[s], p, q, sKind)) continue;
                if (p == q || p == z || q == z || p == x || q == x) continue;
                u64 vx = val[x], vp = val[p], vq = val[q];
                if (vx > L / vp || vx > L / vq) continue;
                u64 p1 = vx * vp, p2 = vx * vq;
                if (p1 == vz || p2 == vz || p1 == p2) continue;
                // Quick filter: at least one product already in V OR s has low degree (likely private)
                bool hit1 = (look(p1) >= 0), hit2 = (look(p2) >= 0);
                if (!hit1 && !hit2 && inc[s].size() > 3) continue;

                int fRm = computeRm(z, 12);
                if (fRm < 1 || find(rb.Rm.begin(), rb.Rm.end(), s) == rb.Rm.end()) {
                    releaseRm();
                    continue;
                }
                syncPairs(); closureK(); loadK(); genS1(vz);
                unordered_set<u64> forb = {vz};
                vector<u64> plan;
                int c1 = gravSynthVal(p1, 1, plan, forb);
                int c2 = (c1 < 99) ? gravSynthVal(p2, 1, plan, forb) : 99;
                if (c1 < 99 && c2 < 99) {
                    int net = (int)plan.size() - fRm;
                    bool hasNov = false;
                    for (u64 pv : plan) if (look(pv) < 0) hasNov = true;
                    if (net < 0 || (net == 0 && hasNov)) {
                        double pPos = min(posv[z] - 0.01, max(posv[x], max(posv[p], posv[q])) + 0.01);
                        bool spB = (pPos < posv[s]);
                        if (!foundBest || net < bestC.net || (net == bestC.net && spB && !bestC.spanBetter)) {
                            foundBest = true;
                            bestC = {z, rb.Rm, move(plan), pPos, net, spB};
                        }
                    }
                }
                releaseRm();
                if (foundBest && bestC.net < 0) break;
            }
            if (foundBest && bestC.net < 0) break;
        }

        // --- A2: Distributive Factoring z = u +- v with gcd(vu, vv) >= 2 ---
        if ((zKind == 0 || zKind == 1) && (removable(u) || removable(v))) {
            u64 g = std::gcd(vu, vv);
            if (g >= 2) {
                int fRm = computeRm(z, 12);
                if (fRm >= 2) {
                    syncPairs(); closureK(); loadK(); genS1(vz);
                    unordered_set<u64> forb = {vz};
                    u64 dCands[8];
                    int nD = 0;
                    dCands[nD++] = g;
                    for (u64 k : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL}) {
                        if (nD < 8 && g > k && g % k == 0) dCands[nD++] = g / k;
                    }
                    for (int di = 0; di < nD; di++) {
                        u64 d = dCands[di];
                        if (d < 2 || vz % d != 0) continue;
                        u64 q = vz / d;
                        if (q == 0 || q == vz || q == d) continue;
                        vector<u64> plan;
                        int cd = gravSynthVal(d, 1, plan, forb);
                        if (cd >= 99) continue;
                        int remB = fRm - (int)plan.size();
                        if (remB < 0) continue;
                        int cq = gravSynthVal(q, min(2, max(1, remB)), plan, forb);
                        if (cq >= 99) continue;
                        int net = (int)plan.size() - fRm;
                        bool hasNov = false;
                        for (u64 pv : plan) if (look(pv) < 0) hasNov = true;
                        if (net < 0 || (net == 0 && hasNov)) {
                            if (!foundBest || net < bestC.net) {
                                foundBest = true;
                                bestC = {z, rb.Rm, move(plan), posv[z] - 0.01, net, true};
                            }
                            if (net < 0) break;
                        }
                    }
                }
                releaseRm();
                if (foundBest && bestC.net < 0) break;
            }
        }

        // --- A3: Associative Commutator (a op b) op c <-> (a op c) op b ---
        {
            int zIsM = (zKind >= 2) ? 1 : 0;
            int pairs[2][2] = {{u, v}, {v, u}};
            for (int pi = 0; pi < 2; pi++) {
                int m = pairs[pi][0], c = pairs[pi][1];
                if (isS[m] || isT[m] || fre(m) || sup[m] < 0) continue;
                if ((tm[sup[m]] != 0) != (zIsM != 0)) continue;
                int a, b, mKind;
                if (!gravDecodeTriple(m, sup[m], a, b, mKind)) continue;
                if (a == b || a == c || b == c || a == z || b == z || c == z) continue;

                // Compute the two conjugate associative intermediates m1=(a,c) and m2=(b,c)
                u64 mCands[2] = {0, 0};
                double mPos[2] = {0.0, 0.0};
                if (!zIsM) {
                    // Signed coefficients: val[m] = sA*A + sB*B, val[z] = sM*val[m] + sC*C
                    int sA = 1, sB = (mKind == 0) ? 1 : -1;
                    int sM = 1, sC = 1;
                    if (zKind == 0) { sM = 1; sC = 1; }
                    else {
                        // z = u - v
                        if (m == u) { sM = 1; sC = -1; }
                        else { sM = -1; sC = 1; }
                    }
                    int eA = sM * sA, eB = sM * sB, eC = sC;
                    __int128 va = (__int128)val[a], vb = (__int128)val[b], vc = (__int128)val[c];
                    __int128 r1 = eA * va + eC * vc;
                    if (r1 != 0) {
                        __int128 am1 = r1 > 0 ? r1 : -r1;
                        if (am1 <= (__int128)L && (u64)am1 != val[m] && (u64)am1 != vz) {
                            mCands[0] = (u64)am1;
                            mPos[0] = max(posv[a], posv[c]) + 1e-4;
                        }
                    }
                    __int128 r2 = eB * vb + eC * vc;
                    if (r2 != 0) {
                        __int128 am2 = r2 > 0 ? r2 : -r2;
                        if (am2 <= (__int128)L && (u64)am2 != val[m] && (u64)am2 != vz) {
                            mCands[1] = (u64)am2;
                            mPos[1] = max(posv[b], posv[c]) + 1e-4;
                        }
                    }
                } else {
                    // Multiplicative exponents in {+1, -1}
                    int sA = 1, sB = (mKind == 2) ? 1 : -1;
                    int sM = 1, sC = 1;
                    if (zKind == 2) { sM = 1; sC = 1; }
                    else {
                        if (m == u) { sM = 1; sC = -1; }
                        else { sM = -1; sC = 1; }
                    }
                    int eA = sM * sA, eB = sM * sB, eC = sC;
                    auto mulPair = [&](u64 x, int ex, u64 y, int ey) -> u64 {
                        if (ex == ey) return (x <= L / y) ? (x * y) : 0;
                        if (ex == 1 && ey == -1) return (y > 0 && x % y == 0) ? (x / y) : 0;
                        return (x > 0 && y % x == 0) ? (y / x) : 0;
                    };
                    u64 r1 = mulPair(val[a], eA, val[c], eC);
                    if (r1 > 0 && r1 <= L && r1 != val[m] && r1 != vz) {
                        mCands[0] = r1;
                        mPos[0] = max(posv[a], posv[c]) + 1e-4;
                    }
                    u64 r2 = mulPair(val[b], eB, val[c], eC);
                    if (r2 > 0 && r2 <= L && r2 != val[m] && r2 != vz) {
                        mCands[1] = r2;
                        mPos[1] = max(posv[b], posv[c]) + 1e-4;
                    }
                }

                if (mCands[0] == 0 && mCands[1] == 0) continue;

                int fRm = computeRm(z, 8);
                if (fRm >= 1 && find(rb.Rm.begin(), rb.Rm.end(), m) != rb.Rm.end() &&
                    !gone[a] && !gone[b] && !gone[c]) {
                    double oldSpan = max(posv[a], posv[b]);
                    for (int ci = 0; ci < 2; ci++) {
                        u64 mc = mCands[ci];
                        if (mc == 0) continue;
                        int sl = look(mc);
                        bool inK = (sl >= 0 && !gone[sl]);
                        int net = (inK ? 0 : 1) - fRm;
                        bool spB = (mPos[ci] < oldSpan);
                        if (net < 0 || (net == 0 && !inK && (spB || rng.u() < 0.35))) {
                            vector<u64> plan;
                            if (!inK) plan.push_back(mc);
                            if (!foundBest || net < bestC.net || (net == bestC.net && spB && !bestC.spanBetter)) {
                                foundBest = true;
                                bestC = {z, rb.Rm, move(plan), min(posv[z] - 1e-3, mPos[ci]), net, spB};
                            }
                        }
                    }
                }
                releaseRm();
                if (foundBest && bestC.net < 0) break;
            }
            if (foundBest && bestC.net < 0) break;
        }
    }

    if (!foundBest) return 0;
    stGravHits++;
    bool allowHop = (bestC.net == 0) && (bestC.spanBetter ? (rng.u() < 0.70) : (rng.u() < 0.35));
    int res = gravCommitGauge(bestC.rmSlots, bestC.plan, bestC.placePos, allowHop);
    if (res > 0) stGravRing++;
    return res;
}

// =================================================================================================
// Generators 2-5: Multi-Consumer Hub Pivot Elimination + Covariant Gauge Shift / Scale / SL_2(Z)
// =================================================================================================
int graverHubAndPivotMove() {
    struct HubCand { int h; vector<HubConsumer> cons; int addCnt; int mulCnt; };
    vector<HubCand> hubs;
    hubs.reserve(24);

    int off = (int)rng(nal);
    int scanned = 0;
    for (int step = 0; step < nal && scanned < 48 && hubs.size() < 12; step++) {
        int h = al[(off + step * 13) % nal];
        if (isS[h] || isT[h] || fre(h)) continue;
        scanned++;

        vector<HubConsumer> cons;
        int addCnt = 0, mulCnt = 0;
        unordered_set<int> seenY;
        for (int t : inc[h]) {
            int a = ta[t], b = tb[t], c = tc[t];
            bool isM = (tm[t] != 0);
            int m3[3] = {a, b, c};
            for (int y : m3) {
                if (y == h || sup[y] != t || fre(y) || !seenY.insert(y).second) continue;
                int other = (a == h && b == y) ? c : (b == h && a == y) ? c :
                            (a == h && c == y) ? b : (b == h && c == y) ? a :
                            (c == h && a == y) ? b : a;
                if (other == h || other == y) continue;
                if (!isM) {
                    cons.push_back({y, -1, 1, val[other], 0});
                    addCnt++;
                } else if (c == y) {
                    // y = m * h. Check 2-level affine z = (m * h) +- r
                    int zOnly = -1, zOther = -1, zCnt = 0;
                    if (!isT[y]) {
                        for (int t2 : inc[y]) {
                            if (t2 == t) continue;
                            int m2[3] = {ta[t2], tb[t2], tc[t2]};
                            for (int z : m2) {
                                if (z != y && sup[z] == t2) {
                                    zCnt++;
                                    if (!tm[t2] && zCnt == 1) {
                                        zOnly = z;
                                        int o2 = (ta[t2] == y && tb[t2] == z) ? tc[t2] :
                                                 (tb[t2] == y && ta[t2] == z) ? tc[t2] :
                                                 (ta[t2] == y && tc[t2] == z) ? tb[t2] :
                                                 (tb[t2] == y && tc[t2] == z) ? ta[t2] :
                                                 (tc[t2] == y && ta[t2] == z) ? tb[t2] : ta[t2];
                                        zOther = o2;
                                    }
                                }
                            }
                        }
                    }
                    if (zCnt == 1 && zOnly >= 0 && zOther >= 0 && zOnly != h && !fre(zOnly)) {
                        cons.push_back({zOnly, y, val[other], val[zOther], 2});
                        addCnt++;
                        mulCnt++;
                    } else {
                        cons.push_back({y, -1, val[other], 0, 1});
                        mulCnt++;
                    }
                } else {
                    // Exact division consumer: y = h / m (c == h) or y = m / h (c == other)
                    cons.push_back({y, -1, val[other], 0, 3});
                    mulCnt++;
                }
            }
        }
        if (cons.size() >= 2 && cons.size() <= 7) {
            hubs.push_back({h, move(cons), addCnt, mulCnt});
        }
    }
    if (hubs.empty()) return -1;

    // Bayesian priority selection across multi-consumer hubs (cooled-down dead hubs skipped unless all cooled)
    size_t hIdx = 0;
    double totW = 0.0;
    vector<double> hw(hubs.size(), 0.0);
    for (size_t i = 0; i < hubs.size(); ++i) {
        hw[i] = targetPriority(val[hubs[i].h], 1);
        totW += hw[i];
    }
    if (totW > 0.0) {
        double pk = rng.u() * totW;
        hIdx = hubs.size() - 1;
        for (size_t i = 0; i < hubs.size(); ++i) {
            pk -= hw[i];
            if (pk <= 0.0) { hIdx = i; break; }
        }
    } else {
        hIdx = rng(hubs.size());
    }
    const HubCand& hc = hubs[hIdx];
    int h = hc.h;
    u64 H = val[h];
    vector<int> Yslots;
    unordered_set<u64> forbidY;
    for (const auto& c : hc.cons) {
        if (find(Yslots.begin(), Yslots.end(), c.ySlot) == Yslots.end()) {
            Yslots.push_back(c.ySlot);
            forbidY.insert(val[c.ySlot]);
        }
    }
    if (Yslots.size() < 2) return -1;

    int fRm = computeRmMulti(Yslots, 24);
    if (fRm < 2) { releaseRm(); return 0; }
    bool hubRemoved = (find(rb.Rm.begin(), rb.Rm.end(), h) != rb.Rm.end());

    syncPairs();
    closureK();
    loadK();
    genS1(H);

    vector<u64> bestPlan;
    int bestNet = 99;
    int bestGenTag = 0; // 1=AddShift, 2=MulScale, 3=SL2Z-Rot, 5=PivotElim

    // --- Generator 2: Consumer-Pivot Binomial Elimination (Grobner reduction!) ---
    // Pick one consumer Y_p as pivot, derive Y_p from K (0 or 1 helper), then chain remaining Y_j off derived set!
    {
        int nY = (int)Yslots.size();
        int maxPiv = min(nY, 4);
        for (int pi = 0; pi < maxPiv; pi++) {
            u64 Yp = val[Yslots[pi]];
            vector<u64> plan;
            plan.reserve(12);
            // Derive pivot Yp itself (Yp is NOT in Rm, so only its helper needs to be added to plan!)
            bool pivOk = false;
            if (inS1x(Yp)) {
                pivOk = true; // 0 new ops!
            } else if (fRm >= 2) {
                u64 w = s2of(Yp);
                if (w && w <= L && !forbidY.count(w) && !inKv(w)) {
                    plan.push_back(w);
                    pivOk = true; // 1 new op
                }
            }
            if (!pivOk) continue;

            vector<u64> derived;
            derived.push_back(Yp);
            bool allOk = true;
            for (int j = 0; j < nY; j++) {
                if (j == pi) continue;
                u64 Yj = val[Yslots[j]];
                if ((int)plan.size() > fRm) { allOk = false; break; }

                // First check 0-cost direct link to K u derived u plan
                bool direct = inS1x(Yj) || gravDerivableFromPlan(Yj, plan) || gravDerivableFromPlan(Yj, derived);
                if (direct) {
                    derived.push_back(Yj);
                    continue;
                }
                // Try linking Yj to any already-derived consumer d via 1 helper r in { |Yj-d|, Yj+d, Yj/d, d/Yj }
                int remB = fRm - (int)plan.size();
                if (remB <= 0) { allOk = false; break; }
                int bestLinkC = 99;
                vector<u64> bestLinkP;
                for (u64 d : derived) {
                    u64 cands[4] = {
                        (Yj > d) ? (Yj - d) : (d - Yj),
                        (Yj <= L - d) ? (Yj + d) : 0,
                        (d > 1 && Yj % d == 0) ? (Yj / d) : 0,
                        (Yj > 1 && d % Yj == 0) ? (d / Yj) : 0
                    };
                    for (u64 r : cands) {
                        if (r == 0 || r > L || forbidY.count(r)) continue;
                        vector<u64> pTry = plan;
                        int cr = gravSynthVal(r, min(2, remB), pTry, forbidY);
                        if (cr < bestLinkC) {
                            bestLinkC = cr;
                            bestLinkP.swap(pTry);
                            if (bestLinkC <= 1) break;
                        }
                    }
                    if (bestLinkC <= 1) break;
                }
                // Also try direct S2(K) synthesis of Yj (1 helper w)
                if (bestLinkC > 1) {
                    u64 w = s2of(Yj);
                    if (w && w <= L && !forbidY.count(w) && !inKv(w)) {
                        vector<u64> pTry = plan;
                        if (find(pTry.begin(), pTry.end(), w) == pTry.end()) pTry.push_back(w);
                        bestLinkC = 1;
                        bestLinkP.swap(pTry);
                    }
                }
                if (bestLinkC >= 99) { allOk = false; break; }
                plan.swap(bestLinkP);
                derived.push_back(Yj);
            }
            if (!allOk) continue;

            int newCnt = 0, kept = 0;
            bool hasNov = false;
            for (u64 v : plan) {
                int s = look(v);
                if (s < 0) { newCnt++; hasNov = true; }
                else if (gone[s]) kept++;
            }
            int net = newCnt - (fRm - kept);
            if ((net < 0 || (net == 0 && hasNov)) && (net < bestNet || (net == bestNet && rng(2) == 0))) {
                bestNet = net;
                bestPlan = move(plan);
                bestGenTag = 5;
                if (bestNet < 0) break;
            }
        }
    }

    // --- Generators 3-5: Covariant Hub Gauge Transform H -> H' (only when hub H is in Rm) ---
    if (hubRemoved && bestNet >= 0) {
        struct GaugeCand { u64 Hp; int genTag; u64 scaleC; bool scaleUp; int maxHCost; };
        vector<GaugeCand> gCands;
        gCands.reserve(112);
        unordered_set<u64> seenHp;
        seenHp.insert(H);

        auto pushHp = [&](u64 hp, int tag, u64 sc, bool up) {
            if (hp == 0 || hp > L || forbidY.count(hp) || !seenHp.insert(hp).second) return;
            if (inKv(hp) || inS1x(hp)) {
                gCands.push_back({hp, tag, sc, up, 1});
            } else if (fRm >= 3 && s2of(hp) != 0) {
                gCands.push_back({hp, tag, sc, up, 2});
            }
        };

        // Pairwise exact anchors from first two consumers (midpoint, half-diff, gcd)
        {
            u64 Y0 = val[Yslots[0]], Y1 = val[Yslots[1]];
            if (Y0 <= L - Y1 && ((Y0 + Y1) & 1) == 0) pushHp((Y0 + Y1) >> 1, 1, 0, false);
            u64 diff = (Y0 > Y1) ? (Y0 - Y1) : (Y1 - Y0);
            if (diff > 1 && (diff & 1) == 0) pushHp(diff >> 1, 1, 0, false);
            u64 g = std::gcd(Y0, Y1);
            if (g >= 2) {
                pushHp(g, 2, 0, false);
                for (u64 d : {2ULL, 3ULL, 4ULL}) if (g > d && g % d == 0) pushHp(g / d, 2, d, false);
            }
        }

        // Generator 3: Additive Gauge Shift (partner shifts H +- r_j, Y0 +- K, H +- K)
        if (hc.addCnt >= 1) {
            for (const auto& con : hc.cons) {
                if (con.mode == 0 && con.rVal > 0) {
                    if (H > con.rVal) pushHp(H - con.rVal, 1, 0, false);
                    if (H <= L - con.rVal) pushHp(H + con.rVal, 1, 0, false);
                }
            }
            int anch = -1;
            for (size_t i = 0; i < hc.cons.size(); i++) if (hc.cons[i].mode == 0) { anch = (int)i; break; }
            if (anch >= 0) {
                u64 Y0 = val[hc.cons[anch].ySlot];
                int kStep = max(1, nk / 40);
                for (int i = 0; i < nk && gCands.size() < 56; i += kStep) {
                    u64 v = kv[i];
                    if (Y0 > v) pushHp(Y0 - v, 1, 0, false);
                    if (v > Y0) pushHp(v - Y0, 1, 0, false);
                    if (Y0 <= L - v) pushHp(Y0 + v, 1, 0, false);
                }
            }
            int kLim = min(nk, 20);
            for (int i = 0; i < kLim && gCands.size() < 72; i++) {
                u64 dk = kv[i];
                if (dk == 0) continue;
                if (H > dk) pushHp(H - dk, 1, 0, false);
                if (H <= L - dk) pushHp(H + dk, 1, 0, false);
            }
        }

        // Generator 4: Multiplicative Gauge Scale (H -> c*H or H/c)
        if (hc.mulCnt >= 1) {
            vector<u64> scaleCs = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16};
            vector<u64> ms;
            for (const auto& c : hc.cons) if (c.mode >= 1 && c.mVal >= 2) ms.push_back(c.mVal);
            for (size_t i = 0; i < ms.size(); i++) {
                scaleCs.push_back(ms[i]);
                for (size_t j = i + 1; j < ms.size(); j++) {
                    u64 g = std::gcd(ms[i], ms[j]);
                    if (g >= 2) scaleCs.push_back(g);
                }
            }
            for (int i = 0; i < min(nk, 16); i++) if (kv[i] >= 2) scaleCs.push_back(kv[i]);
            sort(scaleCs.begin(), scaleCs.end());
            scaleCs.erase(unique(scaleCs.begin(), scaleCs.end()), scaleCs.end());

            for (u64 c : scaleCs) {
                if (c < 2) continue;
                if (H <= L / c) pushHp(H * c, 2, c, true);
                if (H % c == 0 && H / c >= 2) pushHp(H / c, 2, c, false);
            }
        }

        // Generator 5: Unimodular 2-Hub Rotation SL_2(Z) (H' = H +- H2)
        if (hc.addCnt >= 1 && nk >= 4) {
            int rOff = (int)rng(nk);
            for (int q = 0; q < min(nk, 16) && gCands.size() < 112; q++) {
                u64 H2 = kv[(rOff + q * 7) % nk];
                if (H2 == H || H2 == 0) continue;
                if (H <= L - H2) pushHp(H + H2, 3, H2, false);
                pushHp((H > H2) ? (H - H2) : (H2 - H), 3, H2, false);
            }
        }

        for (const auto& gc : gCands) {
            u64 Hp = gc.Hp;
            vector<u64> plan;
            plan.reserve(16);
            int cH = gravSynthVal(Hp, gc.maxHCost, plan, forbidY);
            if (cH >= 99) continue;

            bool allOk = true;
            for (const auto& con : hc.cons) {
                int remB = fRm - (int)plan.size();
                if (remB < 0) { allOk = false; break; }
                u64 Y = val[con.ySlot];
                int stepMaxC = (remB >= 2) ? 2 : 1;

                // Free shortcut: Y already 1-op derivable from K u plan!
                if (inS1x(Y) || gravDerivableFromPlan(Y, plan)) continue;

                if (con.mode == 0) {
                    u64 r1 = (Y > Hp) ? (Y - Hp) : (Hp - Y);
                    u64 r2 = (Y <= L - Hp) ? (Y + Hp) : 0;
                    vector<u64> p1 = plan, p2 = plan;
                    int c1 = (r1 > 0) ? gravSynthVal(r1, stepMaxC, p1, forbidY) : 0;
                    int c2 = (r2 > 0) ? gravSynthVal(r2, stepMaxC, p2, forbidY) : 99;
                    if (c1 <= c2 && c1 < 99) { plan.swap(p1); }
                    else if (c2 < 99) { plan.swap(p2); }
                    else if (Hp > 1 && Y % Hp == 0 && gravSynthVal(Y / Hp, stepMaxC, plan, forbidY) < 99) continue;
                    else { allOk = false; break; }
                } else if (con.mode == 1 || con.mode == 3) {
                    bool okM = false;
                    if (Hp > 1 && Y % Hp == 0 && gravSynthVal(Y / Hp, stepMaxC, plan, forbidY) < 99) okM = true;
                    else if (Y > 1 && Hp % Y == 0 && gravSynthVal(Hp / Y, stepMaxC, plan, forbidY) < 99) okM = true;
                    else if (Hp > 1 && Y > 1 && Y <= L / Hp && gravSynthVal(Y * Hp, stepMaxC, plan, forbidY) < 99) okM = true;
                    else {
                        u64 r1 = (Y > Hp) ? (Y - Hp) : (Hp - Y);
                        if (r1 > 0 && gravSynthVal(r1, 1, plan, forbidY) < 99) okM = true;
                    }
                    if (!okM) { allOk = false; break; }
                } else {
                    // 2-level affine: Y = (m' * Hp) +- r'
                    u64 mTries[3] = { con.mVal, 0, 0 };
                    int nM = 1;
                    if (gc.genTag == 2 && gc.scaleC >= 2) {
                        if (gc.scaleUp && con.mVal % gc.scaleC == 0) mTries[nM++] = con.mVal / gc.scaleC;
                        else if (!gc.scaleUp && con.mVal <= L / gc.scaleC) mTries[nM++] = con.mVal * gc.scaleC;
                    }
                    bool okAff = false;
                    for (int mi = 0; mi < nM && !okAff; mi++) {
                        u64 mp = mTries[mi];
                        if (mp < 2 || Hp > L / mp) continue;
                        u64 Pnew = mp * Hp;
                        if (Pnew == Y) {
                            if (gravSynthVal(mp, 1, plan, forbidY) < 99) { okAff = true; break; }
                            continue;
                        }
                        if (forbidY.count(Pnew)) continue;
                        u64 rnew = (Pnew > Y) ? (Pnew - Y) : (Y - Pnew);
                        if (rnew == 0 || forbidY.count(rnew)) continue;
                        vector<u64> pTry = plan;
                        if (gravSynthVal(mp, 1, pTry, forbidY) >= 99) continue;
                        if (gravSynthVal(rnew, 1, pTry, forbidY) >= 99) continue;
                        if (!inKv(Pnew) && find(pTry.begin(), pTry.end(), Pnew) == pTry.end()) pTry.push_back(Pnew);
                        plan.swap(pTry);
                        okAff = true;
                    }
                    if (!okAff) { allOk = false; break; }
                }
            }
            if (!allOk) continue;

            int newCnt = 0, kept = 0;
            bool hasNov = false;
            for (u64 v : plan) {
                int s = look(v);
                if (s < 0) { newCnt++; hasNov = true; }
                else if (gone[s]) kept++;
            }
            int net = newCnt - (fRm - kept);
            if ((net < 0 || (net == 0 && hasNov)) && (net < bestNet || (net == bestNet && rng(2) == 0))) {
                bestNet = net;
                bestPlan = move(plan);
                bestGenTag = gc.genTag;
                if (bestNet < 0) break;
            }
        }
    }

    vector<int> RmSlots = rb.Rm;
    releaseRm();

    if (bestNet > 0) {
        recordTargetOutcome(H, 1, false);
        return 0;
    }

    double px = 1e18;
    for (int y : Yslots) px = min(px, posv[y]);
    if (px > 1e17) px = (double)nal * 0.5;

    stGravHits++;
    bool allowHop = (bestNet == 0) && (rng.u() < 0.55);
    int res = gravCommitGauge(RmSlots, bestPlan, px, allowHop);
    recordTargetOutcome(H, 1, res > 0);
    if (res > 0) {
        if (bestGenTag == 1) stGravAdd++;
        else if (bestGenTag == 2) stGravMul++;
        else if (bestGenTag == 3) stGravRot++;
        else if (bestGenTag == 5) stGravPiv++;
    }
    return res;
}

// Entry point called from coolLoop()
int graverGaugeMove() {
    stGravCalls++;
    if (nal < 16) return -1;
    // 45% Ring Automorphisms (Distributive + Associative Commutator), 55% Hub Pivot + Covariant Gauge
    if (rng.u() < 0.45) {
        int r = graverRingMove();
        if (r != 0) return r;
        return graverHubAndPivotMove();
    } else {
        int r = graverHubAndPivotMove();
        if (r != 0) return r;
        return graverRingMove();
    }
}
