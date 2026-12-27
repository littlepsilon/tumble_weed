#pragma once
// v2/include/cube48_repair.hpp
// Cube48: 48-Register Live-Range Bottleneck-Cut Pinpoint Surgery + Span-Guided Repair
//
// Core idea ("48-slot Rubik's Cube management"):
// Instead of blind random neutralSwap() across all 260+ nodes, inspect the exact
// RegisterScheduler live-range profile c[0..n-1], locate the overflow peak window [tLo, tHi]
// where c[t] + 1 > 48, identify the exact long-span culprit values u in L_cut
// (born before tLo, last-used after tHi), and perform PINPOINT algebraic rewrites
// on the late consumer x of u (preferring locally-alive operands near pos[x],
// banning u during targeted rebuild/GPU/IDDFS surgery) — plus allowing +1 op
// bridge moves whenever cost() + 1 < lim!

#include "dag_walk.hpp"
#include "register_scheduler.hpp"

struct Cube48Repair {
    Walker& w;
    RegisterScheduler s;
    int lim; // strict upper bound on final program length (must achieve < lim)
    atomic<int>* gpuGate = nullptr;
    int oracle_max_slots = 4;

    double eBest = 1e18, e0 = 0;
    vector<u64> bestESet;
    int bestECost = 1 << 30;
    double bestECur = 1e18;
    ll steps = 0, acc = 0, surgCalls = 0, surgAcc = 0, oracle_surgery_calls = 0, oracle_surgery_accepted = 0, ringSurgCalls = 0, ringSurgAcc = 0, swapAcc = 0;
    vector<pair<int, int>> der; // engine slot -> {operand slot p, operand slot q}

    explicit Cube48Repair(Walker& x, int targetLim, atomic<int>* gGate = nullptr, int gMax = 4)
        : w(x), s(x), lim(targetLim), gpuGate(gGate), oracle_max_slots(gMax), der(MV, {-1, -1}) {}

    void remember() {
        auto& S = w.sc;
        for (int i = 0; i < s.n; i++) {
            int x = s.seq[i];
            w.posv[S.slotOf[x]] = i;
            auto& d = s.der(x);
            der[S.slotOf[x]] = {S.slotOf[d.p], S.slotOf[d.q]};
        }
    }

    bool warmInit() {
        w.schedBuild();
        auto& S = w.sc;
        s.N = S.N; s.k = S.k; s.n = S.N - S.k;
        int N = s.N;
        s.ch.assign(N, -1); s.pos.assign(N, -1); s.isT.assign(N, 0);
        for (int i = 0; i < N; i++) s.isT[i] = w.isT[S.slotOf[i]];
        vector<int> o;
        o.reserve(s.n);
        for (int i = s.k; i < N; i++) o.push_back(i);
        sort(o.begin(), o.end(), [&](int a, int b) { return w.posv[S.slotOf[a]] < w.posv[S.slotOf[b]]; });
        vector<char> done(N, 0);
        for (int i = 0; i < s.k; i++) done[i] = 1;
        s.seq.clear();
        while (!o.empty()) {
            size_t k = 0;
            bool any = false;
            for (size_t q = 0; q < o.size(); q++) {
                int x = o[q];
                auto& O = S.opts[x];
                int pick = -1, nd = 0;
                bool keep = false;
                auto pr = der[S.slotOf[x]];
                for (int j = 0; j < (int)O.size() && !keep; j++) {
                    if (done[O[j].p] && done[O[j].q]) {
                        if (S.slotOf[O[j].p] == pr.first && S.slotOf[O[j].q] == pr.second) {
                            pick = j; keep = true;
                        } else if (w.rng(++nd) == 0) {
                            pick = j;
                        }
                    }
                }
                if (pick >= 0) {
                    s.ch[x] = pick;
                    done[x] = 1;
                    s.seq.push_back(x);
                    any = true;
                } else {
                    o[k++] = x;
                }
            }
            o.resize(k);
            if (!any) return false;
        }
        return true;
    }

    struct Culprit {
        int uSlot;      // engine slot of long-span value crossing peak
        int xSlot;      // engine slot of late consumer (last user of u after peak)
        int bornPos;    // schedule position where u is defined
        int lastPos;    // schedule position of x (last user of u)
        int usersAfter; // how many users of u exist >= tLo
        double score;   // higher = more urgent culprit
    };

    // Analyze current RegisterScheduler live profile to find the exact peak overflow window [tLo, tHi]
    // and extract top long-span culprit edges (u -> x) crossing the peak!
    void findCulprits(int& tLo, int& tHi, int& maxLive, vector<Culprit>& out) {
        out.clear();
        tLo = s.n; tHi = -1; maxLive = 0;
        for (int i = 0; i < s.n; i++) {
            int lv = s.c[i] + 1;
            if (lv > maxLive) maxLive = lv;
            if (lv > s.R) {
                if (i < tLo) tLo = i;
                if (i > tHi) tHi = i;
            }
        }
        if (tHi < tLo) {
            // Near-feasible: focus on maxLive steps
            for (int i = 0; i < s.n; i++) {
                if (s.c[i] + 1 >= maxLive - 1) {
                    if (i < tLo) tLo = i;
                    if (i > tHi) tHi = i;
                }
            }
        }
        if (tHi < tLo) return;

        auto& S = w.sc;
        // Count users of each local node after tLo, and find its last user local id
        vector<int> usersAfter(s.N, 0), lastUser(s.N, -1), lastUserPos(s.N, -1);
        for (int i = 0; i < s.n; i++) {
            int x = s.seq[i];
            auto& d = s.der(x);
            for (int p : {d.p, d.q}) {
                if (i >= tLo) usersAfter[p]++;
                if (i > lastUserPos[p]) { lastUserPos[p] = i; lastUser[p] = x; }
            }
        }
        // Scan all non-start local nodes born before tLo whose last use is >= tLo
        for (int u = s.k; u < s.N; u++) {
            int bPos = s.pos[u];
            int lPos = lastUserPos[u];
            if (bPos < 0 || bPos >= tLo || lPos < tLo) continue;
            int uSl = S.slotOf[u];
            int xLoc = lastUser[u];
            if (xLoc < s.k) continue;
            int xSl = S.slotOf[xLoc];
            if (!w.alive[uSl] || !w.alive[xSl]) continue;
            // Overlap with [tLo, tHi]
            int ovLen = min(lPos, tHi) - tLo + 1;
            if (ovLen <= 0) continue;
            // Huge priority when u has ONLY 1 or 2 users after tLo (cutting x frees u across the WHOLE peak!)
            double sc = (double)ovLen * (1.0 + 0.01 * (lPos - bPos)) / (double)max(1, usersAfter[u]);
            if (usersAfter[u] == 1) sc *= 2.5;
            if (!w.isT[uSl]) sc *= 1.3;
            out.push_back({uSl, xSl, bPos, lPos, usersAfter[u], sc});
        }
        sort(out.begin(), out.end(), [](const Culprit& a, const Culprit& b) { return a.score > b.score; });
        if (out.size() > 24) out.resize(24);
    }

    // Targeted local algebraic surgery on consumer xSlot to break its dependence on culprit uSlot:
    // Searches for a replacement of x's cone (or just x) using values ALIVE NEAR pos[x] (NOT uSlot!),
    // allowing up to `allowUp` extra ops (0 when at lim-1, +1 when cost()+1 < lim).
    bool pinpointLocalSurgery(const Culprit& cul, int tLo, int allowUp) {
        surgCalls++;
        int x = cul.xSlot;
        int u = cul.uSlot;
        if (!w.alive[x] || !w.alive[u] || w.fre(x)) return false;

        // First: try targeted rebuildMove-style rewrite specifically on x (or on u if u is non-target removable)!
        // Case 1: Try directly re-deriving x from K_local (values alive near x, excluding u and far-past culprits)
        // or deleting u if u becomes removable after adding 1 local bridge value near x!
        u64 X = w.val[x];
        u64 U = w.val[u];

        // Collect ALL "no-peak-cost" values at pos[x]:
        //   1) starts (always free)
        //   2) values born in [tLo, px) (strictly after peak start -> don't cross peak!)
        //   3) values ALREADY alive across the peak (born < tLo AND lastUserPos >= px) -> already in a register for FREE!
        vector<int> localSlots;
        localSlots.reserve(w.nal);
        double px = w.posv[x];
        auto& S = w.sc;
        vector<char> alreadyLive(MV, 0);
        for (int loc = s.k; loc < s.N; loc++) {
            int sl = S.slotOf[loc];
            if (sl == x || sl == u || !w.alive[sl]) continue;
            if (s.pos[loc] >= 0 && s.pos[loc] < (int)px && s.last[loc] >= (int)px) {
                alreadyLive[sl] = 1;
            }
        }
        for (int i = 0; i < w.nal; i++) {
            int sl = w.al[i];
            if (sl == x || sl == u) continue;
            if (w.isS[sl] || alreadyLive[sl]) { localSlots.push_back(sl); continue; }
            double p = w.posv[sl];
            if (p >= (double)tLo && p < px) localSlots.push_back(sl);
        }
        if (localSlots.size() < 8) return false;

        // Fast 1-op local bridge search: find w1 = a o b (a, b in localSlots) such that X = w1 o c (c in localSlots),
        // OR if allowUp >= 1, add w1 so x can switch derivation off u, then prune u if u becomes dead!
        // Build quick hash set of local values
        U64Set locSet;
        locSet.init(10);
        for (int sl : localSlots) locSet.insert(w.val[sl]);

        vector<u64> candW;
        candW.reserve(32);
        // Check all c in localSlots: what w1 satisfies X = c o w1?
        for (int sl : localSlots) {
            u64 c = w.val[sl];
            invOps(X, c, w.L, [&](u64 w1, int) {
                if (w1 == 0 || w1 > w.L || w1 == X || w1 == U) return;
                if (locSet.has(w1)) return; // already derivable locally (RegisterScheduler can already switch!)
                if (w.look(w1) >= 0) return;
                // Check if w1 = a o b with a, b in localSlots!
                for (size_t i = 0; i < localSlots.size() && candW.size() < 16; i++) {
                    u64 a = w.val[localSlots[i]];
                    bool ok = false;
                    invOps(w1, a, w.L, [&](u64 b, int) {
                        if (!ok && locSet.has(b)) ok = true;
                    });
                    if (ok) { candW.push_back(w1); break; }
                }
            });
            if (candW.size() >= 16) break;
        }

        if (candW.empty()) return false;
        u64 wPick = candW[w.rng(candW.size())];
        if (!w.canAdd() || w.look(wPick) >= 0) return false;

        // Add wPick at position just before x!
        w.syncPairs();
        w.enumerate(wPick);
        bool okDer = (wPick == 1);
        for (auto& r : w.rel) if (w.relDerives(r)) { okDer = true; break; }
        if (!okDer) return false;

        w.ensureR();
        int nsSlot = w.addFull(wPick);
        w.posv[nsSlot] = max(0.0, px - 0.5);
        w.rAdded(nsSlot);

        // Immediately try removing u (if u was only needed by x, u is now removable!) or any other removable node
        int net = 1;
        auto tryDel = [&](int sl) -> bool {
            if (!w.alive[sl] || !w.removable(sl) || sl == nsSlot) return false;
            if (!w.tryRemove(sl)) { w.touchR(); return false; }
            w.recZeroed = false;
            w.commitRemove(sl);
            w.recZeroed = true;
            w.rRemoved(sl);
            return true;
        };

        if (tryDel(u)) {
            net--;
        } else {
            // Try removing any removable node (preferring culprits/non-targets) to keep net <= allowUp
            w.ensureR();
            if (w.nM > 0) {
                int delSl = nsSlot;
                for (int g = 0; g < 12 && delSl == nsSlot && w.nM > 1; g++) delSl = w.pickM();
                if (delSl != nsSlot && tryDel(delSl)) net--;
            }
        }
        // Prune any further removable nodes that became free
        w.ensureR();
        while (w.nM > 0) {
            int remSl = w.pickM();
            if (remSl == nsSlot && net <= allowUp) break;
            if (!tryDel(remSl)) break;
            net--;
            w.ensureR();
        }

        if (net > allowUp) {
            // Revert!
            if (w.alive[nsSlot] && w.tryRemove(nsSlot)) { w.commitRemove(nsSlot); w.touchR(); }
            return false;
        }

        // Update derivation hint for x so warmInit() immediately picks the new local derivation (NOT u)!
        for (int sl : localSlots) {
            if (!w.alive[sl]) continue;
            u64 c = w.val[sl];
            bool match = false;
            invOps(X, c, w.L, [&](u64 z, int) { if (z == wPick) match = true; });
            if (match) {
                der[x] = {nsSlot, sl};
                break;
            }
        }
        surgAcc++;
        return true;
    }

    // Targeted Bottleneck-Cut GPU Deep-Oracle Surgery:
    // Picks a late consumer x of a culprit u crossing [tLo, tHi], bans u via pban,
    // and runs GPU Deep-Oracle on x (with K_kept) to re-synthesize x WITHOUT u!
    bool pinpointGpuSurgery(const vector<Culprit>& culs, int allowUp) {
        if (!w.gpu || culs.empty()) return false;
        oracle_surgery_calls++;

        // Pick one of the top 6 culprits that has anyRm(x) or can be rebuilt
        int pickIdx = (int)w.rng(min<size_t>(culs.size(), 6));
        const Culprit& cul = culs[pickIdx];
        int x = cul.xSlot;
        int u = cul.uSlot;
        if (!w.alive[x] || !w.alive[u] || w.fre(x)) return false;

        // Acquire GPU slot safely BEFORE computeRmMulti!
        bool gotSlot = false;
        if (gpuGate) {
            int cur = gpuGate->load(memory_order_relaxed);
            while (cur < oracle_max_slots && !gpuGate->compare_exchange_weak(cur, cur + 1, memory_order_acquire)) {}
            gotSlot = (cur < oracle_max_slots);
        } else {
            gotSlot = true;
        }
        if (!gotSlot) return false;

        // Temporarily ban u's value in pban so GPU Oracle cannot reuse u in new plans!
        bool oldHasPban = w.hasPban;
        w.pban.init(8);
        w.pban.insert(w.val[u]);
        w.hasPban = true;

        int oldCap = w.cap;
        double oldPlat = w.pPlateauDeep;
        w.cap = max(0, allowUp);
        w.pPlateauDeep = 1.0;

        // Call targeted single-node GPU query on x (allow f >= 1 so 1-for-1 culprit rewrites fire!)
        int r = 0;
        if (w.anyRm(x) || allowUp >= 1) {
            int f = w.computeRm(x, w.deepRmCap);
            if (f >= 1 || allowUp >= 1) {
                vector<u64> RmV;
                for (int rm : w.rb.Rm) RmV.push_back(w.val[rm]);
                w.needSP = false;
                w.computeK(true, false);
                w.needSP = true;

                // Remove culprit U from q.K so GPU Oracle builds x using OTHER values!
                DeepQuery q;
                q.Xs = {w.val[x]}; q.X = w.val[x]; q.L = w.L;
                q.lim = max(1, min(6, f + allowUp));
                for (size_t i = 0; i < w.rb.K.size(); i++) {
                    if (w.rb.K[i] == w.val[u]) continue;
                    q.K.push_back(w.rb.K[i]);
                    q.KC.push_back(w.rb.KC[i]);
                }
                q.S1 = w.rb.S1; q.SC = w.rb.SC;
                q.Y = {q.X}; q.Yextra = {0}; q.Ybase = {0};
                q.split2 = true; q.horner3 = (q.lim >= 3); q.horner3full = (q.lim >= 4);

                vector<Hit> hits; double gms = 0;
                w.gpu->query(q, hits, gms);
                w.gpuMsTot += gms;

                vector<u64> bestPlan;
                int bestNet = 99;
                double bestSpan = 1e18;
                double px = w.posv[x];
                int tried = 0;
                for (auto& h : hits) {
                    if (++tried > 400) break;
                    vector<u64> plan; int ti = 0;
                    if (!w.hitPlan(h, q, plan, ti)) continue;
                    bool usesU = false;
                    for (u64 v : plan) if (v == w.val[u]) { usesU = true; break; }
                    if (usesU) continue;
                    vector<u64> own{q.X};
                    int c = w.planCost(plan, &own);
                    int kept = 0;
                    for (u64 v : plan) for (u64 rv : RmV) if (v == rv) kept++;
                    int net = c - (f - kept);
                    if (net > allowUp || (c == 0 && kept == f)) continue;
                    if (!w.planDerivable(plan, own)) continue;
                    // Score plan by locality (prefer small plan + close to px)!
                    double spanSc = (double)c * 5.0;
                    if (net < bestNet || (net == bestNet && spanSc < bestSpan)) {
                        bestNet = net; bestSpan = spanSc; bestPlan = move(plan);
                    }
                }
                vector<int> RmSlots = w.rb.Rm;
                w.releaseRm();
                if (!bestPlan.empty() && bestNet <= allowUp) {
                    if (w.applyPlan(x, RmSlots, bestPlan, allowUp)) {
                        r = 1;
                        oracle_surgery_accepted++;
                    }
                }
            } else {
                w.releaseRm();
            }
        }

        w.cap = oldCap;
        w.pPlateauDeep = oldPlat;
        w.hasPban = oldHasPban;
        if (gpuGate) gpuGate->fetch_sub(1, memory_order_release);
        return r > 0;
    }

    // M48 Span-Shrinking Ring Syzygy Surgery (Delta len <= 0, O(1) algebraic peak cutter!):
    // Targets culprits crossing [tLo, tHi] with Associative Commutator (a op b) op c <-> (a op c) op b
    // and Distributive Flip c*(a +- b) <-> (c*a) +- (c*b) to kill peak-crossing live edges!
    bool ringSpanSurgery(const vector<Culprit>& culs, int tLo, int tHi) {
        if (culs.empty()) return false;
        ringSurgCalls++;
        u64 L = w.L;

        auto inferKind = [&](u64 a, u64 b, u64 v, int& kind) -> bool {
            // kind: 0: v = a+b, 1: v = a-b, 2: v = b-a, 3: v = a*b, 4: v = a/b, 5: v = b/a
            if (a <= L - b && a + b == v) { kind = 0; return true; }
            if (a > b && a - b == v) { kind = 1; return true; }
            if (b > a && b - a == v) { kind = 2; return true; }
            if (a > 0 && b > 0 && a <= L / b && a * b == v) { kind = 3; return true; }
            if (b > 0 && a % b == 0 && a / b == v) { kind = 4; return true; }
            if (a > 0 && b % a == 0 && b / a == v) { kind = 5; return true; }
            return false;
        };

        unordered_set<int> culSet;
        for (const auto& c : culs) { culSet.insert(c.uSlot); culSet.insert(c.xSlot); }

        vector<int> zCands;
        zCands.reserve(32);
        for (const auto& c : culs) {
            if (w.alive[c.xSlot] && !w.fre(c.xSlot)) zCands.push_back(c.xSlot);
            if (zCands.size() >= 14) break;
        }
        for (int i = max(0, tLo); i < min(s.n, tHi + 28) && zCands.size() < 28; i++) {
            int z = w.sc.slotOf[s.seq[i]];
            if (!w.alive[z] || w.fre(z)) continue;
            auto dz = der[z];
            if (dz.first >= 0 && dz.second >= 0 && (culSet.count(dz.first) || culSet.count(dz.second))) {
                zCands.push_back(z);
            }
        }
        if (zCands.empty()) return false;

        struct RingPlan {
            int zSlot;
            int mSlot;
            u64 mNewVal;
            int p1Slot, p2Slot, remSlot;
            double newPos;
            int priority;
        };
        vector<RingPlan> plans;

        for (int z : zCands) {
            auto dz = der[z];
            int u = dz.first, v = dz.second;
            if (u < 0 || v < 0 || !w.alive[u] || !w.alive[v] || u == v) continue;
            int zKind = -1;
            if (!inferKind(w.val[u], w.val[v], w.val[z], zKind)) continue;
            bool zAdd = (zKind <= 2);

            int pairs[2][2] = {{u, v}, {v, u}};
            for (int pi = 0; pi < 2; pi++) {
                int m = pairs[pi][0], c = pairs[pi][1];
                if (!w.alive[m] || w.isS[m] || w.isT[m] || w.fre(m)) continue;
                auto dm = der[m];
                int a = dm.first, b = dm.second;
                if (a < 0 || b < 0 || !w.alive[a] || !w.alive[b] || a == b || a == c || b == c || a == z || b == z) continue;
                int mKind = -1;
                if (!inferKind(w.val[a], w.val[b], w.val[m], mKind)) continue;
                bool mAdd = (mKind <= 2);

                double pm = w.posv[m], pz = w.posv[z];
                double pa = w.posv[a], pb = w.posv[b], pc = w.posv[c];

                // --- Case 1: Associative Ring Commutator (both +- or both */) ---
                if (mAdd == zAdd) {
                    auto addPlan = [&](u64 mVal, int p1, int p2, int remOp) {
                        if (mVal == 0 || mVal > L || mVal == w.val[m] || mVal == w.val[z]) return;
                        double p12 = max(w.posv[p1], w.posv[p2]);
                        double prem = w.posv[remOp];
                        int prio = 0;
                        if (w.look(mVal) >= 0) prio += 120; // strict -1 op!
                        if (pm < tLo && pz >= tLo && p12 >= tLo) prio += 65; // delays m past peak!
                        if (p12 < tLo && prem >= tLo) prio += 55; // merges 2 pre-peak crossings into 1!
                        if (p12 < max(pa, pb)) prio += 20;
                        if (culSet.count(m) || culSet.count(p1) || culSet.count(p2)) prio += 15;
                        if (prio > 0) {
                            plans.push_back({z, m, mVal, p1, p2, remOp, min(pz - 0.01, p12 + 0.01), prio});
                        }
                    };

                    if (zAdd) {
                        int sA = (mKind == 2) ? -1 : 1;
                        int sB = (mKind == 1) ? -1 : 1;
                        int sM = (zKind == 0 || (zKind == 1 && pi == 0) || (zKind == 2 && pi == 1)) ? 1 : -1;
                        int sC = (zKind == 0 || (zKind == 1 && pi == 1) || (zKind == 2 && pi == 0)) ? 1 : -1;
                        int eA = sM * sA, eB = sM * sB, eC = sC;
                        __int128 r1 = (__int128)eA * w.val[a] + (__int128)eC * w.val[c];
                        if (r1 != 0) {
                            __int128 am1 = r1 > 0 ? r1 : -r1;
                            if (am1 <= (__int128)L) addPlan((u64)am1, a, c, b);
                        }
                        __int128 r2 = (__int128)eB * w.val[b] + (__int128)eC * w.val[c];
                        if (r2 != 0) {
                            __int128 am2 = r2 > 0 ? r2 : -r2;
                            if (am2 <= (__int128)L) addPlan((u64)am2, b, c, a);
                        }
                    } else {
                        int sA = (mKind == 5) ? -1 : 1;
                        int sB = (mKind == 4) ? -1 : 1;
                        int sM = (zKind == 3 || (zKind == 4 && pi == 0) || (zKind == 5 && pi == 1)) ? 1 : -1;
                        int sC = (zKind == 3 || (zKind == 4 && pi == 1) || (zKind == 5 && pi == 0)) ? 1 : -1;
                        int eA = sM * sA, eB = sM * sB, eC = sC;
                        auto mulP = [&](u64 x, int ex, u64 y, int ey) -> u64 {
                            if (ex == ey) return (x <= L / y) ? (x * y) : 0;
                            if (ex == 1 && ey == -1) return (y > 0 && x % y == 0) ? (x / y) : 0;
                            return (x > 0 && y % x == 0) ? (y / x) : 0;
                        };
                        u64 r1 = mulP(w.val[a], eA, w.val[c], eC);
                        if (r1 > 0) addPlan(r1, a, c, b);
                        u64 r2 = mulP(w.val[b], eB, w.val[c], eC);
                        if (r2 > 0) addPlan(r2, b, c, a);
                    }
                }

                // --- Case 2: Distributive Flip z = c * (a +- b) -> (c*a) +- (c*b) ---
                if (zKind == 3 && mAdd) {
                    u64 vc = w.val[c], va = w.val[a], vb = w.val[b];
                    if (vc <= L / va && vc <= L / vb) {
                        u64 p1 = vc * va, p2 = vc * vb;
                        if (p1 != w.val[z] && p2 != w.val[z] && p1 != p2) {
                            int sl1 = w.look(p1), sl2 = w.look(p2);
                            if (sl1 >= 0 && sl2 >= 0) {
                                plans.push_back({z, m, p1, c, a, sl2, pz - 0.01, 130});
                            } else if (sl1 >= 0) {
                                double pNew = max(pc, pb);
                                int prio = 35 + (pm < tLo && pz >= tLo && pNew >= tLo ? 50 : 0);
                                plans.push_back({z, m, p2, c, b, sl1, min(pz - 0.01, pNew + 0.01), prio});
                            } else if (sl2 >= 0) {
                                double pNew = max(pc, pa);
                                int prio = 35 + (pm < tLo && pz >= tLo && pNew >= tLo ? 50 : 0);
                                plans.push_back({z, m, p1, c, a, sl2, min(pz - 0.01, pNew + 0.01), prio});
                            }
                        }
                    }
                }
            }
        }
        if (plans.empty()) return false;

        sort(plans.begin(), plans.end(), [](const RingPlan& x, const RingPlan& y) { return x.priority > y.priority; });
        int tryLim = min<int>((int)plans.size(), 6);
        int startPick = (tryLim > 2 && w.rng.u() < 0.35) ? (int)w.rng(min(tryLim, 4)) : 0;

        for (int ti = 0; ti < tryLim; ti++) {
            const RingPlan& pl = plans[(startPick + ti) % tryLim];
            int fRm = w.computeRm(pl.zSlot, 8);
            bool okRm = (fRm >= 1 &&
                         find(w.rb.Rm.begin(), w.rb.Rm.end(), pl.mSlot) != w.rb.Rm.end() &&
                         !w.gone[pl.p1Slot] && !w.gone[pl.p2Slot] && !w.gone[pl.remSlot]);
            vector<u64> rmVals;
            if (okRm) {
                for (int r : w.rb.Rm) rmVals.push_back(w.val[r]);
            }
            w.releaseRm();
            if (!okRm) continue;

            u64 vZ = w.val[pl.zSlot], vP1 = w.val[pl.p1Slot], vP2 = w.val[pl.p2Slot], vRem = w.val[pl.remSlot];
            unordered_set<u64> rmSet(rmVals.begin(), rmVals.end());
            vector<pair<double, u64>> ord;
            ord.reserve(w.nal + 2);
            unordered_map<u64, double> oldPos;
            oldPos.reserve(w.nal * 2);
            for (int i = 0; i < w.nal; i++) {
                int sl = w.al[i];
                oldPos[w.av[i]] = w.posv[sl];
                if (!w.isS[sl] && !rmSet.count(w.av[i])) ord.push_back({w.posv[sl], w.av[i]});
            }
            if (w.look(pl.mNewVal) < 0 || rmSet.count(pl.mNewVal)) {
                ord.push_back({pl.newPos, pl.mNewVal});
            }
            sort(ord.begin(), ord.end());
            vector<u64> nv;
            nv.reserve(ord.size());
            for (auto& pr : ord) if (nv.empty() || nv.back() != pr.second) nv.push_back(pr.second);

            int c0 = w.cost();
            vector<u64> snap = w.curSetOrdered();
            if (!w.loadSet(nv) || w.cost() > c0) {
                w.loadSet(snap);
                for (int i = 0; i < w.nal; i++) {
                    auto it = oldPos.find(w.av[i]);
                    if (it != oldPos.end()) w.posv[w.al[i]] = it->second;
                }
                continue;
            }
            for (int i = 0; i < w.nal; i++) {
                auto it = oldPos.find(w.av[i]);
                if (it != oldPos.end()) w.posv[w.al[i]] = it->second;
            }
            int sM = w.look(pl.mNewVal), sZ = w.look(vZ), sP1 = w.look(vP1), sP2 = w.look(vP2), sRem = w.look(vRem);
            if (sM >= 0) {
                w.posv[sM] = pl.newPos;
                if (sP1 >= 0 && sP2 >= 0) der[sM] = {sP1, sP2};
            }
            if (sZ >= 0 && sM >= 0 && sRem >= 0) der[sZ] = {sM, sRem};
            ringSurgAcc++;
            return true;
        }
        return false;
    }

    // Neutral swap biased toward removing a culprit or adding a value near the peak!
    bool neutralSwap(const vector<Culprit>& culs, int allowUp) {
        w.syncPairs();
        if (w.pt.cand.empty() || !w.canAdd()) return false;
        u64 v = w.pt.cand[w.rng(w.pt.cand.size())];
        if (v == 1 || v > w.L || w.look(v) >= 0) return false;
        w.enumerate(v);
        bool d = false;
        for (auto& r : w.rel) if (w.relDerives(r)) { d = true; break; }
        if (!d || w.rel.size() < 2) return false;
        w.ensureR();
        int a = w.addFull(v);
        double pm = -1, um = 1e18;
        int t = w.sup[a];
        if (t >= 0) for (int y : {w.ta[t], w.tb[t], w.tc[t]}) if (y != a) pm = max(pm, w.posv[y]);
        for (int t2 : w.inc[a]) for (int y : {w.ta[t2], w.tb[t2], w.tc[t2]}) if (y != a && w.posv[y] > pm) um = min(um, w.posv[y]);
        w.posv[a] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * w.rng.u()) : pm + 0.5;
        w.rAdded(a);

        auto del = [&](int u) {
            if (!w.tryRemove(u)) { w.touchR(); return false; }
            w.recZeroed = false; w.commitRemove(u); w.recZeroed = true; w.rRemoved(u);
            return true;
        };
        w.ensureR();
        // Prefer deleting a culprit in culs if it just became removable!
        int u = a;
        for (const auto& c : culs) {
            int cs = c.uSlot;
            if (cs != a && w.alive[cs] && (w.Mset[cs >> 6] >> (cs & 63) & 1)) { u = cs; break; }
        }
        if (u == a) {
            for (int g = 0; g < 8 && u == a && w.nM > 1; g++) u = w.pickM();
        }
        if (u == a) {
            if (allowUp <= 0) {
                if (w.Mset[a >> 6] >> (a & 63) & 1) del(a);
                return false;
            }
            swapAcc++;
            return true;
        }
        bool k = del(u);
        w.ensureR();
        while (w.nM) {
            if (!del(w.pickM())) break;
            w.ensureR();
        }
        if (k) swapAcc++;
        return k;
    }

    bool emitIf(vector<Instruction>& out) {
        s.exportOrder();
        w.R = 48;
        return w.schedEmit(out);
    }

    // Exact Last-Read Operand Substitution (O(n * deg), < 0.2ms):
    // When an operand has its final read at step i, try switching x to another existing
    // derivation (a o b with pos < i) that releases that operand earlier (smaller live-range area).
    bool substituteLastReads() {
        auto& S = w.sc;
        int N = s.N, n = s.n, k = s.k;
        if (n <= 0) return false;
        s.pos.assign(N, -1);
        for (int i = 0; i < n; i++) s.pos[s.seq[i]] = i;

        vector<vector<int>> uses(N);
        for (int i = 0; i < n; i++) {
            int x = s.seq[i];
            auto& d = s.der(x);
            uses[d.p].push_back(i);
            if (d.q != d.p) uses[d.q].push_back(i);
        }
        auto maxUse = [&](int v, int skipStep) -> int {
            int mx = -1;
            for (int u : uses[v]) if (u != skipStep && u > mx) mx = u;
            return mx;
        };

        bool anyChanged = false;
        for (int i = n - 1; i >= 0; i--) {
            int x = s.seq[i];
            auto& O = S.opts[x];
            if (O.size() < 2) continue;
            auto& od = O[s.ch[x]];
            int op1 = od.p, op2 = od.q;
            bool hasFinal = (op1 >= k && !uses[op1].empty() && uses[op1].back() == i) ||
                            (op2 >= k && !uses[op2].empty() && uses[op2].back() == i);
            if (!hasFinal) continue;

            int bestJ = s.ch[x];
            int bestDelta = 0;
            for (int j = 0; j < (int)O.size(); j++) {
                if (j == s.ch[x]) continue;
                int np1 = O[j].p, np2 = O[j].q;
                if (s.pos[np1] >= i || s.pos[np2] >= i) continue;
                int delta = 0;
                // Cost of newly added operands (extending their lifetime to i)
                auto addCost = [&](int v) {
                    if (v < k || v == op1 || v == op2) return;
                    int prevL = uses[v].empty() ? s.pos[v] : uses[v].back();
                    if (i > prevL) delta += (i - prevL);
                };
                addCost(np1);
                if (np2 != np1) addCost(np2);
                // Savings of dropped operands (releasing them earlier!)
                auto subSave = [&](int v) {
                    if (v < k || v == np1 || v == np2) return;
                    if (!uses[v].empty() && uses[v].back() == i) {
                        int prevL = maxUse(v, i);
                        if (prevL < 0) prevL = s.pos[v];
                        delta -= (i - prevL);
                    }
                };
                subSave(op1);
                if (op2 != op1) subSave(op2);

                if (delta < bestDelta) {
                    bestDelta = delta;
                    bestJ = j;
                }
            }
            if (bestJ != s.ch[x]) {
                auto rmUse = [&](int v) {
                    auto& uv = uses[v];
                    for (size_t q = 0; q < uv.size(); q++) {
                        if (uv[q] == i) { uv.erase(uv.begin() + q); break; }
                    }
                };
                rmUse(op1);
                if (op2 != op1) rmUse(op2);
                s.ch[x] = bestJ;
                auto& nd = O[bestJ];
                auto addUse = [&](int v) {
                    auto& uv = uses[v];
                    auto it = lower_bound(uv.begin(), uv.end(), i);
                    uv.insert(it, i);
                };
                addUse(nd.p);
                if (nd.q != nd.p) addUse(nd.q);
                anyChanged = true;
            }
        }
        if (anyChanged) {
            s.buildUsers();
            s.full();
        }
        return anyChanged;
    }

    // Exact Overlapping W-Instruction Bitmask Subset DP (W = 7 -> 128 states, < 0.5ms):
    // Finds the provably optimal legal permutation inside each overlapping window,
    // minimizing (peak_in_window, cumulative_live_area_in_window)!
    bool scheduleWindowsDP(int W = 7) {
        int N = s.N, n = s.n, k = s.k;
        if (n < 3) return false;
        if (W > 8) W = 8;
        bool anyImproved = false;

        for (int offset : {0, W / 2}) {
            // Count remaining uses of each node from step 0
            vector<int> rem(N, 0);
            for (int i = 0; i < n; i++) {
                auto& d = s.der(s.seq[i]);
                rem[d.p]++;
                if (d.q != d.p) rem[d.q]++;
            }
            int live = 0;
            for (int i = 0; i < k; i++) if (rem[i] > 0) live++;

            int curPos = 0;
            int startLeft = (offset == 0) ? 0 : offset;
            // Advance live/rem up to startLeft
            while (curPos < startLeft && curPos < n) {
                int x = s.seq[curPos++];
                auto& d = s.der(x);
                if (--rem[d.p] == 0) live--;
                if (d.q != d.p && --rem[d.q] == 0) live--;
                if (rem[x] > 0) live++;
            }

            for (int lo = startLeft; lo < n; lo += W) {
                int hi = min(lo + W, n);
                int m = hi - lo;
                if (m < 2) break;

                // Snapshot block
                int block[8];
                int inBlockBit[8];
                int needs[8] = {};
                int producedMask = 0;
                for (int j = 0; j < m; j++) {
                    block[j] = s.seq[lo + j];
                    inBlockBit[j] = 1 << j;
                    if (rem[block[j]] > 0) producedMask |= (1 << j);
                }

                // Map operands referenced inside block -> bitmask of readers inside block
                // Max distinct operands in an 8-instruction block is <= 16
                int opNodes[16];
                int opMask[16];
                int opCnt[16];
                int nOps = 0;
                auto regOp = [&](int v, int j) {
                    for (int t = 0; t < nOps; t++) {
                        if (opNodes[t] == v) { opMask[t] |= (1 << j); opCnt[t]++; return; }
                    }
                    if (nOps < 16) { opNodes[nOps] = v; opMask[nOps] = (1 << j); opCnt[nOps] = 1; nOps++; }
                };
                for (int j = 0; j < m; j++) {
                    auto& d = s.der(block[j]);
                    for (int p : {d.p, d.q}) {
                        for (int q = 0; q < m; q++) if (block[q] == p) needs[j] |= (1 << q);
                    }
                    regOp(d.p, j);
                    if (d.q != d.p) regOp(d.q, j);
                }

                // Only operands whose ENTIRE remaining use count is inside this block die here!
                int finalMask[16];
                int nFinal = 0;
                for (int t = 0; t < nOps; t++) {
                    if (rem[opNodes[t]] == opCnt[t]) finalMask[nFinal++] = opMask[t];
                }

                // Measure current block's (peak, area)
                int origPeak = 0, origArea = 0;
                {
                    int lv = live;
                    int msk = 0;
                    for (int j = 0; j < m; j++) {
                        int nxt = msk | (1 << j);
                        int died = 0;
                        for (int f = 0; f < nFinal; f++) {
                            if ((msk & finalMask[f]) != finalMask[f] && (nxt & finalMask[f]) == finalMask[f]) died++;
                        }
                        int used = lv - died + 1; // register pressure during instruction j (before storing result)
                        if (used > origPeak) origPeak = used;
                        origArea += used;
                        lv = lv - died + ((producedMask >> j) & 1);
                        msk = nxt;
                    }
                }

                const int full = (1 << m) - 1;
                int liveAfter[256];
                for (int msk = 0; msk <= full; msk++) {
                    int dead = 0;
                    for (int f = 0; f < nFinal; f++) if ((msk & finalMask[f]) == finalMask[f]) dead++;
                    liveAfter[msk] = live + __builtin_popcount(msk & producedMask) - dead;
                }

                int dpPeak[256], dpArea[256], prevJ[256];
                for (int msk = 0; msk <= full; msk++) { dpPeak[msk] = 1e9; dpArea[msk] = 1e9; prevJ[msk] = -1; }
                dpPeak[0] = 0; dpArea[0] = 0;

                for (int msk = 0; msk < full; msk++) {
                    if (dpPeak[msk] >= 1000000) continue;
                    int lv = liveAfter[msk];
                    for (int j = 0; j < m; j++) {
                        int bit = 1 << j;
                        if ((msk & bit) || (needs[j] & ~msk)) continue;
                        int nxt = msk | bit;
                        int died = 0;
                        for (int f = 0; f < nFinal; f++) {
                            if ((msk & finalMask[f]) != finalMask[f] && (nxt & finalMask[f]) == finalMask[f]) died++;
                        }
                        int used = lv - died + 1;
                        int nPk = max(dpPeak[msk], used);
                        int nAr = dpArea[msk] + used;
                        if (nPk < dpPeak[nxt] || (nPk == dpPeak[nxt] && nAr < dpArea[nxt])) {
                            dpPeak[nxt] = nPk;
                            dpArea[nxt] = nAr;
                            prevJ[nxt] = j;
                        }
                    }
                }

                if (dpPeak[full] < origPeak || (dpPeak[full] == origPeak && dpArea[full] < origArea)) {
                    int ord[8];
                    int msk = full;
                    for (int k2 = m - 1; k2 >= 0; k2--) {
                        int j = prevJ[msk];
                        ord[k2] = block[j];
                        msk ^= (1 << j);
                    }
                    for (int j = 0; j < m; j++) s.seq[lo + j] = ord[j];
                    anyImproved = true;
                }

                // Advance live & rem past [lo, hi)
                for (int j = 0; j < m; j++) {
                    int x = s.seq[lo + j];
                    auto& d = s.der(x);
                    if (--rem[d.p] == 0) live--;
                    if (d.q != d.p && --rem[d.q] == 0) live--;
                    if (rem[x] > 0) live++;
                }
            }
        }

        if (anyImproved) {
            for (int i = 0; i < n; i++) s.pos[s.seq[i]] = i;
            s.full();
        }
        return anyImproved;
    }

    // 1) Cone-Pull Subtree Coalescing (Non-Algebraic 48-Reg Move):
    // Pulls each node's private movable cone contiguously right before its earliest use,
    // collapsing scattered long-lived subtrees in O(n^2) (~0.3ms) where 1-node SA gets stuck!
    bool conePullPass() {
        int N = s.N, n = s.n, k = s.k;
        if (n < 4) return false;
        s.pos.assign(N, -1);
        for (int i = 0; i < n; i++) s.pos[s.seq[i]] = i;
        s.buildUsers();
        s.full();

        double bestCur = s.cur;
        bool improved = false;
        vector<int> bestSeq = s.seq;

        // Try pulling the private cone of nodes that sit near/after the peak!
        int tLo = 0, tHi = 0, maxLv = 0;
        vector<Culprit> culs;
        findCulprits(tLo, tHi, maxLv, culs);

        vector<int> roots;
        for (const auto& c : culs) {
            int loc = -1;
            for (int i = k; i < N; i++) if (w.sc.slotOf[i] == c.xSlot) { loc = i; break; }
            if (loc >= k) roots.push_back(loc);
        }
        // Also sample a few high-pressure steps
        for (int i = max(0, tLo); i <= min(n - 1, tHi) && roots.size() < 28; i++) {
            roots.push_back(s.seq[i]);
        }

        vector<char> inCone(N, 0);
        for (int root : roots) {
            if (root < k || s.pos[root] < 0) continue;
            fill(inCone.begin(), inCone.end(), 0);
            // Collect maximal private cone of root (nodes whose ALL users are inside inCone)
            vector<int> cone;
            inCone[root] = 1;
            cone.push_back(root);
            for (size_t q = 0; q < cone.size() && cone.size() < 16; q++) {
                int v = cone[q];
                auto& d = s.der(v);
                for (int p : {d.p, d.q}) {
                    if (p < k || inCone[p]) continue;
                    bool priv = true;
                    for (int u : s.users[p]) if (!inCone[u]) { priv = false; break; }
                    if (priv) { inCone[p] = 1; cone.push_back(p); }
                }
            }
            if (cone.size() < 2) continue;

            // Find valid placement range [lo, hi] for the entire cone block!
            int lo = 0, hi = n - 1;
            for (int v : cone) {
                auto& d = s.der(v);
                for (int p : {d.p, d.q}) if (p >= k && !inCone[p]) lo = max(lo, s.pos[p] + 1);
                for (int u : s.users[v]) if (!inCone[u]) hi = min(hi, s.pos[u] - 1);
            }
            if (lo > hi) continue;

            // Extract cone nodes in their existing topological order + remaining nodes
            vector<int> coneOrd, rest;
            coneOrd.reserve(cone.size());
            rest.reserve(n - cone.size());
            for (int i = 0; i < n; i++) {
                if (inCone[s.seq[i]]) coneOrd.push_back(s.seq[i]);
                else rest.push_back(s.seq[i]);
            }

            // Compute exact insertion index in `rest` corresponding to `lo` (as early as possible)
            // and `hi` (as late as possible, right before first external user!)
            int restLo = 0, restHi = (int)rest.size();
            for (int idx = 0; idx < (int)rest.size(); idx++) {
                int v = rest[idx];
                for (int cnode : coneOrd) {
                    auto& d = s.der(cnode);
                    if (d.p == v || d.q == v) restLo = max(restLo, idx + 1);
                }
                auto& dv = s.der(v);
                if ((dv.p >= k && inCone[dv.p]) || (dv.q >= k && inCone[dv.q])) {
                    restHi = min(restHi, idx);
                }
            }
            if (restLo > restHi) continue;

            // Try both extremes: `restHi` (just-in-time before consumers!) and `restLo` (right after producers!)
            for (int ins : {restHi, restLo}) {
                s.seq.clear();
                s.seq.insert(s.seq.end(), rest.begin(), rest.begin() + ins);
                s.seq.insert(s.seq.end(), coneOrd.begin(), coneOrd.end());
                s.seq.insert(s.seq.end(), rest.begin() + ins, rest.end());
                s.full();
                if (s.cur < bestCur - 1e-6) {
                    bestCur = s.cur;
                    bestSeq = s.seq;
                    improved = true;
                }
            }
            s.seq = bestSeq;
            for (int i = 0; i < n; i++) s.pos[s.seq[i]] = i;
            s.full();
            if (s.ov == 0) break;
        }
        return improved;
    }

    // 2) Explicit Non-Cascading Remat-Split Emitter (Pure 48-Register Management):
    // When peak_live > 48 AND we have spare op budget (n < lim), explicitly clones ("splits")
    // up to (lim - 1 - n) cheap values v crossing the peak [tLo, tHi] whose operands (a, b)
    // are ALREADY alive at v's late uses (or are start values)!
    // Unlike greedy runtime eviction, each split costs GUARANTEED +1 op (no cascade)
    // and directly cuts peak_live across the ENTIRE peak window by -1!
    bool explicitRematSplitEmit(vector<Instruction>& out) {
        auto& S = w.sc;
        int N = s.N, n = s.n, k = s.k;
        int maxSplits = lim - 1 - n;
        if (maxSplits <= 0 || n <= 0) return false;

        // Work on a local copy of the schedule as a list of (origLoc, derIdx) steps
        struct Step { int loc; int p; int q; char op; };
        vector<Step> st;
        st.reserve(n + maxSplits);
        for (int i = 0; i < n; i++) {
            int x = s.seq[i];
            auto& d = s.der(x);
            st.push_back({x, d.p, d.q, d.op});
        }

        // Helper: simulate exact live profile of `st` (where duplicate `loc` resets birth at its latest definition!)
        auto evalSteps = [&](const vector<Step>& curSt, int& outPeak, int& outTLo, int& outTHi,
                             vector<int>& bornAt, vector<vector<int>>& usesOf) -> bool {
            int m = (int)curSt.size();
            // Track which version of each `loc` is active at each step!
            // Version id = step index + k (or 0..k-1 for starts)
            vector<int> curVer(N, -1);
            for (int i = 0; i < k; i++) curVer[i] = i;
            int nVers = k + m;
            vector<int> verP(m), verQ(m);
            usesOf.assign(nVers, {});
            bornAt.assign(nVers, -1);
            for (int i = 0; i < k; i++) bornAt[i] = -1;
            for (int i = 0; i < m; i++) {
                int vp = curVer[curSt[i].p];
                int vq = curVer[curSt[i].q];
                if (vp < 0 || vq < 0) return false;
                verP[i] = vp; verQ[i] = vq;
                usesOf[vp].push_back(i);
                if (vq != vp) usesOf[vq].push_back(i);
                int vNew = k + i;
                bornAt[vNew] = i;
                curVer[curSt[i].loc] = vNew;
            }
            vector<int> lastU(nVers, -1);
            for (int v = 0; v < nVers; v++) if (!usesOf[v].empty()) lastU[v] = usesOf[v].back();
            int live = 0;
            for (int i = 0; i < k; i++) if (lastU[i] >= 0) live++;
            outPeak = live; outTLo = m; outTHi = -1;
            for (int i = 0; i < m; i++) {
                int vp = verP[i], vq = verQ[i];
                int die = (lastU[vp] == i) + (vq != vp && lastU[vq] == i);
                int used = live - die + 1;
                if (used > outPeak) outPeak = used;
                if (used > 48) {
                    if (i < outTLo) outTLo = i;
                    if (i > outTHi) outTHi = i;
                }
                live = live - die + (lastU[k + i] > i ? 1 : 0);
            }
            return true;
        };

        // Try emitting exact 48-reg program from `curSt` if peak <= 48!
        auto emitFromSteps = [&](const vector<Step>& curSt, vector<Instruction>& progOut) -> bool {
            int m = (int)curSt.size();
            vector<int> curVer(N, -1);
            for (int i = 0; i < k; i++) curVer[i] = i;
            int nVers = k + m;
            vector<int> verP(m), verQ(m), lastU(nVers, -1);
            for (int i = 0; i < m; i++) {
                int vp = curVer[curSt[i].p], vq = curVer[curSt[i].q];
                if (vp < 0 || vq < 0) return false;
                verP[i] = vp; verQ[i] = vq;
                lastU[vp] = i; lastU[vq] = i;
                curVer[curSt[i].loc] = k + i;
            }
            vector<int> reg(nVers, -1), occ(48, -1);
            for (size_t r = 0; r < w.P.start.size(); r++) {
                int sl = w.look(w.P.start[r]);
                if (sl < 0) continue;
                for (int i = 0; i < k; i++) {
                    if (S.slotOf[i] == sl && reg[i] < 0) { reg[i] = (int)r; occ[r] = i; }
                }
            }
            // Free unused starts immediately
            for (int i = 0; i < k; i++) if (reg[i] >= 0 && lastU[i] < 0) { occ[reg[i]] = -1; reg[i] = -1; }
            progOut.clear();
            progOut.reserve(m);
            for (int i = 0; i < m; i++) {
                int vp = verP[i], vq = verQ[i];
                int ra = reg[vp], rb = reg[vq];
                if (ra < 0 || rb < 0) return false;
                if (lastU[vp] == i) { occ[ra] = -1; reg[vp] = -1; }
                if (vq != vp && lastU[vq] == i) { occ[rb] = -1; reg[vq] = -1; }
                int dd = -1;
                for (int r = 0; r < 48; r++) if (occ[r] < 0) { dd = r; break; }
                if (dd < 0) return false;
                progOut.push_back({curSt[i].op, ra, rb, dd});
                if (lastU[k + i] > i) { reg[k + i] = dd; occ[dd] = k + i; }
            }
            return (int)progOut.size() < lim && validateProg(w.P, progOut) == (int)progOut.size();
        };

        for (int sp = 0; sp < maxSplits; sp++) {
            int pk = 0, tLo = 0, tHi = -1;
            vector<int> bornAt;
            vector<vector<int>> usesOf;
            if (!evalSteps(st, pk, tLo, tHi, bornAt, usesOf)) return false;
            if (pk <= 48) return emitFromSteps(st, out);
            if (pk - 48 > (maxSplits - sp) + 2) return false; // too far over budget

            int m = (int)st.size();
            // Track active version of every `loc` at every step to check if operands (a, b) are ALREADY alive!
            vector<int> verAtTLo(N, -1);
            for (int i = 0; i < k; i++) verAtTLo[i] = i;
            for (int i = 0; i < tLo; i++) verAtTLo[st[i].loc] = k + i;

            // Find the BEST split candidate: a version v born BEFORE tLo, used AFTER tLo,
            // that has a derivation (a, b, op) whose operands a, b are ALREADY alive at its first late use!
            int bestInsertPos = -1;
            Step bestClone{0, 0, 0, '+'};
            int bestGain = -1;

            for (int i = 0; i < tLo; i++) {
                int ver = k + i;
                int loc = st[i].loc;
                if (usesOf[ver].empty() || usesOf[ver].back() < tLo) continue;
                // Find first use >= tLo and last use < tLo
                int firstLate = -1, lastEarly = -1;
                for (int u : usesOf[ver]) {
                    if (u < tLo) lastEarly = u;
                    else { firstLate = u; break; }
                }
                if (firstLate < 0) continue;
                // Compute how many peak steps [tLo, min(lastU, tHi)] this split frees!
                int peakFreed = min(usesOf[ver].back(), tHi) - tLo + 1;
                if (peakFreed <= 0) continue;

                // Check all derivations (p, q, op) of `loc` in S.opts[loc]
                for (const auto& opt : S.opts[loc]) {
                    // Check if both opt.p and opt.q are ALREADY defined before firstLate AND
                    // their active versions at firstLate are ALREADY alive past firstLate (or are starts)!
                    // Quick check: active version of opt.p at tLo has lastUse >= firstLate (so 0 extra peak reg!)
                    auto isFreeAtPeak = [&](int opLoc) -> bool {
                        if (opLoc < k) {
                            // Start value: free if already live at firstLate
                            return !usesOf[opLoc].empty() && usesOf[opLoc].back() >= firstLate;
                        }
                        int ov = verAtTLo[opLoc];
                        if (ov < 0) return false;
                        return !usesOf[ov].empty() && usesOf[ov].back() >= firstLate;
                    };
                    if (isFreeAtPeak(opt.p) && isFreeAtPeak(opt.q)) {
                        // Prefer splits that free the MOST peak steps (and avoid re-cloning before tHi if possible)
                        int gain = peakFreed * 10 + (firstLate > tHi ? 50 : 0) + (lastEarly >= 0 ? 5 : 0);
                        if (gain > bestGain) {
                            bestGain = gain;
                            bestInsertPos = firstLate;
                            bestClone = {loc, opt.p, opt.q, opt.op};
                        }
                    }
                }
            }

            if (bestInsertPos < 0) break;
            // Insert clone right before its first late use!
            st.insert(st.begin() + bestInsertPos, bestClone);
        }

        int pk = 0, tLo = 0, tHi = -1;
        vector<int> bornAt;
        vector<vector<int>> usesOf;
        if (evalSteps(st, pk, tLo, tHi, bornAt, usesOf) && pk <= 48) {
            return emitFromSteps(st, out);
        }
        return false;
    }

    // Combined Exact Compactor: Cone-Pull + Last-Read Substitution + 8-Window Exact Subset DP + Explicit Remat-Split!
    bool compactAndCheck(vector<Instruction>& out) {
        for (int pass = 0; pass < 2; pass++) {
            bool c0 = (pass == 0) ? conePullPass() : false;
            bool c1 = substituteLastReads();
            bool c2 = scheduleWindowsDP(8);
            if (s.ov == 0 && emitIf(out) && (int)out.size() < lim) return true;
            if (!c0 && !c1 && !c2) break;
        }
        if (s.n < lim - 1 && explicitRematSplitEmit(out)) return true;
        return false;
    }

    // Main Cube48 Pinpoint Repair loop!
    bool run(vector<Instruction>& out, double secs, double coldSecs = 0.6) {
        double t0 = clk();
        if (s.run(out, coldSecs, 1 << 30, lim) && (int)out.size() < lim) return true;
        s.restoreBest();
        // Immediate Exact Compactor pass (Last-Read Sub + 7-Window Exact DP) before Repair walk!
        if (compactAndCheck(out)) return true;

        int c0 = w.cost();
        int maxAllowCost = lim - 1; // strictly beat lim!
        w.best = c0; w.gBest = 0; w.cap = max(0, maxAllowCost - c0);
        w.rbUpP = (maxAllowCost > c0) ? 0.15 : 0.0;
        w.pUpCur = 0;
        bool gm = w.gcMode;
        w.gcMode = false;

        remember();
        double LAM = 10.0; // cost-per-extra-op penalty (worth spending +1 op if it cuts >10 overflow!)
        double e = s.cur + LAM * max(0, w.cost() - c0);
        e0 = eBest = e;

        vector<u64> snap = w.curSetOrdered();
        unordered_map<u64, double> pv;
        unordered_map<u64, pair<u64, u64>> dv;
        auto saveState = [&]() {
            snap = w.curSetOrdered();
            pv.clear(); dv.clear();
            for (int i = 0; i < w.nal; i++) {
                int sl = w.al[i];
                pv[w.av[i]] = w.posv[sl];
                auto d = der[sl];
                if (d.first >= 0 && w.alive[d.first] && w.alive[d.second])
                    dv[w.av[i]] = {w.val[d.first], w.val[d.second]};
            }
        };
        auto loadSaved = [&]() {
            w.loadSet(snap);
            for (int i = 0; i < w.nal; i++) {
                int sl = w.al[i];
                auto it = pv.find(w.av[i]);
                if (it != pv.end()) w.posv[sl] = it->second;
                der[sl] = {-1, -1};
                auto jt = dv.find(w.av[i]);
                if (jt != dv.end()) der[sl] = {w.look(jt->second.first), w.look(jt->second.second)};
            }
        };
        saveState();
        bestESet = snap;
        bestECost = c0;
        bestECur = s.cur;

        double Thi = 4.0, Tlo = 0.25;
        int warmIts = 10000;
        double lastRematTry = t0;
        double lastImpT = t0;
        double bestPolishCur = 1e18;
        vector<Culprit> culs;
        int tLo = 0, tHi = 0, maxLive = 0;

        while (clk() - t0 < secs) {
            double tn = clk();
            // Early-bail if eBest has been completely stagnant for >= 3.5s (and we're not near 0)
            if (tn - t0 >= 3.5 && (tn - lastImpT) >= 3.5 && eBest > 22.0) break;
            double fr = (tn - t0) / max(0.05, secs);
            double T = Thi * pow(Tlo / Thi, fr);
            steps++;

            // 1) Analyze current 48-slot cube bottlenecks!
            findCulprits(tLo, tHi, maxLive, culs);
            int curCost = w.cost();
            int allowUp = (curCost < maxAllowCost) ? 1 : 0;

            bool moved = false;
            // 2) Pinpoint Bottleneck Surgery FIRST:
            //    35% local pinpoint, 20% M48 Ring Span-Shrinking Commutator (Delta len <= 0!),
            //    15% GPU pinpoint, 30% culprit-biased swap/rebuild
            double rMove = w.rng.u();
            if (!culs.empty() && rMove < 0.35) {
                // Try pinpoint local surgery on top culprits!
                int tries = min<int>((int)culs.size(), 5);
                for (int k = 0; k < tries && !moved; k++) {
                    int idx = (k == 0) ? (int)w.rng(min<size_t>(culs.size(), 4)) : (int)w.rng(culs.size());
                    moved = pinpointLocalSurgery(culs[idx], tLo, allowUp);
                }
            }
            if (!moved && !culs.empty() && rMove >= 0.35 && rMove < 0.55) {
                moved = ringSpanSurgery(culs, tLo, tHi);
            }
            if (!moved && !culs.empty() && w.gpu && rMove >= 0.55 && rMove < 0.70) {
                moved = pinpointGpuSurgery(culs, allowUp);
            }
            if (!moved) {
                // Fallback: culprit-aware neutralSwap + occasional rebuildMove
                int want = 1 + (int)w.rng(2), got = 0;
                for (int g = 0; g < 2000 && got < want; g++) {
                    if (g % 35 == 34) {
                        ll a0 = w.stRbAcc;
                        w.rebuildMove();
                        got += (w.stRbAcc != a0);
                    } else {
                        got += neutralSwap(culs, allowUp);
                    }
                }
                moved = (got > 0);
            }

            if (!moved || w.cost() > maxAllowCost) {
                loadSaved();
                continue;
            }

            bool ok = warmInit();
            double e1 = 1e18;
            if (ok) {
                bool f = s.anneal(warmIts, 1.5, 0.2, clk() + 0.15);
                e1 = s.cur + LAM * max(0, w.cost() - c0);
                if (f && emitIf(out) && (int)out.size() < lim) {
                    w.gcMode = gm;
                    eBest = 0;
                    return true;
                }
                // Deep finisher burst when we hit a new ultra-low overflow state (s.cur < 28)!
                if (s.cur < 28.0 && s.cur < bestPolishCur - 0.5) {
                    bestPolishCur = s.cur;
                    if (compactAndCheck(out)) {
                        w.gcMode = gm;
                        eBest = 0;
                        return true;
                    }
                    if (s.anneal(350000, 0.9, 0.05, clk() + 0.45) && emitIf(out) && (int)out.size() < lim) {
                        w.gcMode = gm;
                        eBest = 0;
                        return true;
                    }
                    if (compactAndCheck(out)) {
                        w.gcMode = gm;
                        eBest = 0;
                        return true;
                    }
                    e1 = s.cur + LAM * max(0, w.cost() - c0);
                    vector<Instruction> cand;
                    if (s.packSa48Once(cand, s.seq, s.ch, 200000, w.rng.next() ^ 0x99A5ULL, lim) &&
                        (int)cand.size() < lim && validateProg(w.P, cand) == (int)cand.size()) {
                        out = move(cand);
                        w.gcMode = gm;
                        eBest = 0;
                        return true;
                    }
                }
                // Periodically harvest near-feasible states (e.g. peak 49..52) via pack_sa_48 + Belady remat!
                if (s.cur < 35.0 && (clk() - lastRematTry > 0.8)) {
                    lastRematTry = clk();
                    vector<Instruction> cand;
                    if (s.packSa48Once(cand, s.seq, s.ch, 60000, w.rng.next() ^ 0x33CCULL, lim) &&
                        (int)cand.size() < lim && validateProg(w.P, cand) == (int)cand.size()) {
                        out = move(cand);
                        w.gcMode = gm;
                        eBest = 0;
                        return true;
                    }
                }
            }

            if (ok && (e1 <= e || w.rng.u() < exp((e - e1) / T))) {
                acc++;
                e = e1;
                if (e < eBest - 0.5) {
                    eBest = e;
                    lastImpT = clk();
                    bestESet = w.curSetOrdered();
                    bestECost = w.cost();
                    bestECur = s.cur;
                } else if (e < eBest) {
                    eBest = e;
                    bestESet = w.curSetOrdered();
                    bestECost = w.cost();
                    bestECur = s.cur;
                }
                remember();
                saveState();
            } else {
                loadSaved();
            }
        }

        // Final harvest attempt on best state found!
        loadSaved();
        if (warmInit()) {
            s.anneal(30000, 1.2, 0.15, clk() + 0.5);
            if (compactAndCheck(out)) { w.gcMode = gm; return true; }
            if (s.ov == 0 && emitIf(out) && (int)out.size() < lim) {
                w.gcMode = gm; return true;
            }
            vector<Instruction> cand;
            if (s.packSa48Once(cand, s.seq, s.ch, 120000, w.rng.next() ^ 0x77EEULL, lim) &&
                (int)cand.size() < lim && validateProg(w.P, cand) == (int)cand.size()) {
                out = move(cand);
                w.gcMode = gm;
                return true;
            }
        }
        w.gcMode = gm;
        return false;
    }
};
