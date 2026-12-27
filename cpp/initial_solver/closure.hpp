#pragma once
#include "solver_types.hpp"
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace tumbleweed {
// Nodes represent VALUES, not instruction locations. Edges are directed. In
// particular x+x=z does not imply that x can be computed from z alone.
struct Edge { uint16_t a, b, c; uint8_t op; };
struct Network {
    vector<u64> val;
    vector<Edge> edges;
    vector<int> goals, use;
    vector<uint8_t> fixed, allowed, live, needed;
    vector<int> order, witness;
    FlatMap64 ids;
    int s, n, base;
    u64 limit;
    Network():ids(2048), s(0), n(0), base(0), limit(0) {}
    Network(const Puzzle& p, const Dag& cur):ids(cur.size()*4+128), limit(p.limit) {
        init_from(p, cur);
    }
    void reset(const Puzzle& p, const Dag& cur) {
        limit = p.limit;
        val.clear();
        goals.clear();
        ids.clear();
        if (ids.tab.size() < cur.size() * 4 + 128) ids.reserve(cur.size() * 2 + 64);
        init_from(p, cur);
    }
    void init_from(const Puzzle& p, const Dag& cur) {
        for(auto x:p.starts) add(x);
        s=val.size();
        for(auto& r:cur) add(r.out);
        base=val.size();
        use.assign(base, 0);
        for(auto& r:cur) {
            use[ids.at(r.a)]++;
            if (r.a!=r.b) use[ids.at(r.b)]++;
        }
        for(u64 x:p.needed_targets) goals.push_back(ids.at(x));
    }
    int add(u64 x) {
        auto [it,inserted]=ids.emplace(x,(int)val.size());
        if(inserted) val.push_back(x);
        return it->second;
    }
    // Generate all possible legal equations by the latest of their two
    // inputs. Uses FastDiv64 (avoids hardware divisions in the O(n^2) loop)
    // and L1-resident FlatMap64 lookups.
    void build() {
        n=val.size();
        fixed.assign(n,0);
        fill_n(fixed.begin(),s,1);
        for(int t:goals) fixed[t]=1;
        live.resize(n); needed.resize(n); witness.resize(n);
        allowed.resize(n);
        edges.clear(); edges.reserve(n*6);
        prod_off.clear(); user_off.clear(); lag_val.clear();
        // Direct-mapped hot filter for negative probes (8 KiB L1 bitset).
        array<u64, 1024> filter{};
        auto tag=[](u64 x){return (x*0x9e3779b97f4a7c15ULL)>>48;};
        for(u64 x:val) {
            u64 h = tag(x);
            filter[h >> 6] |= (1ULL << (h & 63));
        }
        vector<FastDiv64> fdiv(n);
        for (int i = 0; i < n; ++i) fdiv[i] = FastDiv64::make(val[i]);
        auto offer=[&](int a,int b,u64 x,uint8_t op) {
            u64 h = tag(x);
            if(!((filter[h >> 6] >> (h & 63)) & 1ULL)) return;
            auto it=ids.find(x);
            if(it!=ids.end() && it->second>=s && it->second!=a && it->second!=b)
                edges.push_back({(uint16_t)a,(uint16_t)b,(uint16_t)it->second,op});
        };
        for(int i=0;i<n;i++) {
            u64 vi = val[i];
            for(int j=0;j<=i;j++) {
                int a=i, b=j;
                u64 x=vi, y=val[j];
                if(x<y) { swap(a,b); swap(x,y); }
                if(x+y<=limit) offer(a,b,x+y,OP_ADD);
                if(x>y) offer(a,b,x-y,OP_SUB);
                if((u128)x*y<=limit) offer(a,b,x*y,OP_MUL);
                u64 q;
                if(fdiv[b].divides(x, q)) offer(a,b,q,OP_DIV);
            }
        }
    }
    // Each lane forbids exactly one helper. Start at the least element, so a
    // self-sustaining cycle cannot justify itself. A failed lane stays mandatory
    // in every subgraph of this pool (monotonicity).
    vector<int> deletable() const {
        vector<int> candidates, ok;
        for(int i=s;i<n;i++) if(!fixed[i]) candidates.push_back(i);
#ifdef __AVX2__
        // V8: 256-wide AVX2 bit-parallel reachability (4x throughput over 64-bit scalar)
        struct alignas(32) W256 { u64 v[4]; };
        vector<W256> reach(n), mask(n);
        const __m256i ones = _mm256_set1_epi64x(-1LL);
        const __m256i zeros = _mm256_setzero_si256();
        for (int i = 0; i < n; ++i) _mm256_store_si256((__m256i*)mask[i].v, ones);
        for (int k = 0; k < (int)candidates.size(); k += 256) {
            int m = min(256, (int)candidates.size() - k);
            for (int i = 0; i < s; ++i) _mm256_store_si256((__m256i*)reach[i].v, ones);
            for (int i = s; i < n; ++i) _mm256_store_si256((__m256i*)reach[i].v, zeros);
            for (int j = 0; j < m; ++j) {
                mask[candidates[k + j]].v[j >> 6] = ~(1ULL << (j & 63));
            }
            for (;;) {
                __m256i chg = zeros;
                for (const auto& e : edges) {
                    __m256i ra = _mm256_load_si256((const __m256i*)reach[e.a].v);
                    __m256i rb = _mm256_load_si256((const __m256i*)reach[e.b].v);
                    __m256i mc = _mm256_load_si256((const __m256i*)mask[e.c].v);
                    __m256i rc = _mm256_load_si256((const __m256i*)reach[e.c].v);
                    __m256i cand = _mm256_and_si256(_mm256_and_si256(ra, rb), mc);
                    __m256i add = _mm256_andnot_si256(rc, cand);
                    _mm256_store_si256((__m256i*)reach[e.c].v, _mm256_or_si256(rc, add));
                    chg = _mm256_or_si256(chg, add);
                }
                if (_mm256_testz_si256(chg, chg)) break;
            }
            __m256i poss = ones;
            for (int g : goals) poss = _mm256_and_si256(poss, _mm256_load_si256((const __m256i*)reach[g].v));
            alignas(32) u64 pw[4];
            _mm256_store_si256((__m256i*)pw, poss);
            for (int j = 0; j < m; ++j) {
                mask[candidates[k + j]].v[j >> 6] = ~0ULL;
                if ((pw[j >> 6] >> (j & 63)) & 1ULL) ok.push_back(candidates[k + j]);
            }
        }
#else
        vector<u64> reach(n), mask(n,~0ULL);
        for(int k=0;k<(int)candidates.size();k+=64) {
            int m=min(64,(int)candidates.size()-k);
            fill(reach.begin(),reach.end(),0);
            fill_n(reach.begin(),s,~0ULL);
            for(int j=0;j<m;j++) mask[candidates[k+j]]=~(1ULL<<j);
            u64 change;
            do {
                change=0;
                for(const auto& e:edges) {
                    u64 add=reach[e.a]&reach[e.b]&mask[e.c]&~reach[e.c];
                    reach[e.c]|=add;
                    change|=add;
                }
            } while(change);
            u64 possible=~0ULL;
            for(int g:goals) possible&=reach[g];
            for(int j=0;j<m;j++) {
                mask[candidates[k+j]]=~0ULL;
                if((possible>>j)&1) ok.push_back(candidates[k+j]);
            }
        }
#endif
        return ok;
    }
    // Store a topological witness only when extraction is requested.
    vector<int> active_edges;
    template<bool record> bool closure() {
        fill(live.begin(),live.end(),0);
        fill_n(live.begin(),s,1);
        int missing=goals.size();
        if constexpr(record) order.clear();
        active_edges.clear();
        for(int k=0;k<(int)edges.size();++k) {
            const Edge& e=edges[k];
            if(allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
        }
        bool changed;
        do {
            changed=false;
            for(int k : active_edges) {
                const Edge& e=edges[k];
                int c=e.c;
                if(live[c] || !(live[e.a]&live[e.b])) continue;
                live[c]=1;
                changed=true;
                if constexpr(record) { order.push_back(c); witness[c]=k; }
                if(fixed[c] && --missing==0) return true;
            }
        } while(changed);
        return missing==0;
    }
    Dag extract() {
        if(!closure<true>()) throw logic_error("lost a target");
        needed=fixed;
        Dag out;
        for(auto it=order.rbegin();it!=order.rend();++it) if(needed[*it]) {
            const auto& e=edges[witness[*it]];
            needed[e.a]=needed[e.b]=1;
            out.push_back({e.op,val[e.a],val[e.b],val[*it]});
        }
        reverse(out.begin(),out.end());
        return out;
    }
    // Alternative extraction that scans edges in reverse order so late nodes
    // prefer more recent operands (shorter live ranges / lower register pressure).
    Dag extract_reverse_witness() {
        fill(live.begin(),live.end(),0);
        fill_n(live.begin(),s,1);
        int missing=goals.size();
        order.clear();
        active_edges.clear();
        for(int k=(int)edges.size()-1;k>=0;--k) {
            const Edge& e=edges[k];
            if(allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
        }
        bool changed;
        do {
            changed=false;
            for(int k : active_edges) {
                const Edge& e=edges[k];
                int c=e.c;
                if(live[c] || !(live[e.a]&live[e.b])) continue;
                live[c]=1;
                changed=true;
                order.push_back(c); witness[c]=k;
                if(fixed[c] && --missing==0) break;
            }
        } while(changed && missing>0);
        if(missing>0) return {};
        needed=fixed;
        Dag out;
        for(auto it=order.rbegin();it!=order.rend();++it) if(needed[*it]) {
            const auto& e=edges[witness[*it]];
            needed[e.a]=needed[e.b]=1;
            out.push_back({e.op,val[e.a],val[e.b],val[*it]});
        }
        reverse(out.begin(),out.end());
        return out;
    }
    // V4 Steiner-Minimal Backward Witness Extraction:
    // After forward closure assigns exact topological discovery ranks, traverse
    // needed nodes in reverse topological order and choose the incoming acyclic
    // edge (rank[a] < rank[c], rank[b] < rank[c]) that minimizes newly activated
    // ancestors (!needed[a]) + (b!=a && !needed[b]), breaking ties by Lagrangian
    // hub value (prefer_recent=false) or shorter live range (prefer_recent=true).
    Dag extract_steiner(bool prefer_recent = false) {
        if (prod_off.empty()) index_edges();
        fill(live.begin(), live.end(), 0);
        fill_n(live.begin(), s, 1);
        vector<int> rank(n, -1);
        for (int i = 0; i < s; ++i) rank[i] = 0;
        int missing = (int)goals.size();
        order.clear();
        active_edges.clear();
        if (prefer_recent) {
            for (int k = (int)edges.size() - 1; k >= 0; --k) {
                const Edge& e = edges[k];
                if (allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
            }
        } else {
            for (int k = 0; k < (int)edges.size(); ++k) {
                const Edge& e = edges[k];
                if (allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
            }
        }
        int tick = 0;
        bool changed;
        do {
            changed = false;
            for (int k : active_edges) {
                const Edge& e = edges[k];
                int c = e.c;
                if (live[c] || !(live[e.a] & live[e.b])) continue;
                live[c] = 1;
                rank[c] = ++tick;
                changed = true;
                order.push_back(c);
                witness[c] = k;
                if (fixed[c] && --missing == 0) break;
            }
        } while (changed && missing > 0);
        if (missing > 0) return {};

        needed = fixed;
        Dag out;
        out.reserve(order.size());
        const bool has_lag = ((int)lag_val.size() == n);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int c = *it;
            if (!needed[c]) continue;
            int rc = rank[c];
            int best_k = witness[c];
            int best_marg = 3;
            double best_tie = -1e18;
            for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                int k = prod_idx[pi];
                const Edge& e = edges[k];
                if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                if (rank[e.a] >= rc || rank[e.b] >= rc) continue;
                int marg = (!needed[e.a]) + (e.b != e.a && !needed[e.b]);
                if (marg > best_marg) continue;
                double tie_sc = 0.0;
                if (prefer_recent) {
                    tie_sc = double(rank[e.a] + rank[e.b]);
                    if (e.a == e.b) tie_sc += 0.5;
                } else {
                    if (has_lag) tie_sc += lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b]);
                    if (e.a < base) tie_sc += 0.05 * min(use[e.a], 6);
                    if (e.b < base && e.b != e.a) tie_sc += 0.05 * min(use[e.b], 6);
                }
                if (marg < best_marg || tie_sc > best_tie) {
                    best_marg = marg;
                    best_tie = tie_sc;
                    best_k = k;
                }
            }
            const Edge& e = edges[best_k];
            needed[e.a] = needed[e.b] = 1;
            out.push_back({e.op, val[e.a], val[e.b], val[c]});
        }
        reverse(out.begin(), out.end());
        return out;
    }

    // V8: Reusable BFS depth + backward demand pass shared across extract_steiner_depth & extract_steiner_subcost
    vector<int> bfs_depth, bfs_wave;
    vector<double> bfs_bwd_dem, bfs_cc;
    bool compute_shared_depth_bfs() {
        if (prod_off.empty()) index_edges();
        fill(live.begin(), live.end(), 0);
        fill(witness.begin(), witness.end(), -1);
        bfs_depth.assign(n, -1);
        for (int i = 0; i < s; ++i) { live[i] = 1; bfs_depth[i] = 0; }

        active_edges.clear();
        active_edges.reserve(edges.size());
        for (int k = 0; k < (int)edges.size(); ++k) {
            const Edge& e = edges[k];
            if (allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
        }

        int missing = (int)goals.size();
        bfs_wave.reserve(n);
        order.clear();
        int cur_depth = 0;
        while (missing > 0) {
            ++cur_depth;
            bfs_wave.clear();
            for (int k : active_edges) {
                const Edge& e = edges[k];
                int c = e.c;
                if (live[c]) continue;
                if (bfs_depth[e.a] >= 0 && bfs_depth[e.a] < cur_depth &&
                    bfs_depth[e.b] >= 0 && bfs_depth[e.b] < cur_depth) {
                    live[c] = 1;
                    bfs_depth[c] = cur_depth;
                    witness[c] = k;
                    bfs_wave.push_back(c);
                    if (fixed[c]) --missing;
                }
            }
            if (bfs_wave.empty()) break;
            for (int c : bfs_wave) order.push_back(c);
        }
        if (missing > 0) return false;

        bfs_bwd_dem.assign(n, 0.0);
        for (int g : goals) if (g >= s && g < n) bfs_bwd_dem[g] = 1.0;
        const bool has_lag = ((int)lag_val.size() == n);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int c = *it;
            if (bfs_bwd_dem[c] <= 1e-6) continue;
            int dc = bfs_depth[c];
            int b1 = -1, b2 = -1;
            double s1 = -1e18, s2 = -1e18;
            for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                int k = prod_idx[pi];
                const Edge& e = edges[k];
                if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                if (bfs_depth[e.a] >= dc || bfs_depth[e.b] >= dc) continue;
                double sc = (has_lag ? (lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b])) : 0.0)
                          - 0.11 * double(bfs_depth[e.a] + bfs_depth[e.b]);
                if (sc > s1) { s2 = s1; b2 = b1; s1 = sc; b1 = k; }
                else if (sc > s2) { s2 = sc; b2 = k; }
            }
            auto credit = [&](int k, double w) {
                const Edge& e = edges[k];
                if (e.a >= s) bfs_bwd_dem[e.a] += w;
                if (e.b >= s && e.b != e.a) bfs_bwd_dem[e.b] += w;
            };
            if (b1 >= 0 && b2 >= 0) { credit(b1, 0.70 * bfs_bwd_dem[c]); credit(b2, 0.30 * bfs_bwd_dem[c]); }
            else if (b1 >= 0) { credit(b1, bfs_bwd_dem[c]); }
        }
        return true;
    }

    Dag extract_steiner_depth_cached(bool prefer_recent = false) {
        const auto& depth = bfs_depth;
        const auto& bwd_dem = bfs_bwd_dem;
        const bool has_lag = ((int)lag_val.size() == n);
        auto run_pass = [&](const vector<uint8_t>* warm) -> pair<Dag, vector<uint8_t>> {
            vector<uint8_t> req = fixed;
            Dag out;
            out.reserve(order.size());
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int c = *it;
                if (!req[c]) continue;
                int dc = depth[c];
                int best_k = witness[c];
                int best_marg = 3;
                double best_tie = -1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    int marg = (!req[e.a]) + (e.b != e.a && !req[e.b]);
                    if (marg > best_marg) continue;
                    double tie_sc = 0.0;
                    if (warm) {
                        tie_sc += 0.65 * double(((*warm)[e.a] ? 1 : 0) + (e.b != e.a && (*warm)[e.b] ? 1 : 0));
                    }
                    if (prefer_recent) {
                        tie_sc += 0.35 * double(depth[e.a] + depth[e.b]);
                        if (e.a == e.b) tie_sc += 0.4;
                    } else {
                        tie_sc += 0.45 * (bwd_dem[e.a] + (e.b == e.a ? 0.0 : bwd_dem[e.b]));
                        if (has_lag) tie_sc += lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b]);
                        if (e.a < base) tie_sc += 0.05 * min(use[e.a], 6);
                        if (e.b < base && e.b != e.a) tie_sc += 0.05 * min(use[e.b], 6);
                    }
                    if (marg < best_marg || tie_sc > best_tie) {
                        best_marg = marg;
                        best_tie = tie_sc;
                        best_k = k;
                    }
                }
                const Edge& e = edges[best_k];
                req[e.a] = req[e.b] = 1;
                out.push_back({e.op, val[e.a], val[e.b], val[c]});
            }
            reverse(out.begin(), out.end());
            return {move(out), move(req)};
        };
        auto [d1, req1] = run_pass(nullptr);
        auto [d2, req2] = run_pass(&req1);
        if (!d2.empty() && d2.size() < d1.size()) return move(d2);
        return move(d1);
    }

    Dag extract_steiner_subcost_cached(bool prefer_recent = false) {
        const auto& depth = bfs_depth;
        const auto& bwd_dem = bfs_bwd_dem;
        const bool has_lag = ((int)lag_val.size() == n);
        auto compute_cone_cost = [&](const vector<uint8_t>* warm) {
            bfs_cc.assign(n, 0.0);
            for (int c : order) {
                int dc = depth[c];
                double best_in = 1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    double ec = bfs_cc[e.a] + (e.b == e.a ? 0.0 : bfs_cc[e.b]);
                    if (ec < best_in) best_in = ec;
                }
                double raw = 1.0 + (best_in < 1e17 ? best_in : 0.0);
                double share_div = 1.0 + 0.38 * min(bwd_dem[c], 6.0);
                double val_c = raw / share_div;
                if (warm && (*warm)[c]) val_c *= 0.18;
                bfs_cc[c] = val_c;
            }
        };
        auto run_subcost_pass = [&]() -> pair<Dag, vector<uint8_t>> {
            vector<uint8_t> req = fixed;
            Dag out;
            out.reserve(order.size());
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int c = *it;
                if (!req[c]) continue;
                int dc = depth[c];
                int best_k = witness[c];
                double best_obj = 1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    double obj = (req[e.a] ? 0.0 : bfs_cc[e.a])
                               + ((e.b != e.a && !req[e.b]) ? bfs_cc[e.b] : 0.0);
                    if (prefer_recent) {
                        obj -= 0.06 * double(depth[e.a] + depth[e.b]);
                    } else if (has_lag) {
                        obj -= 0.08 * (lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b]));
                    }
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_k = k;
                    }
                }
                const Edge& e = edges[best_k];
                req[e.a] = req[e.b] = 1;
                out.push_back({e.op, val[e.a], val[e.b], val[c]});
            }
            reverse(out.begin(), out.end());
            return {move(out), move(req)};
        };
        compute_cone_cost(nullptr);
        auto [d1, req1] = run_subcost_pass();
        compute_cone_cost(&req1);
        auto [d2, req2] = run_subcost_pass();
        if (!d2.empty() && d2.size() < d1.size()) return move(d2);
        return move(d1);
    }

    // V5: Exact BFS Minimum-Depth Iterated Steiner Extraction:
    // Assigns true minimum DAG depth (eliminating arbitrary edge-scan rank blocks),
    // propagates backward demand over all depth-valid incoming edges, and runs a
    // 2-pass self-reinforcing reverse-depth Steiner extraction. Strictly decreasing
    // depth guarantees acyclicity while unlocking intra-layer hub sharing.
    Dag extract_steiner_depth(bool prefer_recent = false) {
        if (prod_off.empty()) index_edges();
        fill(live.begin(), live.end(), 0);
        fill_n(live.begin(), s, 1);
        vector<int> depth(n, -1);
        for (int i = 0; i < s; ++i) depth[i] = 0;

        active_edges.clear();
        active_edges.reserve(edges.size());
        for (int k = 0; k < (int)edges.size(); ++k) {
            const Edge& e = edges[k];
            if (allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
        }

        int missing = (int)goals.size();
        vector<int> wave_nodes;
        wave_nodes.reserve(n);
        order.clear();
        int cur_depth = 0;
        while (missing > 0) {
            ++cur_depth;
            wave_nodes.clear();
            for (int k : active_edges) {
                const Edge& e = edges[k];
                int c = e.c;
                if (live[c]) continue;
                if (depth[e.a] >= 0 && depth[e.a] < cur_depth &&
                    depth[e.b] >= 0 && depth[e.b] < cur_depth) {
                    live[c] = 1;
                    depth[c] = cur_depth;
                    witness[c] = k;
                    wave_nodes.push_back(c);
                    if (fixed[c]) --missing;
                }
            }
            if (wave_nodes.empty()) break;
            for (int c : wave_nodes) order.push_back(c);
        }
        if (missing > 0) return {};

        // Pass 1: Backward demand propagation over depth-valid incoming edges.
        vector<double> bwd_dem(n, 0.0);
        for (int g : goals) if (g >= s && g < n) bwd_dem[g] = 1.0;
        const bool has_lag = ((int)lag_val.size() == n);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int c = *it;
            if (bwd_dem[c] <= 1e-6) continue;
            int dc = depth[c];
            int b1 = -1, b2 = -1;
            double s1 = -1e18, s2 = -1e18;
            for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                int k = prod_idx[pi];
                const Edge& e = edges[k];
                if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                double sc = (has_lag ? (lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b])) : 0.0)
                          - 0.12 * double(depth[e.a] + depth[e.b]);
                if (sc > s1) { s2 = s1; b2 = b1; s1 = sc; b1 = k; }
                else if (sc > s2) { s2 = sc; b2 = k; }
            }
            auto credit = [&](int k, double w) {
                const Edge& e = edges[k];
                if (e.a >= s) bwd_dem[e.a] += w;
                if (e.b >= s && e.b != e.a) bwd_dem[e.b] += w;
            };
            if (b1 >= 0 && b2 >= 0) { credit(b1, 0.70 * bwd_dem[c]); credit(b2, 0.30 * bwd_dem[c]); }
            else if (b1 >= 0) { credit(b1, bwd_dem[c]); }
        }

        auto run_pass = [&](const vector<uint8_t>* warm) -> pair<Dag, vector<uint8_t>> {
            vector<uint8_t> req = fixed;
            Dag out;
            out.reserve(order.size());
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int c = *it;
                if (!req[c]) continue;
                int dc = depth[c];
                int best_k = witness[c];
                int best_marg = 3;
                double best_tie = -1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    int marg = (!req[e.a]) + (e.b != e.a && !req[e.b]);
                    if (marg > best_marg) continue;
                    double tie_sc = 0.0;
                    if (warm) {
                        tie_sc += 0.65 * double(((*warm)[e.a] ? 1 : 0) + (e.b != e.a && (*warm)[e.b] ? 1 : 0));
                    }
                    if (prefer_recent) {
                        tie_sc += 0.35 * double(depth[e.a] + depth[e.b]);
                        if (e.a == e.b) tie_sc += 0.4;
                    } else {
                        tie_sc += 0.45 * (bwd_dem[e.a] + (e.b == e.a ? 0.0 : bwd_dem[e.b]));
                        if (has_lag) tie_sc += lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b]);
                        if (e.a < base) tie_sc += 0.05 * min(use[e.a], 6);
                        if (e.b < base && e.b != e.a) tie_sc += 0.05 * min(use[e.b], 6);
                    }
                    if (marg < best_marg || tie_sc > best_tie) {
                        best_marg = marg;
                        best_tie = tie_sc;
                        best_k = k;
                    }
                }
                const Edge& e = edges[best_k];
                req[e.a] = req[e.b] = 1;
                out.push_back({e.op, val[e.a], val[e.b], val[c]});
            }
            reverse(out.begin(), out.end());
            return {move(out), move(req)};
        };

        auto [d1, req1] = run_pass(nullptr);
        auto [d2, req2] = run_pass(&req1);
        if (!d2.empty() && d2.size() < d1.size()) return move(d2);
        return move(d1);
    }

    // V6: Amortized-Cone-Cost 2-Pass Iterated Steiner Extraction (`extract_steiner_subcost`).
    // Unlike 1-hop marginal counting, computes bottom-up amortized unactivated ancestor cone cost
    // `cone_cost[v]` (discounted by backward multi-target demand `bwd_dem[v]`), then selects
    // incoming edges minimizing full amortized subtree cost, with a second cost-reweighted pass.
    Dag extract_steiner_subcost(bool prefer_recent = false) {
        if (prod_off.empty()) index_edges();
        fill(live.begin(), live.end(), 0);
        fill(witness.begin(), witness.end(), -1);
        vector<int> depth(n, -1);
        for (int i = 0; i < s; ++i) { live[i] = 1; depth[i] = 0; }

        active_edges.clear();
        active_edges.reserve(edges.size());
        for (int k = 0; k < (int)edges.size(); ++k) {
            const Edge& e = edges[k];
            if (allowed[e.c] && allowed[e.a] && allowed[e.b]) active_edges.push_back(k);
        }

        int missing = (int)goals.size();
        vector<int> wave_nodes;
        wave_nodes.reserve(n);
        order.clear();
        int cur_depth = 0;
        while (missing > 0) {
            ++cur_depth;
            wave_nodes.clear();
            for (int k : active_edges) {
                const Edge& e = edges[k];
                int c = e.c;
                if (live[c]) continue;
                if (depth[e.a] >= 0 && depth[e.a] < cur_depth &&
                    depth[e.b] >= 0 && depth[e.b] < cur_depth) {
                    live[c] = 1;
                    depth[c] = cur_depth;
                    witness[c] = k;
                    wave_nodes.push_back(c);
                    if (fixed[c]) --missing;
                }
            }
            if (wave_nodes.empty()) break;
            for (int c : wave_nodes) order.push_back(c);
        }
        if (missing > 0) return {};

        // Step 1: Backward demand propagation
        vector<double> bwd_dem(n, 0.0);
        for (int g : goals) if (g >= s && g < n) bwd_dem[g] = 1.0;
        const bool has_lag = ((int)lag_val.size() == n);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int c = *it;
            if (bwd_dem[c] <= 1e-6) continue;
            int dc = depth[c];
            int b1 = -1, b2 = -1;
            double s1 = -1e18, s2 = -1e18;
            for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                int k = prod_idx[pi];
                const Edge& e = edges[k];
                if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                double sc = (has_lag ? (lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b])) : 0.0)
                          - 0.10 * double(depth[e.a] + depth[e.b]);
                if (sc > s1) { s2 = s1; b2 = b1; s1 = sc; b1 = k; }
                else if (sc > s2) { s2 = sc; b2 = k; }
            }
            auto credit = [&](int k, double w) {
                const Edge& e = edges[k];
                if (e.a >= s) bwd_dem[e.a] += w;
                if (e.b >= s && e.b != e.a) bwd_dem[e.b] += w;
            };
            if (b1 >= 0 && b2 >= 0) { credit(b1, 0.68 * bwd_dem[c]); credit(b2, 0.32 * bwd_dem[c]); }
            else if (b1 >= 0) { credit(b1, bwd_dem[c]); }
        }

        // Step 2: Bottom-up amortized cone cost estimation
        auto compute_cone_cost = [&](const vector<uint8_t>* warm) -> vector<double> {
            vector<double> cc(n, 0.0);
            for (int c : order) {
                int dc = depth[c];
                double best_in = 1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    double ec = cc[e.a] + (e.b == e.a ? 0.0 : cc[e.b]);
                    if (ec < best_in) best_in = ec;
                }
                double raw = 1.0 + (best_in < 1e17 ? best_in : 0.0);
                double share_div = 1.0 + 0.38 * min(bwd_dem[c], 6.0);
                double val_c = raw / share_div;
                if (warm && (*warm)[c]) val_c *= 0.18;
                cc[c] = val_c;
            }
            return cc;
        };

        auto run_subcost_pass = [&](const vector<double>& cc) -> pair<Dag, vector<uint8_t>> {
            vector<uint8_t> req = fixed;
            Dag out;
            out.reserve(order.size());
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                int c = *it;
                if (!req[c]) continue;
                int dc = depth[c];
                int best_k = witness[c];
                double best_obj = 1e18;
                for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                    int k = prod_idx[pi];
                    const Edge& e = edges[k];
                    if (!allowed[e.a] || !allowed[e.b] || !live[e.a] || !live[e.b]) continue;
                    if (depth[e.a] >= dc || depth[e.b] >= dc) continue;
                    double obj = (req[e.a] ? 0.0 : cc[e.a])
                               + ((e.b != e.a && !req[e.b]) ? cc[e.b] : 0.0);
                    if (prefer_recent) {
                        obj -= 0.06 * double(depth[e.a] + depth[e.b]);
                    } else if (has_lag) {
                        obj -= 0.08 * (lag_val[e.a] + (e.b == e.a ? 0.0 : lag_val[e.b]));
                    }
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_k = k;
                    }
                }
                const Edge& e = edges[best_k];
                req[e.a] = req[e.b] = 1;
                out.push_back({e.op, val[e.a], val[e.b], val[c]});
            }
            reverse(out.begin(), out.end());
            return {move(out), move(req)};
        };

        auto cc1 = compute_cone_cost(nullptr);
        auto [d1, req1] = run_subcost_pass(cc1);
        auto cc2 = compute_cone_cost(&req1);
        auto [d2, req2] = run_subcost_pass(cc2);
        if (!d2.empty() && d2.size() < d1.size()) return move(d2);
        return move(d1);
    }

    // Flat CSR adjacency lists for cache-friendly try_drop & Lagrangian pricing.
    vector<int> prod_off, prod_idx;
    vector<int> user_off, user_idx;
    vector<double> lag_val;
    vector<int> damaged, backup, queue, wdeg;
    void index_edges() {
        prod_off.assign(n + 1, 0);
        user_off.assign(n + 1, 0);
        for(const auto& e : edges) {
            ++prod_off[e.c + 1];
            ++user_off[e.a + 1];
            if(e.b != e.a) ++user_off[e.b + 1];
        }
        for(int i = 0; i < n; ++i) {
            prod_off[i + 1] += prod_off[i];
            user_off[i + 1] += user_off[i];
        }
        prod_idx.resize(prod_off[n]);
        user_idx.resize(user_off[n]);
        vector<int> pcur = prod_off, ucur = user_off;
        for(int k = 0; k < (int)edges.size(); ++k) {
            const auto& e = edges[k];
            prod_idx[pcur[e.c]++] = k;
            user_idx[ucur[e.a]++] = k;
            if(e.b != e.a) user_idx[ucur[e.b]++] = k;
        }
        // Iterative Subgradient Lagrangian Dual Pricing (Caprara, Fischetti & Toth 1999):
        // Routes goal demand preferentially through lowest reduced-cost producers so
        // shared CSE hubs accumulate high dual value across multiple targets.
        lag_val.assign(n, 0.0);
        vector<double> node_cost(n, 1.0);
        for (int i = 0; i < s; ++i) node_cost[i] = 0.0;
        vector<double> dual(n, 0.0), next_dual(n, 0.0), step_contrib(n, 0.0);
        for (int it = 0; it < 5; ++it) {
            fill(dual.begin(), dual.end(), 0.0);
            fill(step_contrib.begin(), step_contrib.end(), 0.0);
            for (int g : goals) {
                if (g >= s && g < n) {
                    int pdeg = prod_off[g + 1] - prod_off[g];
                    dual[g] = 1.0 / double(max(1, min(pdeg, 6)));
                }
            }
            for (int hop = 0; hop < 3; ++hop) {
                fill(next_dual.begin(), next_dual.end(), 0.0);
                for (int c = s; c < n; ++c) {
                    if (dual[c] <= 1e-6 || prod_off[c] == prod_off[c + 1]) continue;
                    int best1 = -1, best2 = -1;
                    double c1 = 1e18, c2 = 1e18;
                    for (int pi = prod_off[c]; pi < prod_off[c + 1]; ++pi) {
                        int k = prod_idx[pi];
                        const auto& e = edges[k];
                        double ec = node_cost[e.a] + (e.b == e.a ? 0.0 : node_cost[e.b]);
                        if (ec < c1) { c2 = c1; best2 = best1; c1 = ec; best1 = k; }
                        else if (ec < c2) { c2 = ec; best2 = k; }
                    }
                    auto credit = [&](int k, double w) {
                        const auto& e = edges[k];
                        if (e.a >= s) { step_contrib[e.a] += w; next_dual[e.a] += 0.60 * w; }
                        if (e.b >= s && e.b != e.a) { step_contrib[e.b] += w; next_dual[e.b] += 0.60 * w; }
                    };
                    if (best1 >= 0 && best2 >= 0) {
                        credit(best1, 0.70 * dual[c]);
                        credit(best2, 0.30 * dual[c]);
                    } else if (best1 >= 0) {
                        credit(best1, dual[c]);
                    }
                }
                dual.swap(next_dual);
            }
            double alpha = 0.55 / double(it + 1);
            for (int i = s; i < n; ++i) {
                lag_val[i] = (1.0 - alpha) * lag_val[i] + alpha * step_contrib[i];
                node_cost[i] = max(0.08, 1.0 - 0.38 * min(lag_val[i], 2.4));
            }
        }
    }
    void start_trial() {
        fill(allowed.begin(),allowed.end(),1);
        fill(live.begin(),live.end(),1);
        fill(witness.begin(),witness.end(),-1);
        fill(live.begin()+s,live.end(),0);
        wdeg.assign(n, 0);
        bool changed;
        do {
            changed=false;
            for(int k=0;k<(int)edges.size();k++) {
                const auto& e=edges[k];
                if(!live[e.c] && live[e.a] && live[e.b]) {
                    live[e.c]=1; witness[e.c]=k;
                    ++wdeg[e.a];
                    if(e.b != e.a) ++wdeg[e.b];
                    changed=true;
                }
            }
        } while(changed);
    }
    inline void try_drop(int x) {
        if(!live[x]) return;
        // True O(1) leaf fast-path: wdeg[x] == 0 means no live nodes use x as active witness.
        if(wdeg[x] == 0) {
            live[x] = 0;
            allowed[x] = 0;
            int wk = witness[x];
            if(wk >= 0) {
                const auto& we = edges[wk];
                --wdeg[we.a];
                if(we.b != we.a) --wdeg[we.b];
            }
            return;
        }
        damaged.clear(); backup.clear(); queue.clear();
        live[x]=0;
        damaged.push_back(x);
        bool instant_fail = false;
        for(size_t j=0;j<damaged.size();++j) {
            int a=damaged[j];
            int wk = witness[a];
            backup.push_back(wk);
            if(wk >= 0) {
                const auto& we = edges[wk];
                --wdeg[we.a];
                if(we.b != we.a) --wdeg[we.b];
            }
            if(fixed[a] && (prod_off[a + 1] - prod_off[a] <= 1) && wk >= 0 && (edges[wk].a == x || edges[wk].b == x)) {
                instant_fail = true;
                break;
            }
            const int lo = user_off[a], hi = user_off[a + 1];
            for(int ui = lo; ui < hi; ++ui) {
                int k = user_idx[ui];
                int c = edges[k].c;
                if(live[c] && witness[c] == k) {
                    live[c]=0; damaged.push_back(c);
                }
            }
        }
        if(instant_fail) {
            for(size_t j=0;j<damaged.size();++j) {
                int a = damaged[j];
                live[a] = 1;
                if(j < backup.size()) {
                    int wk = backup[j];
                    witness[a] = wk;
                    if(wk >= 0) {
                        const auto& we = edges[wk];
                        ++wdeg[we.a];
                        if(we.b != we.a) ++wdeg[we.b];
                    }
                }
            }
            return;
        }
        auto repair=[&](int k) {
            const auto& e=edges[k];
            if(!live[e.c] && (live[e.a]&live[e.b])) {
                live[e.c]=1; witness[e.c]=k;
                ++wdeg[e.a];
                if(e.b != e.a) ++wdeg[e.b];
                queue.push_back(e.c);
                return true;
            }
            return false;
        };
        allowed[x]=0;
        for(size_t j=1;j<damaged.size();++j) {
            int d = damaged[j];
            const int plo = prod_off[d], phi = prod_off[d + 1];
            for(int pi = plo; pi < phi; ++pi) if(repair(prod_idx[pi])) break;
        }
        for(size_t j=0;j<queue.size();++j) {
            int q = queue[j];
            const int ulo = user_off[q], uhi = user_off[q + 1];
            for(int ui = ulo; ui < uhi; ++ui) {
                int k = user_idx[ui];
                if(allowed[edges[k].c]) repair(k);
            }
        }
        for(int a:damaged) if(fixed[a] && !live[a]) {
            // Rollback: undo any repairs added to queue, then restore original damaged witnesses
            for(int q : queue) {
                int wk = witness[q];
                if(wk >= 0) {
                    const auto& we = edges[wk];
                    --wdeg[we.a];
                    if(we.b != we.a) --wdeg[we.b];
                }
            }
            allowed[x]=1;
            for(size_t j=0;j<damaged.size();++j) {
                int a2 = damaged[j];
                int wk = backup[j];
                live[a2]=1;
                witness[a2]=wk;
                if(wk >= 0) {
                    const auto& we = edges[wk];
                    ++wdeg[we.a];
                    if(we.b != we.a) ++wdeg[we.b];
                }
            }
            return;
        }
        // No future deletion can make an unreachable node reachable again.
        for(int a:damaged) if(!live[a]) allowed[a]=0;
    }
    // E-Graph 1-in / k-out Shared-Hub Swap Refinement:
    void refine_swaps(const vector<int>& removable, int max_hubs = 6) {
        int cur_live = 0;
        for (int i = s; i < n; ++i) if (live[i]) ++cur_live;
        vector<tuple<int, int, int>> cands;
        for (int y : removable) {
            if (allowed[y] || live[y] || fixed[y]) continue;
            int prod_k = -1;
            for (int pi = prod_off[y]; pi < prod_off[y + 1]; ++pi) {
                int k = prod_idx[pi];
                const auto& e = edges[k];
                if (live[e.a] && live[e.b]) { prod_k = k; break; }
            }
            if (prod_k < 0) continue;
            int uout = 0;
            for (int ui = user_off[y]; ui < user_off[y + 1]; ++ui) {
                const auto& e = edges[user_idx[ui]];
                if (!live[e.c]) continue;
                int other = (e.a == y) ? e.b : e.a;
                if (other == y || live[other]) ++uout;
            }
            if (uout >= 2) cands.emplace_back(uout, y, prod_k);
        }
        if (cands.empty()) return;
        int lim = min<int>((int)cands.size(), max_hubs);
        partial_sort(cands.begin(), cands.begin() + lim, cands.end(),
                     [](const auto& a, const auto& b) { return get<0>(a) > get<0>(b); });
        vector<uint8_t> saved_allowed, saved_live;
        vector<int> saved_witness, saved_wdeg;
        vector<int> drop_order;
        drop_order.reserve(cur_live);
        for (int ci = 0; ci < lim; ++ci) {
            int y = get<1>(cands[ci]);
            int prod_k = get<2>(cands[ci]);
            if (live[y]) continue;
            if (!live[edges[prod_k].a] || !live[edges[prod_k].b]) continue;
            saved_allowed = allowed;
            saved_live = live;
            saved_witness = witness;
            saved_wdeg = wdeg;
            allowed[y] = 1;
            live[y] = 1;
            witness[y] = prod_k;
            ++wdeg[edges[prod_k].a];
            if (edges[prod_k].b != edges[prod_k].a) ++wdeg[edges[prod_k].b];
            vector<uint8_t> priority(n, 0);
            for (int ui = user_off[y]; ui < user_off[y + 1]; ++ui) {
                int c = edges[user_idx[ui]].c;
                if (!live[c] || witness[c] < 0) continue;
                const auto& old_e = edges[witness[c]];
                if (old_e.a >= s && !fixed[old_e.a]) priority[old_e.a] = 1;
                if (old_e.b >= s && !fixed[old_e.b]) priority[old_e.b] = 1;
            }
            drop_order.clear();
            for (int x : removable) {
                if (x != y && live[x] && !fixed[x]) drop_order.push_back(x);
            }
            sort(drop_order.begin(), drop_order.end(), [&](int a, int b) {
                if (priority[a] != priority[b]) return priority[a] > priority[b];
                return lag_val[a] < lag_val[b];
            });
            for (int x : drop_order) try_drop(x);
            int new_live = 0;
            for (int i = s; i < n; ++i) if (live[i]) ++new_live;
            if (new_live < cur_live) {
                cur_live = new_live;
            } else {
                allowed.swap(saved_allowed);
                live.swap(saved_live);
                witness.swap(saved_witness);
                wdeg.swap(saved_wdeg);
            }
        }
    }
    // Reverse Local Branching (forced_drop) + Iterative Lagrangian dual pricing (lag_val)
    // + Cross-Entropy / Pheromone elite backbone weights (ce_weight) + 1-in/k-out hub swap.
    Dag sample(const vector<int>& removable, Rng& rng, int trial, bool mix,
               const vector<int>* forced_drop = nullptr,
               const unordered_map<u64, double>* ce_weight = nullptr) {
        if(prod_off.empty()) index_edges();
        vector<uint8_t> is_forced;
        if(forced_drop && !forced_drop->empty()) {
            is_forced.assign(n, 0);
            for(int id : *forced_drop) if(id >= s && id < n) is_forced[id] = 1;
        }
        vector<pair<double,int>> keys;
        keys.reserve(removable.size());
        int mode=trial%5;
        for(int x:removable) {
            double key=rng.uniform();
            if(!is_forced.empty() && is_forced[x]) {
                key -= 10.0;
            } else {
                if(x<base) {
                    if(mode==4) key-=0.14*min(use[x],4);
                    else if(mode==1) key+=0.05*min(use[x],4);
                    else key+=0.13*min(use[x],4);
                } else {
                    if(mode==0) key+=0.48;
                    else if(mode==1) key+=0.62;
                    else if(mode==2) key-=0.25;
                    else if(mode==3) key+=0.25+0.06*min<int>(user_off[x+1]-user_off[x],6);
                    else key+=0.18;
                }
                if (mode == 0 || mode == 3 || mix) {
                    key += 0.28 * min(lag_val[x], 2.5);
                }
                if (ce_weight && !ce_weight->empty()) {
                    auto it = ce_weight->find(val[x]);
                    if (it != ce_weight->end()) key += 0.14 * min(it->second, 2.0);
                }
                if(mix && trial%4==3 && x>=base) key+=0.7;
            }
            keys.emplace_back(key,x);
        }
        sort(keys.begin(),keys.end());
        start_trial();
        for(auto& key:keys) try_drop(key.second);
        if (mix && trial < 2) {
            refine_swaps(removable, 6);
        }
        // V8: Run ONE shared depth-BFS + backward-demand pass for both subcost & depth extractors.
        bool pref_rec = ((trial % 2) == 1);
        Dag best_d;
        if (compute_shared_depth_bfs()) {
            best_d = extract_steiner_subcost_cached(pref_rec);
            Dag d_depth = extract_steiner_depth_cached(pref_rec);
            if (!d_depth.empty() && (best_d.empty() || d_depth.size() < best_d.size())) {
                best_d = move(d_depth);
            }
        }
        if (mix || trial < 3) {
            Dag d_rank = extract_steiner(pref_rec);
            if (!d_rank.empty() && (best_d.empty() || d_rank.size() < best_d.size())) {
                best_d = move(d_rank);
            }
        }
        return best_d.empty() ? extract_steiner(pref_rec) : best_d;
    }
};
}
