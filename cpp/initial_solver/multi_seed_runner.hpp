#pragma once
#include "shared_anchor_pool.hpp"

namespace tumbleweed::shared {
using six::Table;
using six::Tail;
inline void emit(Dag& d,Recipe r) {
    for(auto& e:d) if(e.out==r.out) return;
    d.push_back(r);
}
inline void leaf(const Table& t,Dag& d,u64 v) {
    auto* s=t.get(v);
    if(!s || s->recipe==six::GIVEN) return;
    unsigned r=s->recipe;
    emit(d,{uint8_t(r>>20),t.base[(r>>10)&1023],t.base[r&1023],v});
}
inline void tail(const Table& t,Dag& d,Tail r,u64 x) {
    leaf(t,d,r.a); leaf(t,d,r.b); emit(d,{r.op,r.a,r.b,x});
}
inline vector<u64> values(const Dag& d) {
    vector<u64> v; for(auto r:d) v.push_back(r.out);
    sort(v.begin(),v.end()); return v;
}
struct Options {
    vector<Dag> ds;
    set<vector<u64>> seen;
    void add(Dag d) {
        if(d.empty() || ds.size()>=80 || !seen.insert(values(d)).second) return;
        ds.push_back(move(d));
    }
    void trim(int n) {
        stable_sort(ds.begin(),ds.end(),[](auto& a,auto& b){return a.size()<b.size();});
        if(int(ds.size())>n) ds.resize(n);
    }
};
inline void independent(const Table& t,Options& opts,int width) {
    for(u64 v:t.s) {
        auto z=six::match(t.tab.data(),t.mask,t.limit,t.x,v);
        if(z.a) { Dag d; tail(t,d,z,t.x); opts.add(move(d)); }
        if(opts.ds.size()>=16) break;
    }
    for(auto h:t.window(width,16)) opts.add(t.decode(h,{}));
    int joins=0;
    for(auto h:t.products(0,18)) {
        Tail z{};
        if(h.r && !t.get(h.r)) {
            z=t.cheap(h.r);
            if(!z.a && joins++<4) {
                for(u64 v:t.s) {
                    z=six::match(t.tab.data(),t.mask,t.limit,h.r,v);
                    if(z.a) break;
                }
            }
            if(!z.a) continue;
        }
        opts.add(t.decode(h,z));
    }
    for(auto& sq:t.near_squares()) opts.add(move(sq));
    if(width>0) {
        auto scales=t.div_scales(4);
        for(auto& [sc,h]:t.div_lift_from_rows(min(width,8),8,scales))
            opts.add(t.decode_scaled(h,sc));
    }
    opts.trim(20);
}

// V4: Direct target-to-target affine/delta bridge: T_dest = k*T_src +/- r (k=1 or small k in K)
// or exact quotient/multiple T_dest = T_src * q / (T_src / q), with r in F0 U F1 U (F0 op F1) or F1 op F1.
inline void affine_bridge(const Table& t, u64 t_src, const Options& source, Options& dest, int max_cost) {
    if(source.ds.empty() || t_src==t.x) return;
    auto attach = [&](const Dag& tail_steps) {
        int lim = min(4, int(source.ds.size()));
        for(int i=0;i<lim;++i) {
            if(int(source.ds[i].size()+tail_steps.size())>max_cost) continue;
            Dag path=source.ds[i];
            bool cycle=false;
            for(auto& e:path) if(e.out==t.x) { cycle=true; break; }
            if(cycle) continue;
            for(auto& e:tail_steps) emit(path,e);
            dest.add(move(path));
        }
    };
    auto try_delta = [&](u64 anchor, const Dag& pre) {
        u64 diff = t.x > anchor ? t.x - anchor : anchor - t.x;
        if(!diff) return;
        uint8_t op = t.x > anchor ? OP_ADD : OP_SUB;
        if(t.get(diff)) {
            Dag d=pre; leaf(t,d,diff); emit(d,{op,anchor,diff,t.x}); attach(d);
            return;
        }
        if(auto z=t.cheap(diff); z.a) {
            Dag d=pre; tail(t,d,z,diff); emit(d,{op,anchor,diff,t.x}); attach(d);
            return;
        }
        // Only run 2-op F1xF1 residual match when k==1 (pre empty) to stay O(|F1|).
        if(pre.empty()) {
            for(u64 v:t.s) {
                auto z=six::match(t.tab.data(),t.mask,t.limit,diff,v);
                if(z.a) {
                    Dag d; tail(t,d,z,diff); emit(d,{op,anchor,diff,t.x}); attach(d);
                    break;
                }
            }
        }
    };
    // 1) Direct difference T_dest = T_src +/- diff and sum T_dest = sum - T_src
    try_delta(t_src, {});
    if(t_src <= t.limit - t.x) {
        u64 sum = t.x + t_src;
        if(t.get(sum)) {
            Dag d; leaf(t,d,sum); emit(d,{OP_SUB,sum,t_src,t.x}); attach(d);
        } else if(auto z=t.cheap(sum); z.a) {
            Dag d; tail(t,d,z,sum); emit(d,{OP_SUB,sum,t_src,t.x}); attach(d);
        }
    }
    // 2) Exact quotient/multiple between targets
    if(t_src>1 && t.x%t_src==0) {
        u64 q=t.x/t_src;
        if(t.get(q)) { Dag d; leaf(t,d,q); emit(d,{OP_MUL,t_src,q,t.x}); attach(d); }
        else if(auto z=t.cheap(q); z.a) { Dag d; tail(t,d,z,q); emit(d,{OP_MUL,t_src,q,t.x}); attach(d); }
    }
    if(t.x>1 && t_src%t.x==0) {
        u64 q=t_src/t.x;
        if(t.get(q)) { Dag d; leaf(t,d,q); emit(d,{OP_DIV,t_src,q,t.x}); attach(d); }
        else if(auto z=t.cheap(q); z.a) { Dag d; tail(t,d,z,q); emit(d,{OP_DIV,t_src,q,t.x}); attach(d); }
    }
    // 3) Small-multiplier scaled difference T_dest = k*T_src +/- diff (k in K, 2<=k<=32)
    for(u64 k:t.base) {
        if(k<2 || k>32) continue;
        if(k<=t.limit/t_src) {
            u64 kt=k*t_src;
            if(kt==t.x) { Dag d; emit(d,{OP_MUL,t_src,k,t.x}); attach(d); }
            else {
                Dag pre{{OP_MUL,t_src,k,kt}};
                try_delta(kt, pre);
            }
        }
        // 4) V6 Exact-Divisor Down-Scale Bridge: T_dest = (T_src / k) +/- diff (bridges GroupA scales!)
        if(t_src % k == 0) {
            u64 q = t_src / k;
            if(q == t.x) { Dag d; emit(d,{OP_DIV,t_src,k,t.x}); attach(d); }
            else if(q > 0) {
                Dag pre{{OP_DIV,t_src,k,q}};
                try_delta(q, pre);
            }
        }
        // 5) V6 Exact Division-Lift Target Bridge: k*T_dest = T_src +/- diff => T_dest = (T_src +/- diff) / k
        if(k <= t.limit / t.x) {
            u64 ktx = k * t.x;
            if(ktx != t_src) {
                u64 diff = ktx > t_src ? ktx - t_src : t_src - ktx;
                uint8_t op = ktx > t_src ? OP_ADD : OP_SUB;
                if(t.get(diff)) {
                    Dag d; leaf(t,d,diff); emit(d,{op,t_src,diff,ktx}); emit(d,{OP_DIV,ktx,k,t.x}); attach(d);
                } else if(auto z=t.cheap(diff); z.a) {
                    Dag d; tail(t,d,z,diff); emit(d,{op,t_src,diff,ktx}); emit(d,{OP_DIV,ktx,k,t.x}); attach(d);
                }
            }
        }
    }
}

// V6: Simultaneous Shared-Product Anchor synthesis for a pair (x1, x2):
// Finds a SINGLE shared product P = a*b (a,b in F0 U F1, P NOT necessarily in F0 U F1)
// with x1 = P +/- r1 and x2 = P +/- r2 (r1,r2 in {0} U F0 U F1).
inline void joint_product_inject(
    const Table& t, u64 x1, u64 x2, int max_union,
    Options& opt1, Options& opt2, vector<Dag>& direct_patches
) {
    const unsigned n = unsigned(t.s.size());
    if(n < 2) return;
    const unsigned stride = n > 6000 ? (n / 6000) : 1;
    six::JointProdHit row_hits[8];
    int collected = 0;
    for(unsigned i = 0; i < n && collected < 24; i += stride) {
        if(t.s[i] > t.limit / max<u64>(t.s[i], 1)) break;
        int nh = six::shared_product_row(t.tab.data(), t.mask, t.s.data(), n, i, x1, x2, t.limit, 10, row_hits, 8);
        for(int h = 0; h < nh && collected < 24; ++h) {
            const auto& jh = row_hits[h];
            Dag d1, d2, joint;
            auto build_side = [&](Dag& dst, u64 target, u64 rem) {
                leaf(t, dst, jh.a);
                leaf(t, dst, jh.b);
                emit(dst, {OP_MUL, jh.a, jh.b, jh.p});
                if(rem) {
                    leaf(t, dst, rem);
                    emit(dst, {jh.p > target ? OP_SUB : OP_ADD, jh.p, rem, target});
                }
            };
            build_side(d1, x1, jh.r1);
            build_side(d2, x2, jh.r2);
            joint = d1;
            for(auto& e : d2) emit(joint, e);
            if(int(joint.size()) <= max_union) {
                opt1.add(move(d1));
                opt2.add(move(d2));
                direct_patches.push_back(move(joint));
                ++collected;
            }
        }
    }
}

// V4: Simultaneous Shared-Quotient Anchor synthesis for a pair (x1, x2):
// Finds shared Q in F0 U F1 with x1 = a*Q +/- r1 and x2 = b*Q +/- r2 (a,b,r1,r2 in F0 U F1).
inline void joint_quotient_inject(
    const Table& t, u64 x1, u64 x2, int max_union,
    Options& opt1, Options& opt2, vector<Dag>& direct_patches
) {
    const unsigned n = unsigned(t.s.size());
    if(n < 2) return;
    const unsigned stride = n > 6000 ? (n / 6000) : 1;
    six::JointQuotHit row_hits[8];
    int collected = 0;
    for(unsigned i = 0; i < n && collected < 24; i += stride) {
        int nh = six::shared_quotient_row(t.tab.data(), t.mask, t.s.data(), n, i, x1, x2, t.limit, 6, row_hits, 8);
        for(int h = 0; h < nh && collected < 24; ++h) {
            const auto& jh = row_hits[h];
            Dag d1, d2, joint;
            auto build_side = [&](Dag& dst, u64 target, u64 fac, u64 rem) {
                leaf(t, dst, jh.q);
                leaf(t, dst, fac);
                u64 prod = fac * jh.q;
                emit(dst, {OP_MUL, fac, jh.q, prod});
                if(rem) {
                    leaf(t, dst, rem);
                    emit(dst, {prod > target ? OP_SUB : OP_ADD, prod, rem, target});
                }
            };
            build_side(d1, x1, jh.a, jh.r1);
            build_side(d2, x2, jh.b, jh.r2);
            joint = d1;
            for(auto& e : d2) emit(joint, e);
            if(int(joint.size()) <= max_union) {
                opt1.add(move(d1));
                opt2.add(move(d2));
                direct_patches.push_back(move(joint));
                ++collected;
            }
        }
    }
}
// Reuse a helper by importing only the prefix it actually depends on.
// This permits a new expression for B to use a value invented for A.
inline void bridge(const Table& t,const Options& source,Options& dest) {
    unordered_set<u64> tried;
    for(auto& d:source.ds) {
        for(auto it=d.rbegin();it!=d.rend() && tried.size()<40;++it) {
            u64 h=it->out;
            if(h==t.x || !tried.insert(h).second) continue;
            inverse(t.x,h,t.limit,[&](u64 r,Recipe last){
                Tail z{};
                if(r!=h && !t.get(r)) {
                    z=t.cheap(r);
                    if(!z.a) return;
                }
                Dag path;
                unordered_set<u64> need{h};
                for(auto j=it;j!=d.rend();++j) if(need.count(j->out)) {
                    need.insert(j->a); need.insert(j->b); path.push_back(*j);
                }
                if(need.count(t.x)) return;
                reverse(path.begin(),path.end());
                if(r!=h) {
                    if(z.a) tail(t,path,z,r);
                    else leaf(t,path,r);
                }
                emit(path,last);
                dest.add(move(path));
            });
        }
    }
}
inline vector<Dag> rebuild(const Puzzle& p,const Dag& d,const Plan& plan,const Group& q,int width) {
    auto kept=plan.keep(d,q);
    if(int(d.size()-kept.size())!=q.freed) return {};
    vector<u64> base=p.starts;
    for(auto e:kept) base.push_back(e.out);
    if(base.empty() || base.size()>512) return {};
    Options choices[3];
    // One sorted table is reused across goals. A one-step value that is
    // itself a goal may be a useful operand for another goal.
    Table t(base,q.goal[0],p.limit);
    for(int a=0;a<q.n;++a) {
        t.x=q.goal[a];
        Dag original;
        for(size_t j=0;j<d.size();++j) {
            auto& tag=plan.uses[j];
            if(tag.inside(q.goal) && find(tag.id.begin(),tag.id.end(),t.x)!=tag.id.end())
                original.push_back(d[j]);
        }
        choices[a].add(move(original));
        if(auto r=t.get(t.x); r && r->recipe!=six::GIVEN) {
            Dag one; leaf(t,one,t.x); choices[a].add(move(one));
        }
        independent(t,choices[a],width);
    }
    vector<Dag> direct_patches;
    for(int a=0;a<q.n;++a) {
        for(int b=a+1;b<q.n;++b) {
            joint_quotient_inject(t, q.goal[a], q.goal[b], q.freed, choices[a], choices[b], direct_patches);
            joint_product_inject(t, q.goal[a], q.goal[b], q.freed, choices[a], choices[b], direct_patches);
        }
    }
    for(int a=0;a<q.n;++a) {
        t.x=q.goal[a];
        for(int b=0;b<q.n;++b) if(a!=b) {
            affine_bridge(t, q.goal[b], choices[b], choices[a], q.freed);
            bridge(t,choices[b],choices[a]);
        }
        choices[a].trim(q.n==2?36:18);
    }
    // Enumerate all combinations in the bounded lists and score by exact
    // union. Keep distinct sets, then run full dependency pruning and pack.
    vector<Dag> frontier(1);
    for(int a=0;a<q.n;++a) {
        vector<Dag> next;
        set<vector<u64>> seen;
        for(auto& prefix:frontier) for(auto& x:choices[a].ds) {
            Dag patch=prefix;
            for(auto& e:x) emit(patch,e);
            if(int(patch.size())>q.freed || !seen.insert(values(patch)).second) continue;
            next.push_back(move(patch));
        }
        frontier=move(next);
        if(frontier.empty()) return {};
    }
    if(q.n==2 && !direct_patches.empty()) {
        for(auto& dp:direct_patches) if(int(dp.size())<=q.freed) frontier.push_back(move(dp));
    }
    stable_sort(frontier.begin(),frontier.end(),[](auto& a,auto& b){return a.size()<b.size();});
    vector<Dag> ans;
    for(auto& patch:frontier) {
        Dag candidate=kept;
        candidate.insert(candidate.end(),patch.begin(),patch.end());
        candidate=prune_recipes(p,candidate);
        if(candidate.empty() || candidate.size()>d.size()) continue;
        ans.push_back(move(candidate));
        if(ans.size()>=12) break;
    }
    return ans;
}
inline int setting(const char* name,int def,int hi) {
    auto s=getenv(name); return s?clamp(atoi(s),0,hi):def;
}
}
