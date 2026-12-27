#pragma once
#include "window_motif_table.hpp"
#include <map>
#include <set>

// An instruction can be dropped iff every final target using it is
// being rebuilt. More than three distinct owners is a permanent barrier.
namespace tumbleweed::shared {
using Key=array<u64,3>;
struct Owners {
    Key id{};
    int n=0;
    void add(u64 x) {
        if(n>3) return;
        for(int i=0;i<n;++i) if(id[i]==x) return;
        if(n==3) { ++n; return; }
        int j=n++;
        while(j && id[j-1]>x) { id[j]=id[j-1]; --j; }
        id[j]=x;
    }
    void absorb(const Owners& x) {
        if(x.n>3) n=4;
        else for(int i=0;i<x.n;++i) add(x.id[i]);
    }
    bool inside(const Key& group) const {
        if(n>3 || !n) return false;
        for(int i=0;i<n;++i)
            if(find(group.begin(),group.end(),id[i])==group.end()) return false;
        return true;
    }
};
struct Group {
    Key goal{};
    array<int,3> cost{};
    int n=0,freed=0,extra=0,score=0;
};
struct Plan {
    vector<Owners> uses;
    vector<Group> pairs,triples;
    Plan(const Puzzle& p,const Dag& d) {
        if(p.needed_targets.size()<2 || d.empty()) return;
        DagGraph g;
        if(!build_dag_graph(p,d,g)) return;
        vector<Owners> tag(g.n_nodes);
        map<Key,int> freq;
        map<u64,int> roots;
        for(int i=g.n_nodes-1;i>=g.n_starts;--i) {
            if(g.is_target[i]) { tag[i].add(g.val[i]); roots[g.val[i]]=i; }
            if(tag[i].n<=3 && tag[i].n) ++freq[tag[i].id];
            tag[g.left_id[i]].absorb(tag[i]);
            if(g.left_id[i]!=g.right_id[i]) tag[g.right_id[i]].absorb(tag[i]);
        }
        uses.assign(tag.begin()+g.n_starts,tag.end());
        auto count=[&](Key k) {
            auto it=freq.find(k); return it==freq.end()?0:it->second;
        };
        vector<pair<int,u64>> top;
        for(auto [v,i]:roots) if(tag[i].n==1) top.emplace_back(count({v,0,0}),v);
        sort(top.rbegin(),top.rend());
        if(top.size()>14) top.resize(14);
        set<Key> groups;
        for(auto [k,_]:freq) if(k[1]) {
            groups.insert(k);
            if(!k[2]) for(int i=0;i<min(4,int(top.size()));++i) {
                u64 c=top[i].second;
                if(c!=k[0] && c!=k[1]) {
                    Key t{k[0],k[1],c}; sort(t.begin(),t.end()); groups.insert(t);
                }
            }
        }
        for(int i=0;i<int(top.size());++i) for(int j=0;j<i;++j) {
            u64 a=top[i].second,b=top[j].second;
            groups.insert({min(a,b),max(a,b),0});
            if(i<7) for(int k=0;k<j;++k) {
                Key t{a,b,top[k].second}; sort(t.begin(),t.end()); groups.insert(t);
            }
        }
        // V4: Also add numerically closest target pairs (sorted by value) so dense
        // same-digit puzzles (e.g. GroupB) expose shared-difference & shared-quotient anchors.
        vector<u64> sorted_roots;
        sorted_roots.reserve(roots.size());
        for(auto [v,i]:roots) if(tag[i].n==1) sorted_roots.push_back(v);
        for(size_t i=0;i<sorted_roots.size();++i) {
            if(i+1<sorted_roots.size()) groups.insert({sorted_roots[i],sorted_roots[i+1],0});
            if(i+2<sorted_roots.size()) groups.insert({sorted_roots[i],sorted_roots[i+2],0});
        }
        for(auto k:groups) {
            Group q; q.goal=k; q.n=k[2]?3:2;
            bool valid=true;
            int singles=0;
            for(int a=0;a<q.n;++a) {
                auto it=roots.find(k[a]);
                if(it==roots.end() || !tag[it->second].inside(k)) { valid=false;break; }
                q.cost[a]=count({k[a],0,0});
                singles+=q.cost[a];
            }
            if(!valid) continue;
            for(int a=0;a<q.n;++a) for(int b=0;b<a;++b)
                q.extra+=count({k[b],k[a],0});
            if(q.n==3) q.extra+=count(k);
            q.freed=singles+q.extra;
            if(q.freed<=q.n) continue;
            for(int a=0;a<q.n;++a) {
                q.cost[a]+=q.n==3 ? count(k):0;
                for(int b=0;b<q.n;++b) if(a!=b)
                    q.cost[a]+=count({min(k[a],k[b]),max(k[a],k[b]),0});
            }
            // Reward shared work and short reachable rewrites, with
            // pairs of similar magnitude as a deterministic tie-break.
            int gap=int(bit_width(k[q.n-1]))-int(bit_width(k[0]));
            int prox=0;
            if(q.n==2 && k[1]>k[0]) {
                int saved_bits=int(bit_width(k[1]))-int(bit_width(k[1]-k[0]));
                if(saved_bits>=3) prox=min(saved_bits*4,24);
            }
            q.score=48*min(q.extra,6)+12*min(q.freed,6*q.n)+prox-gap;
            (q.n==2 ? pairs:triples).push_back(q);
        }
        for(auto v:{&pairs,&triples}) sort(v->begin(),v->end(),[](auto& a,auto& b){
            return a.score!=b.score ? a.score>b.score : a.goal<b.goal;
        });
    }
    Dag keep(const Dag& d,const Group& q) const {
        Dag kept;
        for(size_t j=0;j<d.size();++j) if(!uses[j].inside(q.goal)) kept.push_back(d[j]);
        return kept;
    }
};
// Given a helper in a different target's expression, solve the other
// operand exactly. Both orientations of - and / are necessary here.
template<class F> inline void inverse(u64 x,u64 h,u64 lim,F f) {
    if(h<x) f(x-h,Recipe{OP_ADD,h,x-h,x});
    if(h>x) f(h-x,Recipe{OP_SUB,h,h-x,x});
    if(x<=lim-h) f(x+h,Recipe{OP_SUB,x+h,h,x});
    if(h>1 && x%h==0) f(x/h,Recipe{OP_MUL,h,x/h,x});
    if(h>1 && h<=lim/x) f(x*h,Recipe{OP_DIV,x*h,h,x});
    if(h>x && h%x==0) f(h/x,Recipe{OP_DIV,h,h/x,x});
}
}
