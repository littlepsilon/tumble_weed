#pragma once
#include "solver_types.hpp"
#include "factor_decomposition.hpp"
#include <queue>
#include <tuple>

// Value-based, bounded search. A cut never exposes its root or descendants as inputs.
// Host and CUDA use the same positive-integer predicates and exact slot keys.
#ifdef __CUDACC__
#define ELF_HD __host__ __device__
#else
#define ELF_HD
#endif
namespace tumbleweed::six {
struct Slot { u64 key; unsigned recipe; };
constexpr unsigned GIVEN = 0xffffffffu;
ELF_HD inline unsigned bucket(u64 x, unsigned mask) {
    x *= 0x9e3779b97f4a7c15ULL;
    return unsigned(x ^ (x >> 32)) & mask;
}
ELF_HD inline const Slot* probe(const Slot* tab, unsigned mask, u64 v) {
    unsigned i=bucket(v,mask);
    while(tab[i].key) {
        if(tab[i].key==v) return tab+i;
        i=(i+1)&mask;
    }
    return nullptr;
}
struct Tail { u64 a,b; uint8_t op; };
// R = C+D, D-C, C*D, or D/C. Also used for the GPU residual join.
ELF_HD inline Tail match(const Slot* tab, unsigned mask, u64 limit, u64 r, u64 c) {
    if(c<=r/2 && probe(tab,mask,r-c)) return {c,r-c,OP_ADD};
    if(c<=limit-r && probe(tab,mask,r+c)) return {r+c,c,OP_SUB};
    if(c>=2 && c<=r/c && r%c==0 && probe(tab,mask,r/c)) return {c,r/c,OP_MUL};
    if(c>=2 && c<=limit/r && probe(tab,mask,c*r)) return {c*r,c,OP_DIV};
    return {};
}
struct Product {
    u64 r,a,b,k,z;
    uint8_t mode; // z = b, b+k, b-k, k-b
    bool operator<(const Product& h) const {
        return tie(r,a,z,b,k,mode)<tie(h.r,h.a,h.z,h.b,h.k,h.mode);
    }
};
struct WindowRow { u64 hits; unsigned first; };
// One row per smaller factor. The low 48 bits describe up to 24 positions
// on each side of ceil(x/a). No floating point and no shared hit counter.
ELF_HD inline WindowRow window_row(const Slot* table,unsigned mask,const u64* sorted,
                                    unsigned n,unsigned i,u64 x,u64 limit,unsigned width) {
    u64 a=sorted[i];
    if(a<2 || a>limit/a || !width || width>24) return {};
    u64 pivot=x/a+(x%a!=0);
    if(pivot<a) pivot=a;
    unsigned lo=i,hi=n;
    while(lo<hi) {
        unsigned mid=(lo+hi)/2;
        if(sorted[mid]<pivot) lo=mid+1;
        else hi=mid;
    }
    unsigned first=lo-i>width?lo-width:i;
    unsigned end=lo+width<n?lo+width:n;
    u64 hits=0;
    for(unsigned j=first;j<end;++j) {
        if(sorted[j]>limit/a) break;
        u64 prod=a*sorted[j],r=prod>x?prod-x:x-prod;
        if(!r || probe(table,mask,r)) hits|=u64(1)<<(j-first);
    }
    return {hits,first};
}

// Exact 64-bit integer floor square root (exact integer arithmetic above 2^53).
ELF_HD inline u64 isqrt64(u64 x) {
    if (x < 2) return x;
    u64 r = 0;
    u64 bit = u64(1) << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

// V6: Exact 64-bit integer floor cube root (exact integer arithmetic up to 2^64-1).
ELF_HD inline u64 icbrt64(u64 x) {
    if (x < 2) return x;
    u64 lo = 1, hi = 2642245ULL; // floor((2^64 - 1)^(1/3))
    if (x < hi) hi = x;
    while (lo < hi) {
        u64 mid = lo + ((hi - lo + 1) >> 1);
        u64 sq = mid * mid;
        if (sq <= x / mid) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

struct JointQuotHit {
    u64 a, b, q, r1, r2;
};

struct JointProdHit {
    u64 a, b, p, r1, r2;
};

// V6 Host+Device Simultaneous Shared-Product Row Kernel:
// Given factor a = sorted[i], searches b >= a in sorted[] near the midpoint
// pivot (x1 + x2) / (2*a) (and x1/a, x2/a when far apart) to find a SINGLE
// shared product P = a * b (not necessarily in F0 U F1!) such that BOTH
// r1 = |P - x1| and r2 = |P - x2| are 0 or in F0 U F1.
ELF_HD inline int shared_product_row(
    const Slot* table, unsigned mask, const u64* sorted, unsigned n,
    unsigned i, u64 x1, u64 x2, u64 limit, unsigned b_window,
    JointProdHit* out, int max_out
) {
    u64 a = sorted[i];
    if (a < 2 || a > limit / a || max_out <= 0 || !b_window) return 0;
    u64 mid_x = (x1 >> 1) + (x2 >> 1) + ((x1 & x2) & 1ULL);
    u64 piv = mid_x / a + (mid_x % a != 0);
    if (piv < a) piv = a;
    unsigned lo = i, hi = n;
    while (lo < hi) {
        unsigned mid = (lo + hi) >> 1;
        if (sorted[mid] < piv) lo = mid + 1;
        else hi = mid;
    }
    unsigned first = (lo - i > b_window) ? (lo - b_window) : i;
    unsigned end = (lo + b_window < n) ? (lo + b_window) : n;
    int cnt = 0;
    for (unsigned j = first; j < end && cnt < max_out; ++j) {
        u64 b = sorted[j];
        if (b > limit / a) break;
        u64 p = a * b;
        u64 r1 = p > x1 ? p - x1 : x1 - p;
        if (r1 && !probe(table, mask, r1)) continue;
        u64 r2 = p > x2 ? p - x2 : x2 - p;
        if (r2 && !probe(table, mask, r2)) continue;
        out[cnt++] = {a, b, p, r1, r2};
    }
    return cnt;
}

// V4 Host+Device Simultaneous Shared-Quotient Row Kernel:
// Given factor a = sorted[i], test Q in {floor(x1/a), ceil(x1/a)}.
// If Q in F0 U F1 and r1 = |x1 - a*Q| is 0 or in F0 U F1, binary-search
// sorted[] for b ~= x2 / Q within +/-b_window and emit hits where
// r2 = |x2 - b*Q| is 0 or in F0 U F1.
ELF_HD inline int shared_quotient_row(
    const Slot* table, unsigned mask, const u64* sorted, unsigned n,
    unsigned i, u64 x1, u64 x2, u64 limit, unsigned b_window,
    JointQuotHit* out, int max_out
) {
    u64 a = sorted[i];
    if (a < 2 || a > x1 || max_out <= 0) return 0;
    int cnt = 0;
    u64 q0 = x1 / a;
    u64 qs[2] = {q0, (x1 % a) ? (q0 + 1) : 0};
    for (int qi = 0; qi < 2 && cnt < max_out; ++qi) {
        u64 q = qs[qi];
        if (q < 2 || q > limit / a) continue;
        if (!probe(table, mask, q)) continue;
        u64 p1 = a * q;
        u64 r1 = p1 > x1 ? p1 - x1 : x1 - p1;
        if (r1 && !probe(table, mask, r1)) continue;
        u64 b_piv = x2 / q + (x2 % q != 0);
        unsigned lo = 0, hi = n;
        while (lo < hi) {
            unsigned mid = (lo + hi) >> 1;
            if (sorted[mid] < b_piv) lo = mid + 1;
            else hi = mid;
        }
        unsigned first = lo > b_window ? lo - b_window : 0;
        unsigned end = lo + b_window < n ? lo + b_window : n;
        for (unsigned j = first; j < end && cnt < max_out; ++j) {
            u64 b = sorted[j];
            if (b < 2 || b > limit / q) continue;
            u64 p2 = b * q;
            u64 r2 = p2 > x2 ? p2 - x2 : x2 - p2;
            if (!r2 || probe(table, mask, r2)) {
                out[cnt++] = {a, b, q, r1, r2};
            }
        }
    }
    return cnt;
}

struct Table {
    vector<u64> base,s;
    vector<FastDiv64> base_fdiv;
    vector<Slot> tab;
    unsigned mask;
    u64 limit,x;
    const Slot* get(u64 v) const {return probe(tab.data(),mask,v);}
    void insert(u64 v, unsigned recipe) {
        if(!v || v==x || v>limit) return;
        unsigned j=bucket(v,mask);
        while(tab[j].key) {
            if(tab[j].key==v) return;
            j=(j+1)&mask;
        }
        tab[j]={v,recipe};
        s.push_back(v);
    }
    Table(vector<u64> k,u64 target,u64 lim):base(move(k)),limit(lim),x(target) {
        const unsigned n=(unsigned)base.size();
        if(!n || n>512 || !x || x>limit) throw invalid_argument("six table bounds");
        unsigned cap=64;
        while(cap < 4*n*n+8*n) cap*=2;
        mask=cap-1; tab.resize(cap); s.reserve(2*n*n+n);
        base_fdiv.resize(n);
        for(unsigned i=0;i<n;++i) {
            base_fdiv[i] = FastDiv64::make(base[i]);
            insert(base[i],GIVEN);
        }
        for(unsigned i=0;i<n;++i) for(unsigned j=0;j<=i;++j) {
            unsigned a=i,b=j;
            if(base[a]<base[b]) swap(a,b);
            u64 u=base[a],v=base[b];
            unsigned ab=(a<<10)|b;
            if(u<=limit-v) insert(u+v,ab | (OP_ADD<<20));
            if(u>v) insert(u-v,ab | (OP_SUB<<20));
            if((u128)u*v<=limit) insert(u*v,ab | (OP_MUL<<20));
            u64 q;
            if(base_fdiv[b].divides(u,q)) insert(q,ab | (OP_DIV<<20));
        }
        radix_sort_u64(s);
    }
    // Keep separate queues for each shift. Use integer pivots even above 2^53.
    vector<Product> products(u64 k,int top) const {
        priority_queue<Product> q;
        if(top<=0) return {};
        for(u64 a:s) {
            if(a<2) continue;
            u64 y=x/a;
            if((!k && a>y+1) || !y) break;
            auto near_b=[&](u64 pivot,uint8_t mode) {
                if(!pivot || pivot>limit) return;
                auto it=lower_bound(s.begin(),s.end(),pivot);
                auto add=[&](u64 b){
                    u64 z=b;
                    if(mode==1) {if(b>limit-k) return; z=b+k;}
                    if(mode==2) {if(b<=k) return; z=b-k;}
                    if(mode==3) {if(b>=k) return; z=k-b;}
                    if(z<2 || z>limit/a || (!k && a>z)) return;
                    u64 p=a*z, r=p>x?p-x:x-p;
                    if(r==x) return;
                    Product h{r,a,b,k,z,mode};
                    if((int)q.size()==top) {
                        if(!(h<q.top())) return;
                        q.pop();
                    }
                    q.push(h);
                };
                if(it!=s.end()) add(*it);
                if(it!=s.begin()) add(*prev(it));
            };
            u64 cy=y+(x%a!=0);
            if(!k) near_b(cy,0);
            else {
                if(cy>k) near_b(cy-k,1);
                if(cy<=limit-k) near_b(cy+k,2);
                if(k>y) near_b(k-y,3);
            }
        }
        vector<Product> ans;
        while(!q.empty()) {ans.push_back(q.top());q.pop();}
        reverse(ans.begin(),ans.end());
        return ans;
    }
    // Explore each factor locally before truncating by numeric distance.
    // Keep only exact products or corrections already in K or one op from K.
    vector<Product> window(int width,int cap,const WindowRow* device=nullptr) const {
        if(width<=0 || width>24 || cap<=0) return {};
        using Hit=pair<int,Product>;
        priority_queue<Hit> heap;
        for(unsigned i=0;i<s.size();++i) {
            u64 a=s[i];
            if(a<2) continue;
            if(a>limit/a) break;
            WindowRow row=device?device[i]:window_row(tab.data(),mask,s.data(),unsigned(s.size()),i,x,limit,width);
            while(row.hits) {
                unsigned offset=unsigned(countr_zero(row.hits));
                row.hits&=row.hits-1;
                if(size_t(row.first)+offset>=s.size()) throw runtime_error("window index");
                u64 b=s[row.first+offset];
                if(b<a || b>limit/a) throw runtime_error("window factor");
                u64 prod=a*b,r=prod>x?prod-x:x-prod;
                const Slot* diff=r?get(r):nullptr;
                if(r && !diff) throw runtime_error("window residual");
                int cost=1+(get(a)->recipe!=GIVEN)+(a!=b && get(b)->recipe!=GIVEN)
                         +(r!=0)+(diff && diff->recipe!=GIVEN && r!=a && r!=b);
                Hit h{cost,Product{r,a,b,0,b,0}};
                if(int(heap.size())==cap) {
                    if(!(h<heap.top())) continue;
                    heap.pop();
                }
                heap.push(h);
            }
        }
        vector<Product> hits;
        while(!heap.empty()) { hits.push_back(heap.top().second); heap.pop(); }
        reverse(hits.begin(),hits.end());
        return hits;
    }
    // One factor in K. Unlike a symmetric scan, both operand orders matter.
    Tail cheap(u64 r) const {
        if (!r) return {};
        const u64 lim_div_r = limit / r;
        const FastDiv64 r_fdiv = FastDiv64::make(r);
        const size_t nb = base.size();
        for(size_t i = 0; i < nb; ++i) {
            u64 c = base[i];
            if(c<r && get(r-c)) return {c,r-c,OP_ADD};
            if(c>r && get(c-r)) return {c,c-r,OP_SUB};
            if(c<=limit-r && get(c+r)) return {c+r,c,OP_SUB};
            u64 q;
            if(c>1 && base_fdiv[i].divides(r,q) && get(q)) return {c,q,OP_MUL};
            if(c>1 && c<=lim_div_r && get(c*r)) return {c*r,c,OP_DIV};
            if(c>r && r_fdiv.divides(c,q) && get(q)) return {c,q,OP_DIV};
        }
        return {};
    }
    Dag decode(const Product& h,Tail t) const {
        Dag d;
        auto put=[&](uint8_t op,u64 a,u64 b,u64 v) {
            if(!a || !b || !v || eval_op(op,a,b,limit)!=v) return false;
            auto sl=get(v);
            if(sl && sl->recipe==GIVEN) return true;
            for(auto& e:d) if(e.out==v) return true;
            d.push_back({op,a,b,v});
            return true;
        };
        auto emit=[&](u64 v){
            auto sl=get(v); if(!sl) return false;
            unsigned rec=sl->recipe;
            return rec==GIVEN || put(uint8_t(rec>>20),base[(rec>>10)&1023],base[rec&1023],v);
        };
        if(!emit(h.a) || !emit(h.b)) return {};
        if(h.mode && !put(h.mode==1?OP_ADD:OP_SUB,h.mode==3?h.k:h.b,h.mode==3?h.b:h.k,h.z)) return {};
        u64 p=h.a*h.z;
        if(!put(OP_MUL,h.a,h.z,p)) return {};
        if(h.r) {
            if(t.a) {
                if(!emit(t.a) || !emit(t.b) || !put(t.op,t.a,t.b,h.r)) return {};
            } else if(!emit(h.r)) return {};
            if(!put(p>x?OP_SUB:OP_ADD,p,h.r,x)) return {};
        }
        return d;
    }

    // V4: Collect small base multipliers d in K (2 <= d <= 64, d*x <= limit)
    // for Exact Division-Lift: x = (a*b +/- r) / d.
    vector<u64> div_scales(int max_scales = 8) const {
        vector<u64> ds;
        if (max_scales <= 0 || !x) return ds;
        for (u64 v : base) {
            if (v >= 2 && v <= 64 && v <= limit / x) ds.push_back(v);
        }
        sort(ds.begin(), ds.end());
        ds.erase(unique(ds.begin(), ds.end()), ds.end());
        if ((int)ds.size() > max_scales) ds.resize(max_scales);
        return ds;
    }

    // V4: Decode exact division-lift x = (a*b +/- r) / div_scale.
    Dag decode_scaled(const Product& h, u64 div_scale) const {
        if (div_scale <= 1) return decode(h, {});
        if (div_scale > limit / x) return {};
        u64 dx = x * div_scale;
        Dag d;
        auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
            if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
            auto sl = get(v);
            if (sl && sl->recipe == GIVEN) return true;
            for (auto& e : d) if (e.out == v) return true;
            d.push_back({op, a, b, v});
            return true;
        };
        auto emit = [&](u64 v) {
            auto sl = get(v); if (!sl) return false;
            unsigned rec = sl->recipe;
            return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
        };
        if (!emit(h.a) || !emit(h.b) || !emit(div_scale)) return {};
        u64 p = h.a * h.b;
        if (!put(OP_MUL, h.a, h.b, p)) return {};
        if (h.r) {
            if (!emit(h.r)) return {};
            if (!put(p > dx ? OP_SUB : OP_ADD, p, h.r, dx)) return {};
        } else if (p != dx) {
            return {};
        }
        if (!put(OP_DIV, dx, div_scale, x)) return {};
        return d;
    }

    // V4: Decode exact division-lift window hits over scales d in K.
    vector<pair<u64, Product>> div_lift_from_rows(
        int width, int cap, const vector<u64>& scales, const WindowRow* device_rows = nullptr
    ) const {
        if (width <= 0 || width > 24 || cap <= 0 || scales.empty()) return {};
        using ScaledHit = pair<int, pair<u64, Product>>;
        priority_queue<ScaledHit> heap;
        const size_t n = s.size();
        for (size_t si = 0; si < scales.size(); ++si) {
            u64 d = scales[si];
            if (d < 2 || d > limit / x) continue;
            u64 dx = x * d;
            for (unsigned i = 0; i < n; ++i) {
                u64 a = s[i];
                if (a < 2) continue;
                if (a > limit / a) break;
                WindowRow row = device_rows
                    ? device_rows[si * n + i]
                    : window_row(tab.data(), mask, s.data(), unsigned(n), i, dx, limit, width);
                while (row.hits) {
                    unsigned offset = unsigned(countr_zero(row.hits));
                    row.hits &= row.hits - 1;
                    if (size_t(row.first) + offset >= n) continue;
                    u64 b = s[row.first + offset];
                    if (b < a || b > limit / a) continue;
                    u64 prod = a * b, r = prod > dx ? prod - dx : dx - prod;
                    const Slot* diff = r ? get(r) : nullptr;
                    if (r && !diff) continue;
                    int cost = 2 + (get(a)->recipe != GIVEN) + (a != b && get(b)->recipe != GIVEN)
                             + (r != 0) + (diff && diff->recipe != GIVEN && r != a && r != b);
                    ScaledHit h{cost, {d, Product{r, a, b, 0, b, 0}}};
                    if (int(heap.size()) == cap) {
                        if (!(h < heap.top())) continue;
                        heap.pop();
                    }
                    heap.push(h);
                }
            }
        }
        vector<pair<u64, Product>> hits;
        while (!heap.empty()) { hits.push_back(heap.top().second); heap.pop(); }
        reverse(hits.begin(), hits.end());
        return hits;
    }

    // V4: Near-Square Synthesis: x = s^2 +/- r where s in {floor(sqrt(x)), ceil(sqrt(x))}
    // is in F0 U F1 U (F0 op F1), and r = |x - s^2| is 0 or in F0 U F1 U (F0 op F1).
    vector<Dag> near_squares() const {
        vector<Dag> out;
        if (x < 4) return out;
        u64 s0 = isqrt64(x);
        u64 cands[2] = {s0, s0 + 1};
        for (u64 sv : cands) {
            if (sv < 2 || sv > limit / sv) continue;
            u64 sq = sv * sv;
            if (sq > limit) continue;
            Tail s_tail{};
            const Slot* s_sl = get(sv);
            if (!s_sl) {
                s_tail = cheap(sv);
                if (!s_tail.a) continue;
            }
            u64 r = sq > x ? sq - x : x - sq;
            Tail r_tail{};
            const Slot* r_sl = r ? get(r) : nullptr;
            if (r && !r_sl) {
                r_tail = cheap(r);
                if (!r_tail.a) continue;
            }
            Dag d;
            auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                auto sl = get(v);
                if (sl && sl->recipe == GIVEN) return true;
                for (auto& e : d) if (e.out == v) return true;
                d.push_back({op, a, b, v});
                return true;
            };
            auto emit = [&](u64 v) {
                auto sl = get(v); if (!sl) return false;
                unsigned rec = sl->recipe;
                return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
            };
            bool ok = true;
            if (s_sl) ok = emit(sv);
            else ok = emit(s_tail.a) && emit(s_tail.b) && put(s_tail.op, s_tail.a, s_tail.b, sv);
            if (!ok || !put(OP_MUL, sv, sv, sq)) continue;
            if (r) {
                if (r_sl) ok = emit(r);
                else ok = emit(r_tail.a) && emit(r_tail.b) && put(r_tail.op, r_tail.a, r_tail.b, r);
                if (!ok || !put(sq > x ? OP_SUB : OP_ADD, sq, r, x)) continue;
            }
            if (!d.empty()) out.push_back(move(d));
        }
        return out;
    }

    // V5: Scaled-Square Synthesis: x = k * s^2 +/- r for small k in K (2..32) and s in S.
    vector<Dag> scaled_squares(int cap = 12) const {
        vector<Dag> out;
        if (x < 8 || s.empty() || cap <= 0) return out;
        auto make_patch = [&](u64 k, u64 sv, u64 ks2, u64 r, const Slot* r_sl, const Tail& r_tail) -> Dag {
            Dag d;
            auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                auto sl = get(v);
                if (sl && sl->recipe == GIVEN) return true;
                for (auto& e : d) if (e.out == v) return true;
                d.push_back({op, a, b, v});
                return true;
            };
            auto emit = [&](u64 v) {
                auto sl = get(v); if (!sl) return false;
                unsigned rec = sl->recipe;
                return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
            };
            u64 sq = sv * sv;
            if (!emit(sv) || !put(OP_MUL, sv, sv, sq) || !put(OP_MUL, k, sq, ks2)) return {};
            if (r) {
                bool ok = r_sl ? emit(r) : (emit(r_tail.a) && emit(r_tail.b) && put(r_tail.op, r_tail.a, r_tail.b, r));
                if (!ok || !put(ks2 > x ? OP_SUB : OP_ADD, ks2, r, x)) return {};
            }
            return d;
        };
        for (u64 k : base) {
            if (k < 2 || k > 32 || (int)out.size() >= cap) continue;
            u64 qk = x / k;
            if (qk < 4) continue;
            u64 s0 = isqrt64(qk);
            auto it = lower_bound(s.begin(), s.end(), s0);
            size_t pos = size_t(it - s.begin());
            size_t lo = pos > 2 ? pos - 2 : 0;
            size_t hi = min(s.size(), pos + 3);
            for (size_t idx = lo; idx < hi && (int)out.size() < cap; ++idx) {
                u64 sv = s[idx];
                if (sv < 2 || sv > limit / sv) continue;
                u64 sq = sv * sv;
                if (sq > limit / k) continue;
                u64 ks2 = k * sq;
                u64 r = ks2 > x ? ks2 - x : x - ks2;
                const Slot* r_sl = r ? get(r) : nullptr;
                Tail r_tail{};
                if (r && !r_sl) {
                    r_tail = cheap(r);
                    if (!r_tail.a) continue;
                }
                Dag d = make_patch(k, sv, ks2, r, r_sl, r_tail);
                if (!d.empty()) out.push_back(move(d));
            }
        }
        return out;
    }

    // V5: Exact 2-Stage Horner Synthesis: x = d * q +/- e (or e - d * q)
    // where d in K (2..128), e in {0} U K, and q in S = F0 U F1 (FastDiv64).
    vector<Dag> horner2_exact(int cap = 12) const {
        vector<Dag> out;
        if (x < 4 || cap <= 0) return out;
        auto emit_horner = [&](u64 d, u64 q, u64 e, int mode) -> Dag {
            // mode 0: d*q, 1: d*q + e, 2: d*q - e, 3: e - d*q
            Dag dag;
            auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                auto sl = get(v);
                if (sl && sl->recipe == GIVEN) return true;
                for (auto& r : dag) if (r.out == v) return true;
                dag.push_back({op, a, b, v});
                return true;
            };
            auto emit = [&](u64 v) {
                auto sl = get(v); if (!sl) return false;
                unsigned rec = sl->recipe;
                return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
            };
            if (!emit(q)) return {};
            if (q > limit / d) return {};
            u64 p = d * q;
            if (!put(OP_MUL, d, q, p)) return {};
            if (mode == 1) { if (!put(OP_ADD, p, e, x)) return {}; }
            else if (mode == 2) { if (!put(OP_SUB, p, e, x)) return {}; }
            else if (mode == 3) { if (!put(OP_SUB, e, p, x)) return {}; }
            return dag;
        };
        for (u64 d : base) {
            if (d < 2 || d > 128 || (int)out.size() >= cap) continue;
            FastDiv64 fd = FastDiv64::make(d);
            u64 q = 0;
            if (fd.divides(x, q) && q >= 2 && get(q)) {
                Dag dag = emit_horner(d, q, 0, 0);
                if (!dag.empty()) out.push_back(move(dag));
            }
            for (u64 e : base) {
                if ((int)out.size() >= cap) break;
                if (x > e && fd.divides(x - e, q) && q >= 2 && get(q)) {
                    Dag dag = emit_horner(d, q, e, 1);
                    if (!dag.empty()) out.push_back(move(dag));
                }
                if (e <= limit - x && fd.divides(x + e, q) && q >= 2 && get(q)) {
                    Dag dag = emit_horner(d, q, e, 2);
                    if (!dag.empty()) out.push_back(move(dag));
                }
                if (e > x && fd.divides(e - x, q) && q >= 2 && get(q)) {
                    Dag dag = emit_horner(d, q, e, 3);
                    if (!dag.empty()) out.push_back(move(dag));
                }
            }
        }
        return out;
    }

    // V6: Exact 64-bit Near-Cube Synthesis: x = s^3 +/- r (3-4 ops for ~50-bit targets!)
    vector<Dag> near_cubes(int cap = 10) const {
        vector<Dag> out;
        if (x < 8 || cap <= 0) return out;
        u64 s0 = icbrt64(x);
        auto it = lower_bound(s.begin(), s.end(), s0);
        size_t pos = size_t(it - s.begin());
        size_t lo = pos > 3 ? pos - 3 : 0;
        size_t hi = min(s.size(), pos + 4);
        for (size_t idx = lo; idx < hi && (int)out.size() < cap; ++idx) {
            u64 sv = s[idx];
            if (sv < 2 || sv > 2642245ULL || sv > limit / sv) continue;
            u64 sq = sv * sv;
            if (sq > limit / sv) continue;
            u64 cb = sq * sv;
            u64 r = cb > x ? cb - x : x - cb;
            const Slot* r_sl = r ? get(r) : nullptr;
            Tail r_tail{};
            if (r && !r_sl) {
                r_tail = cheap(r);
                if (!r_tail.a) continue;
            }
            Dag d;
            auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                auto sl = get(v);
                if (sl && sl->recipe == GIVEN) return true;
                for (auto& e : d) if (e.out == v) return true;
                d.push_back({op, a, b, v});
                return true;
            };
            auto emit = [&](u64 v) {
                auto sl = get(v); if (!sl) return false;
                unsigned rec = sl->recipe;
                return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
            };
            if (!emit(sv) || !put(OP_MUL, sv, sv, sq) || !put(OP_MUL, sq, sv, cb)) continue;
            if (r) {
                bool ok = r_sl ? emit(r) : (emit(r_tail.a) && emit(r_tail.b) && put(r_tail.op, r_tail.a, r_tail.b, r));
                if (!ok || !put(cb > x ? OP_SUB : OP_ADD, cb, r, x)) continue;
            }
            if (!d.empty()) out.push_back(move(d));
        }
        return out;
    }

    // V6: Shifted-Square Synthesis: x = s * (s +/- k) +/- r for s in S near isqrt64(x), k in K (1..64).
    vector<Dag> shifted_squares(int cap = 10) const {
        vector<Dag> out;
        if (x < 9 || cap <= 0) return out;
        u64 s0 = isqrt64(x);
        auto it = lower_bound(s.begin(), s.end(), s0);
        size_t pos = size_t(it - s.begin());
        size_t lo = pos > 2 ? pos - 2 : 0;
        size_t hi = min(s.size(), pos + 3);
        for (size_t idx = lo; idx < hi && (int)out.size() < cap; ++idx) {
            u64 sv = s[idx];
            if (sv < 3) continue;
            for (u64 k : base) {
                if (k < 1 || k > 64 || (int)out.size() >= cap) continue;
                for (int sign = 0; sign < 2 && (int)out.size() < cap; ++sign) {
                    u64 sv2 = 0;
                    uint8_t sop = OP_ADD;
                    if (sign == 0) {
                        if (sv > limit - k) continue;
                        sv2 = sv + k; sop = OP_ADD;
                    } else {
                        if (sv <= k + 1) continue;
                        sv2 = sv - k; sop = OP_SUB;
                    }
                    if (sv > limit / sv2) continue;
                    u64 prod = sv * sv2;
                    u64 r = prod > x ? prod - x : x - prod;
                    const Slot* r_sl = r ? get(r) : nullptr;
                    if (r && !r_sl) continue;
                    Dag d;
                    auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                        if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                        auto sl = get(v);
                        if (sl && sl->recipe == GIVEN) return true;
                        for (auto& e : d) if (e.out == v) return true;
                        d.push_back({op, a, b, v});
                        return true;
                    };
                    auto emit = [&](u64 v) {
                        auto sl = get(v); if (!sl) return false;
                        unsigned rec = sl->recipe;
                        return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
                    };
                    if (!emit(sv)) continue;
                    if (!get(sv2)) {
                        if (!put(sop, sv, k, sv2)) continue;
                    } else if (!emit(sv2)) continue;
                    if (!put(OP_MUL, sv, sv2, prod)) continue;
                    if (r) {
                        if (!emit(r) || !put(prod > x ? OP_SUB : OP_ADD, prod, r, x)) continue;
                    }
                    if (!d.empty()) out.push_back(move(d));
                }
            }
        }
        return out;
    }

    // V9: Exact 64-Bit Brent Pollard-Rho Factor-Pair & Shifted-Factor Rebuilds:
    // Finds exact x = d1 * d2 and x = (d1 * d2) +/- c (c in base) where d1, d2 in F0 U F1
    // (or d2 reachable via cheap(d2)) without window-width truncation
    vector<Dag> exact_factor_rebuilds(int max_shifts = 8, int max_out = 14) const {
        vector<Dag> out;
        if (x < 4 || max_out <= 0) return out;

        auto emit_factor_hit = [&](u64 d1, u64 d2, u64 prod, u64 shift_c, bool add_c, bool rev_sub, Tail t2) {
            Dag d;
            auto put = [&](uint8_t op, u64 a, u64 b, u64 v) {
                if (!a || !b || !v || eval_op(op, a, b, limit) != v) return false;
                auto sl = get(v);
                if (sl && sl->recipe == GIVEN) return true;
                for (auto& e : d) if (e.out == v) return true;
                d.push_back({op, a, b, v});
                return true;
            };
            auto emit = [&](u64 v) {
                auto sl = get(v); if (!sl) return false;
                unsigned rec = sl->recipe;
                return rec == GIVEN || put(uint8_t(rec >> 20), base[(rec >> 10) & 1023], base[rec & 1023], v);
            };
            if (!emit(d1)) return;
            if (t2.a) {
                if (!emit(t2.a) || !emit(t2.b) || !put(t2.op, t2.a, t2.b, d2)) return;
            } else if (!emit(d2)) return;
            if (!put(OP_MUL, d1, d2, prod)) return;
            if (shift_c) {
                if (!emit(shift_c)) return;
                if (rev_sub) {
                    if (!put(OP_SUB, shift_c, prod, x)) return;
                } else {
                    if (!put(add_c ? OP_ADD : OP_SUB, prod, shift_c, x)) return;
                }
            }
            if (!d.empty()) out.push_back(move(d));
        };

        auto scan_val = [&](u64 target_v, u64 shift_c, bool add_c, bool rev_sub) {
            if (target_v < 4 || target_v > limit || (int)out.size() >= max_out) return;
            auto divs = factor64::nontrivial_divisors(target_v, 192, 3000);
            for (u64 d1 : divs) {
                if ((int)out.size() >= max_out) break;
                u64 d2 = target_v / d1;
                if (d1 > d2) break;
                if (get(d1)) {
                    if (get(d2)) {
                        emit_factor_hit(d1, d2, target_v, shift_c, add_c, rev_sub, {});
                    } else if (!shift_c) {
                        if (auto t2 = cheap(d2); t2.a) {
                            emit_factor_hit(d1, d2, target_v, 0, false, false, t2);
                        }
                    }
                } else if (!shift_c && get(d2)) {
                    if (auto t1 = cheap(d1); t1.a) {
                        emit_factor_hit(d2, d1, target_v, 0, false, false, t1);
                    }
                }
            }
        };

        // 1) Direct exact factorization of x = d1 * d2
        scan_val(x, 0, false, false);

        // 2) Shifted exact factorization: x = d1*d2 + c, d1*d2 - c, or c - d1*d2 for small/recent c in base
        vector<u64> shifts;
        shifts.reserve(base.size());
        for (u64 c : base) if (c > 0 && c != x) shifts.push_back(c);
        sort(shifts.begin(), shifts.end());
        if ((int)shifts.size() > max_shifts) {
            // Keep smallest shifts + a few largest shifts near x
            vector<u64> pick;
            int half = max(2, max_shifts / 2);
            for (int i = 0; i < half && i < (int)shifts.size(); ++i) pick.push_back(shifts[i]);
            for (int i = max(half, (int)shifts.size() - (max_shifts - half)); i < (int)shifts.size(); ++i)
                pick.push_back(shifts[i]);
            shifts.swap(pick);
        }
        for (u64 c : shifts) {
            if ((int)out.size() >= max_out) break;
            if (x > c) scan_val(x - c, c, true, false);
            if (c <= limit - x) scan_val(x + c, c, false, false);
            if (c > x) scan_val(c - x, c, false, true);
        }
        return out;
    }
};

struct Cut { u64 x; int cost; Dag kept,after; };
// Remove a root and all private ancestors. Defer consumers, including other
// targets, until after the patch. This also works when X is itself a helper.
inline vector<Cut> cuts(const Puzzle& p,const Dag& d,u64 seed,int count) {
    if(d.empty() || count<=0 || d.size()+p.starts.size()>512) return {};
    DagGraph g;
    if(!build_dag_graph(p,d,g)) return {};
    const int n=g.n_nodes, first=g.n_starts;
    // A helper with several consumers can be discarded when all those
    // consumers disappear together. Count a repeated operand just once.
    vector<int> weight(n), refs(n), left(n), stack;
    vector<unsigned char> skip(n);
    vector<pair<u64,int>> order;
    for(int i=first;i<n;++i) refs[i]=int(g.consumers[i].size());
    auto mark=[&](int root) {
        fill(skip.begin(),skip.end(),0);
        left=refs;
        stack.clear();
        stack.push_back(root);
        skip[root]=1;
        auto release=[&](int v) {
            if(v>=first && !g.is_target[v] && --left[v]==0) {
                skip[v]=1;
                stack.push_back(v);
            }
        };
        for(size_t j=0;j<stack.size();++j) {
            int u=stack[j], l=g.left_id[u], r=g.right_id[u];
            release(l);
            if(l!=r) release(r);
        }
        return int(stack.size());
    };
    for(int i=first;i<n;++i) {
        weight[i]=mark(i);
        if(weight[i]>=5) {
            u64 rank=4*min(9,weight[i])+2*g.is_target[i];
            order.push_back({(rank<<56)|(mix64(seed^g.val[i])>>8),i});
        }
    }
    sort(order.rbegin(),order.rend());
    vector<Cut> out;
    for(auto [rank,v]:order) {
        mark(v);
        Cut c{g.val[v],weight[v],{},{}};
        for(int i=first;i<n;++i) {
            if(skip[i]) continue;
            if(skip[g.left_id[i]] || skip[g.right_id[i]]) {
                skip[i]=1;
                c.after.push_back(d[i-first]);
            } else c.kept.push_back(d[i-first]);
        }
        out.push_back(move(c));
        if((int)out.size()==count) break;
    }
    return out;
}
struct HostJoin {
    vector<Product> window(const Table& t,int width,int cap,bool) const {
        return t.window(width,cap);
    }
    vector<pair<u64,Product>> window_scaled(const Table& t,int width,int cap,const vector<u64>& scales,bool) const {
        return t.div_lift_from_rows(width,cap,scales);
    }
    vector<Tail> operator()(const Table& t,const vector<u64>& rs) const {
        vector<Tail> hits(rs.size());
        for(size_t j=0;j<rs.size();++j) for(u64 c:t.s) {
            auto h=match(t.tab.data(),t.mask,t.limit,rs[j],c);
            if(h.a) {hits[j]=h; break;}
        }
        return hits;
    }
};
// Try a bounded number of unshifted 3+3 residuals and shifted 4+2 products.
// The last instruction writing X counts towards cut.cost (max 7 steps).
template<class Join>
vector<Dag> rebuild(const Puzzle& p,const Cut& cut,u64 seed,int top,int shifts,Join& join) {
    vector<u64> k=p.starts;
    for(auto& r:cut.kept) k.push_back(r.out);
    Table t(k,cut.x,p.limit);
    vector<Dag> answers;
    vector<Product> pending;
    vector<u64> rs;
    auto save=[&](const Product& h,Tail tail) {
        Dag patch=t.decode(h,tail);
        if(patch.empty() || (int)patch.size()>min(7,cut.cost)) return;
        Dag cand=cut.kept;
        cand.insert(cand.end(),patch.begin(),patch.end());
        cand.insert(cand.end(),cut.after.begin(),cut.after.end());
        cand=prune_recipes(p,cand);
        if(!cand.empty()) answers.push_back(move(cand));
    };
    int m=min(shifts,int(k.size()));
    const int offset=int(seed%k.size());
    for(int i=-1;i<m;++i) {
        u64 shift=i<0 ? 0 : k[(offset+i*(int(k.size())/m))%k.size()];
        for(auto h:t.products(shift, i<0 ? top : min(top,12))) {
            if(!h.r || t.get(h.r)) save(h,{});
            else if(auto z=t.cheap(h.r); z.a) save(h,z);
            else if(!shift && cut.cost>=5) {
                // Three operations for the tail, plus product and final combine.
                int min_cost=5+(t.get(h.a)->recipe!=GIVEN)+(h.a!=h.b && t.get(h.b)->recipe!=GIVEN);
                if(min_cost<=cut.cost) {pending.push_back(h); rs.push_back(h.r);}
            }
        }
    }
    if(!rs.empty()) {
        auto hits=join(t,rs);
        for(size_t i=0;i<rs.size();++i) if(hits[i].a) save(pending[i],hits[i]);
    }
    // Host-side in both walk.hpp and gpu_joint_mitm.cu. Preserve the
    // original queues and join budget, and do not export duplicates.
    const char* setting=getenv("ELF_WINDOW");
    const int width=setting?clamp(atoi(setting),0,24):8;
    if(width>0 && top>0) {
        auto extra=join.window(t,width,min(top,32),!rs.empty());
        for(auto& h:extra) {
            size_t old=answers.size();
            save(h,{});
            if(answers.size()==old) continue;
            auto& alt=answers.back();
            bool dup=false;
            for(size_t i=0;i<old && !dup;++i) {
                const auto& q=answers[i];
                dup=q.size()==alt.size() && equal(q.begin(),q.end(),alt.begin(),
                    [](const Recipe& a,const Recipe& b) {
                        return a.op==b.op && a.a==b.a && a.b==b.b && a.out==b.out;
                    });
            }
            if(dup) answers.pop_back();
        }
    }
    auto save_patch = [&](Dag patch) {
        if (patch.empty() || (int)patch.size() > min(7, cut.cost)) return;
        Dag cand = cut.kept;
        cand.insert(cand.end(), patch.begin(), patch.end());
        cand.insert(cand.end(), cut.after.begin(), cut.after.end());
        cand = prune_recipes(p, cand);
        if (cand.empty()) return;
        for (const auto& q : answers) {
            if (q.size() == cand.size() && equal(q.begin(), q.end(), cand.begin(),
                [](const Recipe& a, const Recipe& b) {
                    return a.op == b.op && a.a == b.a && a.b == b.b && a.out == b.out;
                })) return;
        }
        answers.push_back(move(cand));
    };
    for (auto& sq_patch : t.near_squares()) save_patch(move(sq_patch));
    for (auto& sc_patch : t.scaled_squares(12)) save_patch(move(sc_patch));
    for (auto& cb_patch : t.near_cubes(10)) save_patch(move(cb_patch));
    for (auto& sh_patch : t.shifted_squares(10)) save_patch(move(sh_patch));
    for (auto& h2_patch : t.horner2_exact(12)) save_patch(move(h2_patch));
    for (auto& fac_patch : t.exact_factor_rebuilds(8, 12)) save_patch(move(fac_patch));
    if (width > 0 && top > 0 && cut.cost >= 4) {
        auto scales = t.div_scales(6);
        if (!scales.empty()) {
            for (auto& [sc, h] : join.window_scaled(t, min(width, 12), min(top, 16), scales, !rs.empty() || width > 0)) {
                save_patch(t.decode_scaled(h, sc));
            }
        }
    }
    stable_sort(answers.begin(),answers.end(),[](auto& a,auto& b){return a.size()<b.size();});
    return answers;
}
}
#undef ELF_HD
