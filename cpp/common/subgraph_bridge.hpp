// New experimental moves inside Walker. No GPU dependency.
// 3+3: X = A*B +/- (C +/- D), with A,B,C,D one operation away from K.
// 4+2: X = A*(B +/- k) +/- R, R within two operations of K.
// Costs count distinct helpers, not X. A hit only proposes a plan to applyPlan.
double bridgeRate = 0;
int bridgeTop = 12, bridgeShifts = 2;
ll bridgeCalls = 0, bridgeOffers = 0;
template<class Offer>
void bridgeSearch(u64 X, int lim, int f, int& bestC, int& kind, Offer& offer) {
    if (nk < 2 || X < 4 || bridgeTop < 1) return;
    ++bridgeCalls;
    // Reuse the sorted near-index when still fresh. Entries are validated against
    // K or S1(K) before keeping them.
    if (nlAge++ >= oNA) genNear();
    const auto& S = nl.v;
    auto good = [&](u64 w) {return inKv(w) || inS1x(w);};
    struct Item {
        u64 r,a,b,z; // z = b or b +/- k or k - b
        bool operator<(const Item& t) const {return tie(r,a,b,z)<tie(t.r,t.a,t.b,t.z);}
    };
    auto emit = [&](const Item& h,u64 c,u64 d) {
        u64 p[6]; int n = 0;
        for(u64 v : {h.a,h.b,h.z,h.a*h.z,c,d,h.r}) {
            if(!v || inKv(v) || find(p,p+n,v)!=p+n) continue;
            if(v==X) {
                // Only exact products may end here.
                if(h.r==0 && h.a*h.z==X && h.a!=X && h.b!=X && h.z!=X) continue;
                return;
            }
            if(n>=min(6,lim)) return;
            p[n++]=v;
        }
        if(n-f > bestC) return;
        ++bridgeOffers; offer(p,n);
    };
    // k=0 for unshifted products. Keep separate lists so larger products
    // cannot displace all candidates of a cheaper form.
    auto sweep = [&](u64 k) {
        priority_queue<Item> q;
        auto keep = [&](u64 a,u64 b,u64 z) {
            if(z<2 || z>L/a || a==X || b==X || z==X) return;
            u64 P=a*z, r=P>X ? P-X : X-P;
            if(r==X || (q.size()>=(size_t)bridgeTop && r>=q.top().r)) return;
            if(!good(a) || !good(b)) return;
            q.push({r,a,b,z}); if(q.size()>(size_t)bridgeTop) q.pop();
        };
        for(u64 a:S) {
            if(a<2) continue;
            const u64 y=X/a;
            if((!k && a>y+1) || (k && !y)) break;
            if(!k && lim==5 && !inKv(a)) continue;
            if(!inKv(a) && !flt1(sf,fw,a*HC)) continue;
            auto around = [&](u64 t,int sign) {
                if(!t || t>L) return;
                size_t j=nl.lb(t);
                auto probe = [&](u64 b) {
                    if(sign==1) {if(b<=L-k) keep(a,b,b+k);}
                    else if(sign==-1) {if(b>k) keep(a,b,b-k);}
                    else if(k>b) keep(a,b,k-b);
                };
                // ceil(X/a) as pivot for increasing z. For k-b use
                // ceil(k-X/a) instead. Neighbours are just a heuristic.
                if(j<S.size()) probe(S[j]);
                if(j) probe(S[j-1]);
            };
            u64 ceilY=y+(X%a!=0);
            if(ceilY>k) around(ceilY-k,1);
            if(k && ceilY<=L-k) around(ceilY+k,-1);
            if(k>y) around(k-y,0);
        }
        vector<Item> v;
        while(!q.empty()) {v.push_back(q.top()); q.pop();}
        reverse(v.begin(),v.end());
        for(auto h:v) {
            u64 r=h.r;
            kind=k?9:8;
            if(!r || good(r)) {emit(h,0,0);continue;}
            if(u64 w=s2of(r)) {emit(h,w,0);continue;}
            if(k || bestC<0 || 4 + int(!inKv(h.a)) + int(!inKv(h.b)) > lim) continue;
            // Reverse join for C+D=R or D-C=R. Cheap rejection by the
            // engine's S1 filter, then exact derivability checks on both.
            // K operands are covered by the cheaper paths above.
            for(u64 c:S) {
                if(c==X || c==r) continue;
                auto match = [&](u64 d) {
                    if(d==X || !inS1x(d) || !inS1x(c)) return false;
                    emit(h,c,d); return true;
                };
                if(c<=r/2 && match(r-c)) break;
                if(c<=L-r && match(r+c)) break;
                if(c>=2 && c<=r/c && r%c==0 && match(r/c)) break;
            }
        }
    };
    sweep(0);
    if(bestC<0) return;
    int m=min(bridgeShifts,nk);
    int start=(int)rng(nk);
    for(int i=0;i<m && bestC>=0;i++) sweep(kv[(start+i*(nk/m))%nk]);
}
