#pragma once
#include "seed_bridge.hpp"
#include "multi_seed_runner.hpp"
#include "packing.hpp"
#include "motifs.hpp"
#include "construct.hpp"
#include <cmath>
namespace tumbleweed {
u64 signature(const Dag& dag) {
    u64 h=0;
    for(auto& r:dag) h^=mix64(r.out);
    return h;
}

// Universal Las Vegas restart sequence (Luby, Sinclair & Zuckerman 1993): 1,1,2,1,1,2,4,...
inline int luby_seq(int i) {
    if (i <= 1) return 1;
    int k = 1;
    while ((1 << k) - 1 < i) ++k;
    if (i == (1 << k) - 1) return 1 << (k - 1);
    return luby_seq(i - (1 << (k - 1)) + 1);
}

// Structural fingerprint of intermediate (non-start, non-target) values
inline vector<u64> extract_intermediates(const Puzzle& p, const Dag& dag) {
    vector<u64> vals;
    vals.reserve(dag.size());
    for (const auto& r : dag) vals.push_back(r.out);
    sort(vals.begin(), vals.end());
    vals.erase(unique(vals.begin(), vals.end()), vals.end());
    vector<u64> targets = p.needed_targets;
    sort(targets.begin(), targets.end());
    vector<u64> out;
    out.reserve(vals.size());
    size_t ti = 0;
    for (u64 v : vals) {
        while (ti < targets.size() && targets[ti] < v) ++ti;
        if (ti < targets.size() && targets[ti] == v) continue;
        out.push_back(v);
    }
    return out;
}

inline double jaccard_sorted(const vector<u64>& a, const vector<u64>& b) {
    if (a.empty() && b.empty()) return 1.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++inter; ++i; ++j; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    size_t uni = a.size() + b.size() - inter;
    return uni ? double(inter) / double(uni) : 1.0;
}

// 2-Tier Scatter Search RefSet + 2D MAP-Elites Behavioral Grid + Nested Sampling Ceiling
struct RefSet {
    struct Entry {
        Dag dag;
        vector<u64> skel;
        u64 sig = 0;
    };
    static constexpr int Q_CAP = 12;
    static constexpr int D_CAP = 12;
    static constexpr int REG_BINS = 3;
    static constexpr int MUL_BINS = 3;
    static constexpr int ALG_BINS = 3; // 0: div-heavy, 1: low-bit additive, 2: high-bit multiplicative
    static constexpr double SAME_BASIN_J = 0.90;
    static constexpr size_t SAME_BASIN_MAX_SYM = 14;
    static inline bool same_basin_skel(const vector<u64>& a, const vector<u64>& b) {
        if (a.empty() && b.empty()) return true;
        size_t i = 0, j = 0, inter = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) { ++inter; ++i; ++j; }
            else if (a[i] < b[j]) ++i;
            else ++j;
        }
        size_t sym = (a.size() - inter) + (b.size() - inter);
        if (sym >= SAME_BASIN_MAX_SYM) return false;
        size_t uni = a.size() + b.size() - inter;
        double jac = uni ? double(inter) / double(uni) : 1.0;
        return jac > SAME_BASIN_J;
    }
    vector<Entry> quality;
    vector<Entry> diverse;
    Entry grid[REG_BINS][MUL_BINS][ALG_BINS];
    bool grid_used[REG_BINS][MUL_BINS][ALG_BINS] = {};

    bool has_sig(u64 sig) const {
        for (const auto& e : quality) if (e.sig == sig) return true;
        for (const auto& e : diverse) if (e.sig == sig) return true;
        return false;
    }

    bool is_known_basin(const Puzzle& p, const Dag& dag) const {
        if (dag.empty()) return true;
        auto skel = extract_intermediates(p, dag);
        for (const auto& e : quality) {
            if (same_basin_skel(skel, e.skel)) return true;
        }
        for (const auto& e : diverse) {
            if (same_basin_skel(skel, e.skel)) return true;
        }
        return false;
    }

    void shrink_ceiling(int max_len) {
        while (diverse.size() > 2) {
            int worst = -1;
            for (int i = 0; i < (int)diverse.size(); ++i) {
                if ((int)diverse[i].dag.size() > max_len) {
                    if (worst < 0 || diverse[i].dag.size() > diverse[worst].dag.size()) worst = i;
                }
            }
            if (worst < 0) break;
            diverse.erase(diverse.begin() + worst);
        }
    }

    double min_dist_to(const vector<u64>& skel, const vector<Entry>& pool) const {
        if (pool.empty()) return 1.0;
        double md = 1.0;
        for (const auto& e : pool) {
            double d = 1.0 - jaccard_sorted(skel, e.skel);
            if (d < md) md = d;
        }
        return md;
    }

    void submit_grid(const Puzzle& p, const Dag& dag, const vector<u64>& skel, u64 sig, int max_grid_len) {
        if ((int)dag.size() > max_grid_len) return;
        int peak = (dag.size() >= 36) ? estimate_peak_regs(p, dag) : 36;
        int rb = (peak <= 43) ? 0 : (peak <= 47) ? 1 : 2;
        int muls = 0, divs = 0;
        int sum_bits = 0;
        for (const auto& r : dag) {
            if (r.op == OP_MUL) ++muls;
            else if (r.op == OP_DIV) ++divs;
            sum_bits += bit_len(r.out);
        }
        double mr = double(muls) / double(max<size_t>(1, dag.size()));
        int mb = (mr < 0.35) ? 0 : (mr <= 0.55) ? 1 : 2;
        int max_tb = max(1, bit_len(p.limit));
        double avg_br = double(sum_bits) / double(max<size_t>(1, dag.size()) * (size_t)max_tb);
        int ab = (divs >= 2) ? 0 : (avg_br < 0.45 ? 1 : 2);
        if (!grid_used[rb][mb][ab] || dag.size() < grid[rb][mb][ab].dag.size()) {
            grid[rb][mb][ab] = {dag, skel, sig};
            grid_used[rb][mb][ab] = true;
        }
    }

    bool submit(const Puzzle& p, const Dag& dag, int max_diverse_len) {
        if (dag.empty() || dag.size() > 768) return false;
        u64 sig = signature(dag);
        auto skel = extract_intermediates(p, dag);
        submit_grid(p, dag, skel, sig, max_diverse_len + 2);
        if (has_sig(sig)) return false;

        int match = -1;
        double best_j = -1.0;
        for (int i = 0; i < (int)quality.size(); ++i) {
            if (same_basin_skel(skel, quality[i].skel)) {
                double j = jaccard_sorted(skel, quality[i].skel);
                if (j > best_j) { best_j = j; match = i; }
            }
        }
        if (match >= 0) {
            if (dag.size() < quality[match].dag.size()) {
                quality[match] = {dag, move(skel), sig};
                return true;
            }
            return false;
        }
        if ((int)quality.size() < Q_CAP) {
            quality.push_back({dag, move(skel), sig});
            return true;
        }
        int worst_q = 0;
        for (int i = 1; i < (int)quality.size(); ++i) {
            if (quality[i].dag.size() > quality[worst_q].dag.size()) worst_q = i;
        }
        if (dag.size() < quality[worst_q].dag.size()) {
            Entry old = move(quality[worst_q]);
            quality[worst_q] = {dag, move(skel), sig};
            submit_diverse(move(old), max_diverse_len);
            return true;
        }
        return submit_diverse({dag, move(skel), sig}, max_diverse_len);
    }

    bool submit_diverse(Entry e, int max_diverse_len) {
        if ((int)e.dag.size() > max_diverse_len) return false;
        double d_q = min_dist_to(e.skel, quality);
        double min_dq = min(0.22, 16.0 / double(max<size_t>(75, e.skel.size())));
        if (d_q < min_dq) return false;
        for (int i = 0; i < (int)diverse.size(); ++i) {
            if (same_basin_skel(e.skel, diverse[i].skel)) {
                if (e.dag.size() < diverse[i].dag.size()) {
                    diverse[i] = move(e);
                    return true;
                }
                return false;
            }
        }
        if ((int)diverse.size() < D_CAP) {
            diverse.push_back(move(e));
            return true;
        }
        int weakest = 0;
        double min_sc = 1e9;
        for (int i = 0; i < (int)diverse.size(); ++i) {
            double sc = min_dist_to(diverse[i].skel, quality) - 0.02 * double(diverse[i].dag.size());
            if (sc < min_sc) { min_sc = sc; weakest = i; }
        }
        double new_sc = d_q - 0.02 * double(e.dag.size());
        if (new_sc > min_sc) {
            diverse[weakest] = move(e);
            return true;
        }
        return false;
    }

    const Dag* pick_guiding_pole(const Puzzle& p, const Dag& cur, Rng& rng) const {
        auto cur_skel = extract_intermediates(p, cur);
        u64 cur_sig = signature(cur);
        const Dag* best_ptr = nullptr;
        double best_sc = -1e9;
        auto consider_one = [&](const Entry& e, double bonus) {
            if (e.sig == cur_sig || e.dag.empty()) return;
            double dist = 1.0 - jaccard_sorted(cur_skel, e.skel);
            if (dist < 0.10) return;
            double sc = dist + bonus - 0.025 * double(e.dag.size()) + rng.uniform() * 0.18;
            if (sc > best_sc) { best_sc = sc; best_ptr = &e.dag; }
        };
        for (const auto& e : diverse) consider_one(e, 0.15);
        for (const auto& e : quality) consider_one(e, 0.05);
        for (int r = 0; r < REG_BINS; ++r) {
            for (int m = 0; m < MUL_BINS; ++m) {
                for (int a = 0; a < ALG_BINS; ++a) {
                    if (grid_used[r][m][a]) consider_one(grid[r][m][a], 0.10);
                }
            }
        }
        return best_ptr;
    }

    vector<const Dag*> collect_cmsa_poles(int k) const {
        vector<const Entry*> all;
        unordered_set<u64> seen;
        auto add_e = [&](const Entry& e) {
            if (!e.dag.empty() && seen.insert(e.sig).second) all.push_back(&e);
        };
        for (const auto& e : quality) add_e(e);
        for (const auto& e : diverse) add_e(e);
        for (int r = 0; r < REG_BINS; ++r) {
            for (int m = 0; m < MUL_BINS; ++m) {
                for (int a = 0; a < ALG_BINS; ++a) {
                    if (grid_used[r][m][a]) add_e(grid[r][m][a]);
                }
            }
        }
        sort(all.begin(), all.end(), [](const Entry* a, const Entry* b) {
            if (a->dag.size() != b->dag.size()) return a->dag.size() < b->dag.size();
            return a->sig < b->sig;
        });
        vector<const Dag*> out;
        for (const Entry* e : all) {
            if ((int)out.size() >= k) break;
            out.push_back(&e->dag);
        }
        return out;
    }
};

struct OperatorBandit {
    static constexpr int ARMS = 5;
    int pulls[ARMS] = {0, 0, 0, 0, 0};
    double reward[ARMS] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int total = 0;

    int select(Rng& rng) {
        for (int a = 0; a < ARMS; ++a) if (pulls[a] == 0) return a;
        double log_t = log(double(total + 1));
        int best_a = 0;
        double best_ucb = -1e18;
        for (int a = 0; a < ARMS; ++a) {
            double ucb = reward[a] / double(pulls[a]) + 1.15 * sqrt(log_t / double(pulls[a]))
                         + rng.uniform() * 0.05;
            if (ucb > best_ucb) { best_ucb = ucb; best_a = a; }
        }
        return best_a;
    }
    void update(int arm, double r) {
        if (arm < 0 || arm >= ARMS) return;
        pulls[arm]++;
        reward[arm] += r;
        total++;
    }
};

bool pack(Job& job,const Dag& dag,u64 seed) {
    Program pr;
    if(dag.size()>=job.out.size()) return false;
    DagGraph g;
    if(!build_dag_graph(job.p,dag,g)) throw logic_error("bad extraction");
    vector<int> ord(dag.size());
    iota(ord.begin(),ord.end(),g.n_starts);
    if(!allocate_order_with_remat(job.p,g,ord,pr,false) &&
       !reverse_pack(job,g,pr,seed) &&
       !schedule_and_allocate(job.p,dag,pr,14,seed)) return false;
    if(pr.size()>=job.out.size() || !verify_program(job.p,pr)) return false;
    job.out=move(pr);
    ++job.st.records;
    return true;
}

inline vector<pair<int, vector<u64>>> target_cones(const Puzzle& p, const Dag& dag) {
    vector<pair<int, vector<u64>>> res;
    if (dag.empty()) return res;
    unordered_map<u64, int> id_of;
    id_of.reserve((p.starts.size() + dag.size()) * 2 + 16);
    int n = 0;
    for (u64 x : p.starts) id_of.emplace(x, n++);
    int s = n;
    for (const auto& r : dag) id_of.emplace(r.out, n++);
    vector<int> left(n, 0), right(n, 0), use(n, 0);
    vector<uint8_t> prot(n, 0);
    fill_n(prot.begin(), s, 1);
    for (u64 t : p.needed_targets) {
        auto it = id_of.find(t);
        if (it != id_of.end()) prot[it->second] = 1;
    }
    for (int i = s; i < n; ++i) {
        left[i] = id_of.at(dag[i - s].a);
        right[i] = id_of.at(dag[i - s].b);
        use[left[i]]++;
        if (right[i] != left[i]) use[right[i]]++;
    }
    vector<int> work;
    vector<uint8_t> blk;
    for (u64 t : p.needed_targets) {
        auto it = id_of.find(t);
        if (it == id_of.end() || it->second < s) {
            res.push_back({0, {}});
            continue;
        }
        int tv = it->second;
        work = use;
        blk.assign(n, 0);
        blk[tv] = 1;
        vector<u64> cone;
        for (int x = tv; x >= s; --x) if (blk[x]) {
            cone.push_back(dag[x - s].out);
            auto dec = [&](int a) {
                if (!prot[a] && --work[a] == 0) blk[a] = 1;
            };
            dec(left[x]);
            if (right[x] != left[x]) dec(right[x]);
        }
        res.push_back({(int)cone.size(), move(cone)});
    }
    return res;
}

void optimize(Job& job,u64 seed,int rounds,int width,int slack,bool explore,int hot_rounds=0) {
    const auto& p=job.p; Stats& st=job.st;
    Rng rng(seed);
    vector<Dag> donors;
    unordered_set<u64> unique;
    RefSet refset;
    for(auto& pr:job.seeds) {
        Dag dag=prune_recipes(p,replay_to_recipes(p,pr));
        if(!dag.empty() && unique.insert(signature(dag)).second) {
            donors.push_back(move(dag));
        }
    }
    if(donors.empty()) return;
    Dag best=donors.front();
    if(best.size()>768) return;
    pack(job,best,rng.next());
    // Automatic Multi-Funnel Cold-Start Seeding: when warm-starting with only 1-2 donors,
    // synthesize orthogonal cold-start DAGs (GCD-hub & non-power-spine modes) so RefSet,
    // hot PT replicas, CMSA, Path Relinking, and Cut-and-Splice have distinct funnels from iter 1.
    if (explore && rounds >= 12 && donors.size() < 3 && p.needed_targets.size() >= 4) {
        int cold_modes[3] = {0, 3, 4};
        for (int cm = 0; cm < 3; ++cm) {
            Dag cd = construct_f1_divmod_dag(p, cold_modes[cm], seed ^ (0x517cc1b727220a95ULL * (u64)(cm + 1)), 16);
            if (!cd.empty() && cd.size() <= 768 && unique.insert(signature(cd)).second) {
                if (cd.size() < job.out.size()) {
                    pack(job, cd, rng.next());
                    if (cd.size() < best.size()) best = cd;
                }
                donors.push_back(move(cd));
            }
        }
    }
    int init_div_cap = max((int)job.out.size() + 8, min(768, (int)job.out.size() + 48));
    for(const auto& d : donors) refset.submit(p, d, init_div_cap);

    constexpr int NREP = 4;
    Dag rep[NREP] = {best, best, best, best};
    if (donors.size() >= 2 && donors[1].size() <= 768) rep[1] = donors[1];
    if (donors.size() >= 3 && donors[2].size() <= 768) rep[2] = donors[2];
    if (donors.size() >= 4 && donors[3].size() <= 768) rep[3] = donors[3];
    else if (donors.size() >= 2 && donors.back().size() <= 768) rep[3] = donors.back();
    vector<u64> rep_skel[NREP] = {
        extract_intermediates(p, rep[0]),
        extract_intermediates(p, rep[1]),
        extract_intermediates(p, rep[2]),
        extract_intermediates(p, rep[3])
    };
    // Feedback-Optimized Parallel Tempering (Katzgraber, Trebst, Huse & Troyer 2006)
    double rep_beta[NREP] = {4.5, 1.8, 0.75, 0.28};
    int pt_tries[NREP - 1] = {};
    int pt_acc[NREP - 1] = {};

    // 2D 1/t-Wang-Landau (Belardinelli & Pereyra 2007) + Well-Tempered Metadynamics (Barducci et al. 2008)
    double wl_lng[12][5] = {};
    double wl_f = 0.45;
    int wl_steps = 0;
    vector<u64> best_skel = extract_intermediates(p, best);

    auto wl_bins = [&](const Dag& d) -> pair<int, int> {
        int de = (int)d.size() - (int)best.size();
        int eb = max(0, min(11, de));
        double dist = 1.0 - jaccard_sorted(extract_intermediates(p, d), best_skel);
        int db = max(0, min(4, int(dist * 5.0)));
        return {eb, db};
    };

    Bridges bridges;
    Network g_work, g_relax, g_vnd;
    OperatorBandit bandit;
    unordered_set<u64> visited{signature(best)};
    unordered_map<u64, int> hub_penalty;
    hub_penalty.reserve(256);
    unordered_set<u64> target_set(p.needed_targets.begin(), p.needed_targets.end());

    // Cross-Entropy / Pheromone Elite Backbone weights (Rubinstein 1999 / Dorigo et al. 1996)
    // Deterministic evaporation via ce_keys vector (never iterating unordered_map directly).
    unordered_map<u64, double> ce_weight;
    vector<u64> ce_keys;
    ce_weight.reserve(512);
    auto update_ce_weights = [&]() {
        for (u64 k : ce_keys) ce_weight[k] *= 0.85;
        auto reinforce = [&](const vector<u64>& skel, double amount) {
            for (u64 v : skel) {
                auto [it, ins] = ce_weight.emplace(v, 0.0);
                if (ins) ce_keys.push_back(v);
                it->second = min(2.0, it->second + amount);
            }
        };
        for (const auto& e : refset.quality) reinforce(e.skel, 0.30);
        for (const auto& e : refset.diverse) reinforce(e.skel, 0.12);
    };
    update_ce_weights();

    int cycle_len = max(14, min(32, max(rounds, 14)));
    int luby_idx = 1;
    int restart_limit = max(6, min(cycle_len, 6 * luby_seq(luby_idx)));
    int stagnation = 0;
    int kick_cones = 2;
    int total_budget = rounds;
    bool hot_promoted = false;
    int max_budget = rounds + hot_rounds * 2;

    auto top_hub_vals = [&](const Dag& d, int top_k) -> vector<u64> {
        vector<u64> out;
        if (d.empty()) return out;
        unordered_map<u64, int> fanout;
        fanout.reserve(d.size() * 2 + 16);
        for (const auto& r : d) {
            fanout[r.a]++;
            if (r.b != r.a) fanout[r.b]++;
        }
        vector<pair<int, u64>> hubs;
        hubs.reserve(d.size());
        for (const auto& r : d) {
            if (target_set.count(r.out)) continue;
            int fo = fanout[r.out];
            if (fo >= 2) hubs.push_back({fo, r.out});
        }
        if (hubs.empty()) return out;
        sort(hubs.begin(), hubs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        int lim_k = min<int>(top_k, (int)hubs.size());
        out.reserve(lim_k);
        for (int i = 0; i < lim_k; ++i) out.push_back(hubs[i].second);
        return out;
    };

    auto deposit_hub_penalty = [&](const Dag& d) {
        for (u64 hv : top_hub_vals(d, 3)) {
            int& pen = hub_penalty[hv];
            if (pen < 6) ++pen;
        }
    };

    auto gls_penalty_score = [&](const Dag& d) -> double {
        if (hub_penalty.empty() || d.empty()) return 0.0;
        int sum_p = 0;
        for (const auto& r : d) {
            auto it = hub_penalty.find(r.out);
            if (it != hub_penalty.end()) sum_p += it->second;
        }
        return 0.09 * double(sum_p);
    };

    auto relax_and_pack = [&](Dag& cand) -> bool {
        if (cand.empty() || cand.size() >= job.out.size() || cand.size() > 768) return false;
        int peak = estimate_peak_regs(p, cand);
        if (peak > 51) return false;
        g_relax.reset(p, cand); auto& rg = g_relax;
        rg.build();
        auto ropts = rg.deletable();
        if (ropts.empty()) return false;
        int best_peak = peak;
        Dag best_alt;
        for (int h = 0; h < 4; ++h) {
            ++st.trials;
            auto alt = rg.sample(ropts, rng, h, false);
            if (alt.empty() || alt.size() >= job.out.size()) continue;
            int pk = estimate_peak_regs(p, alt);
            if (pk <= 48 && pack(job, alt, rng.next())) {
                cand = move(alt);
                return true;
            }
            if (pk < best_peak) {
                best_peak = pk;
                best_alt = move(alt);
            }
        }
        if (!best_alt.empty() && pack(job, best_alt, rng.next())) {
            cand = move(best_alt);
            return true;
        }
        return false;
    };

    auto try_pack_and_record = [&](Dag& cand, Network* net_opt, const vector<uint8_t>* allowed_opt) -> bool {
        if (cand.empty() || cand.size() >= job.out.size()) return false;
        bool packed = pack(job, cand, rng.next());
        if (!packed && net_opt && allowed_opt && !allowed_opt->empty()) {
            net_opt->allowed = *allowed_opt;
            auto alt1 = net_opt->extract_reverse_witness();
            if (!alt1.empty() && alt1.size() < job.out.size() && pack(job, alt1, rng.next())) {
                cand = move(alt1);
                packed = true;
            } else {
                net_opt->allowed = *allowed_opt;
                auto alt_d = net_opt->extract_steiner_depth(true);
                if (!alt_d.empty() && alt_d.size() < job.out.size() && pack(job, alt_d, rng.next())) {
                    cand = move(alt_d);
                    packed = true;
                } else {
                    net_opt->allowed = *allowed_opt;
                    auto alt2 = net_opt->extract();
                    if (!alt2.empty() && alt2.size() < job.out.size() && pack(job, alt2, rng.next())) {
                        cand = move(alt2);
                        packed = true;
                    }
                }
            }
        }
        if (!packed) {
            packed = relax_and_pack(cand);
        }
        if (packed) {
            best = cand;
            best_skel = extract_intermediates(p, best);
            rep[0] = best;
            rep_skel[0] = best_skel;
            stagnation = 0;
            kick_cones = 2;
            hub_penalty.clear();
            refset.submit(p, cand, (int)job.out.size() + 4);
            update_ce_weights();
            if (hot_rounds > 0 && total_budget < max_budget) {
                total_budget = max(total_budget, min(max_budget, st.epochs + hot_rounds));
                hot_promoted = true;
            }
            return true;
        }
        ++st.failures;
        return false;
    };

    auto vnd_quench = [&](Dag state, int q_width) -> Dag {
        if (state.empty() || state.size() > 768) return state;
        const int vnd_arms[3] = {0, 2, 1};
        int k = 0, steps = 0;
        while (k < 3 && steps < 4) {
            ++steps;
            g_vnd.reset(p, state); auto& g = g_vnd;
            bridges.expand(g, state, rng, st, q_width, vnd_arms[k], 2);
            g.build();
            auto opts = g.deletable();
            if (opts.empty()) { ++k; continue; }
            Dag best_q = state;
            int nq = min(q_width, opts.size() > 160 ? 2 : 3);
            for (int h = 0; h < nq; ++h) {
                ++st.trials;
                auto cand = g.sample(opts, rng, h, false, nullptr, &ce_weight);
                if (!cand.empty() && cand.size() < best_q.size()) best_q = move(cand);
            }
            if (best_q.size() < state.size()) {
                state = move(best_q);
                k = 0;
            } else {
                ++k;
            }
        }
        return state;
    };

    // 5-Node Discrete String Method Relaxation (E, Ren & Vanden-Eijnden 2002):
    // Builds a 5-point string S[0]=A .. S[4]=B and relaxes interior points S[1..3]
    // inside their neighbor union (S[i-1] U S[i] U S[i+1]) to find the lowest saddle pass.
    auto run_string_relaxation = [&](const Dag& A, const Dag& B) -> Dag {
        if (A.empty() || B.empty() || A.size() > 680 || B.size() > 680) return {};
        unordered_set<u64> inA;
        inA.reserve(A.size() * 2 + 16);
        for (u64 x : p.starts) inA.insert(x);
        for (const auto& r : A) inA.insert(r.out);
        unordered_map<u64, int> useB;
        useB.reserve(B.size() * 2 + 16);
        for (const auto& r : B) {
            useB[r.a]++;
            if (r.b != r.a) useB[r.b]++;
        }
        vector<pair<int, u64>> diffB;
        diffB.reserve(B.size());
        for (const auto& r : B) {
            if (!inA.count(r.out)) diffB.push_back({useB[r.out], r.out});
        }
        if (diffB.size() < 4) return {};
        sort(diffB.begin(), diffB.end(), [](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        });

        Dag S[5];
        S[0] = A;
        S[4] = B;
        Dag best_s;
        for (int i = 1; i <= 3; ++i) {
            size_t hi = (diffB.size() * (size_t)i) / 4;
            g_work.reset(p, A); auto& g = g_work;
            for (size_t k = 0; k < hi && (int)g.val.size() < 764; ++k) g.add(diffB[k].second);
            ++st.mixes;
            g.build();
            auto opts = g.deletable();
            if (opts.empty()) { S[i] = A; continue; }
            Dag local_b;
            vector<uint8_t> local_al;
            for (int h = 0; h < 2; ++h) {
                ++st.trials;
                auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
                if (!cand.empty() && (local_b.empty() || cand.size() < local_b.size())) {
                    local_b = move(cand);
                    local_al = g.allowed;
                }
            }
            if (!local_b.empty()) {
                if (local_b.size() < job.out.size()) try_pack_and_record(local_b, &g, &local_al);
                if (best_s.empty() || local_b.size() < best_s.size()) best_s = local_b;
                S[i] = move(local_b);
            } else {
                S[i] = A;
            }
        }
        // Relaxation sweep: relax each interior image S[i] inside S[i-1] U S[i] U S[i+1]
        for (int i = 1; i <= 3; ++i) {
            if (S[i].empty() || S[i].size() > 680) continue;
            g_work.reset(p, S[i]); auto& g = g_work;
            for (const auto& r : S[i - 1]) { if ((int)g.val.size() >= 766) break; g.add(r.out); }
            for (const auto& r : S[i + 1]) { if ((int)g.val.size() >= 766) break; g.add(r.out); }
            ++st.mixes;
            g.build();
            auto opts = g.deletable();
            if (opts.empty()) continue;
            Dag local_b;
            vector<uint8_t> local_al;
            for (int h = 0; h < 3; ++h) {
                ++st.trials;
                auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
                if (!cand.empty() && (local_b.empty() || cand.size() < local_b.size())) {
                    local_b = move(cand);
                    local_al = g.allowed;
                }
            }
            if (!local_b.empty()) {
                if (local_b.size() < job.out.size()) try_pack_and_record(local_b, &g, &local_al);
                if (best_s.empty() || local_b.size() < best_s.size()) best_s = local_b;
                if (local_b.size() <= S[i].size()) S[i] = move(local_b);
            }
        }
        return best_s;
    };

    auto run_cmsa_merge = [&](const Dag& anchor) -> Dag {
        auto poles = refset.collect_cmsa_poles(4);
        if (poles.size() < 2 || anchor.empty() || anchor.size() > 700) return {};
        g_work.reset(p, anchor); auto& g = g_work;
        int injected = 0;
        for (const Dag* pd : poles) {
            for (const auto& r : *pd) {
                if ((int)g.val.size() >= 766) break;
                if (!g.ids.count(r.out)) { g.add(r.out); ++injected; }
            }
            if ((int)g.val.size() >= 766) break;
        }
        if (injected == 0) return {};
        ++st.mixes;
        g.build();
        auto opts = g.deletable();
        if (opts.empty()) return {};
        Dag best_c;
        vector<uint8_t> best_allowed;
        int ntry = min(width + 3, opts.size() > 180 ? 5 : 8);
        for (int h = 0; h < ntry; ++h) {
            ++st.trials;
            auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
            if (cand.empty()) continue;
            if (best_c.empty() || cand.size() < best_c.size()) {
                best_c = move(cand);
                best_allowed = g.allowed;
            }
        }
        if (!best_c.empty() && best_c.size() < job.out.size()) {
            try_pack_and_record(best_c, &g, &best_allowed);
        }
        return best_c;
    };

    auto run_cut_and_splice = [&](const Dag& A, const Dag& B) -> Dag {
        if (A.empty() || B.empty() || A.size() > 720 || B.size() > 720) return {};
        auto conesA = target_cones(p, A);
        auto conesB = target_cones(p, B);
        if (conesA.size() != conesB.size()) return {};
        g_work.reset(p, A); auto& g = g_work;
        int injected = 0;
        for (size_t i = 0; i < conesA.size(); ++i) {
            if (conesB[i].first < conesA[i].first ||
                (conesB[i].first == conesA[i].first && rng.uniform() < 0.45)) {
                for (u64 v : conesB[i].second) {
                    if ((int)g.val.size() < 764 && !g.ids.count(v)) { g.add(v); ++injected; }
                }
            }
        }
        for (const auto& r : B) {
            if ((int)g.val.size() >= 766) break;
            if (!g.ids.count(r.out)) { g.add(r.out); ++injected; }
        }
        if (injected == 0) return {};
        ++st.mixes;
        g.build();
        auto opts = g.deletable();
        if (opts.empty()) return {};
        Dag best_c;
        vector<uint8_t> best_allowed;
        int ntry = min(width, opts.size() > 160 ? 4 : 6);
        for (int h = 0; h < ntry; ++h) {
            ++st.trials;
            auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
            if (cand.empty()) continue;
            if (best_c.empty() || cand.size() < best_c.size()) {
                best_c = move(cand);
                best_allowed = g.allowed;
            }
        }
        if (!best_c.empty() && best_c.size() < job.out.size()) {
            try_pack_and_record(best_c, &g, &best_allowed);
        }
        return best_c;
    };

    auto run_partition_crossover = [&](const Dag& A, const Dag& B) -> Dag {
        if (A.empty() || B.empty() || A.size() > 720 || B.size() > 720) return {};
        auto conesA = target_cones(p, A);
        auto conesB = target_cones(p, B);
        int T = (int)conesA.size();
        if (T < 2 || T != (int)conesB.size()) return {};

        unordered_set<u64> setA, common;
        setA.reserve(A.size() * 2 + 16);
        for (u64 x : p.starts) setA.insert(x);
        for (const auto& r : A) setA.insert(r.out);
        for (const auto& r : B) if (setA.count(r.out)) common.insert(r.out);

        vector<int> uf(T);
        iota(uf.begin(), uf.end(), 0);
        auto find_uf = [&](int x) {
            while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
            return x;
        };
        auto unite_uf = [&](int a, int b) {
            a = find_uf(a); b = find_uf(b);
            if (a != b) uf[b] = a;
        };

        unordered_map<u64, int> owner;
        owner.reserve((A.size() + B.size()) * 2 + 16);
        auto link_cones = [&](const vector<pair<int, vector<u64>>>& cones) {
            for (int ti = 0; ti < T; ++ti) {
                for (u64 v : cones[ti].second) {
                    if (common.count(v) || target_set.count(v)) continue;
                    auto it = owner.find(v);
                    if (it == owner.end()) owner.emplace(v, ti);
                    else unite_uf(it->second, ti);
                }
            }
        };
        link_cones(conesA);
        link_cones(conesB);

        vector<vector<int>> comps(T);
        for (int ti = 0; ti < T; ++ti) comps[find_uf(ti)].push_back(ti);

        g_work.reset(p, A); auto& g = g_work;
        int injected = 0;
        for (int root = 0; root < T; ++root) {
            if (comps[root].empty()) continue;
            unordered_set<u64> uA, uB;
            for (int ti : comps[root]) {
                for (u64 v : conesA[ti].second) uA.insert(v);
                for (u64 v : conesB[ti].second) uB.insert(v);
            }
            if (uB.size() < uA.size() || (uB.size() == uA.size() && rng.uniform() < 0.50)) {
                for (int ti : comps[root]) {
                    for (u64 v : conesB[ti].second) {
                        if ((int)g.val.size() < 764 && !g.ids.count(v)) { g.add(v); ++injected; }
                    }
                }
            }
        }
        for (const auto& r : B) {
            if ((int)g.val.size() >= 766) break;
            if (!g.ids.count(r.out)) { g.add(r.out); ++injected; }
        }
        if (injected == 0) return {};
        ++st.mixes;
        g.build();
        auto opts = g.deletable();
        if (opts.empty()) return {};
        Dag best_c;
        vector<uint8_t> best_allowed;
        int ntry = min(width, opts.size() > 160 ? 4 : 6);
        for (int h = 0; h < ntry; ++h) {
            ++st.trials;
            auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
            if (cand.empty()) continue;
            if (best_c.empty() || cand.size() < best_c.size()) {
                best_c = move(cand);
                best_allowed = g.allowed;
            }
        }
        if (!best_c.empty() && best_c.size() < job.out.size()) {
            try_pack_and_record(best_c, &g, &best_allowed);
        }
        return best_c;
    };

    // Shaw/Relatedness Macro-LNS (Ropke & Pisinger 2006 + Hcub/BP Multi-Target Rebuild):
    // Destroys 25%-35% of targets (related by bit-length or highest cone cost), retains
    // the complement skeleton, extracts shared GCD/kernel hubs across the destroyed targets,
    // rebuilds them jointly via ForwardMITM + backward_beam_mitm, then merges with `cur`
    // in g_work to extract the best hybrid subgraph.
    auto run_macro_lns = [&](const Dag& base_dag) -> Dag {
        if (base_dag.empty() || base_dag.size() > 700 || p.needed_targets.size() < 6) return {};
        auto cones = target_cones(p, base_dag);
        int T = (int)cones.size();
        if (T < 6) return {};
        int k_drop = max(4, min(10, T / 3));

        unordered_map<u64, int> idx_map;
        idx_map.reserve(base_dag.size() * 2);
        for (int i = 0; i < (int)base_dag.size(); ++i) idx_map[base_dag[i].out] = i;

        vector<uint8_t> drop_t(T, 0);
        vector<u64> rem;
        bool joint_picked = false;

        // Mode 2 (30% when T <= 32): Shared-Cone 2-3 Target Joint Destruction
        // Finds target pairs/triples sharing high internal cone ops (joint_removed - indiv_sum)
        // and destroys ONLY those 2-3 targets for focused multi-target MITM/hub resynthesis.
        double joint_prob = (stagnation >= 4) ? 0.35 : 0.0;
        if (T <= 32 && joint_prob > 0.0 && rng.uniform() < joint_prob) {
            vector<uint32_t> dep_mask(base_dag.size(), 0);
            for (int ti = 0; ti < T; ++ti) {
                auto it = idx_map.find(p.needed_targets[ti]);
                if (it != idx_map.end()) dep_mask[it->second] |= (1u << ti);
            }
            for (int i = (int)base_dag.size() - 1; i >= 0; --i) {
                uint32_t m = dep_mask[i];
                if (!m) continue;
                auto ita = idx_map.find(base_dag[i].a);
                if (ita != idx_map.end()) dep_mask[ita->second] |= m;
                auto itb = idx_map.find(base_dag[i].b);
                if (itb != idx_map.end()) dep_mask[itb->second] |= m;
            }
            unordered_map<uint32_t, int> mask_cnt;
            mask_cnt.reserve(base_dag.size());
            for (uint32_t m : dep_mask) if (m) ++mask_cnt[m];

            vector<pair<int, uint32_t>> jcands;
            jcands.reserve(32);
            for (const auto& [m, cnt] : mask_cnt) {
                int pc = __builtin_popcount(m);
                if (pc < 2 || pc > 3) continue;
                int shared = cnt;
                int indiv = 0;
                int bits[3], nb = 0;
                for (int ti = 0; ti < T; ++ti) {
                    if (m & (1u << ti)) {
                        bits[nb++] = ti;
                        auto it1 = mask_cnt.find(1u << ti);
                        if (it1 != mask_cnt.end()) indiv += it1->second;
                    }
                }
                if (nb == 3) {
                    auto add_sub = [&](uint32_t sm) {
                        auto its = mask_cnt.find(sm);
                        if (its != mask_cnt.end()) shared += its->second;
                    };
                    add_sub((1u << bits[0]) | (1u << bits[1]));
                    add_sub((1u << bits[0]) | (1u << bits[2]));
                    add_sub((1u << bits[1]) | (1u << bits[2]));
                }
                int total_rem = shared + indiv;
                if (shared >= 2 && total_rem >= 5) {
                    jcands.push_back({shared * 3 + total_rem, m});
                }
            }
            if (!jcands.empty()) {
                sort(jcands.begin(), jcands.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                int top_k = min<int>((int)jcands.size(), 5);
                uint32_t chosen = jcands[rng.randint(0, top_k - 1)].second;
                rem.reserve(3);
                for (int ti = 0; ti < T; ++ti) {
                    if (chosen & (1u << ti)) {
                        drop_t[ti] = 1;
                        rem.push_back(p.needed_targets[ti]);
                    }
                }
                joint_picked = !rem.empty();
            }
        }

        // Mode 3 (25% when stagnation >= 3 and T <= 32): Mathematical-Affinity Cone Re-Clustering
        // Targets LowTopo+HighCone gaps: finds 2-3 targets with high mathematical affinity
        // (shared GCD, small difference, or near-integer ratio) whose cones are currently
        // disjoint/weakly shared, and destroys them jointly so bridge MITM can fuse their cones.
        if (!joint_picked && T <= 32 && stagnation >= 3 && rng.uniform() < 0.25) {
            vector<uint32_t> dep_mask(base_dag.size(), 0);
            for (int ti = 0; ti < T; ++ti) {
                auto it = idx_map.find(p.needed_targets[ti]);
                if (it != idx_map.end()) dep_mask[it->second] |= (1u << ti);
            }
            for (int i = (int)base_dag.size() - 1; i >= 0; --i) {
                uint32_t m = dep_mask[i];
                if (!m) continue;
                auto ita = idx_map.find(base_dag[i].a);
                if (ita != idx_map.end()) dep_mask[ita->second] |= m;
                auto itb = idx_map.find(base_dag[i].b);
                if (itb != idx_map.end()) dep_mask[itb->second] |= m;
            }
            vector<pair<int, pair<int, int>>> aff_pairs;
            aff_pairs.reserve(32);
            for (int i = 0; i < T; ++i) {
                u64 t1 = p.needed_targets[i];
                int b1 = bit_len(t1);
                for (int j = i + 1; j < T; ++j) {
                    u64 t2 = p.needed_targets[j];
                    int b2 = bit_len(t2);
                    uint32_t pair_m = (1u << i) | (1u << j);
                    int shared = 0;
                    for (uint32_t m : dep_mask) {
                        if ((m & pair_m) == pair_m) ++shared;
                    }
                    if (shared > 2) continue; // already sharing a cone; Mode 2 handles that
                    int score = 0;
                    u64 g = std::gcd(t1, t2);
                    if (g >= 16) score += 2 * bit_len(g);
                    u64 diff = (t1 > t2) ? (t1 - t2) : (t2 - t1);
                    int mb = max(b1, b2);
                    if (diff > 0 && bit_len(diff) <= mb - 8) {
                        score += 2 * (mb - bit_len(diff));
                    }
                    u64 lo = min(t1, t2), hi = max(t1, t2);
                    if (lo >= 64) {
                        u64 q = hi / lo;
                        u64 r = hi % lo;
                        u64 ra = min(r, lo - r);
                        int blo = bit_len(lo);
                        if (q >= 2 && q <= 65536 && bit_len(ra) <= blo - 6) {
                            score += 2 * (blo - bit_len(ra));
                        }
                    }
                    if (score >= 12) {
                        aff_pairs.push_back({score + (cones[i].first + cones[j].first) / 2, {i, j}});
                    }
                }
            }
            if (!aff_pairs.empty()) {
                sort(aff_pairs.begin(), aff_pairs.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                int top_k = min<int>((int)aff_pairs.size(), 5);
                auto [ai, aj] = aff_pairs[rng.randint(0, top_k - 1)].second;
                drop_t[ai] = 1;
                drop_t[aj] = 1;
                rem.push_back(p.needed_targets[ai]);
                rem.push_back(p.needed_targets[aj]);
                // Optionally pull a 3rd target with affinity to ai or aj
                for (const auto& [sc, pr] : aff_pairs) {
                    (void)sc;
                    int cand = -1;
                    if (pr.first == ai || pr.first == aj) cand = pr.second;
                    else if (pr.second == ai || pr.second == aj) cand = pr.first;
                    if (cand >= 0 && !drop_t[cand]) {
                        drop_t[cand] = 1;
                        rem.push_back(p.needed_targets[cand]);
                        break;
                    }
                }
                joint_picked = true;
            }
        }

        // Mode 4 (25% when slack >= 5, stagnation >= 6, and 10 <= T <= 32): Heavy Mid-Hub Cluster Ruin
        // Non-regression gated strictly on slack >= 5 (escape/escalation mode).
        if (!joint_picked && slack >= 5 && T >= 10 && T <= 32 && stagnation >= 6 && rng.uniform() < 0.25) {
            vector<uint32_t> dep_mask(base_dag.size(), 0);
            for (int ti = 0; ti < T; ++ti) {
                auto it = idx_map.find(p.needed_targets[ti]);
                if (it != idx_map.end()) dep_mask[it->second] |= (1u << ti);
            }
            for (int i = (int)base_dag.size() - 1; i >= 0; --i) {
                uint32_t m = dep_mask[i];
                if (!m) continue;
                auto ita = idx_map.find(base_dag[i].a);
                if (ita != idx_map.end()) dep_mask[ita->second] |= m;
                auto itb = idx_map.find(base_dag[i].b);
                if (itb != idx_map.end()) dep_mask[itb->second] |= m;
            }
            int max_c = min(14, T / 2);
            vector<pair<int, uint32_t>> hcands;
            hcands.reserve(32);
            for (int i = 0; i < (int)base_dag.size(); ++i) {
                uint32_t m = dep_mask[i];
                int pc = __builtin_popcount(m);
                if (pc >= 5 && pc <= max_c && bit_len(base_dag[i].out) >= 10) {
                    hcands.push_back({pc * 3 + bit_len(base_dag[i].out), m});
                }
            }
            if (!hcands.empty()) {
                sort(hcands.begin(), hcands.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                int top_k = min<int>((int)hcands.size(), 6);
                uint32_t chosen = hcands[rng.randint(0, top_k - 1)].second;
                rem.reserve(max_c);
                for (int ti = 0; ti < T; ++ti) {
                    if (chosen & (1u << ti)) {
                        drop_t[ti] = 1;
                        rem.push_back(p.needed_targets[ti]);
                    }
                }
                joint_picked = !rem.empty();
            }
        }

        if (!joint_picked) {
            // Choose relatedness mode: 0 = heaviest cones, 1 = Shaw bit-length neighborhood
            vector<int> order(T);
            iota(order.begin(), order.end(), 0);
            if (rng.uniform() < 0.50) {
                sort(order.begin(), order.end(), [&](int a, int b) {
                    return cones[a].first > cones[b].first;
                });
                // Slightly randomize top 2*k_drop
                int pool_k = min(T, k_drop * 2);
                for (int i = 0; i < k_drop; ++i) {
                    int j = rng.randint(i, pool_k - 1);
                    swap(order[i], order[j]);
                }
            } else {
                int seed_t = rng.randint(0, T - 1);
                int sb = bit_len(p.needed_targets[seed_t]);
                sort(order.begin(), order.end(), [&](int a, int b) {
                    int da = abs(bit_len(p.needed_targets[a]) - sb);
                    int db = abs(bit_len(p.needed_targets[b]) - sb);
                    if (da != db) return da < db;
                    return cones[a].first > cones[b].first;
                });
            }
            rem.reserve(k_drop);
            for (int i = 0; i < k_drop; ++i) {
                drop_t[order[i]] = 1;
                rem.push_back(p.needed_targets[order[i]]);
            }
        }

        // Build complement skeleton: keep only nodes required by the surviving targets
        unordered_set<u64> keep_vals(p.starts.begin(), p.starts.end());
        vector<uint8_t> need_r(base_dag.size(), 0);
        for (int ti = 0; ti < T; ++ti) {
            if (drop_t[ti]) continue;
            auto it = idx_map.find(p.needed_targets[ti]);
            if (it != idx_map.end()) need_r[it->second] = 1;
        }
        for (int i = (int)base_dag.size() - 1; i >= 0; --i) {
            if (!need_r[i]) continue;
            auto ita = idx_map.find(base_dag[i].a);
            if (ita != idx_map.end()) need_r[ita->second] = 1;
            auto itb = idx_map.find(base_dag[i].b);
            if (itb != idx_map.end()) need_r[itb->second] = 1;
        }

        vector<u64> avail = p.starts;
        unordered_set<u64> seen(p.starts.begin(), p.starts.end());
        Dag rebuilt;
        rebuilt.reserve(base_dag.size() + 32);
        for (int i = 0; i < (int)base_dag.size(); ++i) {
            if (need_r[i] && seen.insert(base_dag[i].out).second) {
                rebuilt.push_back(base_dag[i]);
                avail.push_back(base_dag[i].out);
            }
        }
        // Remove any already-available targets
        rem.erase(remove_if(rem.begin(), rem.end(), [&](u64 t) { return seen.count(t) > 0; }), rem.end());
        if (rem.empty()) return {};

        auto emit = [&](uint8_t op, u64 a, u64 b) -> u64 {
            u64 out = eval_op(op, a, b, p.limit);
            if (out == 0) return 0;
            if (seen.insert(out).second) {
                rebuilt.push_back({op, a, b, out});
                avail.push_back(out);
            }
            return out;
        };

        // Dual-Engine Macro-LNS rebuilder:
        // 65%: ForwardMITM + GCD/diff hub (proven high-yield on medium/mixed puzzles)
        // 35% (or fallback if ForwardMITM stalls on 60-bit targets): Register-Aware LRU(120) F1+Divmod
        int max_rem_b = 0; for (u64 t : rem) max_rem_b = max(max_rem_b, bit_len(t));
        bool use_f1 = (max_rem_b >= 45 && rng.uniform() < 0.25);
        if (!use_f1) {
            ForwardMITM mitm;
            if (rem.size() >= 2) {
                unordered_map<u64, int> hcnt;
                int diff_w = (rem.size() == 2) ? 2 : 1;
                for (size_t i = 0; i < rem.size(); ++i) {
                    for (size_t j = i + 1; j < rem.size(); ++j) {
                        u64 g = gcd_u64(rem[i], rem[j]);
                        if (g >= 16 && g <= p.limit && !seen.count(g)) hcnt[g] += 2;
                        u64 diff = (rem[i] > rem[j]) ? (rem[i] - rem[j]) : (rem[j] - rem[i]);
                        if (diff >= 16 && diff <= p.limit && !seen.count(diff) &&
                            bit_len(diff) <= max(bit_len(rem[i]), bit_len(rem[j])) - 2) {
                            hcnt[diff] += diff_w;
                        }
                    }
                }
                vector<pair<double, u64>> hsc;
                for (auto [h, c] : hcnt) {
                    if (c >= 2) hsc.push_back({(double)c * (double)bit_len(h), h});
                }
                sort(hsc.begin(), hsc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int hi = 0; hi < (int)hsc.size() && hi < 2; ++hi) {
                    mitm.build(avail, p.limit, 200);
                    vector<Recipe> hr;
                    if (backward_beam_mitm(hsc[hi].second, mitm, 4, 6, hr)) {
                        for (const auto& r : hr) emit(r.op, r.a, r.b);
                    }
                }
            }
            while (!rem.empty() && rebuilt.size() < 740) {
                mitm.build(avail, p.limit, 220);
                int best_i = -1, best_c = 1e9;
                vector<Recipe> best_r;
                for (int i = 0; i < (int)rem.size(); ++i) {
                    if (seen.count(rem[i])) { best_i = i; best_c = 0; best_r.clear(); break; }
                    vector<Recipe> qr;
                    int qc = mitm.mitm_1_or_2(rem[i], qr);
                    if (qc <= 2 && qc < best_c) {
                        best_c = qc; best_i = i; best_r = move(qr);
                    }
                }
                if (best_i < 0) {
                    int try_lim = min<int>((int)rem.size(), 4);
                    for (int i = 0; i < try_lim; ++i) {
                        vector<Recipe> hr;
                        if (backward_beam_mitm(rem[i], mitm, 4, 8, hr) && (int)hr.size() < best_c) {
                            best_c = (int)hr.size(); best_i = i; best_r = move(hr);
                        }
                    }
                }
                if (best_i < 0) break;
                for (const auto& r : best_r) emit(r.op, r.a, r.b);
                if (!seen.count(rem[best_i])) break;
                rem.erase(rem.begin() + best_i);
            }
        }
        if (!rem.empty()) {
            Dag added_recs;
            if (!rebuild_targets_f1_divmod(p, avail, rem, rng, added_recs, 16, 104)) return {};
            for (const auto& r : added_recs) rebuilt.push_back(r);
        }

        // Merge rebuilt subgraph with base_dag in g_work so Lagrangian + try_drop picks the best hybrid!
        g_work.reset(p, base_dag); auto& g = g_work;
        int injected = 0;
        for (const auto& r : rebuilt) {
            if ((int)g.val.size() >= 766) break;
            if (!g.ids.count(r.out)) { g.add(r.out); ++injected; }
        }
        if (injected == 0) return {};
        ++st.mixes;
        g.build();
        auto opts = g.deletable();
        if (opts.empty()) return {};
        Dag best_m;
        int ntr = min(width, 6);
        for (int h = 0; h < ntr; ++h) {
            ++st.trials;
            auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
            if (!cand.empty() && cand.size() <= job.out.size() + slack + 4) {
                if (cand.size() < job.out.size()) try_pack_and_record(cand, &g, &g.allowed);
                if (best_m.empty() || cand.size() < best_m.size()) best_m = move(cand);
            }
        }
        return best_m;
    };

    auto run_path_relinking = [&](const Dag& A, const Dag& B) -> Dag {
        if (A.empty() || B.empty() || A.size() > 700 || B.size() > 700) return {};
        unordered_set<u64> inA;
        inA.reserve(A.size() * 2 + 16);
        for (u64 x : p.starts) inA.insert(x);
        for (const auto& r : A) inA.insert(r.out);

        unordered_map<u64, int> useB;
        useB.reserve(B.size() * 2 + 16);
        for (const auto& r : B) {
            useB[r.a]++;
            if (r.b != r.a) useB[r.b]++;
        }
        vector<pair<int, u64>> diffB;
        diffB.reserve(B.size());
        for (const auto& r : B) {
            if (!inA.count(r.out)) diffB.push_back({useB[r.out], r.out});
        }
        if (diffB.size() < 4) return {};
        sort(diffB.begin(), diffB.end(), [](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        });

        Dag step_cur = A;
        Dag best_hybrid;
        int nsteps = 3;
        size_t chunk = max<size_t>(2, (diffB.size() + nsteps - 1) / nsteps);
        for (int s = 0; s < nsteps; ++s) {
            size_t lo = (size_t)s * chunk;
            size_t hi = min(diffB.size(), lo + chunk);
            if (lo >= hi) break;
            g_work.reset(p, step_cur); auto& g = g_work;
            for (size_t k = 0; k < hi && (int)g.val.size() < 764; ++k) {
                g.add(diffB[k].second);
            }
            ++st.mixes;
            g.build();
            auto opts = g.deletable();
            if (opts.empty()) break;
            Dag step_best;
            vector<uint8_t> step_allowed;
            int ntry = min(4, max(2, width / 2));
            for (int h = 0; h < ntry; ++h) {
                ++st.trials;
                auto cand = g.sample(opts, rng, h, true, nullptr, &ce_weight);
                if (cand.empty()) continue;
                if (step_best.empty() || cand.size() < step_best.size()) {
                    step_best = move(cand);
                    step_allowed = g.allowed;
                }
            }
            if (step_best.empty()) break;
            if (step_best.size() < job.out.size()) {
                try_pack_and_record(step_best, &g, &step_allowed);
            }
            if (best_hybrid.empty() || step_best.size() < best_hybrid.size()) {
                best_hybrid = step_best;
            }
            if (step_best.size() <= job.out.size() + 2) {
                refset.submit(p, step_best, (int)job.out.size() + 4);
            }
            step_cur = move(step_best);
        }
        return best_hybrid;
    };

    // Keep per-job state. A zero period reproduces the original move set.
    const char* six_env=getenv("ELF_SIX_PERIOD");
    const int six_period=six_env ? max(0,atoi(six_env)) : 96;
    six::HostJoin six_join;
    unordered_set<u64> six_seen;
    for(int iter=0;iter<total_budget && job.out.size()>p.needed_targets.size();++iter) {
        ++st.epochs;
        if(six_period && iter>0 && iter%six_period==0 && stagnation>=4) {
            // Alternate the incumbent with a drifting replica. A neutral patch
            // is fed to a hot walker without displacing a verified champion.
            const Dag& src=(iter/six_period)%2 ? rep[2] : best;
            const u64 trial=mix64(seed+iter);
            const auto src_sig=signature(src);
            six_seen.insert(src_sig);
            bool won=false, drifted=false;
            for(auto& cut:six::cuts(p,src,trial,2)) {
                ++st.six_cuts;
                auto answers=six::rebuild(p,cut,trial,12,2,six_join);
                for(auto& d:answers) {
                    if(!six_seen.insert(signature(d)).second) continue;
                    ++st.six_candidates;
                    int prev_len=(int)job.out.size();
                    if((int)d.size()<prev_len && try_pack_and_record(d,nullptr,nullptr)) {
                        st.six_saved+=prev_len-(int)job.out.size();
                        won=true;
                        break;
                    }
                    if(!drifted && (int)d.size()==prev_len && d.size()<=rep[3].size()) {
                        refset.submit(p,d,prev_len+4);
                        rep[3]=d;
                        rep_skel[3]=extract_intermediates(p,d);
                        drifted=true;
                        ++st.six_neutral;
                    }
                }
                if(won) break;
            }
        }
        bool final_quench = (total_budget >= 8 && iter >= (total_budget * 4) / 5);
        double progress = double(iter) / double(max(1, total_budget - 1));

        int nested_ceil = (int)job.out.size() + max(2, 8 - int(progress * 6.0));
        if (iter > 0 && iter % 6 == 0) {
            refset.shrink_ceiling(nested_ceil);
            update_ce_weights();
        }

        int rid = 0;
        if (!final_quench) {
            int rmod = iter % 5;
            rid = (rmod <= 1) ? 0 : (rmod - 1); // 0, 0, 1, 2, 3
        }
        Dag& cur = rep[rid];

        if (!final_quench && iter > 0 && iter % 4 == 0) {
            for (int r = 0; r < NREP - 1; ++r) {
                ++pt_tries[r];
                double dE = double((int)rep[r].size() - (int)rep[r + 1].size());
                double dB = rep_beta[r] - rep_beta[r + 1];
                double arg = dB * dE;
                if (arg >= 0.0 || rng.uniform() < exp(arg)) {
                    ++pt_acc[r];
                    swap(rep[r], rep[r + 1]);
                    swap(rep_skel[r], rep_skel[r + 1]);
                }
            }
            // Feedback-Optimized PT beta adaptation every 16 iterations
            if (iter % 16 == 0) {
                for (int r = 0; r < NREP - 1; ++r) {
                    if (pt_tries[r] < 2) continue;
                    double rate = double(pt_acc[r]) / double(pt_tries[r]);
                    if (rate < 0.20) {
                        rep_beta[r + 1] = min(rep_beta[r] * 0.85, rep_beta[r + 1] * 1.18);
                    } else if (rate > 0.65) {
                        rep_beta[r + 1] = max(0.15, rep_beta[r + 1] * 0.84);
                    }
                    pt_tries[r] = 0;
                    pt_acc[r] = 0;
                }
            }
        }

        if(!final_quench && stagnation > 0 && stagnation % 4 == 0) {
            deposit_hub_penalty(cur);
        }

        // Luby Universal Restart Schedule (cold/warm replicas only; keep hot/WL rid>=2 on unbroken long-horizon drift)
        if(rid < 2 && stagnation >= restart_limit) {
            if(!final_quench && rng.uniform() < 0.72) {
                const Dag* pole = refset.pick_guiding_pole(p, cur, rng);
                cur = pole ? *pole : best;
            } else {
                cur = best;
            }
            rep_skel[rid] = extract_intermediates(p, cur);
            stagnation = 0;
            ++luby_idx;
            restart_limit = max(10, min(max_budget, 10 * luby_seq(luby_idx)));
        } else if (rid >= 2 && !final_quench && stagnation >= 160) {
            const Dag* pole = refset.pick_guiding_pole(p, cur, rng);
            if (pole) {
                cur = *pole;
                rep_skel[rid] = extract_intermediates(p, cur);
            }
            stagnation = 0;
        }

        int arm = final_quench ? 0 : bandit.select(rng);
        bool do_basin_hop = (!final_quench && slack > 0 && ((stagnation > 0 && stagnation % 6 == 0) || rid >= 2));

        // Arm 4: CMSA + String Relaxation + Path Relinking + GPX2 Partition Crossover + Cut-and-Splice
        if(arm == 4 && !final_quench) {
            int before_rec = st.records;
            int mode = iter % 6;
            Dag hybrid;
            if (mode == 5 || (stagnation >= 8 && rid >= 2) || (slack >= 5 && stagnation >= 6)) {
                hybrid = run_macro_lns(cur);
            } else if (mode == 0) {
                hybrid = run_cmsa_merge(cur);
            }
            if (hybrid.empty()) {
                const Dag* pole = refset.pick_guiding_pole(p, cur, rng);
                if (pole) {
                    hybrid = (mode == 1) ? run_string_relaxation(cur, *pole)
                           : (mode == 2) ? run_path_relinking(cur, *pole)
                           : (mode == 3) ? run_partition_crossover(cur, *pole)
                                         : run_cut_and_splice(cur, *pole);
                }
            }
            if (!hybrid.empty()) {
                double rwd = (st.records > before_rec) ? 3.5 : 0.0;
                u64 hsig = signature(hybrid);
                bool known = refset.is_known_basin(p, hybrid);
                if(hybrid.size() <= (size_t)nested_ceil &&
                   refset.submit(p, hybrid, nested_ceil)) {
                    rwd += 1.0;
                }
                if(!known) kick_cones = 2;
                size_t acc_lim = cur.size() + ((!known && slack >= 5 && stagnation >= 6) ? (size_t)min(slack - 2, 3) : 0);
                if(hybrid.size() <= acc_lim && !visited.count(hsig)) {
                    rwd += 0.35;
                    visited.insert(hsig);
                    cur = move(hybrid);
                    rep_skel[rid] = extract_intermediates(p, cur);
                }
                bandit.update(arm, rwd);
                if(st.records == before_rec) ++stagnation;
                if(!hot_promoted && hot_rounds>0 && iter+1==rounds) {
                    int puzzle_slack=(int)job.out.size()-(int)p.needed_targets.size();
                    if(st.records>0 || st.failures>0 || puzzle_slack>=110) {
                        total_budget=min(max_budget, rounds+hot_rounds);
                        hot_promoted=true;
                    }
                }
                continue;
            } else {
                arm = 0;
            }
        }

        g_work.reset(p, cur); auto& g = g_work;
        bridges.expand(g,cur,rng,st,width,arm, final_quench ? 2 : (rid >= 2 ? max(3, kick_cones) : kick_cones));
        if(explore && (arm == 2 || iter % 3 == 0 || do_basin_hop)) motifs(g,rng,width);
        if(!final_quench && rid >= 2) {
            algebraic_neutral_expand(g, cur, rng, rid == 3 ? 64 : 44);
        }

        bool mix = false;
        if(do_basin_hop || (donors.size() > 1 && iter % 4 == 2)) {
            const Dag* pole = refset.pick_guiding_pole(p, cur, rng);
            if(pole && pole->size() <= 768 && rng.uniform() < 0.72) {
                for(auto& r : *pole) g.add(r.out);
                ++st.mixes;
                mix = true;
            } else if(donors.size() > 1) {
                auto& other = donors[rng.randint(1,(int)donors.size()-1)];
                if(other.size() <= 768) {
                    for(auto& r : other) g.add(r.out);
                    ++st.mixes;
                    mix = true;
                }
            }
        }

        g.build();
        auto opts=g.deletable();
        if(opts.empty()) { ++stagnation; bandit.update(arm, 0.0); continue; }

        vector<int> forced_drop;
        if (do_basin_hop && !final_quench) {
            for (u64 hv : top_hub_vals(cur, min(4, kick_cones))) {
                auto it = g.ids.find(hv);
                if (it != g.ids.end()) forced_drop.push_back(it->second);
            }
        }

        double j_perp = final_quench ? 0.0 : (0.04 + 0.20 * progress);
        int peer_rep = (rid == 0) ? 1 : (rid == 1 ? 0 : 1);

        Dag next;
        vector<uint8_t> next_allowed;
        double rank=1e30;
        int ntry=width;
        if(opts.size()>160) ntry=min(width,5);
        int eff_slack = final_quench ? 0 : (rid == NREP - 1 ? slack + 3 : (rid == 2 ? slack + 1 : slack));

        for(int h=0;h<ntry;h++) {
            ++st.trials;
            const vector<int>* fptr = (!forced_drop.empty() && h % 2 == 0) ? &forced_drop : nullptr;
            const unordered_map<u64, double>* ce_ptr = (!final_quench || mix) ? &ce_weight : nullptr;
            auto cand=g.sample(opts,rng,h,mix,fptr,ce_ptr);
            if(cand.size()>job.out.size()+eff_slack) continue;
            u64 sig=signature(cand);
            bool seen=visited.count(sig);
            double score=double(cand.size())+rng.uniform()*0.22;
            if(!final_quench) {
                score += gls_penalty_score(cand);
                if (rid < 2 && j_perp > 0.0 && !rep_skel[peer_rep].empty()) {
                    double d_peer = 1.0 - jaccard_sorted(extract_intermediates(p, cand), rep_skel[peer_rep]);
                    score += j_perp * d_peer;
                }
            }
            if(cand.size()>=44) {
                int peak=estimate_peak_regs(p,cand);
                if(peak>48) score+=0.45*double(peak-48);
                else if(peak>44) score+=0.03*double(peak-44);
            }
            if(seen) score+=0.8;
            if(eff_slack>0 && (do_basin_hop || iter%6==1) && !seen && cand.size()>cur.size()) score-=1.2;
            if(score<rank) {
                next=move(cand);
                next_allowed=g.allowed;
                rank=score;
            }
        }
        if(next.empty()) { ++stagnation; bandit.update(arm, 0.0); continue; }

        if(do_basin_hop && next.size() > cur.size() && next.size() <= job.out.size() + eff_slack) {
            auto quenched = vnd_quench(next, max(3, width / 2));
            if(quenched.size() < next.size()) {
                next = move(quenched);
                next_allowed.clear();
            }
            if(refset.is_known_basin(p, next)) {
                kick_cones = min(5, kick_cones + 1);
            } else {
                kick_cones = 2;
            }
        }

        int delta=(int)next.size()-(int)cur.size();
        u64 sig=signature(next);
        double arm_reward = 0.0;
        bool pack_failed=false;

        if(next.size()<job.out.size()) {
            if(try_pack_and_record(next, &g, &next_allowed)) {
                arm_reward += 3.0;
            } else {
                pack_failed = true;
            }
        } else {
            ++stagnation;
            if((int)next.size() <= nested_ceil && refset.submit(p, next, nested_ceil)) {
                arm_reward += 1.0;
                kick_cones = 2;
            } else if(delta <= 0 && !visited.count(sig)) {
                arm_reward += 0.25;
            }
        }
        bandit.update(arm, arm_reward);

        if(!hot_promoted && hot_rounds>0 && iter+1==rounds) {
            int puzzle_slack=(int)job.out.size()-(int)p.needed_targets.size();
            if(st.records>0 || st.failures>0 || puzzle_slack>=110) {
                total_budget=min(max_budget, rounds+hot_rounds);
                hot_promoted=true;
            }
        }

        if(pack_failed && rng.uniform()>0.15) continue;

        bool accept = false;
        if (rid == NREP - 1 && !final_quench) {
            auto [oe, od] = wl_bins(cur);
            auto [ne, nd] = wl_bins(next);
            ++wl_steps;
            double eff_f = max(0.025, min(wl_f, 4.0 / double(wl_steps + 4)));
            double log_p = wl_lng[oe][od] - wl_lng[ne][nd];
            if (delta <= 0 || log_p >= 0.0 || rng.uniform() < exp(log_p)) {
                accept = true;
                double wt_bump = eff_f * exp(-wl_lng[ne][nd] / 6.0);
                wl_lng[ne][nd] += wt_bump;
            } else {
                double wt_bump = eff_f * exp(-wl_lng[oe][od] / 6.0);
                wl_lng[oe][od] += wt_bump;
            }
        } else {
            double phase=double(stagnation % max(1, restart_limit))/double(max(1, restart_limit-1));
            double base_t = (rid == 0) ? 0.30 : (rid == 1 ? 0.85 : 1.65);
            double temp = final_quench ? 0.01 : base_t * pow(0.15, phase);
            if (delta < 0) accept = true;
            else if (delta == 0) accept = (eff_slack > 0 && !visited.count(sig));
            else accept = (eff_slack > 0 && rng.uniform() < exp(-delta / temp));
        }

        if(!accept) continue;
        if(delta>0) ++st.uphill;
        if(!delta) ++st.neutral;
        visited.insert(sig);
        cur=move(next);
        rep_skel[rid] = extract_intermediates(p, cur);
    }
    // Finish separately, leaving the baseline random trajectory untouched
    // on short runs. Recompute cuts after a gain to avoid stale dependencies.
    vector<Dag> six_donors;
    for(int pass=0;six_period && pass<2;++pass) {
        Dag src=prune_recipes(p,replay_to_recipes(p,job.out));
        six_seen.insert(signature(src));
        bool won=false;
        u64 trial=mix64(seed+pass);
        for(auto& cut:six::cuts(p,src,trial,4)) {
            ++st.six_cuts;
            for(auto& d:six::rebuild(p,cut,trial,24,3,six_join)) {
                if(!six_seen.insert(signature(d)).second) continue;
                ++st.six_candidates;
                int prev_len=(int)job.out.size();
                if((int)d.size()<prev_len && pack(job,d,trial)) {
                    st.six_saved+=prev_len-(int)job.out.size();
                    best=d;
                    won=true;
                    break;
                }
                if(d.size()==job.out.size() && six_donors.size()<4) six_donors.push_back(move(d));
            }
            if(won) break;
        }
        if(!won) break;
    }
    // V3 operates on a verified incumbent after the existing random walk.
    const int pairs=shared::setting("ELF_V3_PAIRS",4,64);
    const int triples=shared::setting("ELF_V3_TRIPLES",2,32);
    const int window=shared::setting("ELF_WINDOW",8,24);
    for(int pass=0;pass<2 && (pairs||triples);++pass) {
        Dag src=prune_recipes(p,replay_to_recipes(p,job.out));
        if(src.size()+p.starts.size()>512) break;
        shared::Plan plan(p,src);
        six_seen.insert(signature(src));
        bool won=false;
        for(int kind=0;kind<2 && !won;++kind) {
            auto& groups=kind?plan.triples:plan.pairs;
            int cap=min(int(groups.size()),kind?triples:pairs);
            for(int g=0;g<cap && !won;++g) {
                auto& q=groups[g];
                ++st.v3_groups;
                st.v3_shared+=(q.extra>0);
                for(auto& d:shared::rebuild(p,src,plan,q,window)) {
                    if(!six_seen.insert(signature(d)).second) continue;
                    ++st.v3_candidates;
                    int before=int(job.out.size());
                    if(int(d.size())<before && pack(job,d,mix64(seed+g+pass*73))) {
                        st.v3_saved+=before-int(job.out.size());
                        best=d; won=true; break;
                    }
                    if(int(d.size())==before && six_donors.size()<8)
                        six_donors.push_back(move(d));
                }
            }
        }
        if(!won) break;
    }
    // Export distinct verified Donor-Retaining Pool (RefSet quality + diverse + MAP-Elites grid + replicas)
    // so downstream GPU AHC Merge + CUDA Island GA receives ALL freshly drifted near-length diverse variants!
    unordered_set<u64> seen_pool;
    seen_pool.insert(signature(best));
    job.pool.clear();
    job.pool.push_back(job.out);
    auto try_export_dag = [&](const Dag& d, int max_slack_exp) {
        if ((int)job.pool.size() >= 24) return;
        if (d.empty() || (int)d.size() > (int)job.out.size() + max_slack_exp) return;
        u64 s = signature(d);
        if (seen_pool.count(s)) return;
        Program pr;
        if (schedule_and_allocate(p, d, pr, 12, rng.next()) && verify_program(p, pr)) {
            if ((int)pr.size() <= (int)job.out.size() + max_slack_exp) {
                seen_pool.insert(s);
                job.pool.push_back(move(pr));
            }
        }
    };
    for(const auto& d:six_donors) {
        size_t before=job.pool.size();
        try_export_dag(d,0);
        if(job.pool.size()>before) ++st.six_neutral;
    }
    for (const auto& e : refset.quality) try_export_dag(e.dag, 3);
    for (const auto& e : refset.diverse) try_export_dag(e.dag, 4);
    for (int rb = 0; rb < RefSet::REG_BINS; ++rb)
        for (int mb = 0; mb < RefSet::MUL_BINS; ++mb)
            for (int ab = 0; ab < RefSet::ALG_BINS; ++ab)
                if (refset.grid_used[rb][mb][ab]) try_export_dag(refset.grid[rb][mb][ab].dag, 4);
    for (int r = 0; r < NREP; ++r) try_export_dag(rep[r], 6);
}
}
