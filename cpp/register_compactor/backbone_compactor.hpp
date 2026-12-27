#pragma once

#include "alns_core.hpp"
#include "optimizer_core.hpp"
#include "frontier_bridge.hpp"

namespace tumbleweed {

// ============================================================================
// v24: Exact Multi-Constant Backbone Compaction (Shortest Addition/Mul Chain Micro-Solver)
// Decouples the small/medium constant sub-DAG (<= thresh) from large ops and compacts
// it jointly via Multi-Target Backward-Hit Greedy + Dedicated Mini-Puzzle ALNS (F1+F2).
// ============================================================================
inline std::vector<DagNode> compact_small_constant_backbone(
    const Puzzle& puz,
    const std::vector<DagNode>& dag,
    uint64_t seed = 4242,
    const std::vector<u64>& thresholds = {200000ULL, 2000000ULL, 20000000ULL}) {
    if (dag.size() < 12) return dag;
    std::vector<DagNode> best = dag;
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_set<u64> orig_tset(puz.targets.begin(), puz.targets.end());
    std::mt19937_64 rng(seed);

    for (u64 thresh : thresholds) {
        // Partition `best` into small_dag (out <= thresh and all ancestors <= thresh) and big_dag
        std::unordered_set<u64> big_vals;
        std::vector<DagNode> small_dag, big_dag;
        for (const auto& vi : best) {
            if (vi.out > thresh || big_vals.count(vi.va) || big_vals.count(vi.vb)) {
                big_vals.insert(vi.out);
                big_dag.push_back(vi);
            } else {
                small_dag.push_back(vi);
            }
        }
        if (small_dag.size() < 8 || big_dag.empty()) continue;

        // Collect required outputs C_out of small_dag:
        // (1) any original target in small_dag, and (2) any operand of big_dag that is in small_dag
        std::unordered_set<u64> small_outs;
        for (const auto& vi : small_dag) small_outs.insert(vi.out);
        std::unordered_set<u64> c_out_set;
        for (const auto& vi : small_dag) {
            if (orig_tset.count(vi.out)) c_out_set.insert(vi.out);
        }
        for (const auto& vi : big_dag) {
            if (small_outs.count(vi.va) && !start_set.count(vi.va)) c_out_set.insert(vi.va);
            if (small_outs.count(vi.vb) && !start_set.count(vi.vb)) c_out_set.insert(vi.vb);
        }
        if (c_out_set.size() < 4 || c_out_set.size() >= small_dag.size()) continue;

        std::vector<u64> c_out(c_out_set.begin(), c_out_set.end());
        std::sort(c_out.begin(), c_out.end());

        // Construct decoupled mini-puzzle for the small/medium constant backbone
        Puzzle mini;
        mini.id = puz.id + "_backbone";
        mini.starts = puz.starts;
        mini.limit = std::min<u64>(puz.limit, std::max<u64>(thresh * 4ULL, c_out.back() * 4ULL));
        mini.targets = c_out;

        // Phase A: Joint Multi-Constant Backward-Hit Greedy Chain Builder (8 restarts)
        std::vector<DagNode> best_small = small_dag;
        auto& pad = thread_scratchpad();
        auto& mf1 = pad.f1;
        auto& mf2 = pad.f2;

        for (int r = 0; r < 8; ++r) {
            std::vector<DagNode> mdag;
            std::vector<u64> avail = mini.starts;
            std::unordered_set<u64> avail_set(mini.starts.begin(), mini.starts.end());
            std::unordered_set<u64> rem(c_out.begin(), c_out.end());
            for (u64 s : mini.starts) rem.erase(s);

            auto add_step = [&](Op op, u64 a, u64 b, u64 out) -> bool {
                if (avail_set.count(out)) { rem.erase(out); return true; }
                if (!avail_set.count(a) || !avail_set.count(b)) return false;
                auto chk = eval_op(op, a, b, mini.limit);
                if (!chk || *chk != out) return false;
                mdag.push_back({op, a, b, out});
                avail_set.insert(out);
                avail.push_back(out);
                rem.erase(out);
                return true;
            };

            int guard = 0;
            while (!rem.empty() && mdag.size() < best_small.size() && ++guard < 80) {
                alns_detail::build_one_op_frontier(mini, avail, avail_set, mf1, rng);
                // 1) Immediately grab any remaining constant in C_out that is 1-op away (0 helper cost!)
                bool took_direct = false;
                std::vector<u64> rem_vec(rem.begin(), rem.end());
                if (r > 0) std::shuffle(rem_vec.begin(), rem_vec.end(), rng);
                for (u64 c : rem_vec) {
                    if (const OneOpRecipe* s1 = mf1.find(c)) {
                        if (add_step(s1->op, s1->a, s1->b, c)) {
                            took_direct = true;
                            break;
                        }
                    }
                }
                if (took_direct) continue;

                // 2) Joint Multi-Target Backward Hit: find m in F1 that hits the MOST remaining constants in B1(c)!
                std::unordered_map<u64, int> hit_cnt;
                hit_cnt.reserve(512);
                for (u64 c : rem_vec) {
                    for (u64 a : avail) {
                        if (a == 0) continue;
                        if (c > a && mf1.find(c - a)) hit_cnt[c - a]++;
                        if (c <= mini.limit - a && mf1.find(c + a)) hit_cnt[c + a]++;
                        if (a > c && mf1.find(a - c)) hit_cnt[a - c]++;
                        if (a > 1 && c % a == 0 && mf1.find(c / a)) hit_cnt[c / a]++;
                        if (a > 1 && a <= 32 && static_cast<u128>(c) * a <= mini.limit && mf1.find(c * a)) hit_cnt[c * a]++;
                    }
                }
                u64 best_m = 0;
                int best_h = 0;
                for (const auto& [m, cnt] : hit_cnt) {
                    int score = cnt * 10 + (r > 0 ? static_cast<int>(rng() % 5) : 0);
                    if (score > best_h) { best_h = score; best_m = m; }
                }
                if (best_m != 0) {
                    if (const OneOpRecipe* sm = mf1.find(best_m)) {
                        if (add_step(sm->op, sm->a, sm->b, best_m)) continue;
                    }
                }

                // 3) Fallback: bridge one remaining constant via F1+F2 hash-bridge
                alns_detail::build_two_op_frontier(mini, avail, avail_set, mf1, mf2, rng);
                u64 pick_c = rem_vec[rng() % rem_vec.size()];
                if (!alns_detail::synthesize_single_target_randomized(mini, pick_c, mdag, avail, avail_set, mf1, rng, &mf2)) {
                    break;
                }
                rem.erase(pick_c);
            }
            if (rem.empty()) {
                mdag = global_peephole_collapse(mini, std::move(mdag));
                if (mdag.size() < best_small.size()) best_small = std::move(mdag);
            }
        }

        // Phase B: Fast Dedicated ALNS on the mini-puzzle C_out (500 iters, takes ~0.3s!)
        AlnsConfig mcfg;
        mcfg.iterations = 500;
        mcfg.max_destroy_k = 4;
        mcfg.seed = seed ^ thresh;
        auto alns_small = run_value_dag_alns(mini, best_small, mcfg);
        if (!alns_small.empty() && alns_small.size() < best_small.size()) {
            best_small = std::move(alns_small);
        }

        if (best_small.size() < small_dag.size()) {
            // Splice compacted small/medium backbone in front of big_dag!
            std::vector<DagNode> merged = best_small;
            std::unordered_set<u64> mset(puz.starts.begin(), puz.starts.end());
            for (const auto& vi : merged) mset.insert(vi.out);
            for (const auto& vi : big_dag) {
                if (!mset.count(vi.out)) {
                    merged.push_back(vi);
                    mset.insert(vi.out);
                }
            }
            merged = global_peephole_collapse(puz, std::move(merged));
            std::unordered_set<u64> cov(puz.starts.begin(), puz.starts.end());
            for (const auto& vi : merged) cov.insert(vi.out);
            bool all_cov = true;
            for (u64 tv : puz.targets) if (!cov.count(tv)) { all_cov = false; break; }
            if (all_cov && merged.size() < best.size()) {
                best = std::move(merged);
            }
        }
    }
    return best;
}

} // namespace tumbleweed
