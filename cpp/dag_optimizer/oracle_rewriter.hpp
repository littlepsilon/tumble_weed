#pragma once
// include/elf/v3_oracle_rewrite.hpp
// Pillar (b) + v3 CPU Deep-Oracle Structural Cone Rewriter (v29.2)
//
// Combines v3's L2-resident FlatHT (cost-0 pool K + cost-1 pool K1 = K op K)
// with:
//   (1) Cycle-safe ALL-NODE exclusive cone replacement (targets AND internal nodes),
//   (2) Cost 1..4 Deep Euclidean / Ratio-Peel Oracle:
//         - 1-op: a op b  (a, b in K)
//         - 2-op: a*b +- c, (a op b) op c, X*q +- r (q,r in K)
//         - 3-op: X*q +- r (one in K1, one in K), (X +- r)*q (r in K1, q in K),
//                 (a op b) * (c op d) ... via K1
//         - 4-op: X*q +- r (both q in K1 and r in K1), (X +- r)*q (q in K1, r in K1)
//   (3) Multi-node neutral structural hops (Pillar (a)+(b)+(c)):
//         when ops tie, prefer fewer '*', fewer small/med intermediates,
//         more large shared-anchor (>10^8) & target reuse, and shorter live span.

#include "optimizer_core.hpp"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

// L2-resident open-addressing hash table storing value -> (cost, recipe_idx)
struct L2OracleHT {
    struct Slot {
        u64 key = 0;
        uint32_t gen = 0;
        uint32_t rec = 0; // index into K1 recipe table (or 0xFFFFFFFF for K0)
        uint8_t cost = 255;
    };
    std::vector<Slot> tab;
    uint32_t mask = 0;
    uint32_t gen = 1;
    uint32_t cnt = 0;
    uint32_t cap_lim = 0;

    static inline uint64_t mix64(u64 x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void init(int bits = 16) {
        size_t n = size_t(1) << bits;
        if (tab.size() != n) tab.assign(n, Slot{});
        mask = uint32_t(n - 1);
        cap_lim = uint32_t((n * 7) / 10);
        clear();
    }

    void clear() {
        gen++;
        if (gen == 0) {
            std::fill(tab.begin(), tab.end(), Slot{});
            gen = 1;
        }
        cnt = 0;
    }

    inline bool insert(u64 k, uint8_t cost, uint32_t rec) noexcept {
        if (k == 0 || cnt >= cap_lim) return false;
        uint32_t idx = uint32_t(mix64(k)) & mask;
        for (uint32_t p = 0; p < 24; ++p) {
            Slot& s = tab[(idx + p) & mask];
            if (s.gen != gen) {
                s.key = k; s.gen = gen; s.cost = cost; s.rec = rec;
                cnt++;
                return true;
            }
            if (s.key == k) {
                if (cost < s.cost) { s.cost = cost; s.rec = rec; }
                return false;
            }
        }
        return false;
    }

    inline const Slot* find(u64 k) const noexcept {
        if (k == 0 || tab.empty()) return nullptr;
        uint32_t idx = uint32_t(mix64(k)) & mask;
        for (uint32_t p = 0; p < 24; ++p) {
            const Slot& s = tab[(idx + p) & mask];
            if (s.gen != gen) return nullptr;
            if (s.key == k) return &s;
        }
        return nullptr;
    }
};

struct StructuralScore {
    int ops = 0;
    int mul_cnt = 0;
    int small_med = 0;
    int big_anchor_uses = 0;
    int target_reuse = 0;

    bool strictly_better_than(const StructuralScore& o, bool allow_neutral_struct) const {
        if (ops != o.ops) return ops < o.ops;
        if (!allow_neutral_struct) return false;
        int sa = mul_cnt * 4 + small_med * 2 - big_anchor_uses * 3 - target_reuse * 2;
        int sb = o.mul_cnt * 4 + o.small_med * 2 - o.big_anchor_uses * 3 - o.target_reuse * 2;
        return sa < sb;
    }
};

inline StructuralScore evaluate_structural_score(const Puzzle& puz, const std::vector<DagNode>& dag) {
    StructuralScore sc;
    sc.ops = (int)dag.size();
    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    std::unordered_map<u64, int> big_uses;
    for (const auto& nd : dag) {
        if (nd.op == Op::Mul) sc.mul_cnt++;
        if (nd.out <= 100000000ULL) sc.small_med++;
        if (nd.va > 100000000ULL) big_uses[nd.va]++;
        if (nd.vb > 100000000ULL) big_uses[nd.vb]++;
        if (tset.count(nd.va)) sc.target_reuse++;
        if (tset.count(nd.vb)) sc.target_reuse++;
    }
    for (const auto& kv : big_uses) {
        if (kv.second >= 2) sc.big_anchor_uses += kv.second;
    }
    return sc;
}

// Compute exclusive fan-in cone of ANY node `root_idx` (target OR internal node!).
// A node `i` is in `root_idx`'s exclusive cone iff:
//   - `i == root_idx` OR `i` is an ancestor of `root_idx` that is NOT a target (unless i==root_idx),
//   - AND `i` is NOT needed by any node outside `root_idx`'s exclusive cone (nor by any other target).
// Also computes `forbidden` = transitive downstream of `root_idx` (cannot be used as inputs to
// resynthesize `root_idx`, otherwise a cycle would form!).
inline void compute_node_cone_and_forbidden(
    const Puzzle& puz,
    const std::vector<DagNode>& dag,
    int root_idx,
    std::vector<int>& out_cone,
    std::vector<uint8_t>& out_forbidden) {
    int n = (int)dag.size();
    out_cone.clear();
    out_forbidden.assign(n, 0);

    std::unordered_map<u64, int> prod;
    prod.reserve(n * 2 + 16);
    for (int i = 0; i < n; ++i) prod[dag[i].out] = i;

    std::unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());

    // 1) Build adjacency (consumers of each node)
    std::vector<std::vector<int>> consumers(n);
    for (int i = 0; i < n; ++i) {
        auto ita = prod.find(dag[i].va);
        if (ita != prod.end()) consumers[ita->second].push_back(i);
        if (dag[i].vb != dag[i].va) {
            auto itb = prod.find(dag[i].vb);
            if (itb != prod.end()) consumers[itb->second].push_back(i);
        }
    }

    // 2) Mark transitive downstream of root_idx as forbidden (cycle prevention)
    std::vector<int> q;
    q.push_back(root_idx);
    out_forbidden[root_idx] = 1;
    for (size_t qi = 0; qi < q.size(); ++qi) {
        int u = q[qi];
        for (int v : consumers[u]) {
            if (!out_forbidden[v]) {
                out_forbidden[v] = 1;
                q.push_back(v);
            }
        }
    }

    // 3) Compute exclusive cone of root_idx:
    // Start with cone = {root_idx}. Iteratively add an ancestor `p` of a cone node
    // if `p` is NOT a target and ALL consumers of `p` are already in `cone`.
    std::vector<uint8_t> in_cone(n, 0);
    in_cone[root_idx] = 1;
    out_cone.push_back(root_idx);

    std::vector<int> cand_stack;
    auto push_parents = [&](int u) {
        auto ita = prod.find(dag[u].va);
        if (ita != prod.end() && !in_cone[ita->second]) cand_stack.push_back(ita->second);
        auto itb = prod.find(dag[u].vb);
        if (itb != prod.end() && !in_cone[itb->second]) cand_stack.push_back(itb->second);
    };
    push_parents(root_idx);

    while (!cand_stack.empty()) {
        int p = cand_stack.back();
        cand_stack.pop_back();
        if (in_cone[p]) continue;
        if (tset.count(dag[p].out)) continue; // never delete another target
        bool all_in = true;
        for (int c : consumers[p]) {
            if (!in_cone[c]) { all_in = false; break; }
        }
        if (all_in) {
            in_cone[p] = 1;
            out_cone.push_back(p);
            out_forbidden[p] = 1;
            push_parents(p);
        }
    }
    std::sort(out_cone.begin(), out_cone.end());
}

// Helper: build K1 = K op K into L2OracleHT (cost 0 for K, cost 1 for K1).
// Stores exact recipes so any value in K1 can be materialized in 1 op!
struct K1Pool {
    L2OracleHT ht;
    std::vector<DagNode> k1_recipes;

    void build(const std::vector<u64>& K, u64 L, int max_k1_nodes = 28000) {
        ht.init(16); // 65536 slots -> fits comfortably in L2 cache (~1MB)
        k1_recipes.clear();
        k1_recipes.reserve(max_k1_nodes);

        for (u64 v : K) {
            ht.insert(v, 0, 0xFFFFFFFFU);
        }

        // Prioritize adding K1 combinations:
        // Pass 1: all pairs with + and - (cheapest, non-mul, Pillar (a)!)
        // Pass 2: all pairs with * and /
        int n = (int)K.size();
        auto try_add = [&](Op op, u64 a, u64 b, u64 r) {
            if (r == 0 || r > L) return;
            if ((int)k1_recipes.size() >= max_k1_nodes) return;
            if (ht.find(r) != nullptr) return;
            uint32_t id = (uint32_t)k1_recipes.size();
            if (ht.insert(r, 1, id)) {
                k1_recipes.push_back(DagNode{op, a, b, r});
            }
        };

        // Limit quadratic pairs for very large K (keep all K for +- up to 220)
        int lim_add = std::min(n, 220);
        for (int i = 0; i < lim_add && (int)k1_recipes.size() < max_k1_nodes; ++i) {
            u64 a = K[i];
            if (a <= L / 2) try_add(Op::Add, a, a, a + a);
            for (int j = i + 1; j < lim_add; ++j) {
                u64 b = K[j];
                if (a <= L - b) try_add(Op::Add, a, b, a + b);
                if (a > b) try_add(Op::Sub, a, b, a - b);
                else if (b > a) try_add(Op::Sub, b, a, b - a);
            }
        }
        int lim_mul = std::min(n, 180);
        for (int i = 0; i < lim_mul && (int)k1_recipes.size() < max_k1_nodes; ++i) {
            u64 a = K[i];
            if (a > 1 && a <= L / a) try_add(Op::Mul, a, a, a * a);
            for (int j = i + 1; j < lim_mul; ++j) {
                u64 b = K[j];
                if (a > 1 && b > 1 && a <= L / b) try_add(Op::Mul, a, b, a * b);
                if (b > 1 && a >= b && a % b == 0) try_add(Op::Div, a, b, a / b);
                if (a > 1 && b >= a && b % a == 0) try_add(Op::Div, b, a, b / a);
            }
        }
    }

    // Append materialization ops for value `v` (0 ops if in K0, 1 op if in K1). Returns cost or -1.
    inline int cost_of(u64 v) const noexcept {
        const auto* s = ht.find(v);
        return s ? int(s->cost) : -1;
    }

    inline void emit(u64 v, std::vector<DagNode>& out) const {
        const auto* s = ht.find(v);
        if (!s || s->cost == 0) return;
        out.push_back(k1_recipes[s->rec]);
    }
};

// Deep Cost 1..4 v3 CPU Oracle using K0 + K1Pool:
// Finds minimum-op (<= max_new) recipe to synthesize `target` from pool `K`.
// Searches:
//   - Cost 0: target in K0
//   - Cost 1: target in K1
//   - Cost 2: target = x (+|-|*|/) y  where x in K0, y in K1
//   - Cost 2..4 (Euclidean / Ratio Peel):
//       For each x in K0 (x >= 2):
//         q0 = target / x, q1 = q0 + 1
//         For q in {q0, q1} (q >= 1):
//           r = |target - q * x|
//           If q in K0/K1 and (r==0 or r in K0/K1):
//             total_cost = cost(q) + (q>1 ? 1 : 0) + (r>0 ? cost(r)+1 : 0)
//         Also factored form: target = q * (x +- d)  (exact divisor q of target!)
//           For each q in K0 (q >= 2) dividing target:
//             m = target / q; d = |m - x| for x in K0
//             if d in K0/K1: total_cost = cost(d) + 2  (e.g. T3 = 163 * (T2 - 5811)!)
inline bool deep_oracle_resynthesize(
    u64 target, u64 L, int max_new,
    const std::vector<u64>& K,
    const K1Pool& pool,
    std::vector<DagNode>& out_nodes) {
    out_nodes.clear();
    if (max_new < 0 || target == 0 || target > L) return false;

    // Cost 0 or 1 directly from L2OracleHT!
    int c01 = pool.cost_of(target);
    if (c01 == 0) return true;
    if (c01 == 1 && max_new >= 1) {
        pool.emit(target, out_nodes);
        return true;
    }
    if (max_new < 2) return false;

    int best_cost = max_new + 1;
    int best_tie = 1 << 28;
    std::vector<DagNode> best_nodes;

    auto consider = [&](const std::vector<DagNode>& cand) {
        // Deduplicate internal ops if two sub-expressions happened to produce the same value
        std::vector<DagNode> clean;
        clean.reserve(cand.size());
        for (const auto& nd : cand) {
            if (pool.cost_of(nd.out) == 0) continue;
            bool dup = false;
            for (const auto& prev : clean) {
                if (prev.out == nd.out) { dup = true; break; }
            }
            if (!dup) clean.push_back(nd);
        }
        int c = (int)clean.size();
        if (c > max_new || c > best_cost) return;
        int tie = 0;
        for (const auto& nd : clean) {
            if (nd.op == Op::Mul) tie += 4;
            if (nd.out <= 100000000ULL) tie += 2;
            if (nd.va > 100000000ULL) tie -= 3;
            if (nd.vb > 100000000ULL) tie -= 3;
        }
        if (c < best_cost || (c == best_cost && tie < best_tie)) {
            best_cost = c;
            best_tie = tie;
            best_nodes = std::move(clean);
        }
    };

    std::vector<DagNode> tmp;
    tmp.reserve(5);

    // 1) Cost 2: target = x (+|-|*|/) y  with x in K0, y in K1
    for (u64 x : K) {
        // target = x + y -> y = target - x
        if (target > x) {
            u64 y = target - x;
            int cy = pool.cost_of(y);
            if (cy >= 0 && cy + 1 <= best_cost) {
                tmp.clear();
                pool.emit(y, tmp);
                tmp.push_back(DagNode{Op::Add, x, y, target});
                consider(tmp);
            }
        }
        // target = x - y -> y = x - target
        if (x > target) {
            u64 y = x - target;
            int cy = pool.cost_of(y);
            if (cy >= 0 && cy + 1 <= best_cost) {
                tmp.clear();
                pool.emit(y, tmp);
                tmp.push_back(DagNode{Op::Sub, x, y, target});
                consider(tmp);
            }
        }
        // target = y - x -> y = target + x
        if (x <= L - target) {
            u64 y = target + x;
            int cy = pool.cost_of(y);
            if (cy >= 0 && cy + 1 <= best_cost) {
                tmp.clear();
                pool.emit(y, tmp);
                tmp.push_back(DagNode{Op::Sub, y, x, target});
                consider(tmp);
            }
        }
        // target = x * y -> y = target / x (exact)
        if (x > 1 && target % x == 0) {
            u64 y = target / x;
            int cy = pool.cost_of(y);
            if (cy >= 0 && cy + 1 <= best_cost) {
                tmp.clear();
                pool.emit(y, tmp);
                tmp.push_back(DagNode{Op::Mul, x, y, target});
                consider(tmp);
            }
        }
        // target = y / x -> y in [target*x, target*x + x - 1] (try exact target*x)
        if (x > 1 && target <= L / x) {
            u64 y = target * x;
            int cy = pool.cost_of(y);
            if (cy >= 0 && cy + 1 <= best_cost) {
                tmp.clear();
                pool.emit(y, tmp);
                tmp.push_back(DagNode{Op::Div, y, x, target});
                consider(tmp);
            }
        }
    }

    if (best_cost <= 2) {
        out_nodes = std::move(best_nodes);
        return true;
    }

    // 2) Cost 2..4 Euclidean / Ratio Peel: target = q * x +- r  (x in K0, q in K0/K1, r in K0/K1)
    for (u64 x : K) {
        if (x < 2) continue;
        u64 q0 = target / x;
        for (int dq = 0; dq <= 1; ++dq) {
            u64 q = q0 + (u64)dq;
            if (q < 2) continue;
            int cq = pool.cost_of(q);
            if (cq < 0) continue;
            if (q > L / x) continue;
            u64 prod = q * x;
            u64 r = (prod >= target) ? (prod - target) : (target - prod);
            if (r == 0) {
                if (cq + 1 <= best_cost) {
                    tmp.clear();
                    pool.emit(q, tmp);
                    tmp.push_back(DagNode{Op::Mul, q, x, target});
                    consider(tmp);
                }
            } else {
                int cr = pool.cost_of(r);
                if (cr >= 0 && cq + cr + 2 <= best_cost) {
                    tmp.clear();
                    pool.emit(q, tmp);
                    pool.emit(r, tmp);
                    if (pool.cost_of(prod) != 0)
                        tmp.push_back(DagNode{Op::Mul, q, x, prod});
                    if (prod < target) tmp.push_back(DagNode{Op::Add, prod, r, target});
                    else               tmp.push_back(DagNode{Op::Sub, prod, r, target});
                    consider(tmp);
                }
            }
        }
    }

    // 3) Cost 2..4 Factored Peel: target = q * (x +- d)  when q in K0/K1 divides target!
    // Directly catches patterns like T3 = 163 * (T2 - 5811)!
    for (u64 q : K) {
        if (q < 2 || target % q != 0) continue;
        u64 m = target / q; // need m = x +- d
        if (m == 0) continue;
        // Check if m itself is in K0/K1 (already covered in step 1, skip)
        for (u64 x : K) {
            if (x == m) continue;
            u64 d = (x > m) ? (x - m) : (m - x);
            int cd = pool.cost_of(d);
            if (cd >= 0 && cd + 2 <= best_cost) {
                tmp.clear();
                pool.emit(d, tmp);
                if (x < m) tmp.push_back(DagNode{Op::Add, x, d, m});
                else       tmp.push_back(DagNode{Op::Sub, x, d, m});
                tmp.push_back(DagNode{Op::Mul, q, m, target});
                consider(tmp);
            }
        }
    }

    // 4) Cost 3..4 Double-Shift / Product-Plus-Product for small/medium targets:
    //    target = k1_a (+|-) k1_b  where k1_a, k1_b in K1 (cost <= 3!)
    //    Check a bounded subset of K1 (first 4000 recipes) if best_cost > 3 and max_new >= 3
    if (best_cost > 3 && max_new >= 3 && !pool.k1_recipes.empty()) {
        int lim = std::min((int)pool.k1_recipes.size(), 4000);
        for (int i = 0; i < lim; ++i) {
            u64 a = pool.k1_recipes[i].out;
            if (target > a) {
                u64 b = target - a;
                int cb = pool.cost_of(b);
                if (cb >= 0 && cb + 2 <= best_cost) {
                    tmp.clear();
                    tmp.push_back(pool.k1_recipes[i]);
                    pool.emit(b, tmp);
                    tmp.push_back(DagNode{Op::Add, a, b, target});
                    consider(tmp);
                    if (best_cost <= 3) break;
                }
            } else if (a > target) {
                u64 b = a - target;
                int cb = pool.cost_of(b);
                if (cb >= 0 && cb + 2 <= best_cost) {
                    tmp.clear();
                    tmp.push_back(pool.k1_recipes[i]);
                    pool.emit(b, tmp);
                    tmp.push_back(DagNode{Op::Sub, a, b, target});
                    consider(tmp);
                    if (best_cost <= 3) break;
                }
            }
            if (a > 1 && target % a == 0) {
                u64 b = target / a;
                int cb = pool.cost_of(b);
                if (cb >= 0 && cb + 2 <= best_cost) {
                    tmp.clear();
                    tmp.push_back(pool.k1_recipes[i]);
                    pool.emit(b, tmp);
                    tmp.push_back(DagNode{Op::Mul, a, b, target});
                    consider(tmp);
                    if (best_cost <= 3) break;
                }
            }
        }
    }

    if (best_cost <= max_new) {
        out_nodes = std::move(best_nodes);
        return true;
    }
    return false;
}

// Run iterative v3 CPU Deep-Oracle Structural Cone Rewriter across ALL nodes
// (targets AND internal intermediate nodes!) in the DAG.
inline std::vector<DagNode> run_v3_oracle_cone_rewrite(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int max_passes = 8,
    double time_budget_sec = 2.0,
    bool allow_neutral_struct = true) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<DagNode> cur = init_dag;
    if (cur.empty()) return cur;

    StructuralScore cur_sc = evaluate_structural_score(puz, cur);
    K1Pool pool;

    for (int pass = 0; pass < max_passes; ++pass) {
        bool any_change = false;
        std::vector<int> order(cur.size());
        for (size_t i = 0; i < cur.size(); ++i) order[i] = (int)i;
        // Prioritize larger-value nodes and later nodes first (where big anchors & cones live)
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return cur[a].out > cur[b].out;
        });

        for (int idx : order) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= time_budget_sec) return cur;
            if (idx >= (int)cur.size()) continue;

            std::vector<int> cone;
            std::vector<uint8_t> forbidden;
            compute_node_cone_and_forbidden(puz, cur, idx, cone, forbidden);
            int cone_sz = (int)cone.size();
            if (cone_sz < 2) continue;

            // Build available pool K0 = starting_values U {cur[i].out | !forbidden[i]}
            std::vector<u64> K;
            K.reserve(puz.starts.size() + cur.size());
            std::unordered_set<u64> seen;
            for (u64 v : puz.starts) {
                if (seen.insert(v).second) K.push_back(v);
            }
            for (int i = 0; i < (int)cur.size(); ++i) {
                if (!forbidden[i] && seen.insert(cur[i].out).second) {
                    K.push_back(cur[i].out);
                }
            }

            int max_new = std::min(4, allow_neutral_struct ? cone_sz : (cone_sz - 1));
            if (max_new < 1) continue;

            pool.build(K, puz.limit, 24000);
            std::vector<DagNode> repl;
            if (!deep_oracle_resynthesize(cur[idx].out, puz.limit, max_new, K, pool, repl)) {
                continue;
            }
            if ((int)repl.size() > cone_sz) continue;
            if (!allow_neutral_struct && (int)repl.size() >= cone_sz) continue;

            // Construct candidate DAG: keep all non-cone nodes, insert repl before first downstream consumer
            std::vector<uint8_t> in_cone(cur.size(), 0);
            for (int c : cone) in_cone[c] = 1;

            std::vector<DagNode> cand;
            cand.reserve(cur.size() - cone_sz + repl.size());
            // Put all non-forbidden nodes first (guaranteed topological before repl),
            // then repl, then remaining non-cone forbidden (downstream) nodes!
            for (int i = 0; i < (int)cur.size(); ++i) {
                if (!forbidden[i]) cand.push_back(cur[i]);
            }
            for (const auto& r : repl) cand.push_back(r);
            for (int i = 0; i < (int)cur.size(); ++i) {
                if (forbidden[i] && !in_cone[i]) cand.push_back(cur[i]);
            }

            // Prune dead nodes & verify exact target coverage
            auto pruned = alns_detail::prune_dag_to_subset(puz, cand, std::unordered_set<u64>(puz.targets.begin(), puz.targets.end()));
            if (pruned.empty()) continue;
            StructuralScore sc = evaluate_structural_score(puz, pruned);
            if (sc.strictly_better_than(cur_sc, allow_neutral_struct)) {
                cur = std::move(pruned);
                cur_sc = sc;
                any_change = true;
                break; // restart pass on updated DAG
            }
        }
        if (!any_change) break;
    }
    return cur;
}


// Operator 2C: Exact 2-Target Shared-Anchor M in K1 Joint Fusion (Pillar (b)!)
// For pairs of targets (t1, t2) whose joint removal frees >= 4 ops, searches for a SINGLE
// shared anchor M in K1 (1 op from surviving K0) such that BOTH t1 and t2 are 1 op from K0 U {M},
// synthesizing BOTH targets in 3 ops total (saving >= 1 op AND creating a shared anchor!).
inline std::vector<DagNode> run_joint_anchor_fusion(
    const Puzzle& puz,
    const std::vector<DagNode>& init_dag,
    int max_passes = 4,
    double time_budget_sec = 1.5,
    bool allow_neutral_struct = true) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<DagNode> cur = init_dag;
    if (cur.empty() || puz.targets.size() < 2) return cur;

    StructuralScore cur_sc = evaluate_structural_score(puz, cur);
    std::vector<u64> tlist = puz.targets;
    std::sort(tlist.begin(), tlist.end());
    int nt = (int)tlist.size();
    K1Pool pool;

    auto find_1op_from_M = [&](u64 target, u64 M, const std::vector<u64>& K0, const K1Pool& p, DagNode& out) -> bool {
        if (target == M) return false;
        // target = M + x -> x = target - M
        if (target > M && p.cost_of(target - M) == 0) {
            out = DagNode{Op::Add, M, target - M, target}; return true;
        }
        // target = M - x -> x = M - target
        if (M > target && p.cost_of(M - target) == 0) {
            out = DagNode{Op::Sub, M, M - target, target}; return true;
        }
        // target = x - M -> x = target + M
        if (M <= puz.limit - target && p.cost_of(target + M) == 0) {
            out = DagNode{Op::Sub, target + M, M, target}; return true;
        }
        // target = M * x
        if (M > 1 && target % M == 0 && p.cost_of(target / M) == 0) {
            out = DagNode{Op::Mul, M, target / M, target}; return true;
        }
        // target = M / x
        if (M > target && M % target == 0 && p.cost_of(M / target) == 0) {
            out = DagNode{Op::Div, M, M / target, target}; return true;
        }
        // target = x / M
        if (M > 1 && target <= puz.limit / M && p.cost_of(target * M) == 0) {
            out = DagNode{Op::Div, target * M, M, target}; return true;
        }
        (void)K0;
        return false;
    };

    for (int pass = 0; pass < max_passes; ++pass) {
        bool improved = false;
        for (int i = 0; i < nt && !improved; ++i) {
            for (int j = i + 1; j < nt && !improved; ++j) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= time_budget_sec) return cur;

                u64 t1 = tlist[i], t2 = tlist[j];
                std::unordered_set<u64> keep_t;
                for (u64 t : tlist) if (t != t1 && t != t2) keep_t.insert(t);

                auto base = alns_detail::prune_dag_to_subset(puz, cur, keep_t);
                int freed = (int)cur.size() - (int)base.size();
                if (freed < (allow_neutral_struct ? 3 : 4)) continue;

                std::vector<u64> K0;
                std::unordered_set<u64> seen;
                for (u64 v : puz.starts) if (seen.insert(v).second) K0.push_back(v);
                for (const auto& nd : base) if (seen.insert(nd.out).second) K0.push_back(nd.out);
                if (seen.count(t1) || seen.count(t2)) continue;

                pool.build(K0, puz.limit, 24000);

                // Generate candidate shared anchors M in K1 such that t1 = M op x (x in K0)
                std::vector<std::pair<u64, DagNode>> cands;
                auto try_M = [&](u64 M, Op op, u64 a, u64 b) {
                    if (M == 0 || M > puz.limit) return;
                    if (pool.cost_of(M) == 1) {
                        cands.push_back({M, DagNode{op, a, b, t1}});
                    }
                };
                for (u64 x : K0) {
                    if (t1 > x) try_M(t1 - x, Op::Add, t1 - x, x);
                    if (x <= puz.limit - t1) try_M(t1 + x, Op::Sub, t1 + x, x);
                    if (x > t1) try_M(x - t1, Op::Sub, x, x - t1);
                    if (x > 1 && t1 % x == 0) try_M(t1 / x, Op::Mul, t1 / x, x);
                    if (x > 1 && t1 <= puz.limit / x) try_M(t1 * x, Op::Div, t1 * x, x);
                }

                for (const auto& cm : cands) {
                    u64 M = cm.first;
                    DagNode op2;
                    if (!find_1op_from_M(t2, M, K0, pool, op2)) continue;
                    // Found 3-op joint synthesis: M (1 op in K1) + op1 (t1) + op2 (t2)!
                    std::vector<DagNode> cand = base;
                    pool.emit(M, cand);
                    cand.push_back(cm.second);
                    cand.push_back(op2);

                    std::unordered_set<u64> all_t(tlist.begin(), tlist.end());
                    auto pruned = alns_detail::prune_dag_to_subset(puz, cand, all_t);
                    StructuralScore sc = evaluate_structural_score(puz, pruned);
                    if (sc.strictly_better_than(cur_sc, allow_neutral_struct)) {
                        cur = std::move(pruned);
                        cur_sc = sc;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (!improved) break;
    }
    return cur;
}

} // namespace tumbleweed
