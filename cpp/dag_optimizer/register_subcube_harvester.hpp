#pragma once
#include <functional>

#include "optimizer_core.hpp"
#include <cmath>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace tumbleweed {

// U-Union Crossover: combines two valid programs by uniting their DAG definitions
// and extracting a minimal covering subgraph in topological order.
inline std::vector<DagNode> crossover_union_dags(
    const Puzzle& puz,
    const std::vector<DagNode>& prog_a,
    const std::vector<DagNode>& prog_b,
    std::mt19937_64& rng) {
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    // Build adjacency map: value -> candidate defining recipes from A and B
    std::unordered_map<u64, std::vector<DagNode>> recipes;
    auto add_recipes = [&](const std::vector<DagNode>& p) {
        for (const auto& ins : p) {
            if (start_set.count(ins.out)) continue;
            auto& vec = recipes[ins.out];
            bool dup = false;
            for (const auto& e : vec) {
                if (e.op == ins.op && e.va == ins.va && e.vb == ins.vb) { dup = true; break; }
            }
            if (!dup) vec.push_back(ins);
        }
    };
    add_recipes(prog_a);
    add_recipes(prog_b);

    // Choose a recipe for each needed value via randomized DFS with cycle protection
    std::unordered_set<u64> visited;
    std::unordered_set<u64> active;
    std::vector<DagNode> order;

    std::function<bool(u64)> build = [&](u64 v) -> bool {
        if (start_set.count(v) || visited.count(v)) return true;
        if (active.count(v)) return false; // cycle
        auto it = recipes.find(v);
        if (it == recipes.end() || it->second.empty()) return false;

        active.insert(v);
        auto opts = it->second;
        // Prefer recipes whose operands are already visited/starts (maximizes sharing!)
        std::shuffle(opts.begin(), opts.end(), rng);
        std::stable_sort(opts.begin(), opts.end(), [&](const DagNode& x, const DagNode& y) {
            int sx = (start_set.count(x.va) || visited.count(x.va) ? 1 : 0) +
                     (start_set.count(x.vb) || visited.count(x.vb) ? 1 : 0);
            int sy = (start_set.count(y.va) || visited.count(y.va) ? 1 : 0) +
                     (start_set.count(y.vb) || visited.count(y.vb) ? 1 : 0);
            return sx > sy;
        });

        for (const auto& ins : opts) {
            size_t snap = order.size();
            auto vis_snap = visited;
            if (build(ins.va) && build(ins.vb)) {
                order.push_back(ins);
                visited.insert(v);
                active.erase(v);
                return true;
            }
            // Rollback
            order.resize(snap);
            visited = std::move(vis_snap);
        }
        active.erase(v);
        return false;
    };

    // Order targets randomly or by shortest recipe tree first
    std::vector<u64> targets = puz.targets;
    std::shuffle(targets.begin(), targets.end(), rng);
    for (u64 t : targets) {
        build(t);
    }
    return eliminate_dead_dag_nodes(puz, order);
}

// pack_registers_simulated_annealing: Simulated Annealing scheduler on a DAG value program to reduce peak live registers <= 48.
inline std::optional<std::vector<PhysicalInst>> pack_registers_simulated_annealing(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog_in,
    std::mt19937_64& rng,
    int max_iters = 4000) {
    auto vprog = eliminate_dead_dag_nodes(puz, vprog_in);
    // Fast path: already fits in 48 registers!
    if (auto packed = allocate_registers_belady(puz, vprog)) {
        return packed;
    }

    const size_t n = vprog.size();
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    // Build value -> index map for dependency checking
    std::unordered_map<u64, int> def_idx;
    def_idx.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) def_idx[vprog[i].out] = static_cast<int>(i);

    std::vector<std::vector<int>> preds(n), succs(n);
    for (size_t i = 0; i < n; ++i) {
        auto add_dep = [&](u64 v) {
            if (start_set.count(v)) return;
            auto it = def_idx.find(v);
            if (it != def_idx.end()) {
                int p = it->second;
                if (std::find(preds[i].begin(), preds[i].end(), p) == preds[i].end()) {
                    preds[i].push_back(p);
                    succs[p].push_back(static_cast<int>(i));
                }
            }
        };
        add_dep(vprog[i].va);
        add_dep(vprog[i].vb);
    }

    // Current topological order of indices 0..n-1
    std::vector<int> perm(n), pos(n);
    for (size_t i = 0; i < n; ++i) {
        perm[i] = static_cast<int>(i);
        pos[i] = static_cast<int>(i);
    }

    auto eval_perm = [&](const std::vector<int>& p) -> int {
        std::vector<DagNode> ordered(n);
        for (size_t i = 0; i < n; ++i) ordered[i] = vprog[p[i]];
        return peak_live_pressure(puz, ordered);
    };

    int cur_peak = eval_perm(perm);
    std::vector<int> best_perm = perm;
    int best_peak = cur_peak;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<size_t> uidx(0, n - 1);

    for (int it = 0; it < max_iters && best_peak > NUM_REGS; ++it) {
        double temp = 4.0 * std::pow(0.02, static_cast<double>(it) / std::max(1, max_iters));
        int node = static_cast<int>(uidx(rng));
        int lo = 0, hi = static_cast<int>(n) - 1;
        for (int p : preds[node]) lo = std::max(lo, pos[p] + 1);
        for (int s : succs[node]) hi = std::min(hi, pos[s] - 1);
        if (lo >= hi) continue;

        std::uniform_int_distribution<int> upos(lo, hi);
        int old_p = pos[node];
        int new_p = upos(rng);
        if (new_p == old_p) continue;

        // Relocate node from old_p to new_p
        std::vector<int> cand = perm;
        if (new_p < old_p) {
            for (int k = old_p; k > new_p; --k) cand[k] = cand[k - 1];
        } else {
            for (int k = old_p; k < new_p; ++k) cand[k] = cand[k + 1];
        }
        cand[new_p] = node;

        int cand_peak = eval_perm(cand);
        int delta = cand_peak - cur_peak;
        if (delta <= 0 || u01(rng) < std::exp(-static_cast<double>(delta) / temp)) {
            perm = std::move(cand);
            for (size_t k = 0; k < n; ++k) pos[perm[k]] = static_cast<int>(k);
            cur_peak = cand_peak;
            if (cur_peak < best_peak) {
                best_peak = cur_peak;
                best_perm = perm;
            }
        }
    }

    std::vector<DagNode> best_vprog(n);
    for (size_t i = 0; i < n; ++i) best_vprog[i] = vprog[best_perm[i]];
    return allocate_registers_belady(puz, best_vprog);
}

// Cube48Repair: when a value program still exceeds 48 registers after SA scheduling,
// performs rematerialization (recomputing cheap evicted values on demand) to repair it
// into a strictly valid <= 48 register physical program.
// Greedy pressure-minimizing topological order (prioritizes instructions that kill
// the most currently-live values / finish targets early; crucial when T > 48!).
inline std::vector<DagNode> order_min_live_pressure(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    const size_t n = vprog.size();
    if (n <= 1) return vprog;
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_map<u64, int> def_idx;
    for (size_t i = 0; i < n; ++i) def_idx[vprog[i].out] = static_cast<int>(i);

    std::vector<int> indeg(n, 0);
    std::vector<std::vector<int>> succs(n);
    std::unordered_map<u64, int> rem_uses;
    for (size_t i = 0; i < n; ++i) {
        auto add_op = [&](u64 v) {
            rem_uses[v]++;
            if (!start_set.count(v)) {
                auto it = def_idx.find(v);
                if (it != def_idx.end()) {
                    succs[it->second].push_back(static_cast<int>(i));
                    indeg[i]++;
                }
            }
        };
        add_op(vprog[i].va);
        if (vprog[i].vb != vprog[i].va) add_op(vprog[i].vb);
    }

    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::vector<int> ready;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) ready.push_back(static_cast<int>(i));
    }

    std::vector<DagNode> out;
    out.reserve(n);
    while (!ready.empty()) {
        int best_pos = 0;
        int best_score = -1000000;
        for (size_t p = 0; p < ready.size(); ++p) {
            int idx = ready[p];
            const auto& ins = vprog[idx];
            int kills = 0;
            if (!start_set.count(ins.va) && rem_uses[ins.va] == 1) ++kills;
            if (ins.vb != ins.va && !start_set.count(ins.vb) && rem_uses[ins.vb] == 1) ++kills;
            int is_dead_target = (target_set.count(ins.out) && rem_uses[ins.out] == 0) ? 3 : 0;
            int score = kills * 4 + is_dead_target - (rem_uses[ins.out] > 2 ? 1 : 0);
            if (score > best_score) {
                best_score = score;
                best_pos = static_cast<int>(p);
            }
        }
        int cur = ready[best_pos];
        ready[best_pos] = ready.back();
        ready.pop_back();

        out.push_back(vprog[cur]);
        const auto& ins = vprog[cur];
        rem_uses[ins.va]--;
        if (ins.vb != ins.va) rem_uses[ins.vb]--;
        for (int s : succs[cur]) {
            if (--indeg[s] == 0) ready.push_back(s);
        }
    }
    return (out.size() == n) ? out : vprog;
}

inline std::optional<std::vector<PhysicalInst>> repair_register_spills_48_single(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog_in) {
    auto vprog = eliminate_dead_dag_nodes(puz, vprog_in);
    if (auto packed = allocate_registers_belady(puz, vprog)) {
        return packed;
    }


    const size_t n = vprog.size();
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_map<u64, DagNode> recipe;
    for (const auto& ins : vprog) recipe[ins.out] = ins;

    std::array<u64, NUM_REGS> reg_val{};
    std::array<bool, NUM_REGS> reg_used{};
    std::unordered_map<u64, int> val_to_reg;

    if (puz.starts.size() > NUM_REGS) return std::nullopt;
    for (size_t i = 0; i < puz.starts.size(); ++i) {
        reg_val[i] = puz.starts[i];
        reg_used[i] = true;
        val_to_reg[puz.starts[i]] = static_cast<int>(i);
    }

    // Track next use indices for Belady eviction
    std::unordered_map<u64, std::vector<size_t>> uses;
    for (size_t i = 0; i < n; ++i) {
        uses[vprog[i].va].push_back(i);
        if (vprog[i].vb != vprog[i].va) uses[vprog[i].vb].push_back(i);
    }

    auto next_use = [&](u64 v, size_t cur_step) -> size_t {
        auto it = uses.find(v);
        if (it == uses.end()) return std::numeric_limits<size_t>::max();
        auto lb = std::upper_bound(it->second.begin(), it->second.end(), cur_step);
        return (lb == it->second.end()) ? std::numeric_limits<size_t>::max() : *lb;
    };

    std::vector<PhysicalInst> out;
    out.reserve(n + 32);

    auto pick_victim = [&](size_t cur_step, const std::unordered_set<u64>& pinned) -> int {
        for (int r = 0; r < NUM_REGS; ++r) {
            if (!reg_used[r]) return r;
        }
        int best_r = -1;
        size_t best_nu = 0;
        for (int r = 0; r < NUM_REGS; ++r) {
            if (pinned.count(reg_val[r])) continue;
            // Never evict start values (recursive rematerialization may still need them!)
            if (start_set.count(reg_val[r])) continue;
            size_t nu = next_use(reg_val[r], cur_step);
            if (nu == std::numeric_limits<size_t>::max()) return r;
            // Cost-aware eviction: strongly prefer evicting 1-op cheap-to-rematerialize values
            // (both operands already live in registers) over deep hubs whose operands were evicted!
            size_t adj_score = nu;
            auto rit = recipe.find(reg_val[r]);
            if (rit != recipe.end()) {
                bool a_live = (val_to_reg.count(rit->second.va) > 0);
                bool b_live = (val_to_reg.count(rit->second.vb) > 0);
                if (a_live && b_live) adj_score += 200; // cheap 1-op recompute!
                else if (!a_live && !b_live) adj_score = (adj_score > 120) ? (adj_score - 120) : 1; // expensive hub!
            }
            if (adj_score > best_nu) { best_nu = adj_score; best_r = r; }
        }
        return best_r;
    };

    // Recursively materialize a value into a register without touching pinned values
    std::function<int(u64, size_t, std::unordered_set<u64>&, int)> ensure_in_reg =
        [&](u64 v, size_t cur_step, std::unordered_set<u64>& pinned, int depth) -> int {
        auto it = val_to_reg.find(v);
        if (it != val_to_reg.end()) return it->second;
        if (depth > 16 || out.size() >= MAX_OPS) return -1;
        auto rit = recipe.find(v);
        if (rit == recipe.end()) return -1;

        const DagNode& ins = rit->second;
        int ra = ensure_in_reg(ins.va, cur_step, pinned, depth + 1);
        if (ra < 0) return -1;
        bool pin_a = pinned.insert(ins.va).second;

        int rb = ensure_in_reg(ins.vb, cur_step, pinned, depth + 1);
        if (rb < 0) {
            if (pin_a) pinned.erase(ins.va);
            return -1;
        }
        bool pin_b = pinned.insert(ins.vb).second;

        int dst = pick_victim(cur_step, pinned);
        if (dst < 0) {
            if (pin_b) pinned.erase(ins.vb);
            if (pin_a) pinned.erase(ins.va);
            return -1;
        }

        out.push_back({ins.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(dst)});
        if (reg_used[dst]) val_to_reg.erase(reg_val[dst]);
        reg_used[dst] = true;
        reg_val[dst] = v;
        val_to_reg[v] = dst;

        if (pin_b) pinned.erase(ins.vb);
        if (pin_a) pinned.erase(ins.va);
        return dst;
    };

    for (size_t i = 0; i < n; ++i) {
        std::unordered_set<u64> pinned;
        int r = ensure_in_reg(vprog[i].out, i, pinned, 0);
        if (r < 0) return std::nullopt;
    }

    auto check = validate_program(puz, out);
    if (!check.ok) return std::nullopt;
    return out;
}



// Sethi-Ullman target-by-target DFS scheduler: finishes each target's dependency subtree
// completely before starting the next target (dramatically cuts peak live registers when T > 48!).
inline std::vector<DagNode> order_sethi_ullman(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    const size_t n = vprog.size();
    if (n <= 1) return vprog;
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_map<u64, DagNode> recipe;
    std::unordered_map<u64, int> height;
    for (const auto& ins : vprog) recipe[ins.out] = ins;

    std::function<int(u64, int)> get_h = [&](u64 v, int d) -> int {
        if (start_set.count(v) || d > 60) return 0;
        auto it = height.find(v);
        if (it != height.end()) return it->second;
        auto rit = recipe.find(v);
        if (rit == recipe.end()) return 0;
        int ha = get_h(rit->second.va, d + 1);
        int hb = get_h(rit->second.vb, d + 1);
        // Strahler / Sethi-Ullman register demand estimate
        int h = (ha == hb) ? (ha + 1) : std::max(ha, hb);
        return height[v] = h;
    };

    std::unordered_set<u64> emitted = start_set;
    std::vector<DagNode> out;
    out.reserve(n);

    std::function<void(u64, int)> emit_dfs = [&](u64 v, int d) {
        if (emitted.count(v) || d > 64) return;
        auto rit = recipe.find(v);
        if (rit == recipe.end()) return;
        const DagNode& ins = rit->second;
        // Evaluate higher-register-demand child FIRST!
        int ha = get_h(ins.va, 0);
        int hb = get_h(ins.vb, 0);
        if (ha >= hb) {
            emit_dfs(ins.va, d + 1);
            emit_dfs(ins.vb, d + 1);
        } else {
            emit_dfs(ins.vb, d + 1);
            emit_dfs(ins.va, d + 1);
        }
        if (!emitted.count(v)) {
            emitted.insert(v);
            out.push_back(ins);
        }
    };

    // Order targets by ascending unshared height (finish cheap/small targets immediately!)
    std::vector<u64> targets = puz.targets;
    std::sort(targets.begin(), targets.end(), [&](u64 a, u64 b) {
        int ha = get_h(a, 0), hb = get_h(b, 0);
        if (ha != hb) return ha < hb;
        return a < b;
    });
    for (u64 t : targets) emit_dfs(t, 0);
    return (out.size() == n) ? eliminate_dead_dag_nodes(puz, out) : vprog;
}

inline std::optional<std::vector<PhysicalInst>> repair_register_spills_48(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog_in) {
    auto vprog = eliminate_dead_dag_nodes(puz, vprog_in);
    if (auto packed = allocate_registers_belady(puz, vprog)) return packed;
    auto ordered = order_min_live_pressure(puz, vprog);
    if (auto packed = allocate_registers_belady(puz, ordered)) return packed;
    auto su = order_sethi_ullman(puz, vprog);
    if (auto packed = allocate_registers_belady(puz, su)) return packed;

    std::optional<std::vector<PhysicalInst>> best;
    for (const auto* cand : {&vprog, &ordered, &su}) {
        auto r = repair_register_spills_48_single(puz, *cand);
        if (r && (!best || r->size() < best->size())) best = std::move(r);
    }
    return best;
}

// Elite archive of diverse (J < jaccard_thresh) solutions for U-Union harvesting
struct SolutionEntry {
    std::vector<PhysicalInst> prog;
    std::vector<DagNode> vprog;
    std::unordered_set<u64> mid_vals;
    int ops = 0;
};

class DiverseSolutionPool {
public:
    explicit DiverseSolutionPool(size_t max_size = 16, double jaccard_thresh = 0.78)
        : max_size_(max_size), jaccard_thresh_(jaccard_thresh) {}

    bool try_insert(const Puzzle& puz, const std::vector<PhysicalInst>& prog) {
        auto vprog = program_to_val_insts(puz, prog);
        auto mid = intermediate_values(puz, vprog);
        int ops = static_cast<int>(prog.size());

        // Diversity check: reject near-duplicates with J >= 0.78 unless strictly shorter
        for (auto& leaf : leaves_) {
            double j = jaccard_similarity(mid, leaf.mid_vals);
            if (j >= jaccard_thresh_) {
                if (ops < leaf.ops) {
                    leaf = {prog, std::move(vprog), std::move(mid), ops};
                    std::sort(leaves_.begin(), leaves_.end(), [](const SolutionEntry& a, const SolutionEntry& b) {
                        return a.ops < b.ops;
                    });
                    return true;
                }
                return false;
            }
        }

        leaves_.push_back({prog, std::move(vprog), std::move(mid), ops});
        std::sort(leaves_.begin(), leaves_.end(), [](const SolutionEntry& a, const SolutionEntry& b) {
            return a.ops < b.ops;
        });
        if (leaves_.size() > max_size_) leaves_.pop_back();
        return true;
    }

    // Run U-Union crossover across diverse pairs and repair with pack_registers_simulated_annealing -> Cube48Repair
    std::optional<std::vector<PhysicalInst>> run_harvest(const Puzzle& puz, std::mt19937_64& rng, int pairs = 8) {
        if (leaves_.size() < 2) return std::nullopt;
        int best_ops = leaves_.front().ops;
        std::optional<std::vector<PhysicalInst>> best_new;

        int tried = 0;
        for (size_t i = 0; i < leaves_.size() && tried < pairs; ++i) {
            for (size_t j = i + 1; j < leaves_.size() && tried < pairs; ++j) {
                double sim = jaccard_similarity(leaves_[i].mid_vals, leaves_[j].mid_vals);
                if (sim >= jaccard_thresh_) continue;
                ++tried;

                auto merged = crossover_union_dags(puz, leaves_[i].vprog, leaves_[j].vprog, rng);
                if (static_cast<int>(merged.size()) >= best_ops) continue;

                auto packed = pack_registers_simulated_annealing(puz, merged, rng, 2500);
                if (!packed.has_value()) {
                    packed = repair_register_spills_48(puz, merged);
                }
                if (packed.has_value()) {
                    auto vr = validate_program(puz, *packed);
                    if (vr.ok && vr.ops < best_ops) {
                        best_ops = vr.ops;
                        best_new = std::move(*packed);
                    }
                }
            }
        }
        if (best_new.has_value()) {
            try_insert(puz, *best_new);
        }
        return best_new;
    }

    const std::vector<SolutionEntry>& leaves() const { return leaves_; }

private:
    size_t max_size_;
    double jaccard_thresh_;
    std::vector<SolutionEntry> leaves_;
};

} // namespace tumbleweed
