#pragma once

#include "optimizer_core.hpp"
#include "register_subcube_harvester.hpp"
#include "micro_iddfs_oracle.hpp"
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace tumbleweed {

enum class DestroyType : uint8_t {
    D1_LiveWindow = 0, // Order-preserving contiguous window destruction
    D2_SharedHub = 1   // Destroy a high-fanout hub value and its direct consumers
};

struct LnsAction {
    DestroyType type;
    size_t start_idx = 0;
    size_t win_len = 0;
    u64 hub_val = 0;
};

struct MctsConfig {
    int iterations = 64;
    int batch_size = 8;          // Virtual Loss parallel leaf selection batch
    double c_ucb = 1.414;
    double virtual_loss = 1.0;
    int max_window_len = 6;
    uint64_t seed = 42;
};

struct MctsNode {
    std::vector<PhysicalInst> prog;
    std::vector<DagNode> vprog;
    int ops = 0;

    int visits = 0;
    double total_reward = 0.0;
    int virtual_inflight = 0;

    MctsNode* parent = nullptr;
    std::vector<std::unique_ptr<MctsNode>> children;
    std::vector<LnsAction> untried_actions;

    double ucb_score(double c_ucb, double vl) const {
        if (parent == nullptr) return 0.0;
        double eff_n = static_cast<double>(visits + virtual_inflight);
        if (eff_n <= 0.0) return 1e18;
        double eff_p = static_cast<double>(std::max(1, parent->visits + parent->virtual_inflight));
        double exploit = (total_reward - vl * virtual_inflight) / eff_n;
        double explore = c_ucb * std::sqrt(std::log(eff_p) / eff_n);
        return exploit + explore;
    }
};

// Macro Layer: MCTS + Order-Preserving LNS orchestrating Micro IDDFS+Oracle and Harvest U-Union+Cube48
class MacroMctsEngine {
public:
    MacroMctsEngine(const IOracleBackend* oracle,
                    MctsConfig mcts_cfg = {},
                    MicroConfig micro_cfg = {})
        : oracle_(oracle), mcts_cfg_(mcts_cfg), micro_(oracle, micro_cfg) {}

    std::vector<PhysicalInst> optimize(const Puzzle& puz, const std::vector<PhysicalInst>& initial_prog) {
        auto v0 = validate_program(puz, initial_prog);
        if (!v0.ok) {
            std::cerr << "[Macro] Warning: initial program invalid (" << v0.error << "), building seed.\n";
            return optimize(puz, build_greedy_baseline_program(puz));
        }

        std::mt19937_64 rng(mcts_cfg_.seed);
        DiverseSolutionPool harvest(16, 0.78);
        harvest.try_insert(puz, initial_prog);

        std::vector<PhysicalInst> best_prog = initial_prog;
        int best_ops = v0.ops;

        auto root = std::make_unique<MctsNode>();
        root->prog = initial_prog;
        root->vprog = program_to_val_insts(puz, initial_prog);
        root->ops = v0.ops;
        root->untried_actions = generate_actions(puz, root->vprog, rng);

        // Run MCTS iterations in batches with Virtual Loss
        int done = 0;
        while (done < mcts_cfg_.iterations) {
            int cur_batch = std::min(mcts_cfg_.batch_size, mcts_cfg_.iterations - done);
            std::vector<std::pair<MctsNode*, LnsAction>> selected;
            selected.reserve(cur_batch);

            // 1. Selection + Virtual Loss marking
            for (int b = 0; b < cur_batch; ++b) {
                MctsNode* node = root.get();
                std::vector<MctsNode*> path;
                path.push_back(node);

                while (node->untried_actions.empty() && !node->children.empty()) {
                    MctsNode* best_c = nullptr;
                    double best_sc = -1e18;
                    for (auto& ch : node->children) {
                        double sc = ch->ucb_score(mcts_cfg_.c_ucb, mcts_cfg_.virtual_loss);
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_c = ch.get();
                        }
                    }
                    node = best_c;
                    path.push_back(node);
                }

                if (node->untried_actions.empty()) {
                    node->untried_actions = generate_actions(puz, node->vprog, rng);
                }
                if (node->untried_actions.empty()) continue;

                LnsAction act = node->untried_actions.back();
                node->untried_actions.pop_back();

                for (MctsNode* p : path) p->virtual_inflight += 1;
                selected.push_back({node, act});
            }

            if (selected.empty()) break;

            // 2. Parallel Expansion & Micro Re-synthesis
            struct ExpandOut {
                bool ok = false;
                std::vector<PhysicalInst> prog;
                std::vector<DagNode> vprog;
                int ops = 0;
                double reward = 0.0;
            };
            std::vector<ExpandOut> results(selected.size());

            auto worker = [&](size_t idx) {
                auto [parent, act] = selected[idx];
                auto child_prog = apply_lns_action(puz, parent->prog, parent->vprog, act);
                if (!child_prog.has_value()) return;
                auto vr = validate_program(puz, *child_prog);
                if (!vr.ok) return;
                results[idx].ok = true;
                results[idx].ops = vr.ops;
                results[idx].reward = static_cast<double>(parent->ops - vr.ops);
                results[idx].prog = std::move(*child_prog);
                results[idx].vprog = program_to_val_insts(puz, results[idx].prog);
            };

            if (selected.size() > 1) {
                std::vector<std::thread> threads;
                threads.reserve(selected.size());
                for (size_t i = 0; i < selected.size(); ++i) threads.emplace_back(worker, i);
                for (auto& th : threads) th.join();
            } else {
                worker(0);
            }

            // 3. Backpropagation & Virtual Loss removal + Harvest insertion
            for (size_t i = 0; i < selected.size(); ++i) {
                MctsNode* parent = selected[i].first;
                // Remove virtual loss up the tree
                double r = results[i].ok ? results[i].reward : -0.25;
                if (results[i].ok) {
                    harvest.try_insert(puz, results[i].prog);
                    if (results[i].ops < best_ops) {
                        best_ops = results[i].ops;
                        best_prog = results[i].prog;
                    }
                    // Keep improved or lateral diverse moves in the tree
                    if (results[i].ops <= parent->ops + 1 && parent->children.size() < 24) {
                        auto ch = std::make_unique<MctsNode>();
                        ch->prog = std::move(results[i].prog);
                        ch->vprog = std::move(results[i].vprog);
                        ch->ops = results[i].ops;
                        ch->parent = parent;
                        ch->visits = 1;
                        ch->total_reward = r;
                        ch->untried_actions = generate_actions(puz, ch->vprog, rng);
                        parent->children.push_back(std::move(ch));
                    }
                }
                for (MctsNode* p = parent; p != nullptr; p = p->parent) {
                    p->virtual_inflight = std::max(0, p->virtual_inflight - 1);
                    p->visits += 1;
                    p->total_reward += r;
                }
            }

            done += static_cast<int>(selected.size());
        }

        // 4. Final Harvest: U-Union crossover across diverse top leaves + pack_registers_simulated_annealing -> Cube48Repair
        if (auto harvested = harvest.run_harvest(puz, rng, 12)) {
            if (static_cast<int>(harvested->size()) < best_ops) {
                best_ops = static_cast<int>(harvested->size());
                best_prog = std::move(*harvested);
            }
        }

        return best_prog;
    }

private:
    const IOracleBackend* oracle_;
    MctsConfig mcts_cfg_;
    MicroSolver micro_;

    // Generate D1 (Live-Window) and D2 (Shared-Hub) destruction actions
    std::vector<LnsAction> generate_actions(
        const Puzzle& puz,
        const std::vector<DagNode>& vprog,
        std::mt19937_64& rng) const {
        std::vector<LnsAction> acts;
        const size_t n = vprog.size();
        if (n < 2) return acts;

        // D1: Live-Window contiguous slices of length 2..max_window_len
        int max_w = std::min<int>(mcts_cfg_.max_window_len, static_cast<int>(n));
        for (int w = 2; w <= max_w; ++w) {
            for (size_t s = 0; s + w <= n; ++s) {
                acts.push_back({DestroyType::D1_LiveWindow, s, static_cast<size_t>(w), 0});
            }
        }

        // D2: Shared-Hub values (high fanout intermediate definitions)
        std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
        std::unordered_map<u64, int> fanout;
        for (const auto& ins : vprog) {
            if (!start_set.count(ins.va)) fanout[ins.va]++;
            if (ins.vb != ins.va && !start_set.count(ins.vb)) fanout[ins.vb]++;
        }
        std::vector<std::pair<int, u64>> hubs;
        for (const auto& [val, cnt] : fanout) {
            if (cnt >= 2) hubs.push_back({cnt, val});
        }
        std::sort(hubs.begin(), hubs.end(), [](auto& a, auto& b) { return a.first > b.first; });
        size_t take_hubs = std::min<size_t>(hubs.size(), 8);
        for (size_t i = 0; i < take_hubs; ++i) {
            acts.push_back({DestroyType::D2_SharedHub, 0, 0, hubs[i].second});
        }

        // Fix #3: Score actions to prioritize binary-ladder/redundant regions & high-fanout hubs
        std::uniform_real_distribution<double> noise(0.0, 0.85);
        std::vector<std::pair<double, LnsAction>> scored;
        scored.reserve(acts.size());
        for (const auto& a : acts) {
            double sc = noise(rng);
            if (a.type == DestroyType::D2_SharedHub) {
                sc += 2.5 + 0.3 * static_cast<double>(fanout[a.hub_val]);
            } else {
                int ladder_hits = 0;
                for (size_t i = a.start_idx; i < a.start_idx + a.win_len && i < n; ++i) {
                    const auto& ins = vprog[i];
                    if (ins.op == Op::Add && ins.va == ins.vb) ladder_hits += 2; // doubling
                    else if (ins.op == Op::Add && (ins.va == 1 || ins.vb == 1)) ladder_hits += 2; // +1
                    else if (ins.op == Op::Div && ins.va == ins.vb) ladder_hits += 3; // x/x = 1 reset
                }
                sc += static_cast<double>(ladder_hits);
            }
            scored.push_back({sc, a});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        acts.clear();
        size_t keep = std::min<size_t>(scored.size(), 96);
        acts.reserve(keep);
        for (size_t i = 0; i < keep; ++i) acts.push_back(scored[i].second);
        return acts;
    }

    // Order-preserving LNS window destruction + Micro re-synthesis + 48-register check
    std::optional<std::vector<PhysicalInst>> apply_lns_action(
        const Puzzle& puz,
        const std::vector<PhysicalInst>& phys_prog,
        const std::vector<DagNode>& vprog,
        const LnsAction& act) const {
        const size_t n = vprog.size();
        if (n == 0) return std::nullopt;

        std::vector<bool> destroyed(n, false);
        size_t splice_pos = 0;

        if (act.type == DestroyType::D1_LiveWindow) {
            if (act.start_idx + act.win_len > n) return std::nullopt;
            splice_pos = act.start_idx;
            for (size_t i = act.start_idx; i < act.start_idx + act.win_len; ++i) {
                destroyed[i] = true;
            }
        } else {
            // D2: Destroy hub definition and up to 4 of its direct consumers
            bool found_hub = false;
            int cnt = 0;
            for (size_t i = 0; i < n; ++i) {
                if (vprog[i].out == act.hub_val) {
                    destroyed[i] = true;
                    splice_pos = i;
                    found_hub = true;
                    ++cnt;
                } else if (found_hub && cnt < 5 && (vprog[i].va == act.hub_val || vprog[i].vb == act.hub_val)) {
                    destroyed[i] = true;
                    ++cnt;
                }
            }
            if (!found_hub || cnt < 2) return std::nullopt;
        }

        // Gather prefix available values (K_in) and values still required by suffix / targets (Y_out)
        std::unordered_set<u64> avail(puz.starts.begin(), puz.starts.end());
        std::vector<DagNode> prefix, suffix;
        for (size_t i = 0; i < n; ++i) {
            if (destroyed[i]) continue;
            if (i < splice_pos) {
                prefix.push_back(vprog[i]);
                avail.insert(vprog[i].out);
            } else {
                suffix.push_back(vprog[i]);
            }
        }

        // Determine Y_out: destroyed values that are needed by suffix or are puzzle targets
        std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
        std::unordered_set<u64> suffix_defs;
        for (const auto& ins : suffix) suffix_defs.insert(ins.out);

        std::unordered_set<u64> needed;
        for (const auto& ins : suffix) {
            if (!avail.count(ins.va) && !suffix_defs.count(ins.va)) needed.insert(ins.va);
            if (!avail.count(ins.vb) && !suffix_defs.count(ins.vb)) needed.insert(ins.vb);
        }
        for (size_t i = 0; i < n; ++i) {
            if (destroyed[i] && target_set.count(vprog[i].out) && !avail.count(vprog[i].out) && !suffix_defs.count(vprog[i].out)) {
                needed.insert(vprog[i].out);
            }
        }

        int destroyed_count = 0;
        for (bool d : destroyed) if (d) ++destroyed_count;
        if (needed.empty()) {
            // Destroyed instructions were completely dead! Immediate gain.
            std::vector<DagNode> rebuilt = prefix;
            rebuilt.insert(rebuilt.end(), suffix.begin(), suffix.end());
            auto clean = eliminate_dead_dag_nodes(puz, rebuilt);
            return allocate_registers_belady(puz, clean);
        }

        // Fix #1: Use exact live physical register snapshot just before splice_pos (always <= 48)
        std::array<u64, NUM_REGS> snap_reg{};
        std::array<bool, NUM_REGS> snap_def{};
        for (size_t i = 0; i < puz.starts.size() && i < NUM_REGS; ++i) {
            snap_reg[i] = puz.starts[i];
            snap_def[i] = true;
        }
        size_t sim_end = std::min(splice_pos, phys_prog.size());
        for (size_t i = 0; i < sim_end; ++i) {
            const auto& ins = phys_prog[i];
            auto val = eval_op(ins.op, snap_reg[ins.a], snap_reg[ins.b], puz.limit);
            if (!val.has_value()) break;
            snap_reg[ins.dst] = *val;
            snap_def[ins.dst] = true;
        }
        std::unordered_set<u64> live_kin_set;
        for (int r = 0; r < NUM_REGS; ++r) {
            if (snap_def[r] && avail.count(snap_reg[r])) {
                live_kin_set.insert(snap_reg[r]);
            }
        }
        // Only restrict to live_kin_set if all suffix-needed avail values aren't dropped unnecessarily;
        // fallback to full avail if it already fits in 48.
        WindowSpec spec;
        if (avail.size() <= NUM_REGS) {
            spec.k_in.assign(avail.begin(), avail.end());
        } else {
            spec.k_in.assign(live_kin_set.begin(), live_kin_set.end());
        }
        if (spec.k_in.empty() || spec.k_in.size() > NUM_REGS) return std::nullopt;
        spec.y_out.assign(needed.begin(), needed.end());
        spec.limit = puz.limit;
        spec.budget = destroyed_count; // strictly fewer ops required

        auto repl = micro_.solve_window(spec);
        if (!repl.has_value()) return std::nullopt;

        // Splice: prefix + replacement + suffix (order-preserving)
        std::vector<DagNode> rebuilt;
        rebuilt.reserve(prefix.size() + repl->size() + suffix.size());
        rebuilt.insert(rebuilt.end(), prefix.begin(), prefix.end());
        rebuilt.insert(rebuilt.end(), repl->begin(), repl->end());
        rebuilt.insert(rebuilt.end(), suffix.begin(), suffix.end());

        auto clean = eliminate_dead_dag_nodes(puz, rebuilt);
        if (clean.size() >= vprog.size()) return std::nullopt;

        // Strict live[t] <= 48 gate via Belady register allocation
        auto packed = allocate_registers_belady(puz, clean);
        if (packed.has_value()) return packed;
        // Fallback: lightweight Cube48Repair if replacement pushed pressure slightly over 48
        return repair_register_spills_48(puz, clean);
    }
};

} // namespace tumbleweed
