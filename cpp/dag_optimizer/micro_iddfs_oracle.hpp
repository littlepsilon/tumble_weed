#pragma once

#include "optimizer_core.hpp"
#include <cmath>
#include <functional>
#include <queue>
#include <unordered_map>

namespace tumbleweed {

// Abstract interface for endgame Oracle (Deep-Oracle tablebase interface)
// Extend by subclassing IOracleBackend.
class IOracleBackend {
public:
    virtual ~IOracleBackend() = default;

    // Given available values K_in and single target y, attempt exact fast synthesis
    // within max_ops instructions. Returns empty if not found.
    virtual std::optional<std::vector<DagNode>> query(
        const std::vector<u64>& k_in,
        u64 y,
        u64 limit,
        int max_ops) const = 0;
};

// Built-in CPU 2-stage Meet-in-the-Middle / Pattern Database (PDB) Oracle.
// Mirrors the 24:4 tablebase idea on CPU for fast 1-op, 2-op, and 3-op window closures.
class CpuPatternDatabaseOracle final : public IOracleBackend {
public:
    struct Recipe2 {
        Op op1;
        u64 a1, b1, mid;
        Op op2;
        u64 a2, b2; // one of a2, b2 is mid
        bool mid_is_left;
    };

    std::optional<std::vector<DagNode>> query(
        const std::vector<u64>& k_in,
        u64 y,
        u64 limit,
        int max_ops) const override {
        if (max_ops <= 0) return std::nullopt;
        std::unordered_set<u64> kset(k_in.begin(), k_in.end());
        if (kset.count(y)) return std::vector<DagNode>{};

        // 1-op exact closure
        for (size_t i = 0; i < k_in.size(); ++i) {
            u64 a = k_in[i];
            // a + b = y
            if (y > a && kset.count(y - a)) {
                return std::vector<DagNode>{{Op::Add, a, y - a, y}};
            }
            // a * b = y
            if (a > 0 && y % a == 0 && kset.count(y / a)) {
                return std::vector<DagNode>{{Op::Mul, a, y / a, y}};
            }
            // a - b = y
            if (a > y && kset.count(a - y)) {
                return std::vector<DagNode>{{Op::Sub, a, a - y, y}};
            }
            // a / b = y
            if (y > 0 && a % y == 0 && kset.count(a / y)) {
                return std::vector<DagNode>{{Op::Div, a, a / y, y}};
            }
        }
        if (max_ops < 2) return std::nullopt;

        // 2-op Meet-in-the-Middle:
        // Generate forward reachable set F1 (1 op from K_in), then check if F1 reaches y in 1 op.
        std::unordered_map<u64, DagNode> f1;
        f1.reserve(k_in.size() * k_in.size() * 2 + 16);

        const size_t n = k_in.size();
        for (size_t i = 0; i < n; ++i) {
            u64 a = k_in[i];
            for (size_t j = i; j < n; ++j) {
                u64 b = k_in[j];
                // +
                if (auto r = eval_op(Op::Add, a, b, limit)) {
                    if (!kset.count(*r)) f1.emplace(*r, DagNode{Op::Add, a, b, *r});
                }
                // *
                if (a > 1 && b > 1) {
                    if (auto r = eval_op(Op::Mul, a, b, limit)) {
                        if (!kset.count(*r)) f1.emplace(*r, DagNode{Op::Mul, a, b, *r});
                    }
                }
                // -
                if (a != b) {
                    u64 hi = std::max(a, b), lo = std::min(a, b);
                    if (auto r = eval_op(Op::Sub, hi, lo, limit)) {
                        if (!kset.count(*r)) f1.emplace(*r, DagNode{Op::Sub, hi, lo, *r});
                    }
                }
                // /
                if (a >= b && b > 1 && a % b == 0) {
                    u64 r = a / b;
                    if (r >= 1 && !kset.count(r)) f1.emplace(r, DagNode{Op::Div, a, b, r});
                } else if (b > a && a > 1 && b % a == 0) {
                    u64 r = b / a;
                    if (r >= 1 && !kset.count(r)) f1.emplace(r, DagNode{Op::Div, b, a, r});
                }
            }
        }

        // Check inverse 1-op from y into F1 using any k in K_in, or m op m = y
        for (u64 k : k_in) {
            // m + k = y  => m = y - k
            if (y > k) {
                auto it = f1.find(y - k);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Add, it->first, k, y}};
            }
            // m - k = y  => m = y + k
            if (y <= limit - k) {
                auto it = f1.find(y + k);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Sub, it->first, k, y}};
            }
            // k - m = y  => m = k - y
            if (k > y) {
                auto it = f1.find(k - y);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Sub, k, it->first, y}};
            }
            // m * k = y  => m = y / k
            if (k > 1 && y % k == 0) {
                auto it = f1.find(y / k);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Mul, it->first, k, y}};
            }
            // m / k = y  => m = y * k
            if (k > 1 && static_cast<u128>(y) * k <= limit) {
                auto it = f1.find(y * k);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Div, it->first, k, y}};
            }
            // k / m = y  => m = k / y
            if (y > 1 && k % y == 0) {
                auto it = f1.find(k / y);
                if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Div, k, it->first, y}};
            }
        }
        // Self-ops: m + m = y, m * m = y
        if (y % 2 == 0) {
            auto it = f1.find(y / 2);
            if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Add, it->first, it->first, y}};
        }
        {
            u64 s = static_cast<u64>(std::llround(std::sqrt(static_cast<long double>(y))));
            for (u64 d = (s > 1 ? s - 1 : 1); d <= s + 1; ++d) {
                if (static_cast<u128>(d) * d == y) {
                    auto it = f1.find(d);
                    if (it != f1.end()) return std::vector<DagNode>{it->second, {Op::Mul, d, d, y}};
                }
            }
        }

        if (max_ops < 3) return std::nullopt;

        // 3-op Meet-in-the-Middle: check if any m in F1 can combine with any k in K_in to hit an inverse of y,
        // or if m1 op m2 = y with m1, m2 in F1 (only takes 2 ops if we only need 1? Wait: m1+m2=y is 3 ops total!).
        for (const auto& [m1, ins1] : f1) {
            // m1 + m2 = y
            if (y > m1) {
                auto it2 = f1.find(y - m1);
                if (it2 != f1.end()) {
                    if (m1 == it2->first) continue; // handled as 2-op
                    return std::vector<DagNode>{ins1, it2->second, {Op::Add, m1, it2->first, y}};
                }
            }
            // m1 - m2 = y
            if (m1 > y) {
                auto it2 = f1.find(m1 - y);
                if (it2 != f1.end()) {
                    return std::vector<DagNode>{ins1, it2->second, {Op::Sub, m1, it2->first, y}};
                }
            }
            // m1 * m2 = y
            if (m1 > 1 && y % m1 == 0) {
                auto it2 = f1.find(y / m1);
                if (it2 != f1.end() && it2->first != m1) {
                    return std::vector<DagNode>{ins1, it2->second, {Op::Mul, m1, it2->first, y}};
                }
            }
            // m1 / m2 = y
            if (y > 1 && m1 % y == 0) {
                auto it2 = f1.find(m1 / y);
                if (it2 != f1.end()) {
                    return std::vector<DagNode>{ins1, it2->second, {Op::Div, m1, it2->first, y}};
                }
            }
        }

        return std::nullopt;
    }
};

struct MicroConfig {
    int max_depth = 5;
    int max_nodes_per_window = 12000;
    int max_candidates_per_step = 48;
};

struct WindowSpec {
    std::vector<u64> k_in;   // available live values entering window (<= 48)
    std::vector<u64> y_out;  // target values that must be produced in window
    u64 limit = 0;
    int budget = 0;          // must produce strictly fewer than budget ops
};

// Local IDDFS + PDB + Oracle solver for narrowed window (K_in -> Y_out)
class MicroSolver {
public:
    explicit MicroSolver(const IOracleBackend* oracle = nullptr, MicroConfig cfg = {})
        : oracle_(oracle), cfg_(cfg) {}

    // Returns shortest value sequence covering all y_out with strictly < spec.budget ops,
    // or std::nullopt if no improvement is found within the search budget.
    std::optional<std::vector<DagNode>> solve_window(const WindowSpec& spec) const {
        if (spec.y_out.empty()) return std::vector<DagNode>{};
        if (spec.budget <= 0) return std::nullopt;

        std::unordered_set<u64> kset(spec.k_in.begin(), spec.k_in.end());
        std::vector<u64> remaining;
        for (u64 y : spec.y_out) {
            if (!kset.count(y)) remaining.push_back(y);
        }
        if (remaining.empty()) return std::vector<DagNode>{};

        // Fast path: if only 1 target, query Oracle directly up to min(3, budget-1)
        if (remaining.size() == 1 && oracle_) {
            int o_max = std::min(3, spec.budget - 1);
            if (o_max >= 1) {
                auto ans = oracle_->query(spec.k_in, remaining[0], spec.limit, o_max);
                if (ans.has_value()) return ans;
            }
        }

        // Fast multi-target Oracle chain: try closing remaining targets greedily using Oracle
        if (oracle_ && remaining.size() <= 6) {
            std::vector<u64> cur_k = spec.k_in;
            std::unordered_set<u64> cur_set(cur_k.begin(), cur_k.end());
            std::vector<u64> todo = remaining;
            std::vector<DagNode> chain;
            bool all_ok = true;
            while (!todo.empty() && static_cast<int>(chain.size()) < spec.budget) {
                int best_idx = -1;
                std::vector<DagNode> best_seq;
                int left = spec.budget - 1 - static_cast<int>(chain.size());
                int max_q = std::min(3, left);
                if (max_q < 1) { all_ok = false; break; }
                for (size_t i = 0; i < todo.size(); ++i) {
                    auto q = oracle_->query(cur_k, todo[i], spec.limit, std::min(max_q, best_seq.empty() ? max_q : static_cast<int>(best_seq.size()) - 1));
                    if (q.has_value()) {
                        best_idx = static_cast<int>(i);
                        best_seq = std::move(*q);
                        if (best_seq.size() == 1) break;
                    }
                }
                if (best_idx == -1) { all_ok = false; break; }
                for (const auto& ins : best_seq) {
                    if (!cur_set.count(ins.out)) {
                        chain.push_back(ins);
                        cur_k.push_back(ins.out);
                        cur_set.insert(ins.out);
                    }
                }
                todo.erase(todo.begin() + best_idx);
            }
            if (all_ok && static_cast<int>(chain.size()) < spec.budget) {
                return chain;
            }
        }

        // Admissible PDB lower bound:
        // At minimum, every uncovered target requires >= 1 op.
        int max_d = std::min(cfg_.max_depth, spec.budget - 1);
        for (int depth = static_cast<int>(remaining.size()); depth <= max_d; ++depth) {
            nodes_visited_ = 0;
            std::vector<DagNode> path;
            path.reserve(depth);
            std::vector<u64> state = spec.k_in;
            std::unordered_set<u64> state_set(state.begin(), state.end());
            if (dfs(state, state_set, remaining, spec.limit, depth, path)) {
                return path;
            }
            if (nodes_visited_ >= cfg_.max_nodes_per_window) break;
        }
        return std::nullopt;
    }

private:
    const IOracleBackend* oracle_;
    MicroConfig cfg_;
    mutable int nodes_visited_ = 0;

    static int pdb_lower_bound(const std::unordered_set<u64>& state_set,
                               const std::vector<u64>& targets) {
        int missing = 0;
        for (u64 t : targets) {
            if (!state_set.count(t)) ++missing;
        }
        return missing;
    }

    // Score candidate intermediate value by closeness to any remaining target (for move ordering)
    static double heuristic_score(u64 val, const std::vector<u64>& targets, const std::unordered_set<u64>& state_set) {
        double best = 1e30;
        for (u64 t : targets) {
            if (state_set.count(t)) continue;
            if (val == t) return -1e30; // Immediate hit!
            double ratio = (val > t) ? static_cast<double>(val) / t : static_cast<double>(t) / val;
            double diff = std::abs(static_cast<long double>(val) - static_cast<long double>(t));
            double d = std::log2(1.0 + diff);
            // Bonus for exact divisors / multiples
            if (t % val == 0 || val % t == 0) d *= 0.5;
            double s = d + 0.5 * std::log2(ratio);
            if (s < best) best = s;
        }
        return best;
    }

    bool dfs(std::vector<u64>& state,
             std::unordered_set<u64>& state_set,
             const std::vector<u64>& targets,
             u64 limit,
             int depth_left,
             std::vector<DagNode>& path) const {
        ++nodes_visited_;
        if (nodes_visited_ > cfg_.max_nodes_per_window) return false;

        int lb = pdb_lower_bound(state_set, targets);
        if (lb == 0) return true;
        if (lb > depth_left) return false;

        // If oracle is present and depth_left <= 3 and only 1 missing target, check directly
        if (oracle_ && lb == 1 && depth_left <= 3) {
            u64 miss = 0;
            for (u64 t : targets) {
                if (!state_set.count(t)) { miss = t; break; }
            }
            auto q = oracle_->query(state, miss, limit, depth_left);
            if (q.has_value()) {
                for (const auto& ins : *q) path.push_back(ins);
                return true;
            }
            return false;
        }

        // Generate candidate next operations
        struct Cand {
            double score;
            DagNode ins;
        };
        std::vector<Cand> cands;
        const size_t n = state.size();
        cands.reserve(std::min<size_t>(n * n * 2, 2048));

        std::unordered_set<u64> emitted;
        for (size_t i = 0; i < n; ++i) {
            u64 a = state[i];
            for (size_t j = i; j < n; ++j) {
                u64 b = state[j];

                auto try_push = [&](Op op, u64 x, u64 y, u64 r) {
                    if (state_set.count(r) || emitted.count(r)) return;
                    emitted.insert(r);
                    double sc = heuristic_score(r, targets, state_set);
                    cands.push_back({sc, {op, x, y, r}});
                };

                if (auto r = eval_op(Op::Add, a, b, limit)) try_push(Op::Add, a, b, *r);
                if (a > 1 && b > 1) {
                    if (auto r = eval_op(Op::Mul, a, b, limit)) try_push(Op::Mul, a, b, *r);
                }
                if (a != b) {
                    u64 hi = std::max(a, b), lo = std::min(a, b);
                    if (auto r = eval_op(Op::Sub, hi, lo, limit)) try_push(Op::Sub, hi, lo, *r);
                }
                if (a >= b && b > 1 && a % b == 0) {
                    try_push(Op::Div, a, b, a / b);
                } else if (b > a && a > 1 && b % a == 0) {
                    try_push(Op::Div, b, a, b / a);
                }
            }
        }

        if (cands.empty()) return false;
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
            return x.score < y.score;
        });

        int take = std::min<int>(static_cast<int>(cands.size()), cfg_.max_candidates_per_step);
        for (int k = 0; k < take; ++k) {
            const auto& ins = cands[k].ins;
            state.push_back(ins.out);
            state_set.insert(ins.out);
            path.push_back(ins);

            if (dfs(state, state_set, targets, limit, depth_left - 1, path)) {
                return true;
            }

            path.pop_back();
            state_set.erase(ins.out);
            state.pop_back();
        }
        return false;
    }
};

} // namespace tumbleweed
