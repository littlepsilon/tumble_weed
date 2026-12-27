#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tumbleweed {

constexpr int NUM_REGS = 48;
constexpr int MAX_OPS = 4096;

using u64 = uint64_t;
using i64 = int64_t;
using u128 = __uint128_t;

enum class Op : uint8_t {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3
};

inline char op_to_char(Op op) {
    switch (op) {
        case Op::Add: return '+';
        case Op::Sub: return '-';
        case Op::Mul: return '*';
        case Op::Div: return '/';
    }
    return '?';
}

inline std::optional<Op> char_to_op(char c) {
    switch (c) {
        case '+': return Op::Add;
        case '-': return Op::Sub;
        case '*': return Op::Mul;
        case '/': return Op::Div;
        default:  return std::nullopt;
    }
}

struct PhysicalInst {
    Op op;
    uint8_t a;
    uint8_t b;
    uint8_t dst;
};

struct Puzzle {
    std::string id;
    u64 limit = 0;
    std::vector<u64> starts;
    std::vector<u64> targets;
    std::vector<u64> hint_order;
};

// Safe exact arithmetic under [1, limit]
inline std::optional<u64> eval_op(Op op, u64 x, u64 y, u64 limit) {
    if (x == 0 || y == 0) return std::nullopt;
    switch (op) {
        case Op::Add: {
            if (x > limit || y > limit || x > limit - y) return std::nullopt;
            return x + y;
        }
        case Op::Sub: {
            if (x <= y) return std::nullopt;
            u64 r = x - y;
            return (r >= 1 && r <= limit) ? std::optional<u64>(r) : std::nullopt;
        }
        case Op::Mul: {
            u128 p = static_cast<u128>(x) * static_cast<u128>(y);
            if (p == 0 || p > static_cast<u128>(limit)) return std::nullopt;
            return static_cast<u64>(p);
        }
        case Op::Div: {
            if (y == 0 || x % y != 0) return std::nullopt;
            u64 r = x / y;
            return (r >= 1 && r <= limit) ? std::optional<u64>(r) : std::nullopt;
        }
    }
    return std::nullopt;
}

// SSA / value-level instruction (before or independent of physical registers)
struct DagNode {
    Op op;
    u64 va;
    u64 vb;
    u64 out;
};

struct ValidationResult {
    bool ok = false;
    int ops = 0;
    int peak_live = 0;
    size_t covered_targets = 0;
    size_t total_targets = 0;
    std::string error;
};

inline ValidationResult validate_program(const Puzzle& puz, const std::vector<PhysicalInst>& prog) {
    ValidationResult res;
    res.ops = static_cast<int>(prog.size());
    res.total_targets = puz.targets.size();
    if (prog.size() > MAX_OPS) {
        res.error = "Exceeds MAX_OPS (4096)";
        return res;
    }

    std::array<u64, NUM_REGS> reg{};
    std::array<bool, NUM_REGS> def{};
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<u64> seen;

    for (size_t i = 0; i < puz.starts.size(); ++i) {
        if (i >= NUM_REGS) {
            res.error = "Too many starts";
            return res;
        }
        u64 v = puz.starts[i];
        if (v == 0 || v > puz.limit) {
            res.error = "Invalid start value";
            return res;
        }
        reg[i] = v;
        def[i] = true;
        if (target_set.count(v)) seen.insert(v);
    }

    int live = static_cast<int>(puz.starts.size());
    res.peak_live = live;

    for (size_t t = 0; t < prog.size(); ++t) {
        const auto& ins = prog[t];
        if (ins.a >= NUM_REGS || ins.b >= NUM_REGS || ins.dst >= NUM_REGS) {
            res.error = "Register out of range at step " + std::to_string(t);
            return res;
        }
        if (!def[ins.a] || !def[ins.b]) {
            res.error = "Undefined source register at step " + std::to_string(t);
            return res;
        }
        auto val = eval_op(ins.op, reg[ins.a], reg[ins.b], puz.limit);
        if (!val.has_value()) {
            std::ostringstream oss;
            oss << "Illegal arithmetic at step " << t << ": "
                << reg[ins.a] << " " << op_to_char(ins.op) << " " << reg[ins.b];
            res.error = oss.str();
            return res;
        }
        if (!def[ins.dst]) {
            def[ins.dst] = true;
            ++live;
            if (live > res.peak_live) res.peak_live = live;
        }
        reg[ins.dst] = *val;
        if (target_set.count(*val)) seen.insert(*val);
    }

    res.covered_targets = seen.size();
    if (seen.size() != target_set.size()) {
        res.error = "Missing targets: " + std::to_string(target_set.size() - seen.size());
        return res;
    }
    res.ok = true;
    return res;
}

// Convert a valid physical program into its exact sequence of value instructions
inline std::vector<DagNode> program_to_val_insts(const Puzzle& puz, const std::vector<PhysicalInst>& prog) {
    std::array<u64, NUM_REGS> reg{};
    std::vector<DagNode> out;
    out.reserve(prog.size());
    for (size_t i = 0; i < puz.starts.size(); ++i) reg[i] = puz.starts[i];
    for (const auto& ins : prog) {
        u64 va = reg[ins.a];
        u64 vb = reg[ins.b];
        auto r = eval_op(ins.op, va, vb, puz.limit);
        u64 v = r.value_or(0);
        out.push_back({ins.op, va, vb, v});
        reg[ins.dst] = v;
    }
    return out;
}

// Compute live value set BEFORE each instruction t (and after last instruction)
inline std::vector<std::unordered_set<u64>> compute_live_values(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    const size_t n = vprog.size();
    std::vector<std::unordered_set<u64>> live_before(n + 1);
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    // Backward liveness pass over value definitions
    std::unordered_set<u64> live;
    for (size_t i = n; i-- > 0;) {
        const auto& ins = vprog[i];
        live.erase(ins.out);
        if (!start_set.count(ins.va)) live.insert(ins.va);
        else live.insert(ins.va);
        if (!start_set.count(ins.vb)) live.insert(ins.vb);
        else live.insert(ins.vb);
        live_before[i] = live;
    }
    return live_before;
}

// Remove dead / duplicate instructions from a value sequence (preserving order)
inline std::vector<DagNode> eliminate_dead_dag_nodes(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());

    // First deduplicate: keep only the first instruction that defines each value
    std::unordered_set<u64> avail = start_set;
    std::vector<DagNode> dedup;
    dedup.reserve(vprog.size());
    for (const auto& ins : vprog) {
        if (avail.count(ins.out)) continue;
        if (!avail.count(ins.va) || !avail.count(ins.vb)) continue;
        auto chk = eval_op(ins.op, ins.va, ins.vb, puz.limit);
        if (!chk || *chk != ins.out) continue;
        dedup.push_back(ins);
        avail.insert(ins.out);
    }

    // Backward DCE: keep only instructions contributing to uncovered targets
    std::unordered_set<u64> needed;
    for (u64 t : puz.targets) {
        if (!start_set.count(t)) needed.insert(t);
    }
    std::vector<bool> keep(dedup.size(), false);
    for (size_t i = dedup.size(); i-- > 0;) {
        if (needed.count(dedup[i].out)) {
            keep[i] = true;
            needed.erase(dedup[i].out);
            if (!start_set.count(dedup[i].va)) needed.insert(dedup[i].va);
            if (!start_set.count(dedup[i].vb)) needed.insert(dedup[i].vb);
        }
    }

    std::vector<DagNode> out;
    out.reserve(dedup.size());
    for (size_t i = 0; i < dedup.size(); ++i) {
        if (keep[i]) out.push_back(dedup[i]);
    }
    return out;
}

// Compute peak live registers for a value program using optimal offline Belady eviction
// Returns std::nullopt if peak live > NUM_REGS (cannot be packed without recomputation)
inline std::optional<std::vector<PhysicalInst>> allocate_registers_belady(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    const size_t n = vprog.size();
    std::unordered_map<u64, std::vector<size_t>> uses;
    for (size_t i = 0; i < n; ++i) {
        uses[vprog[i].va].push_back(i);
        if (vprog[i].vb != vprog[i].va) {
            uses[vprog[i].vb].push_back(i);
        }
    }
    std::unordered_map<u64, size_t> use_ptr;

    auto next_use_after = [&](u64 v, size_t step) -> size_t {
        auto it = uses.find(v);
        if (it == uses.end()) return std::numeric_limits<size_t>::max();
        auto& vec = it->second;
        size_t& p = use_ptr[v];
        while (p < vec.size() && vec[p] <= step) ++p;
        if (p >= vec.size()) return std::numeric_limits<size_t>::max();
        return vec[p];
    };

    std::array<u64, NUM_REGS> reg_val{};
    std::array<bool, NUM_REGS> reg_used{};
    std::unordered_map<u64, int> val_to_reg;

    if (puz.starts.size() > NUM_REGS) return std::nullopt;
    for (size_t i = 0; i < puz.starts.size(); ++i) {
        reg_val[i] = puz.starts[i];
        reg_used[i] = true;
        val_to_reg[puz.starts[i]] = static_cast<int>(i);
    }

    std::vector<PhysicalInst> out;
    out.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& ins = vprog[i];
        auto ita = val_to_reg.find(ins.va);
        auto itb = val_to_reg.find(ins.vb);
        if (ita == val_to_reg.end() || itb == val_to_reg.end()) {
            return std::nullopt; // Operand was evicted before use
        }
        int ra = ita->second;
        int rb = itb->second;

        // If output already exists in a register, skip (shouldn't happen after DCE)
        if (val_to_reg.count(ins.out)) {
            continue;
        }

        // Prefer: (1) free register, (2) register whose value is never used again,
        // (3) register with farthest next use (Belady's MIN)
        int dst = -1;
        for (int r = 0; r < NUM_REGS; ++r) {
            if (!reg_used[r]) {
                dst = r;
                break;
            }
        }
        if (dst == -1) {
            size_t best_dist = 0;
            for (int r = 0; r < NUM_REGS; ++r) {
                size_t nu = next_use_after(reg_val[r], i);
                if (nu == std::numeric_limits<size_t>::max()) {
                    dst = r;
                    break;
                }
                if (nu > best_dist) {
                    best_dist = nu;
                    dst = r;
                }
            }
            if (dst == -1 || best_dist <= i) {
                // We can overwrite ra or rb ONLY if they are dead after step i
                if (next_use_after(ins.va, i) == std::numeric_limits<size_t>::max()) dst = ra;
                else if (next_use_after(ins.vb, i) == std::numeric_limits<size_t>::max()) dst = rb;
                else return std::nullopt;
            }
        }

        out.push_back({ins.op, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(dst)});
        if (reg_used[dst]) {
            val_to_reg.erase(reg_val[dst]);
        }
        reg_used[dst] = true;
        reg_val[dst] = ins.out;
        val_to_reg[ins.out] = dst;
    }

    return out;
}

// Measure peak live pressure of a value ordering (exact lower bound on registers needed)
inline int peak_live_pressure(const Puzzle& puz, const std::vector<DagNode>& vprog) {
    const size_t n = vprog.size();
    std::unordered_map<u64, size_t> last_use;
    for (size_t i = 0; i < n; ++i) {
        last_use[vprog[i].va] = i;
        last_use[vprog[i].vb] = i;
    }
    std::unordered_set<u64> live;
    for (u64 s : puz.starts) {
        if (last_use.count(s)) live.insert(s);
    }
    int peak = static_cast<int>(live.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& ins = vprog[i];
        // Both sources read before dst written
        if (last_use.count(ins.out)) {
            live.insert(ins.out);
        }
        if (static_cast<int>(live.size()) > peak) peak = static_cast<int>(live.size());
        if (last_use[ins.va] == i) live.erase(ins.va);
        if (last_use[ins.vb] == i) live.erase(ins.vb);
        if (!last_use.count(ins.out) || last_use[ins.out] == i) live.erase(ins.out);
    }
    return peak;
}

// Extract set of intermediate (non-start, non-target) values for Jaccard diversity J
inline std::unordered_set<u64> intermediate_values(
    const Puzzle& puz,
    const std::vector<DagNode>& vprog) {
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<u64> mid;
    for (const auto& ins : vprog) {
        if (!start_set.count(ins.out) && !target_set.count(ins.out)) {
            mid.insert(ins.out);
        }
    }
    return mid;
}

// Jaccard similarity between two programs' intermediate value sets
inline double jaccard_similarity(
    const std::unordered_set<u64>& a,
    const std::unordered_set<u64>& b) {
    if (a.empty() && b.empty()) return 1.0;
    size_t inter = 0;
    const auto& small = (a.size() <= b.size()) ? a : b;
    const auto& large = (a.size() <= b.size()) ? b : a;
    for (u64 v : small) {
        if (large.count(v)) ++inter;
    }
    size_t uni = a.size() + b.size() - inter;
    return uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

// Serialize program to Kaggle JSON format
inline std::string program_to_json(const std::vector<PhysicalInst>& prog) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "[\"" << op_to_char(prog[i].op) << "\","
            << static_cast<int>(prog[i].a) << ","
            << static_cast<int>(prog[i].b) << ","
            << static_cast<int>(prog[i].dst) << "]";
    }
    oss << "]";
    return oss.str();
}

// Fast integer binary-ladder fallback builder to guarantee a valid initial solution
// for any puzzle even without a warm-start CSV.
inline std::vector<DagNode> build_greedy_baseline_dag(const Puzzle& puz) {
    std::vector<DagNode> vprog;
    std::unordered_set<u64> avail(puz.starts.begin(), puz.starts.end());

    auto ensure_val = [&](auto& self, u64 target) -> bool {
        if (avail.count(target)) return true;

        // 1. Check direct 1-op from available values
        std::vector<u64> cur(avail.begin(), avail.end());
        for (u64 x : cur) {
            if (x == 1 && !avail.count(1)) continue;
            if (target > x && avail.count(target - x)) {
                vprog.push_back({Op::Add, x, target - x, target});
                avail.insert(target);
                return true;
            }
            if (target % x == 0 && avail.count(target / x)) {
                vprog.push_back({Op::Mul, x, target / x, target});
                avail.insert(target);
                return true;
            }
            if (x > target && avail.count(x - target)) {
                vprog.push_back({Op::Sub, x, x - target, target});
                avail.insert(target);
                return true;
            }
            if (x % target == 0 && avail.count(x / target)) {
                vprog.push_back({Op::Div, x, x / target, target});
                avail.insert(target);
                return true;
            }
        }

        // 2. Ensure 1 is available
        if (!avail.count(1)) {
            u64 s = puz.starts[0];
            vprog.push_back({Op::Div, s, s, 1});
            avail.insert(1);
            if (target == 1) return true;
        }

        // 3. Binary synthesis (using doubling and +1)
        if (target % 2 == 0) {
            if (!avail.count(2)) {
                vprog.push_back({Op::Add, 1, 1, 2});
                avail.insert(2);
            }
            if (!self(self, target / 2)) return false;
            vprog.push_back({Op::Add, target / 2, target / 2, target});
            avail.insert(target);
            return true;
        } else {
            if (!self(self, target - 1)) return false;
            vprog.push_back({Op::Add, target - 1, 1, target});
            avail.insert(target);
            return true;
        }
    };

    // Sort targets ascending so smaller targets become building blocks
    std::vector<u64> sorted_targets = puz.targets;
    std::sort(sorted_targets.begin(), sorted_targets.end());
    for (u64 t : sorted_targets) {
        if (!avail.count(t)) {
            ensure_val(ensure_val, t);
        }
    }

    return eliminate_dead_dag_nodes(puz, vprog);
}

inline std::vector<PhysicalInst> build_greedy_baseline_program(const Puzzle& puz) {
    std::vector<u64> sorted_targets = puz.targets;
    std::sort(sorted_targets.begin(), sorted_targets.end());
    auto clean = build_greedy_baseline_dag(puz);
    auto packed = allocate_registers_belady(puz, clean);
    if (packed.has_value()) return *packed;

    // Guaranteed-safe sequential fallback (uses <= 3 live registers per target: 1, acc, tmp)
    std::vector<PhysicalInst> safe;
    // Put 1 in r[45], target accumulator in r[46]
    u64 s0 = puz.starts[0];
    int r_one = 45;
    int r_acc = 46;
    if (s0 == 1) {
        r_one = 0;
    } else {
        safe.push_back({Op::Div, 0, 0, static_cast<uint8_t>(r_one)});
    }
    for (u64 t : sorted_targets) {
        if (std::find(puz.starts.begin(), puz.starts.end(), t) != puz.starts.end()) continue;
        // Find highest bit
        int msb = 63 - __builtin_clzll(t);
        safe.push_back({Op::Div, static_cast<uint8_t>(r_one), static_cast<uint8_t>(r_one), static_cast<uint8_t>(r_acc)});
        for (int b = msb - 1; b >= 0; --b) {
            safe.push_back({Op::Add, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(r_acc), static_cast<uint8_t>(r_acc)});
            if ((t >> b) & 1ULL) {
                safe.push_back({Op::Add, static_cast<uint8_t>(r_acc), static_cast<uint8_t>(r_one), static_cast<uint8_t>(r_acc)});
            }
        }
    }
    return safe;
}


// Global 1-op peephole collapse: if any value `out` can be computed in 1 op from
// values already defined earlier in the program, replace its instruction and run DCE
// to eliminate any private subtree that becomes dead. Repeats to fixed point.
inline std::vector<DagNode> global_peephole_collapse(
    const Puzzle& puz,
    std::vector<DagNode> vprog) {
    vprog = eliminate_dead_dag_nodes(puz, vprog);
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    for (int pass = 0; pass < 4; ++pass) {
        bool changed = false;
        std::vector<u64> avail_vec(puz.starts.begin(), puz.starts.end());
        std::unordered_set<u64> avail_set(avail_vec.begin(), avail_vec.end());
        // Track fan-in count of each value so we prefer operands that are already widely used
        std::unordered_map<u64, int> use_cnt;
        for (const auto& ins : vprog) {
            use_cnt[ins.va]++;
            if (ins.vb != ins.va) use_cnt[ins.vb]++;
        }

        for (size_t i = 0; i < vprog.size(); ++i) {
            const u64 t = vprog[i].out;
            // Only rewrite if current operands are NOT already heavily reused elsewhere
            // or if a 1-op rewrite uses strictly higher-fanout operands
            int cur_score = (use_cnt[vprog[i].va] >= 2 ? 1 : 0) + (use_cnt[vprog[i].vb] >= 2 ? 1 : 0);
            if (cur_score == 2) {
                avail_vec.push_back(t);
                avail_set.insert(t);
                continue;
            }
            bool found = false;
            DagNode best_ins = vprog[i];
            int best_score = cur_score;
            for (u64 a : avail_vec) {
                if (a == 0) continue;
                auto check = [&](Op op, u64 x, u64 y) {
                    if (x == best_ins.va && y == best_ins.vb && op == best_ins.op) return;
                    if (!avail_set.count(y)) return;
                    int sc = (use_cnt[x] >= 2 ? 1 : 0) + (use_cnt[y] >= 2 ? 1 : 0);
                    if (sc > best_score) {
                        auto r = eval_op(op, x, y, puz.limit);
                        if (r && *r == t) {
                            best_score = sc;
                            best_ins = {op, x, y, t};
                            found = true;
                        }
                    }
                };
                if (t > a) check(Op::Add, a, t - a);
                if (a > t) check(Op::Sub, a, a - t);
                if (t % a == 0) check(Op::Mul, a, t / a);
                if (t > 0 && a % t == 0) check(Op::Div, a, a / t);
                if (best_score == 2) break;
            }
            if (found) {
                vprog[i] = best_ins;
                changed = true;
            }
            avail_vec.push_back(t);
            avail_set.insert(t);
        }

        auto cleaned = eliminate_dead_dag_nodes(puz, vprog);
        if (cleaned.size() < vprog.size()) {
            vprog = std::move(cleaned);
            changed = true;
        } else {
            vprog = std::move(cleaned);
        }
        if (!changed) break;
    }
    return vprog;
}


// Exact backward physical dead-store elimination (safe on rematerialized <=48-reg programs).
// Removes any instruction writing r[dst] when:
//   (1) r[dst] is NOT live (never read before being overwritten or program end), AND
//   (2) the value written is either not a target, or already achieved by another kept instruction/start.
inline std::vector<PhysicalInst> eliminate_dead_physical_stores(const Puzzle& puz, const std::vector<PhysicalInst>& prog) {
    if (prog.empty()) return prog;
    const size_t n = prog.size();
    std::array<u64, NUM_REGS> reg{};
    std::array<bool, NUM_REGS> def{};
    std::vector<u64> outs(n, 0);
    std::unordered_set<u64> target_set(puz.targets.begin(), puz.targets.end());
    std::unordered_set<u64> start_set(puz.starts.begin(), puz.starts.end());

    for (size_t i = 0; i < puz.starts.size() && i < NUM_REGS; ++i) {
        reg[i] = puz.starts[i];
        def[i] = true;
    }
    for (size_t t = 0; t < n; ++t) {
        const auto& ins = prog[t];
        auto v = eval_op(ins.op, reg[ins.a], reg[ins.b], puz.limit);
        if (!v.has_value()) return prog;
        outs[t] = *v;
        reg[ins.dst] = *v;
        def[ins.dst] = true;
    }

    // Track which targets are satisfied by starts
    std::unordered_set<u64> kept_targets;
    for (u64 s : puz.starts) {
        if (target_set.count(s)) kept_targets.insert(s);
    }

    // Backward liveness pass over physical registers 0..47
    std::array<bool, NUM_REGS> live{};
    std::vector<bool> keep(n, false);
    for (size_t t = n; t-- > 0;) {
        const auto& ins = prog[t];
        bool need_for_target = target_set.count(outs[t]) && !kept_targets.count(outs[t]);
        if (live[ins.dst] || need_for_target) {
            keep[t] = true;
            if (target_set.count(outs[t])) kept_targets.insert(outs[t]);
            live[ins.dst] = false; // overwritten by this instruction
            live[ins.a] = true;
            live[ins.b] = true;
        }
    }

    std::vector<PhysicalInst> out;
    out.reserve(n);
    for (size_t t = 0; t < n; ++t) {
        if (keep[t]) out.push_back(prog[t]);
    }
    return (out.size() < n && validate_program(puz, out).ok) ? out : prog;
}

} // namespace tumbleweed
