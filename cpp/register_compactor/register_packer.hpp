#pragma once

#include "optimizer_core.hpp"
#include "register_subcube_harvester.hpp"
#include "optimizer_profile.hpp"

#include <optional>
#include <random>
#include <vector>

namespace tumbleweed {

// Unified 48-register packing fallback chain:
// Belady optimal spilling -> Simulated Annealing 48-reg packer -> Cube48 repair -> PhysDSE -> Verifier.
inline std::optional<PackableCandidate> pack_to_48_registers(
    const Puzzle& puz,
    const std::vector<DagNode>& dag,
    std::mt19937_64& rng,
    int sa_steps = 4000,
    bool apply_phys_dse = false) {
    auto pk = allocate_registers_belady(puz, dag);
    if (!pk.has_value()) pk = pack_registers_simulated_annealing(puz, dag, rng, sa_steps);
    if (!pk.has_value()) pk = repair_register_spills_48(puz, dag);
    if (!pk.has_value()) return std::nullopt;

    std::vector<PhysicalInst> prog = apply_phys_dse ? eliminate_dead_physical_stores(puz, *pk) : std::move(*pk);
    auto v = validate_program(puz, prog);
    if (!v.ok) return std::nullopt;

    PackableCandidate out;
    out.dag = dag;
    out.prog = std::move(prog);
    out.ops = v.ops;
    out.peak_live = v.peak_live;
    out.covered_targets = v.covered_targets;
    out.total_targets = v.total_targets;
    out.valid = true;
    return out;
}

// Monotonic replacement helper: only accepts a candidate if strictly shorter AND verified valid.
inline bool try_improve_candidate(PackableCandidate& current, PackableCandidate&& cand) {
    if (!cand.valid) return false;
    if (!current.valid || cand.ops < current.ops) {
        current = std::move(cand);
        return true;
    }
    return false;
}

} // namespace tumbleweed
