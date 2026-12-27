#pragma once
// hybrid_wavefront/include/adaptive_fit.hpp
// Standalone Online Bayesian Size-Fit Estimator for all C++ engines
// (slow_cooling, cpu_solver, native_oracles, hybrid_wavefront).
// Replaces ALL hardcoded 205/220/229/230 cutoffs with a continuous R-scaled model:
//   P_fit(n) = (hits[b] + k * p0(n, R)) / (asks[b] + k)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace halfwidth_fit {

class AdaptiveFitModel {
public:
    static constexpr int MAX_BINS = 128;

    explicit AdaptiveFitModel(int num_regs = 48, int bin_width = 8, double bayes_k = 4.0)
        : num_regs_(std::max(1, num_regs)),
          bin_width_(std::max(1, bin_width)),
          bayes_k_(bayes_k) {
        for (auto& x : asks_) x.store(0, std::memory_order_relaxed);
        for (auto& x : hits_) x.store(0, std::memory_order_relaxed);
    }

    int bin_of(int n) const {
        if (n <= 0) return 0;
        return std::min(MAX_BINS - 1, n / bin_width_);
    }

    // Smooth R-scaled logistic prior (no hardcoded 205/220/230 cliffs)
    double prior_prob(int n) const {
        double midpoint = 4.55 * static_cast<double>(num_regs_);
        double scale    = std::max(4.0, 0.25 * static_cast<double>(num_regs_));
        double z        = (static_cast<double>(n) - midpoint) / scale;
        return 1.0 / (1.0 + std::exp(z));
    }

    double fit_prob(int n) const {
        int b = bin_of(n);
        double a = static_cast<double>(asks_[b].load(std::memory_order_relaxed));
        double h = static_cast<double>(hits_[b].load(std::memory_order_relaxed));
        return (h + bayes_k_ * prior_prob(n)) / (a + bayes_k_);
    }

    // Continuous effort multiplier in [0.15, 1.0]:
    //   - Very high P_fit (~1.0): lightweight fast pass (~0.25)
    //   - Uncertain middle band (~0.5): peak effort (1.0)
    //   - Very low P_fit (~0.0): gentle low-cost probe (~0.15)
    double budget_scale(int n) const {
        double p = fit_prob(n);
        double uncertainty = 4.0 * p * (1.0 - p); // peaks at 1.0 when p = 0.5
        return std::clamp(0.15 + 0.85 * uncertainty, 0.15, 1.0);
    }

    void observe(int n, bool ok) {
        int b = bin_of(n);
        asks_[b].fetch_add(1, std::memory_order_relaxed);
        if (ok) hits_[b].fetch_add(1, std::memory_order_relaxed);
    }

private:
    int num_regs_;
    int bin_width_;
    double bayes_k_;
    std::array<std::atomic<uint64_t>, MAX_BINS> asks_{};
    std::array<std::atomic<uint64_t>, MAX_BINS> hits_{};
};

// Shared per-register-count singleton accessor for legacy engines
inline AdaptiveFitModel& global_fit_model(int num_regs = 48) {
    static AdaptiveFitModel inst(num_regs);
    return inst;
}

} // namespace halfwidth_fit
