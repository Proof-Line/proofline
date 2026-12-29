#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace proofline::pareto {

/// Return original indices of all undominated rows of a row-major objective
/// matrix. Every column is minimized. A dominates B if A <= B + tolerance
/// everywhere and A < B - tolerance somewhere. Ties retain their input order.
/// Omitted tolerances mean exact comparisons. +/-infinity are ordered, NaN is not.
[[nodiscard]] std::vector<std::size_t>
frontier(std::span<const double> rows, std::size_t columns, std::span<const double> tolerance = {});

// Track D Pillar 3 (BoundLadderComparability.lean):
// Self-contained foundation-layer certified multi-objective interval Pareto dominance.
// `tier` uses the canonical 4-tier ladder index (0=Uncond, 1=AlgFamily, 2=ScheduleClass, 3=Measured).
struct Interval {
    double lower{};
    double upper{};

    [[nodiscard]] bool valid() const noexcept;
};

struct IntervalBox {
    int tier{0};
    std::vector<Interval> objectives;
};

struct DominatedEntry {
    std::size_t index{};
    std::size_t dominator{};
    std::vector<double> margins;
};

struct CertifiedFrontierResult {
    std::vector<std::size_t> frontier_indices;
    std::vector<DominatedEntry> strictly_dominated;
    bool tier_mismatch{false};
    std::string error;
};

/// Certified interval Pareto frontier (all objectives minimized).
/// Box A strictly dominates box B iff same tier, A.upper[o] <= B.lower[o] for all o,
/// and A.upper[o] < B.lower[o] for at least one o.
[[nodiscard]] CertifiedFrontierResult
certified_frontier(std::span<const IntervalBox> candidates);

} // namespace proofline::pareto
