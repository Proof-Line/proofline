#pragma once

#include "equivalence.hpp"

#include <tuple>
#include <utility>

namespace proofline::transformation::equality::detail {

using Assignment = std::vector<std::pair<Id, Id>>; // postorder (class, chosen term)

[[nodiscard]] inline bool
improves(const Assessment& a, const Assessment& b) {
    return std::tie(a.wall_us, a.work) < std::tie(b.wall_us, b.work);
}

struct Ports {
    double lhs_item{}, rhs_item{};
    bool fused{};
    bool operator==(const Ports&) const = default;
};

// Compile shape-dependent facts once. Operand widths depend on the chosen
// producers and are bound only when walking a complete postorder.
struct TermCost {
    Action action{Action::Compute};
    double element_bytes{};
    Assessment item{};
    const OperatorCost* recipe{};
    std::vector<double> frame;
    std::optional<Id> lhs_slot, rhs_slot, fused_slot;
    std::optional<Ports> bound;

    [[nodiscard]] const Assessment& bind(Ports ports);
};

struct CostModel {
    const SearchPolicy& policy;
    const Target& target;
    const ErrorBudget& budget;
    bool precompute;
    double weight_bytes;

    [[nodiscard]] TermCost prepare(const EGraph& graph, Id id, const Term& term) const;
    void quote(Assessment& cost, std::span<const Step> steps) const;

private:
    [[nodiscard]] Stability stability(const std::string& algorithm, const ErrorBudget& scope) const;
};

// One cache per immutable graph snapshot. Saturation changes both class IDs
// and available terms, so the original and searched DAGs use distinct caches.
class DagPricing {
public:
    DagPricing(const EGraph& graph, const CostModel& model);
    [[nodiscard]] bool stable(Id id, Id index) const;
    // Empty mask: materialize shared products, fuse eligible single uses.
    [[nodiscard]] Assessment
    evaluate(const Assignment& order, std::span<const std::uint8_t> fuse = {});

private:
    const EGraph& graph_;
    std::vector<std::vector<TermCost>> costs_;

    struct Output {
        Id slot{}, uses{};
        double item_bytes{};
        bool can_fuse_bias{};
    };

    std::vector<Output> outputs_;
    std::vector<Step> steps_;
    const CostModel& model_;
};

} // namespace proofline::transformation::equality::detail
