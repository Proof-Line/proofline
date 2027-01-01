#pragma once

#include "equivalence.hpp"

#include <utility>

namespace proofline::transformation::equality::detail {

using Assignment = std::vector<std::pair<Id, Id>>; // postorder (class, chosen term)

struct CostModel {
    const SearchPolicy& policy;
    const Target& target;
    const ErrorBudget& budget;
    bool precompute;
    double weight_bytes;

    [[nodiscard]] Assessment price(const EGraph& graph, Id id, const Term& term) const;

private:
    [[nodiscard]] double width(const EquivalenceClass& group) const;
    [[nodiscard]] Stability stability(const std::string& algorithm, const ErrorBudget& scope) const;
};

// One cache per immutable graph snapshot. Saturation changes both class IDs
// and available terms, so the original and searched DAGs use distinct caches.
class DagPricing {
public:
    DagPricing(const EGraph& graph, const CostModel& model);
    [[nodiscard]] bool stable(Id id, Id index) const;
    [[nodiscard]] Assessment evaluate(const Assignment& order) const;

private:
    std::vector<std::vector<Assessment>> costs_;
    const CostModel& model_;
};

} // namespace proofline::transformation::equality::detail
