#pragma once

#include "proofline/transformation/products.hpp"
#include "proofline/transformation/rewrites.hpp"

namespace proofline::transformation::machine {

// A storage-constrained solve has a different feasible set and must keep
// the full frontier even when the ordinary preference is arithmetic.
[[nodiscard]] inline bool
prefer_work(rewrites::ChainObjective objective, const Target* target) {
    return objective == rewrites::ChainObjective::Work
           && !(target && (target->objective == Objective::Memory || target->memory_budget));
}

// Generic dispatchers can share one target-specific definition per file.
[[nodiscard]] bool chain_has_profile(const Target* target, const std::string& site);

// A concrete observation on (batch, m, k, n, p) overrides the fallback
// rule. An unbounded memory decision instead needs a runtime comparison.
[[nodiscard]] std::optional<products::Predicate> chain_predicate(
    const Target* target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left,
    rewrites::ChainObjective objective
);

[[nodiscard]] std::string render_chain_predicate(
    const products::Predicate&,
    bool left,
    const rewrites::RewritePolicy&,
    rewrites::ChainObjective
);

[[nodiscard]] bool price_profile_shape(
    const Target& target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left,
    std::span<const compiler::Dimension> axes
);

// Each factor keeps its own leading dimensions. Broadcast multiplicity is
// a property of a *subchain*, not of the entire result or one call context.
[[nodiscard]] rewrites::ProductChoice price_source_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const semantics::Region& region,
    std::span<const semantics::Id> members,
    std::span<const semantics::Id> operands,
    std::span<const compiler::Dimension> dimensions,
    std::span<const compiler::Edge> original,
    std::string_view dtype,
    rewrites::ChainQuery* chains
);

// Price the same tree on a linked shape without rebuilding a function,
// re-running rewrites or allocating a second copy of the program.
[[nodiscard]] rewrites::ProductChoice price_linked_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const products::Tree& tree,
    const products::ShapeKey& shapes,
    std::span<const double> widths,
    double activation_bytes,
    rewrites::ChainObjective objective
);

} // namespace proofline::transformation::machine

namespace proofline::transformation::rewrites {
[[nodiscard]] RewritePlan plan_rewrites(
    const semantics::Region&,
    std::span<const Traits>,
    const RewritePolicy&,
    const ProductStudy&,
    std::string_view dtype,
    rewrites::ChainQuery* chains
);
} // namespace proofline::transformation::rewrites
