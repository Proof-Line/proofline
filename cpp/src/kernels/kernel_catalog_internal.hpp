#pragma once

#include <proofline/kernels/kernel_catalog.hpp>
#include <stdexcept>

namespace proofline::kernels::catalog {

// A standalone caller may provide only canonical rates and keep every
// incoming spelling in the alias table. Resolve before checking membership.
inline const resources::Rate&
rate(const resources::ConstraintIR& constraints, std::string_view spelling) {
    const auto& rates = constraints.profile().rates();
    const auto canonical =
        constraints.canonical_format(spelling.empty() ? builtin_kernel_dtype() : spelling);
    const auto it = rates.find(canonical);
    if (it == rates.end())
        throw std::invalid_argument("Unknown kernel precision: " + canonical);
    return it->second;
}
} // namespace proofline::kernels::catalog
