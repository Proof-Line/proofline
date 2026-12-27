#pragma once

#include <proofline/kernels/reduction_search.hpp>
#include <proofline/resources/constraints.hpp>

namespace proofline::kernels {

[[nodiscard]] const ReductionPolicy& builtin_reduction_policy();

// Resolve the packaged search domain and row dataflow into a standalone
// request. Customize the returned policy before reusing it for many shapes.
[[nodiscard]] ReductionRequest builtin_reduction(
    const resources::ConstraintIR& constraints,
    std::string_view operation = {},
    std::string_view dtype = {}
);
[[nodiscard]] ReductionRequest builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation = {},
    std::string_view dtype = {}
);
[[nodiscard]] ReductionRequest builtin_reduction(
    const resources::ConstraintIR& constraints,
    std::string_view operation,
    std::string_view dtype,
    nongemm::AxisPolicy policy
);
[[nodiscard]] ReductionRequest builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation,
    std::string_view dtype,
    nongemm::AxisPolicy policy
);

[[nodiscard]] ReductionPlan schedule_reduction(
    const resources::ConstraintIR& constraints,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation = {},
    std::string_view dtype = {}
);
[[nodiscard]] ReductionPlan schedule_reduction(
    const resources::ResourceProfile& target,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation = {},
    std::string_view dtype = {}
);

} // namespace proofline::kernels
