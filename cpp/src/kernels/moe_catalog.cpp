#include "proofline/kernels/moe_catalog.hpp"
#include "kernel_catalog_internal.hpp"
#include "proofline/kernels/kernel_catalog.hpp"

#include <algorithm>

namespace proofline::kernels {
namespace {
using Axis = std::vector<nongemm::Count>;

struct MoeAxes {
    Axis block_m, block_n, block_k, warps, stages;
    occupancy::Count reserve;
};

#include "moe_defaults.inc"
} // namespace

MoeSearch
builtin_moe(
    const resources::ResourceProfile& profile,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    return builtin_moe(resources::ConstraintIR(profile), dtype, weight_dtype);
}

MoeSearch
builtin_moe(
    const resources::ConstraintIR& constraints,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    return builtin_moe(constraints, dtype, weight_dtype, nongemm::AxisPolicy::Catalog);
}

MoeSearch
builtin_moe(
    const resources::ResourceProfile& profile,
    std::string_view dtype,
    std::string_view weight_dtype,
    nongemm::AxisPolicy policy
) {
    return builtin_moe(resources::ConstraintIR(profile), dtype, weight_dtype, policy);
}

MoeSearch
builtin_moe(
    const resources::ConstraintIR& constraints,
    std::string_view dtype,
    std::string_view weight_dtype,
    nongemm::AxisPolicy policy
) {
    if (weight_dtype.empty())
        weight_dtype = default_weight;
    const KernelTarget target = builtin_kernel_target(constraints, dtype);
    const bool async = target.architecture.has_cp_async || target.architecture.has_tma;
    auto axes = policy == nongemm::AxisPolicy::Catalog ? catalog_axes(async) : legacy_axes(async);
    return {
        target.machine,
        target.limits,
        std::move(axes.block_m),
        std::move(axes.block_n),
        std::move(axes.block_k),
        std::move(axes.warps),
        std::move(axes.stages),
        axes.reserve,
        std::min<occupancy::Count>(max_regs, target.limits.max_registers_per_thread),
        target.element_bytes,
        weight_dtype.empty() ? target.element_bytes
                             : catalog::rate(constraints, weight_dtype).storage_bytes,
        constraints.instruction(dtype.empty() ? builtin_kernel_dtype() : dtype).atom.k,
        async
    };
}

MoePlan
search_moe(
    const resources::ResourceProfile& profile,
    const MoeProblem& problem,
    std::optional<std::size_t> count,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    return search_moe(resources::ConstraintIR(profile), problem, count, dtype, weight_dtype);
}

MoePlan
search_moe(
    const resources::ConstraintIR& constraints,
    const MoeProblem& problem,
    std::optional<std::size_t> count,
    std::string_view dtype,
    std::string_view weight_dtype
) {
    return search_moe(
        builtin_moe(constraints, dtype, weight_dtype),
        problem,
        count.value_or(top_k)
    );
}
} // namespace proofline::kernels
