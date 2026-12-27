#pragma once

#include <proofline/kernels/axis_policy.hpp>
#include <proofline/kernels/dispatch.hpp>
#include <proofline/kernels/gemm_search.hpp>
#include <proofline/nongemm.hpp>
#include <proofline/resources/architecture.hpp>
#include <proofline/resources/catalog.hpp>
#include <proofline/resources/constraints.hpp>

namespace proofline::kernels {

// FX staging follows the actual tensor ABI. The workload keeps the
// caller's traffic convention for costing transfers.
struct FxGemmPlanner {
    GemmPlanner physical;
    double traffic_bytes;
};

[[nodiscard]] FxGemmPlanner fx_gemm(
    const resources::ConstraintIR&,
    std::string_view format,
    double fallback_l2_bw_ratio,
    GemmPolicy policy,
    const BankPolicy& layout
);

// Built-in planners supply the search policy. ConstraintIR supplies all
// target facts; the ResourceProfile overloads use the bundled ISA defaults.
struct KernelTarget {
    nongemm::Machine machine;
    occupancy::Limits limits;
    double element_bytes;
    resources::BuiltinArchitecture architecture;
};

[[nodiscard]] std::string_view builtin_kernel_dtype();
[[nodiscard]] KernelTarget
builtin_kernel_target(const resources::ConstraintIR&, std::string_view format = {});
[[nodiscard]] KernelTarget
builtin_kernel_target(const resources::ResourceProfile&, std::string_view format = {});
[[nodiscard]] const BankPolicy& builtin_bank_policy();
[[nodiscard]] const GemmPolicy& builtin_gemm_policy();
[[nodiscard]] const GemmPolicy& builtin_gemm_policy(AxisPolicy);
// The schedule policy owns the cache-rate fallback. Resolve instruction
// aliases from the requested spelling before consulting the format catalog.
[[nodiscard]] GemmTarget
gemm_target(const resources::ConstraintIR&, std::string_view format, double fallback_l2_bw_ratio);
[[nodiscard]] GemmPlanner
builtin_gemm(const resources::ConstraintIR&, std::string_view format = {});
[[nodiscard]] GemmPlanner
builtin_gemm(const resources::ResourceProfile&, std::string_view format = {});
[[nodiscard]] LaunchPlan builtin_launch(const resources::ConstraintIR&, const LaunchRequest&);
[[nodiscard]] LaunchPlan builtin_launch(const resources::ResourceProfile&, const LaunchRequest&);
} // namespace proofline::kernels
