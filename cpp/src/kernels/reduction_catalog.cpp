#include <proofline/kernels/codegen.hpp>
#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/kernels/reduction_catalog.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace proofline::kernels {
namespace {
struct RowEntry {
    std::string_view name;
    RowOperation operation;
};

#include "reduction_defaults.inc"

RowOperation
lookup(std::string_view name) {
    constexpr std::string_view whitespace = " \t\n\r\v\f";
    const std::size_t begin = name.find_first_not_of(whitespace);
    if (begin == std::string_view::npos)
        throw std::invalid_argument("Expected a row operation");
    name = name.substr(begin, name.find_last_not_of(whitespace) - begin + 1);
    for (const RowEntry& entry : operations)
        if (entry.name == name)
            return entry.operation;
    // The host accepts conventional capitalizations such as RMSNorm.
    std::string key(name);
    for (char& c : key)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    for (const RowEntry& entry : operations)
        if (entry.name == key)
            return entry.operation;
    throw std::invalid_argument("Unknown row operation: " + key);
}
} // namespace

const ReductionPolicy&
builtin_reduction_policy() {
    static const ReductionPolicy policy = default_policy();
    return policy;
}

ReductionRequest
builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation,
    std::string_view dtype
) {
    return builtin_reduction(resources::ConstraintIR(target), operation, dtype);
}

ReductionRequest
builtin_reduction(
    const resources::ConstraintIR& constraints,
    std::string_view operation,
    std::string_view dtype
) {
    return builtin_reduction(constraints, operation, dtype, nongemm::AxisPolicy::Catalog);
}

ReductionRequest
builtin_reduction(
    const resources::ResourceProfile& target,
    std::string_view operation,
    std::string_view dtype,
    nongemm::AxisPolicy policy
) {
    return builtin_reduction(resources::ConstraintIR(target), operation, dtype, policy);
}

ReductionRequest
builtin_reduction(
    const resources::ConstraintIR& constraints,
    std::string_view operation,
    std::string_view dtype,
    nongemm::AxisPolicy policy
) {
    const KernelTarget hardware = builtin_kernel_target(constraints, dtype);
    const nongemm::Count pointer_bytes = emitted_element_bytes(
        constraints.canonical_format(dtype.empty() ? builtin_kernel_dtype() : dtype)
    );
    if (hardware.element_bytes < 1. && !pointer_bytes)
        throw std::invalid_argument("Sub-byte packed reduction dtype is not supported directly");
    return {
        hardware.element_bytes,
        hardware.machine,
        hardware.limits,
        constraints.profile().cache_capacity(),
        std::min(default_limit, hardware.limits.max_registers_per_thread),
        default_top_k,
        lookup(operation.empty() ? default_operation : operation),
        policy == nongemm::AxisPolicy::Legacy ? legacy_policy() : builtin_reduction_policy(),
        RowLowering::any,
        pointer_bytes,
        constraints.profile().usable_vram_bytes()
    };
}

ReductionPlan
schedule_reduction(
    const resources::ResourceProfile& target,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation,
    std::string_view dtype
) {
    return schedule_reduction(resources::ConstraintIR(target), rows, width, operation, dtype);
}

ReductionPlan
schedule_reduction(
    const resources::ConstraintIR& constraints,
    nongemm::Count rows,
    nongemm::Count width,
    std::string_view operation,
    std::string_view dtype
) {
    return schedule_reduction(builtin_reduction(constraints, operation, dtype), rows, width);
}
} // namespace proofline::kernels
