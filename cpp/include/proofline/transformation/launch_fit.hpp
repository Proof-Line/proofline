#pragma once

#include "proofline/kernels/emission.hpp"
#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation {

// A zero extent is symbolic. In a product, M is the flattened outer
// dimension of the left operand, N the width of the output and K the
// reduction extent. Vector expressions only need M and K.
struct LaunchSample {
    std::size_t m{}, n{}, k{};
    double weight{1.};
    auto operator<=>(const LaunchSample&) const = default;
};

struct LaunchCache;

[[nodiscard]] inline bool
has_launch_limits(const machine::Target* target) {
    return target && (target->constraints || target->limits.warp_size || target->shared_bytes > 0.);
}

// One CTA owns a complete logical row. The same geometry drives pricing,
// diagnostics and the generated kernel, even when the row requires a loop.
struct RowLaunch {
    std::size_t width;
    int block, warps;
    kernels::RowResources resources;
    occupancy::Count estimated_registers_per_thread, resident_ctas;
    std::size_t row_count{};
    double requested_bytes{};
    std::optional<occupancy::Count> register_grant{}, registers_for_residency{};
};

// The forward kernel requests data inputs on each scan, and affine
// operands plus an output on the final scan. These are pointer-level
// requests before caching, distinct from a target's outer-memory quote.
[[nodiscard]] inline double
row_requests(
    const kernels::KernelProgram& program,
    std::size_t passes,
    double elements,
    std::size_t element_bytes,
    double saved_statistics = 0.
) {
    const double affine = program.affine_inputs();
    return elements * element_bytes * (passes * (program.input_count - affine) + affine + 1.)
           + saved_statistics;
}

[[nodiscard]] inline double
row_statistics(kernels::KernelFamily family, kernels::Backend backend, bool training, double rows) {
    if (!training
        || backend != kernels::Backend::Triton
        || family == kernels::KernelFamily::Softmax)
        return 0.;
    return rows * (family == kernels::KernelFamily::RmsNorm ? 1. : 2.) * sizeof(float);
}

[[nodiscard]] RowLaunch row_launch(
    const kernels::KernelProgram&,
    kernels::Backend,
    const machine::Target&,
    std::size_t width,
    int block,
    int warps,
    bool training = false
);

struct LaunchSpace {
    std::size_t candidates{};
    occupancy::Count max_shared_bytes{}, max_warps{};
    std::string_view scope{};
    int max_registers_per_thread{};
    std::vector<std::pair<int, int>> register_limits_by_warps{};
    std::vector<RowLaunch> rows{};
};

// Specialize a fresh emitter template before pricing. Every bucket in the
// returned program satisfies the model, including the open-shape tail.
// On failure return a diagnostic and leave the program unchanged.
[[nodiscard]] std::string fit_launch(
    kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const machine::Target& target,
    bool prelude = false,
    std::string_view* adjustment = nullptr,
    std::span<const LaunchSample> workload = {},
    LaunchSpace* domain = nullptr,
    std::size_t lhs_panels = 1,
    LaunchCache* cache = nullptr,
    bool training = false
);
} // namespace proofline::transformation
