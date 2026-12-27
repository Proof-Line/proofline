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

struct LaunchSpace {
    std::size_t candidates{};
    occupancy::Count max_shared_bytes{}, max_warps{};
    std::string_view scope{};
    int max_registers_per_thread{};
    std::vector<std::pair<int, int>> register_limits_by_warps{};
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
    LaunchCache* cache = nullptr
);
} // namespace proofline::transformation
