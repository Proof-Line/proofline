#pragma once

#include "proofline/transformation/launch_fit.hpp"

namespace proofline::transformation {

// For a shared-only profile, the emitter still determines the device
// execution ABI. Other machine properties remain open.
[[nodiscard]] occupancy::Limits launch_limits(const machine::Target& target);

[[nodiscard]] std::string derive_vectors(
    kernels::KernelProgram& program,
    kernels::Backend backend,
    const machine::Target& target,
    std::string_view& adjustment,
    std::size_t& candidates,
    std::span<const LaunchSample> workload,
    std::string_view dtype,
    bool training = false
);
} // namespace proofline::transformation
