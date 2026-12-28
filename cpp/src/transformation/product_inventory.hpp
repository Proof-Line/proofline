#pragma once

#include "proofline/transformation/launch_fit.hpp"

namespace proofline::transformation {

// A trial witnesses one complete fixed-shape launch. Only the original
// project can supply its actual prelude, epilogue and physical layout.
struct ProductCandidate {
    std::size_t bm, bn, bk, warps, stages, scratch_bytes;
    double estimated_us;

    [[nodiscard]] std::string
    trial(std::string_view dtype, const LaunchSample& shape, std::size_t lhs_panels) const;
};

[[nodiscard]] std::vector<ProductCandidate> triton_product_candidates(
    const kernels::KernelProgram& program,
    const machine::Target& target,
    std::string_view dtype,
    const LaunchSample& shape,
    std::size_t lhs_panels = 1
);

// Rebuild the selected frame with the same structural dispatch on other M
// values. The trial is an opaque key into this target's generated domain.
[[nodiscard]] bool install_product_trial(
    kernels::KernelProgram& program,
    LaunchSpace& space,
    const machine::Target& target,
    std::string_view dtype,
    const LaunchSample& shape,
    std::size_t lhs_panels,
    std::string_view trial
);

} // namespace proofline::transformation
