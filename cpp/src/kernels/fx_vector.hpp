#pragma once

#include "vector_domain.hpp"
#include <proofline/resources/constraints.hpp>

#include <algorithm>
#include <bit>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {

// Static one-pass reductions have to retain their full row. FX emits a
// second, streaming implementation and can instead strip-mine a wide row.
inline std::tuple<int, int, std::size_t, std::string_view>
fx_vector_launch(
    const resources::ConstraintIR& target,
    std::string_view family,
    std::int64_t extent,
    std::size_t rows,
    std::optional<occupancy::Count> requested
) {
    const auto& device = target.profile().device();
    const bool nvidia = device.vendor == "nvidia";
    auto limits = nvidia ? compiler_limits(target.limits()) : target.limits();
    const auto kind = parse_family(family);
    const auto domain = vector_domain::derive(
        limits,
        static_cast<std::size_t>(device.sms),
        kind,
        Backend::Triton,
        rows
    );
    if (domain.buckets.empty())
        throw std::invalid_argument("No feasible Triton vector launch on this target");
    const auto& [limit, block, warps] = *std::ranges::lower_bound(
        domain.buckets,
        std::min(extent, std::get<0>(domain.buckets.back())),
        {},
        [](const LaunchBucket& bucket) { return std::get<0>(bucket); }
    );
    if (nvidia && limits.supported && kind != KernelFamily::Pointwise) {
        const auto grant =
            target.register_capacity(warps, 1, requested.value_or(occupancy::unbounded_registers));
        // Retain a vector of FP32 values per lane after reserving the
        // scalar working set. Streaming across binary chunks avoids local
        // memory traffic under a tight grant; this is a cost choice, not
        // an ISA restriction. See .team/schedule.md for the crossover.
        if (grant >= cuda_register_floor) {
            const auto serial = std::max<occupancy::Count>(1, grant - cuda_register_floor);
            const auto width = static_cast<std::uint64_t>(serial * limits.warp_size * warps);
            if (width < static_cast<std::uint64_t>(block))
                return {
                    static_cast<int>(std::bit_floor(width)),
                    warps,
                    domain.candidates,
                    "registers"
                };
        }
    }
    return {block, warps, domain.candidates, domain.adjustment};
}
} // namespace proofline::kernels
