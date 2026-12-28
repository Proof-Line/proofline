#pragma once

#include <proofline/decimal.hpp>
#include <proofline/schedule.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <set>
#include <stdexcept>

namespace proofline::schedule::spatial_detail {
using Counts = std::vector<Count>;

// Keep the first occurrence of a restriction after clipping to the logical
// grid. An empty axis, by contrast, denotes a range, not an empty query.
inline Counts
axis(std::span<const Count> values, Count limit) {
    Counts unique;
    std::set<Count> seen;
    for (const Count value : values) {
        if (value <= 0)
            throw std::invalid_argument("spatial axis values must be positive");
        const Count clipped = std::min(value, limit);
        if (seen.insert(clipped).second)
            unique.push_back(clipped);
    }
    return unique;
}

// Invert a byte cost, including packed/fractional element widths. At an
// exact boundary use the same multiplication as the allocation request.
inline Count
fitting(Count limit, double bytes, Count budget) {
    if (limit * bytes <= budget)
        return limit;
    if (bytes > budget)
        return 0;
    const Count guess = static_cast<Count>(budget / bytes);
    if (guess * bytes > budget)
        return guess - 1;
    return guess + ((guess + 1) * bytes <= budget);
}

struct Launch {
    Count warps, quantized, resident;
    double occupancy;
};

struct Launches {
    Count count{}, max_warps{};
    Counts excluded;
    std::vector<std::vector<Launch>> classes;
};

// A change of halo, channels or element width changes residency only at
// the shared-memory cliffs of the target. Build occupancy once per distinct
// register demand and cliff, using the same allocator as the compiler.
class WarpDomain {
    const occupancy::Limits& limits_;
    const Spatial& problem_;
    std::vector<std::pair<Count, Count>> bounds_;
    Counts ceilings_;
    std::map<Count, Launches> profiles_;

public:
    const occupancy::Capacity capacity;

    WarpDomain(const occupancy::Limits& limits, const Spatial& p, const SpatialDomain& domain)
        : limits_(limits),
          problem_(p),
          capacity(occupancy::capacity(limits)) {
        const auto append = [&](Count nw) {
            bounds_.emplace_back(nw, occupancy::register_capacity(limits, nw, 1, p.max_registers));
        };
        if (domain.warps.empty() && domain.binary_warps) {
            // Triton CUDAOptions requires a power-of-two warp team.
            for (Count nw = 1; nw <= capacity.warps;) {
                append(nw);
                if (nw > capacity.warps / 2)
                    break;
                nw *= 2;
            }
        } else if (domain.warps.empty()) {
            for (Count nw = 1; nw <= capacity.warps; ++nw)
                append(nw);
        } else {
            for (Count nw : axis(domain.warps, std::numeric_limits<Count>::max())) {
                if (domain.binary_warps && !std::has_single_bit(static_cast<std::uint64_t>(nw)))
                    bounds_.emplace_back(nw, 0);
                else
                    append(nw);
            }
        }
        ceilings_.push_back(capacity.shared_bytes);
        if (limits.supported) {
            for (Count k = 2; k <= std::min(limits.max_ctas, limits.max_warps); ++k) {
                const occupancy::Capacity next = occupancy::capacity(limits, k);
                // Zero user bytes is a distinct, valid register-only class.
                if (!next.warps)
                    break;
                if (next.shared_bytes != ceilings_.back())
                    ceilings_.push_back(next.shared_bytes);
            }
        }
    }

    const Launches&
    at(Count registers) {
        if (registers <= 0)
            throw std::invalid_argument("spatial register demand must be positive");
        auto [it, fresh] = profiles_.try_emplace(registers);
        Launches& result = it->second;
        if (!fresh)
            return result;
        result.classes.resize(ceilings_.size());
        for (const auto& [nw, ceiling] : bounds_) {
            if (registers > ceiling) {
                result.excluded.push_back(nw);
                continue;
            }
            ++result.count;
            result.max_warps = std::max(result.max_warps, nw);
            for (std::size_t i = 0; i < ceilings_.size(); ++i) {
                const occupancy::Result occ = occupancy::evaluate(
                    limits_,
                    {registers, nw * limits_.warp_size, double(ceilings_[i])}
                );
                const double pct = limits_.supported ? decimal::round_scaled(occ.occupancy_pct, 10)
                                                     : problem_.saturation_pct;
                // At fixed geometry, more resident CTAs cannot reduce bytes
                // in flight. Strictly higher occupancy also wins one Pareto
                // coordinate, so this reduction preserves every exact tie.
                std::vector<Launch>& group = result.classes[i];
                if (std::any_of(group.begin(), group.end(), [&](const Launch& other) {
                        return other.occupancy > pct && other.resident >= occ.resident_ctas;
                    }))
                    continue;
                std::erase_if(group, [&](const Launch& other) {
                    return pct > other.occupancy && occ.resident_ctas >= other.resident;
                });
                group.push_back({nw, occ.quantized_regs, occ.resident_ctas, pct});
            }
        }
        return result;
    }

    std::span<const Launch>
    active(const Launches& launches, double bytes) const {
        const auto upper =
            std::upper_bound(ceilings_.begin(), ceilings_.end(), bytes, std::greater<>{});
        return launches.classes[static_cast<std::size_t>(upper - ceilings_.begin() - 1)];
    }
};
} // namespace proofline::schedule::spatial_detail
