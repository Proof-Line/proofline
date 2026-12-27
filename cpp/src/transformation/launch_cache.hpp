#pragma once

#include "proofline/transformation/launch_fit.hpp"

#include <map>
#include <tuple>

namespace proofline::transformation {

// Scope: one invocation, with its own immutable target projections.
// Equal shapes in unrelated epilogues share geometry, not eligibility,
// execution measurements or the generated program itself.
struct LaunchCache {
    using Key = std::tuple<
        const machine::Target*,
        kernels::Backend,
        std::string,
        bool,
        std::size_t,
        std::vector<LaunchSample>
    >;

    struct Selection {
        kernels::MatrixSchedule matrix;
        LaunchSpace domain;
        std::string issue;
    };

    // Pointwise grids use a throughput ranking local to one SM. Only the
    // execution limits and backend affect these buckets. Row reductions
    // also depend on row count and normalization width.
    struct Pointwise {
        occupancy::Limits limits{};
        kernels::Backend backend{};
        std::vector<kernels::LaunchBucket> buckets;
        std::size_t candidates{};
        std::string_view adjustment{};
    };

    std::map<Key, Selection> products;
    Pointwise pointwise;
};
} // namespace proofline::transformation
