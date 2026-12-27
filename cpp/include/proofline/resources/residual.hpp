#pragma once

#include <proofline/resources/constraints.hpp>

namespace proofline::resources {

// Remaining fractions of independent physical channels, after scheduling
// another workload. All sizes and rates at this boundary are SI.
struct Residual {
    double tensor, scalar, special, memory, cache, host;
    double occupied_bytes, minimum_bytes, fallback_host_bandwidth;
    bool evict_cache;
};

// Keep resolved formats, alias bindings, ISA and topology. This operation
// never reopens the deployment host's device or precision catalogs.
[[nodiscard]] ConstraintIR residual(const ConstraintIR& base, const Residual& share);

} // namespace proofline::resources
