#pragma once

#include "proofline/inference.hpp"

#include <algorithm>

namespace proofline::inference {

// Both decoder trajectories and linked tensor programs feed the same
// continuous-batching approximation. Times are milliseconds per request.
[[nodiscard]] inline BatchPoint
generation_point(Replica replica, Count batch, double steps, double ttft, double pure) {
    const double tpot = pure + (batch > 1 ? replica.prefill_fraction * ttft / steps : 0);
    const double throughput = tpot > 0 ? batch * 1e3 / std::max(tpot, 1e-6) * replica.replicas : 0;
    return {batch, ttft, pure, tpot, throughput};
}
} // namespace proofline::inference
