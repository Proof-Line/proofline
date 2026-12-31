#pragma once

#include "proofline/inference.hpp"

namespace proofline::inference {

// Isolated TTFT and chunk interference describe latency, not capacity.
// A sustained batch must pay for all its prompts even when chunking is
// disabled or batch == 1. Model serialized prefill and decode phases.
[[nodiscard]] inline BatchPoint
generation_point(
    Replica replica,
    Count batch,
    double steps,
    double ttft,
    double pure,
    double batch_prefill
) {
    const double tpot = pure + (batch > 1 ? replica.prefill_fraction * ttft / steps : 0);
    const double service = batch_prefill + steps * pure;
    const double throughput = service > 0 ? batch * steps * 1e3 * replica.replicas / service : 0;
    return {batch, ttft, pure, tpot, throughput, batch_prefill};
}
} // namespace proofline::inference
