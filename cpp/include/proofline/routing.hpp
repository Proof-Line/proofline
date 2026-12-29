#pragma once

#include <cstdint>
#include <vector>

namespace proofline::routing {
using Count = std::uint64_t;

struct Layer {
    Count tokens;
    Count experts;
    Count top_k;
    Count shared;
    Count ranks;
    Count tile;
    double width;
    double expert_params;
    double activation_flops;
    double gate_flops;
};

struct Rates {
    double tensor_flops;
    double scalar_flops;
    double bandwidth;
    double step_seconds;
    double weight_bytes;
    double activation_bytes;
};

struct Distribution {
    std::vector<Count> loads;
    Count active{};
    Count max_load{};
    Count min_active_load{};
    Count max_rank_load{};
    double work{};
    double padded_work{};
    double weight_bytes{};
    double total_bytes{};
    double seconds{};
};

struct Envelope {
    Distribution collapsed;
    Distribution uniform;
    Distribution concentrated;
    Distribution interpolated;
    double rank_optimistic_seconds;
    double expected_active;
};

[[nodiscard]] Envelope evaluate(const Layer& layer, const Rates& rates, double skew);
[[nodiscard]] Distribution
evaluate_loads(const Layer& layer, const Rates& rates, std::vector<Count> loads);

// GGUF headers and parametric architectures share the same residency algebra.
struct Footprint {
    Count layers;
    Count experts;
    Count top_k;
    Count verify_tokens;
    double backbone;
    double expert_pool;
    double host_table;
    double speculative;
    double state;
    double link_bytes_per_layer;
    double link_table_bytes;
};

struct Cache {
    Count global_layers;
    Count sliding_layers;
    Count window;
    Count budget;
    Count compression_stride;
    Count prompt;
    Count generated;
    double bytes_per_position;
};

struct Tiers {
    bool unified;
    double device_bytes;
    double host_bytes;
    double device_bandwidth;
    double host_bandwidth;
    double link_bandwidth;
};

struct Placement {
    double active_fraction;
    double pinned_bytes;
    double resident_fraction;
    Count resident_layers;
    double host_bytes;
    bool fits;
    double hybrid_seconds;
    double stream_seconds;
    double swap_seconds;
};

[[nodiscard]] Placement place(const Footprint& model, const Cache& cache, const Tiers& tiers);

// Machine-checked MoE active-expert, MMA tile-padding & tiered-offload lower bounds
// (`MoECollectiveTightBounds.lean`: `capacity_factor_active_experts_bound`,
// `cauchy_schwarz_active_experts`, `moe_tile_quantization_rows_bound`,
// `upgraded_tiered_moe_offload_spill`).
[[nodiscard]] Count active_experts_capacity_lb(
    Count tokens,
    Count top_k,
    Count experts,
    Count capacity
) noexcept;

[[nodiscard]] Count active_experts_cauchy_schwarz_lb(
    Count tokens,
    Count top_k,
    Count experts,
    double sum_sq_loads
) noexcept;

[[nodiscard]] Count
padded_rows_tile_lb(Count tokens, Count top_k, Count active_experts, Count block_m) noexcept;

[[nodiscard]] double
tiered_moe_offload_spill_lb(Count e_min, Count e_gpu, double expert_bytes) noexcept;
} // namespace proofline::routing
