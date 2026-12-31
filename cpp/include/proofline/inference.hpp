#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace proofline::inference {
using Count = std::uint64_t;

enum class Routing { Balanced, Collapsed, Independent };
enum class Limiter { Compute, Memory, Serial, None };

// Size products use floating point throughout: a multi-request fleet can easily
// exceed 64-bit total work even when every individual descriptor fits in 32 bits.
struct Mixer {
    Count layers, global_layers, sliding_layers, window, sparse_budget;
    double width, query_heads, kv_heads, key_width, value_width, decode_width;
    double kv_elements, attention_params, attention_period, state_width, state_elements;
};

struct FeedForward {
    double matrices, dense_width, expert_width, shared_width;
    Count moe_layers, experts, selected, shared;
};

struct Embedding {
    double vocabulary, vision_params, vision_work, lookup_rows;
    bool tied, full_logits;
    double resident_aux_params{};
    double resident_mtp_params{};
};

struct Architecture {
    Mixer mixer;
    FeedForward ff;
    Embedding embedding;
    double mixer_params, dense_mlp_params, shared_moe_params, routed_moe_params;
    explicit Architecture(Mixer mixer, FeedForward ff, Embedding embedding);
};

struct Machine {
    double tensor_rate, scalar_rate, bandwidth, launch_seconds;
};

struct Precision {
    double weight_bytes, activation_bytes, kv_bytes, head_bytes;
    double unpack_cost;
    bool unpack_head;
    double embed_bytes{};
    double non_expert_bytes{};
};

struct Coefficients {
    double activation_flops, norm_flops, rotary_flops, softmax_flops, scan_flops, state_bytes;
    Count compressed_stride, unpack_rows;
};

struct Request {
    Count prompt, generated, cached, images;
    Routing routing;
};

struct Layer {
    double compute_params, read_params, stored_params, active_width;
};

struct Demand {
    double tensor_flops, scalar_flops, traffic_bytes, stages;
};

struct Estimate {
    double prefill_floor, prefill_time, prefill_flops, prefill_bytes;
    double decode_time, first_time, last_time, decode_flops, decode_bytes;
    double kv_read, kv_write, kv_retained, state_bytes;
    double active_params, stored_params, weights_bytes, step_weights_bytes;
    std::optional<double> kv_equals_weights;
    Limiter prefill_limiter, decode_limiter;
};

// The resource interpreter needs the work on each channel before the max
// reduction. Unpack work is in tensor-equivalent FLOPs, outside network math.
// Keeping this separate preserves the Estimate ABI and its reported totals.
struct PhaseDemand {
    Estimate estimate;
    Demand prefill, decode;
    double unpack_flops{};
};

// A batch grid is chosen by the caller. The kernel evaluates it in one pass,
// returning raw values before any rounding, ranking or service-level policy.
struct Replica {
    double latency_seconds, seconds_per_token, prefill_fraction;
    Count replicas, prefill_tokens;
};

struct BatchPoint {
    Count batch;
    double ttft_ms, pure_tpot_ms, tpot_ms, throughput;
    double batch_prefill_ms{}; // all prompts for one complete batch, not isolated TTFT
};

struct Plan {
    Architecture architecture;
    Machine device;
    Precision precision;
    Coefficients costs;
    Request request;

    [[nodiscard]] Estimate evaluate(Count batch) const;
    [[nodiscard]] PhaseDemand demand(Count batch) const;
    [[nodiscard]] std::vector<Demand> decode_steps(Count batch) const;
    [[nodiscard]] std::vector<BatchPoint>
    sweep(Replica replica, std::span<const Count> batches) const;
};

[[nodiscard]] Layer layer(const Architecture& model, double tokens, Routing routing);

// For measured packed weights (e.g. GGUF), the frontend already knows the
// exact payload sizes, so these replace the analytical model's layer equations.
struct PackedModel {
    double always_bytes, expert_bytes, selected_fraction, active_params;
    double attention_elements, state_elements, kv_bytes, stages;
    Count sparse_budget;
};

struct PackedResult {
    double prefill_flops, prefill_seconds, decode_seconds, verify_seconds;
};

[[nodiscard]] PackedResult evaluate_packed(
    PackedModel model,
    Machine device,
    Coefficients costs,
    Count prompt,
    Count generated,
    Count batch,
    Count speculative_tokens
);

// Floating evaluation of the stationary linear-cost model on [0, max_gamma]
// (`ServingDecodeKVCacheBounds.lean`: `speculative_global_optimal_gamma`,
// `speculative_impossibility_iff`, `speculative_speedup_universal_ceiling`).
struct SpeculativeBounds {
    bool impossible{false};
    Count gamma_star{0};
    double autoregressive_latency{0.};
    double optimal_expected_latency{0.};
    double optimal_speedup{1.};
    double universal_speedup_ceiling{1.};
    double universal_latency_floor{0.};
    Count max_gamma{0};
    bool search_truncated{false};      // gamma+1 strictly improves, but exceeds the budget
    double expected_output_tokens{1.}; // includes the base token
};

[[nodiscard]] SpeculativeBounds speculative_decoding_bounds(
    double alpha,
    double t_verify_0,
    double t_draft,
    double c_verify_slope = 0.0,
    Count max_gamma = 64
);
} // namespace proofline::inference
