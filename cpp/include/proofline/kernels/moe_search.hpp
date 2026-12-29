#pragma once

#include <proofline/nongemm.hpp>

namespace proofline::kernels {

struct MoeProblem {
    nongemm::Count hidden, ffn;
    bool gated;
    // Expert visit order determines exact ties in dominant-resource attribution.
    std::vector<nongemm::Count> routed;
};

struct MoeSearch {
    nongemm::Machine machine;
    occupancy::Limits limits;
    // Empty axes derive from the two projections and the resolved launch limits.
    std::vector<nongemm::Count> block_m, block_n, block_k, warps, stages;
    occupancy::Count register_reserve, register_cap;
    double activation_bytes, weight_bytes;
    occupancy::Count atom_k{1};
    bool async_copy{};
    // A dense Triton launch has a concrete pointer ABI, distinct from
    // storage prices. Null selects the model; zero denotes a missing ISA.
    std::optional<nongemm::Count> triton_bytes{};
};

struct MoeDomain {
    // Candidate envelopes. Actual pipeline length depends on all three
    // tile dimensions; team size further depends on accumulator allocation.
    std::vector<nongemm::Count> block_m, block_n, block_k, warps;
    occupancy::Capacity capacity{};
    nongemm::Count max_stages{};
    std::size_t admitted_tiles{}, priced_tiles{};
    // Nonempty (M,N,warps) and (M,N,warps,K) fibers, before the three
    // interchangeable strategy labels multiply the launch count.
    std::size_t team_windows{}, stage_windows{};
};

enum class MoeStrategy : std::size_t { Grouped, Padded, Loop };

struct MoeChoice {
    nongemm::Count block_m, block_n, block_k;
    MoeStrategy strategy;
    nongemm::Count warps, stages;
    occupancy::Count registers, resident;
    double smem_bytes, occupancy_pct;
    double seconds, waste, efficiency;
    std::size_t binding;
};

struct MoePlan {
    double useful_flops{}, weight_bytes{}, compulsory_bytes{}, floor_seconds{};

    std::size_t feasible{}, register_rejections{}, shared_rejections{}, residency_rejections{};
    std::vector<MoeChoice> choices;
    std::array<std::optional<MoeChoice>, 3> best_by_strategy;
    MoeDomain domain{};

    [[nodiscard]] std::size_t
    attempted() const noexcept {
        return feasible + register_rejections + shared_rejections + residency_rejections;
    }
};

// Rank distinct (strategy, M, N) signatures while retaining the comparison
// across all strategies independently of the presentation limit.
[[nodiscard]] MoePlan
search_moe(const MoeSearch& request, const MoeProblem& problem, std::size_t top_k);

// Exact MMA grouped-GEMM tile-quantized row lower bound (`moe_tile_quantization_rows_bound`):
// max(total_assignments, active_experts * block_m).
[[nodiscard]] nongemm::Count moe_tile_quantized_rows_floor(
    nongemm::Count total_assignments,
    nongemm::Count active_experts,
    nongemm::Count block_m
) noexcept;

} // namespace proofline::kernels
