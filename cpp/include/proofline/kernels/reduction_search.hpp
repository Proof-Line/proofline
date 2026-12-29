#pragma once

#include "proofline/nongemm.hpp"
#include <array>
#include <map>
#include <optional>
#include <string_view>
#include <utility>

namespace proofline::kernels {

enum class RowPattern { normalized, paired_residual, exponential, scalar_loss, centered };

struct RowOperation {
    RowPattern pattern;
    double alu_per_element;
    double parameter_vectors;
    double saved_vectors;
};

struct ReductionPolicy {
    // Empty axes ask the lowering to derive its team and partition geometry.
    // Nonempty axes preserve the caller's order, including for exact cost ties.
    std::vector<occupancy::Count> threads;
    nongemm::Count split_min_width;
    std::vector<nongemm::Count> splits;
    occupancy::Count register_reserve, shared_reserve, online_reserve, looped_reserve,
        split_reserve;
    nongemm::Count fast_vector_bytes;
    double narrow_bandwidth_fraction, bandwidth_floor_fraction, cache_fraction,
        cache_traffic_fraction;
    nongemm::Count scratch_floor_bytes{};
};

// The recurrent template owns one row per CTA. Explicit Triton reductions
// can also hand FP32 sufficient statistics to a second grid.
enum class RowLowering { any, streaming, triton };

struct RowTrial {
    // Zero leaves a coordinate open. A trial intersects the generated
    // domain; it never replaces the policy's structural axes.
    nongemm::Count warps{}, split{}, iteration{}, vector{}, chunk{};
};

struct ReductionRequest {
    // Calibrated bytes per element for traffic and analytical studies.
    double element_bytes;
    nongemm::Machine machine;
    occupancy::Limits limits;
    double l2_bytes;
    occupancy::Count register_limit;
    std::size_t top_k;
    RowOperation operation;
    ReductionPolicy policy;
    RowLowering lowering{RowLowering::any};
    // A concrete streaming emitter may have a fixed pointer ABI even
    // when the traffic model asks about compressed or padded elements.
    nongemm::Count pointer_bytes{};
    double workspace_capacity_bytes{}; // zero denotes an unspecified device capacity
    RowTrial trial{};
    std::optional<double> max_workspace_bytes{}; // a zero query forbids partial buffers

    [[nodiscard]] double
    operand_bytes() const noexcept {
        return lowering != RowLowering::any && pointer_bytes ? static_cast<double>(pointer_bytes)
                                                             : element_bytes;
    }

    [[nodiscard]] nongemm::Count partial_words() const noexcept;
    [[nodiscard]] nongemm::Count workspace_split_limit(nongemm::Count rows) const;
};

// A host with arbitrary-precision shapes may project indivisible tasks before
// converting work to doubles. Missing chunk means it exceeds uint64; the host
// keeps its exact extent for rendering and it cannot reside on-chip.
struct ReductionShard {
    nongemm::Count split;
    std::optional<nongemm::Count> chunk;
    // Derived split rows use exactly this load width to align their cuts.
    // Explicit partitions and whole rows allow all its narrower variants.
    nongemm::Count vector;
    nongemm::WaveShape geometry;
    double parallel;
};

struct ReductionGrid {
    double rows, width, elements;
    nongemm::Count vector;
    std::vector<ReductionShard> shards;
};

enum class RowStrategy { registers, shared, streaming, split };

struct ReductionSchedule {
    RowStrategy strategy;
    occupancy::Count threads;
    nongemm::Count split;
    std::optional<nongemm::Count> chunk;
    nongemm::Count vector_elements;
    double shared_bytes;
    occupancy::Count registers;
    occupancy::Result occupancy;
    bool reread, cache_hit;
    nongemm::Duration cost;
    occupancy::Count register_grant{};

    // Binary iteration extent for a streaming Triton program.
    [[nodiscard]] nongemm::Count iteration_elements() const;
    [[nodiscard]] nongemm::Count merge_iteration_elements() const;
};

struct ReductionDomain {
    occupancy::Capacity capacity{};
    // Projections of the admitted domain, not a Cartesian product. A split
    // is bounded by the residency of its particular team and vector width.
    std::vector<occupancy::Count> threads;
    std::vector<nongemm::Count> splits;
};

struct ReductionPlan {
    nongemm::Capacity capacity{};
    nongemm::Count vector_elements{};
    double traffic, avoided_bytes, alu, first_scalar, second_scalar, floor_seconds;
    std::size_t attempted{}, feasible{};
    std::map<std::string_view, std::size_t> rejections;
    // One representative per (strategy, threads, split), ordered by full precision cost.
    std::vector<ReductionSchedule> ranked;
    // Winners in RowStrategy order, independent of display limit.
    std::array<std::optional<ReductionSchedule>, 4> winners;
    ReductionDomain domain{};
    double mandatory_reread_bytes{};
};

// Machine-checked multi-pass row-reduction I/O lower bound
// (`FusionReductionLivenessBounds.lean` `row_reduction_total_io_lower_bound`):
// 2*row_bytes + barriers * max(0, row_bytes - fast_mem_bytes) for vector-output reductions.
[[nodiscard]] double row_reduction_multipass_io(
    double rows,
    double width,
    double elem_bytes,
    double fast_mem_bytes,
    double barriers = 1.0,
    bool scalar_out = false,
    double scalar_out_bytes = 4.0
) noexcept;

// (Shard count, load width) before projecting indivisible wave populations.
// Wide-integer hosts may saturate rows and width at UINT64_MAX here.
[[nodiscard]] std::vector<std::pair<nongemm::Count, nongemm::Count>> reduction_partitions(
    const ReductionRequest& request,
    nongemm::Count rows,
    nongemm::Count width,
    nongemm::Count vector
);

[[nodiscard]] ReductionPlan
schedule_reduction(const ReductionRequest& request, nongemm::Count rows, nongemm::Count width);
[[nodiscard]] ReductionPlan
schedule_reduction(const ReductionRequest& request, const ReductionGrid& grid);

} // namespace proofline::kernels
