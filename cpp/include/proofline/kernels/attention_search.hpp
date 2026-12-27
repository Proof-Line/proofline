#pragma once
#include "proofline/nongemm.hpp"
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

namespace proofline::kernels {
using AttentionCount = nongemm::Count;

// The geometry adapter provides exact indivisible-task populations. The same
// population is priced once per overlap regime across all launch allocations.
struct AttentionRow {
    AttentionCount rows;
    double active_blocks;
    // Include the partly masked first block and the clipped final block.
    double active_rows{};
};

struct AttentionGrid {
    std::vector<AttentionRow> rows;
    std::vector<AttentionCount> columns, splits;
    double queries, keys, group_heads, batch_kv_heads;
    double maximum_base_ctas, oversize_floor, oversize_multiple;
    bool decode;
    bool causal{};
};

struct AttentionShape {
    AttentionCount rows, columns, split, packed;
};

// Issue one population request per shape, before any warp/stage expansion.
[[nodiscard]] std::vector<AttentionShape> attention_shapes(const AttentionGrid& grid);

struct AttentionTasks {
    double efficiency, fill, imbalance, largest_tiles;
    double minimum_tiles_per_sm, minimum_scalar_per_sm;
};

struct AttentionTile {
    AttentionCount rows, columns, split, packed;
    double key_padding, value_padding;
    bool aligned;
};

struct AttentionPopulation {
    AttentionTile tile;
    AttentionTasks standard;
    std::optional<AttentionTasks> paired;
    double issued_pairs, rescale_ops, valid_keys, sharing_groups;
    double active_query_elements, merge_rows, merge_parallelism, minimum_merge_per_sm;
};

struct AttentionExtent {
    AttentionCount queries, keys, query_width;
    AttentionCount batch_kv_heads, group_heads, processors;
    bool causal, decode;
};

// Native bounded histogram; wider requests can provide a precomputed
// population to search_attention using arbitrary-width periodic counts.
[[nodiscard]] std::optional<AttentionPopulation>
attention_population(const AttentionExtent& extent, const AttentionTile& tile);

struct AttentionDomain {
    // Empty axes ask the lowering to derive their launch intervals. Explicit
    // lists preserve the caller's order, including archived policy snapshots.
    std::vector<AttentionCount> warps, stages;
    double reserve, barrier_bytes;
    AttentionCount overlap_warps, overlap_tiles;
    double exposed_fraction, kv_cache_fraction, kv_reload_fraction, query_cache_fraction;
    double aligned_factor, unaligned_factor;
    occupancy::Count atom_k{1};
    bool async_copy{}, derived_geometry{};
};

struct AttentionOperands {
    double query_width, value_width, query_bytes, kv_bytes;
};

struct AttentionSearch {
    nongemm::Machine machine;
    occupancy::Limits limits;
    AttentionDomain domain;
    double l2_bytes, register_cap;
    bool overlap_supported, latent;
    double query_width, value_width, query_bytes, kv_bytes;
    double mma_work, useful_pairs, compulsory_kv_bytes, output_bytes, lower_bound;
    // A dense Triton launch stages the padded head and the actual pointer
    // width. The logical widths above still govern in-bounds HBM traffic.
    std::optional<AttentionOperands> triton{};
    double workspace_bytes{};                    // positive iff usable memory was supplied
    std::optional<double> max_workspace_bytes{}; // query; zero permits only a single shard

    [[nodiscard]] AttentionOperands
    staged() const noexcept {
        return triton.value_or(AttentionOperands{query_width, value_width, query_bytes, kv_bytes});
    }
};

struct AttentionAxes {
    std::vector<AttentionCount> rows, columns;
    double minimum_unpadded_shared_bytes{};
};

// Invert Q, score and unpadded KV storage before asking the bank analyzer
// about any layouts. Wide lengths saturate at the on-chip allocation bound.
[[nodiscard]] AttentionAxes attention_axes(
    const AttentionSearch& request,
    double queries,
    double keys,
    double group_heads,
    bool decode,
    std::span<const AttentionCount> rows = {},
    std::span<const AttentionCount> columns = {}
);

struct AttentionTiming {
    bool paired, overlap;
    double tensor_seconds, scalar_seconds, traffic_bytes, workspace_bytes, seconds;
    std::string_view binding;
};

struct AttentionAllocation {
    std::size_t population;
    AttentionCount warps, stages;
    occupancy::Count registers;
    double smem_bytes, occupancy_pct;
    occupancy::Count resident, cliff;
    std::string_view limiter;
};

struct AttentionChoice {
    AttentionAllocation allocation;
    AttentionTiming timing;
};

enum class AttentionLimit { Registers, Shared, Residency };

struct AttentionRejection {
    AttentionAllocation allocation;
    AttentionLimit limit;
};

// A row/column pair shares one fixed Q/score buffer, K/V panel size and
// set of warp teams. Split count bounds the consecutive panels per CTA.
struct AttentionTeam {
    AttentionCount warps;
    occupancy::Count registers;
};

struct AttentionWindow {
    AttentionCount rows, columns, packed;
    double fixed_shared_bytes, stage_bytes;
    AttentionCount storage_stages;
    std::vector<AttentionTeam> teams{};
    AttentionCount max_split_kv{}, max_stages{};
    std::size_t launches{};
};

struct AttentionCoverage {
    occupancy::Capacity capacity{};
    std::vector<AttentionCount> warps;
    AttentionCount max_stages{};
    std::vector<AttentionWindow> windows;
};

struct AttentionPlan {
    std::size_t attempted{}, feasible{};
    std::array<std::size_t, 3> rejected{};
    std::vector<AttentionRejection> examples;
    std::vector<AttentionChoice> choices;
    AttentionCoverage domain{};
};

[[nodiscard]] AttentionPlan search_attention(
    const AttentionSearch& request,
    std::span<const AttentionPopulation> populations,
    std::size_t top_k
);

// Column layouts are independent of query tiling. The bank analyzer supplies
// them once, in policy order, before the schedule search.
struct AttentionLayout {
    AttentionCount columns;
    double key_padding, value_padding;
    bool aligned;
};

// Wide-count adapter. Each row has an exact number of active query blocks;
// this and the native extent path share all physical and split bounds.
[[nodiscard]] std::vector<AttentionShape> attention_shapes(
    const AttentionSearch& request,
    const AttentionGrid& grid,
    std::span<const AttentionLayout> layouts
);

struct AttentionGeometry {
    AttentionExtent extent;
    std::vector<AttentionCount> rows, splits;
    std::vector<AttentionLayout> layouts;
    double maximum_base_ctas, oversize_floor, oversize_multiple;
};

struct AttentionSchedule {
    std::vector<AttentionShape> shapes;
    AttentionPlan plan;
};

// A missing result requests the wide-geometry path, not an infeasible plan.
// An exhausted legal search instead returns a plan with zero feasible launches.
[[nodiscard]] std::optional<AttentionSchedule> schedule_attention(
    const AttentionSearch& request,
    const AttentionGeometry& geometry,
    std::size_t top_k
);
} // namespace proofline::kernels
