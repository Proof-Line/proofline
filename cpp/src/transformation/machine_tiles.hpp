#pragma once

#include "proofline/kernels/codegen.hpp"
#include "proofline/schedule.hpp"
#include "proofline/transformation/machine_plan.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::transformation::machine {

// Keep target-specific tile eligibility and allocation outside the cubic
// matrix-chain search. The symbolic source dispatcher consumes the same rows.
struct Tile {
    double m, n, k, efficiency, scratch, resident, occupancy, stages, warps{1.};
};

// At fixed output geometry and depth, more resident CTAs weakly improve
// latency. Each band ends at the last stage count sharing that residency.
struct StageBand {
    double last, resident, occupancy;
};

struct Panel {
    double k, bytes, pipelined_efficiency;
    std::vector<StageBand> bands;
};

struct OutputTile {
    double m, n, efficiency;
    std::vector<Panel> panels;
};

struct WaveFloor {
    double multiple, efficiency;
};

struct LibrarySpace {
    double minimum_m{}, minimum_n{}, minimum_k{};
    std::vector<OutputTile> outputs;
    std::vector<WaveFloor> wave_floors;
};

struct Tiles {
    explicit Tiles(const Target&);
    std::shared_ptr<const LibrarySpace> library;
    double cache_capacity{}, cache_rate{}, bandwidth_floor{}, vram_limit{}, workspace_limit{};
};

[[nodiscard]] Tiles tiles(const Target& target);

// Off-chip prices can describe compressed storage. Generated panels still
// contain the emitter's arithmetic operands. CUDA widens both to FP32 and
// may add bank padding; Triton stages the input format directly.
struct PanelStorage {
    std::size_t element_bytes, fixed_bytes{}, lhs_count{1};

    [[nodiscard]] static PanelStorage
    triton(std::string_view dtype, std::size_t lhs_count = 1) {
        return {kernels::emitted_element_bytes(dtype), 0, lhs_count};
    }

    [[nodiscard]] static PanelStorage
    cuda(std::size_t edge, bool transpose_b, bool transpose_a = false) {
        return {sizeof(float), kernels::cuda_gemm_shared_bytes(edge, transpose_b, transpose_a)};
    }
};

[[nodiscard]] double tile_efficiency(double area, double panel_row_bytes, bool pipelined);

// A partially populated SM can issue on at most one partition per active warp.
[[nodiscard]] inline double
issue_factor(const occupancy::Limits& limits, double grid, double resident, double warps) {
    const double active = std::min(std::max(1., grid), resident);
    return std::max(1., limits.partitions / (active * warps));
}

struct PanelTiming {
    double span;    // exposed memory dependences, in units of one load latency
    double startup; // seconds spent filling the prologue
};

// A dot consumes one stage; only the remaining stages can prefetch.
// Independent resident CTAs can hide the same dependency. One consuming
// panel per CTA remains live when the prefetch window reaches the share
// of the bandwidth-delay product available to this active SM.
[[nodiscard]] inline PanelTiming
panel_timing(
    const Tile& tile,
    double steps,
    double panel,
    double inflight,
    double grid,
    double sms,
    double cache_rate
) {
    if (steps <= 0.)
        return {};
    const double active = std::min(std::max(1., grid), tile.resident);
    const double prefetch = std::max(1., std::min(steps, tile.stages) - 1.);
    const double slots = std::min(prefetch, tile.warps) * active;
    const double window =
        panel > 0. && inflight > 0. ? inflight / (panel * std::min(1., grid)) : 0.;
    const double streams = std::min(slots, active + window);
    // After the first dot, a nonempty pipeline still has one final
    // dependency to drain. More resident CTAs can overlap the steady
    // state, but cannot turn that last load into a fractional round.
    const double remaining = steps > 1. ? std::max(1., (steps - 1.) / streams) : 0.;
    const double span = (1. + remaining) / std::max(1., grid);
    // With only one live panel the next transfer reuses the storage
    // consumed by this dot. Only independent workgroups can cover it.
    const double serial = prefetch == 1. ? (steps - 1.) / std::max(1., grid) : 0.;
    return {span, (prefetch + serial) * panel * sms / cache_rate};
}

// Admission depends on geometry, not on the number of blocks dispatched.
// Reuse a feasible allocation across each shape in a dispatch bucket.
[[nodiscard]] std::optional<Tile> emitted_tile(
    const Target&,
    occupancy::Count rows,
    occupancy::Count columns,
    occupancy::Count depth,
    occupancy::Count stages,
    occupancy::Count warps,
    PanelStorage
);

class FixedProduct {
public:
    FixedProduct(
        const Target&,
        std::size_t m,
        std::size_t k,
        std::size_t n,
        bool scalar_alu,
        std::optional<schedule::GemmWidths> widths = {},
        double bias_bytes = 0.
    );
    [[nodiscard]] double score(const Tile&) const;
    [[nodiscard]] Cost cost(const Tile&) const;

private:
    const Target& target_;
    std::size_t m_, k_, n_;
    bool scalar_;
    Tiles memory_;
    schedule::GemmWidths widths_;
    double peak_, sms_, a_, b_, c_, compulsory_, cache_bound_, inflight_, wrapper_us_;
    std::optional<resources::MemoryHierarchy> hierarchy_;
    std::optional<calibration::CalibratedProfile> calibration_;
    [[nodiscard]] double price(const Tile&, Cost* details) const;
};

[[nodiscard]] Cost gemm(
    const Target& target,
    const Tiles& candidates,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch = 1,
    std::optional<schedule::GemmWidths> widths = {},
    double bias_bytes = 0.
);

// Price the single emitted kernel, including its fixed K panel and warp
// count. A library may choose a second reduction kernel; this variant cannot.
[[nodiscard]] Cost tiled_gemm(
    const Target& target,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t block,
    std::size_t warps,
    std::size_t max_stages,
    bool scalar_alu,
    std::size_t columns = 0,
    std::size_t depth = 0,
    std::optional<PanelStorage> storage = {},
    std::optional<schedule::GemmWidths> widths = {},
    double bias_bytes = 0.
);

} // namespace proofline::transformation::machine
