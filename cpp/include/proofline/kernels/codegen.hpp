#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <proofline/occupancy.hpp>
#include <proofline/resources/profile.hpp>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace proofline::resources {
class ConstraintIR;
}

namespace proofline::kernels {

// Inclusive logical extent, physical tile (M for GEMM), warps.
// Extent is numel for pointwise, row width for reductions and M for GEMM.
// A target-bound reduction can visit multiple tiles in one logical row.
using LaunchBucket = std::tuple<std::int64_t, int, int>;

// A generated kernel loads concrete pointer elements. A configuration can
// change traffic prices but cannot change that ABI. Zero means no direct
// dense pointer representation is prescribed for this format.
[[nodiscard]] constexpr std::size_t
emitted_element_bytes(std::string_view dtype) noexcept {
    if (dtype == "fp32" || dtype == "tf32")
        return 4;
    if (dtype == "bf16" || dtype == "fp16" || dtype == "fp16_accum")
        return 2;
    if (dtype == "fp64")
        return 8;
    if (dtype == "fp8")
        return 1;
    return 0;
}

// Each Triton warp needs a distinct 16x8 output fragment to avoid stores
// aliasing during redistribution of matrix accumulators.
[[nodiscard]] int dot_warp_limit(std::int64_t rows, std::int64_t columns);

// NVIDIA's ordinary 255-register ceiling is already enforced by the
// backend. Emit an option only for a tighter machine or explicit request.
// The allocator rounds a query to the feasible word grant. PTXAS raises
// directives below its ABI floor; report that case rather than silently
// weakening the request. Zero leaves codegen unmodified; -1 is unsupported.
inline constexpr occupancy::Count cuda_register_floor = 24;
inline constexpr occupancy::Count cuda_register_ceiling = 255;

[[nodiscard]] inline occupancy::Limits
compiler_limits(occupancy::Limits limits) {
    if (limits.supported && limits.max_registers_per_thread >= cuda_register_floor) {
        // The compiler can only promise the ABI floor, even for an
        // arithmetic model with fewer live words. Invert that allocation
        // before generating teams, including non-power-of-two CUDA CTAs.
        const auto words = occupancy::allocated_registers(
            cuda_register_floor,
            limits.warp_size,
            limits.register_quantum
        );
        const auto slots = limits.register_words / limits.partitions / words * limits.partitions;
        const auto teams = std::min(limits.max_registers_per_cta / words, slots);
        if (teams && teams < limits.max_threads / limits.warp_size)
            limits.max_threads = teams * limits.warp_size;
    }
    return limits;
}

// SM70 through SM120 expose 64K 32-bit words over four partitions.
// Compare the target's *effective* team grant against that of an ordinary
// CUDA compiler, so a custom register file constrains only affected teams.
[[nodiscard]] inline occupancy::Count
emitted_register_limit(
    const occupancy::Limits& limits,
    occupancy::Count warps,
    occupancy::Count max_registers = occupancy::unbounded_registers
) {
    if (!limits.supported)
        return 0;
    constexpr occupancy::Count words = 65536, partitions = 4, quantum = 256;
    const bool explicit_limit =
        std::min(max_registers, limits.max_registers_per_thread) < cuda_register_ceiling;
    if (!explicit_limit
        && limits.max_registers_per_cta >= words
        && limits.register_words >= words
        && limits.partitions == partitions
        && limits.register_quantum == quantum)
        return 0;
    const auto ceiling = occupancy::register_capacity(limits, warps, 1, max_registers);
    if (!explicit_limit) {
        occupancy::Limits device = limits;
        device.register_words = device.max_registers_per_cta = words;
        device.partitions = partitions;
        device.register_quantum = quantum;
        device.max_registers_per_thread = cuda_register_ceiling;
        if (ceiling >= occupancy::register_capacity(device, warps))
            return 0;
    }
    return ceiling < cuda_register_floor ? -1 : ceiling;
}

// Keep a power-of-two warp team for a CUDA/Triton template. Backend register
// pressure is unknown here; require at least one word per active thread.
[[nodiscard]] int fit_warps(const occupancy::Limits& limits, int preferred);
[[nodiscard]] int fit_triton_row_warps(const occupancy::Limits& limits, int preferred);

// Match the emitter's integer pitch (TILE + 32/TILE) even for non-dyadic
// tiles. Pricing uses the dense orientation before physical maps are bound.
inline constexpr std::size_t cuda_gemm_bank_words = 32;

[[nodiscard]] constexpr std::size_t
cuda_gemm_shared_bytes(std::size_t block, bool transpose_b, bool transpose_a = false) {
    const std::size_t extra = block ? cuda_gemm_bank_words / block : 0;
    return sizeof(float) * block * (2 * block + extra * (transpose_a + transpose_b));
}

// For generated matrix schedules the reduction panel and register tile
// serve different resources. Standalone launches keep a square output
// tile and a bounded reduction panel, even with no known weight shape.
struct MatrixSchedule {
    std::size_t columns{}, depth{}, stages{};
    std::vector<LaunchBucket> buckets{};

    bool operator==(const MatrixSchedule&) const = default;

    [[nodiscard]] static MatrixSchedule triton(
        std::size_t rows,
        std::size_t columns,
        std::string_view dtype,
        bool transpose_b,
        bool prelude
    );

    [[nodiscard]] static constexpr std::size_t
    triton_panel(std::size_t rows, std::string_view dtype, bool transpose_b, bool prelude) {
        return (rows && rows <= 16) || (dtype == "fp32" && (transpose_b || prelude)) ? 16 : 32;
    }

    // A producer can read several panels per dot. Without pipelining
    // these feed the dot directly instead of occupying additional stages.
    [[nodiscard]] constexpr std::size_t
    pipeline_stages(bool prelude) const {
        return stages ? stages : (prelude ? 1 : 3);
    }

    [[nodiscard]] std::size_t
    tile_n(std::size_t rows) const {
        return columns ? columns : rows;
    }

    [[nodiscard]] std::size_t
    tile_k(std::size_t rows) const {
        return depth ? depth : rows;
    }
};

// A projection of the expression IR: the frontend establishes operand typing,
// aliases and effects. The target checks opcode coverage and numerical policy.
struct KernelSpec {
    std::string family, backend, dtype, semantics;
    std::vector<std::string> ops;
    std::vector<double> constants{};
    std::vector<std::size_t> normalized_shape{};
    MatrixSchedule matrix{};
    std::vector<LaunchBucket> vector_buckets{};
    bool transpose_b{};
    std::size_t data_inputs{1}, affine_inputs{};
    std::size_t dynamic_axes{1};
};

// Empty means the last dimension of the live input. A specified suffix
// is one logical row even when it spans several trailing tensor axes.
[[nodiscard]] std::optional<std::size_t>
normalized_width(std::span<const std::size_t> normalized_shape);

// Product of an observed trailing shape. A zero result is outside the
// positive, indexable domain or the tensor has insufficient rank.
[[nodiscard]] std::size_t
normalized_width(std::span<const std::int64_t> shape, std::size_t dynamic_axes);

struct Guard {
    bool supported{};
    std::string reason;
    int max_width{}; // zero denotes no row-width constraint
    int block{}, warps{};
    int min_sm{};
    // Reserve room for masked tails up to the widest tile before the
    // signed 32-bit pointer offset limit.
    static constexpr int tail_margin = 8192;
    static constexpr std::int64_t max_elements = (std::int64_t{1} << 31) - tail_margin;
    std::vector<LaunchBucket> buckets;
};

// Empty shape requests a dispatch table. For a known nonempty shape the
// selected launch and the bucket lookup for that shape always agree.
[[nodiscard]] Guard plan_kernel(const KernelSpec& spec, std::span<const std::int64_t> shape);

// The portable FX launcher uses a two-pass reduction above its tile size.
[[nodiscard]] std::pair<int, int> fx_pointwise_launch(std::int64_t elements);
[[nodiscard]] std::pair<int, int> fx_reduction_launch(std::int64_t width);

// Only known target limitations exclude a version. Unknown ISA details
// stay in the generated device guard and are checked at execution time.
[[nodiscard]] std::string target_restriction(const resources::ResourceProfile&, const Guard&);

// FX also emits explicit TF32 dots and E4M3FN conversions. These require
// distinct ISA checks even if all input tensors have a supported dtype.
[[nodiscard]] std::string fx_target_restriction(
    const resources::ConstraintIR&,
    std::string_view dtype,
    bool product,
    bool tf32,
    bool fp8_epilogue
);

class GemmPlanner;
struct FxGemmPlanner;

struct FxGemmLaunch {
    std::int64_t m, n, k, warps, stages;
};

// Keep the five-field launch layout available to existing SDK callers.
// A schedule includes the traversal used to price this particular grid.
struct FxGemmSchedule : FxGemmLaunch {
    std::int64_t group_m;
};

[[nodiscard]] FxGemmSchedule fx_gemm_schedule(
    const FxGemmPlanner&,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    std::int64_t max_registers,
    bool fp8_epilogue
);

[[nodiscard]] FxGemmLaunch fx_gemm_launch(
    const FxGemmPlanner&,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    std::int64_t max_registers,
    bool fp8_epilogue
);

// The FX emitter flattens leading axes into M and owns the grid layout.
// A missing planner represents an unavailable schedule for this target.
[[nodiscard]] FxGemmLaunch fx_gemm_launch(
    const GemmPlanner* planner,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    std::int64_t max_registers,
    FxGemmLaunch defaults,
    bool fp8_epilogue
);

} // namespace proofline::kernels
