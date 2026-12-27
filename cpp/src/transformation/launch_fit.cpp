#include "proofline/transformation/launch_fit.hpp"

#include "machine_tiles.hpp"

#include <algorithm>
#include <array>

namespace proofline::transformation {
namespace {
using kernels::Backend;
using kernels::Guard;
using kernels::KernelFamily;
using kernels::KernelProgram;
using kernels::LaunchBucket;
using kernels::MatrixSchedule;
using occupancy::Count;

// Each generated function has one N tile, K panel and pipeline depth. M
// and the warp team may change at dispatch. Preserve the preferred geometry
// if possible, shrinking the pipeline before splitting a tile. A pressure
// increase in registers can require *more* warps, unlike a thread limit.
std::string
product(
    KernelProgram& program,
    Backend backend,
    const machine::Target& target,
    const Guard& guard,
    std::string_view dtype,
    bool prelude,
    std::string_view& adjustment
) {
    const bool cuda = backend == Backend::Cuda;
    const auto& base = program.matrix;
    const std::size_t preferred_depth =
        base.depth ? base.depth
                   : MatrixSchedule::triton_panel(0, "fp32", program.transpose_b, prelude);
    const int largest =
        std::get<1>(*std::ranges::max_element(guard.buckets, {}, [](const LaunchBucket& bucket) {
            return std::get<1>(bucket);
        }));
    std::vector<LaunchBucket> tiles;
    tiles.reserve(guard.buckets.size());
    const auto try_table =
        [&](std::size_t columns, std::size_t depth, int edge, std::size_t stages) {
            tiles.clear();
            for (const auto& [limit, requested, preferred] : guard.buckets) {
                const int rows = std::min(requested, edge);
                const Count n = columns ? columns : rows;
                const Count k = cuda ? rows : depth;
                const int cap = cuda ? rows / 4 : kernels::dot_warp_limit(rows, n);
                const auto storage = cuda ? machine::PanelStorage::cuda(rows, program.transpose_b)
                                          : machine::PanelStorage::triton(dtype);
                const auto admitted = [&](int warps) {
                    if (warps > cap || (cuda && warps != cap))
                        return false;
                    const auto reason =
                        machine::tile_issue(target, rows, n, k, stages, warps, storage);
                    if (adjustment.empty())
                        adjustment = reason;
                    return reason.empty();
                };
                const std::array teams{preferred, 4, 2, 1, 8};
                const auto selected = std::ranges::find_if(teams, admitted);
                if (selected == teams.end())
                    return false;
                tiles.emplace_back(limit, rows, *selected);
            }
            return true;
        };
    // The CUDA scalar emitter uses one square tile, eight thread rows and
    // explicit FP32 arrays. An 8x8 tile leaves one accumulator per lane.
    // Triton permits a rectangular dot down to 16x16.
    for (std::size_t n = cuda ? 0 : base.columns;; n /= 2) {
        for (std::size_t k = cuda ? 0 : preferred_depth;; k /= 2) {
            for (int m = largest; m >= (cuda ? 8 : 16); m /= 2) {
                for (std::size_t s = cuda ? 1 : base.pipeline_stages(prelude); s; --s) {
                    if (try_table(n, k, m, s)) {
                        program.matrix = {n, k, s, std::move(tiles)};
                        return {};
                    }
                }
            }
            if (k <= 16)
                break;
        }
        if (n <= 16)
            break;
    }
    return "No generated GEMM tile fits the target: " + std::string(adjustment);
}

std::string
vector_launch(
    KernelProgram& program,
    Backend backend,
    const machine::Target& target,
    Guard guard,
    std::string_view& adjustment
) {
    const bool cuda = backend == Backend::Cuda;
    const auto& limits = target.limits;
    const int cap = !cuda && guard.max_width
                        ? kernels::fit_triton_row_warps(limits, 8)
                        : kernels::fit_warps(limits, cuda && !guard.max_width ? 32 : 8);
    if (!cap)
        return "A single warp exceeds target workgroup limits";
    for (auto& [bound, block, warps] : guard.buckets) {
        if (warps > cap && adjustment.empty()) {
            const auto used = occupancy::evaluate(
                limits,
                {1,
                 warps * limits.warp_size,
                 guard.max_width && !cuda ? double(kernels::triton_row_shared_bytes(warps)) : 0.}
            );
            adjustment = occupancy::primary_limiter(limits, used);
        }
        warps = std::min(warps, cap);
        if (cuda && !guard.max_width)
            block = 32 * warps;
    }
    if (cuda && guard.max_width) {
        // The CTA holds the exact live width plus separate partial arrays
        // for independent reductions. Width need not be a power of two.
        Count lo = 0, hi = guard.max_width;
        while (lo < hi) {
            const Count middle = (lo + hi + 1) / 2;
            const double scratch = kernels::cuda_row_shared_bytes(program.family, middle);
            if ((target.shared_bytes <= 0 || scratch <= target.shared_bytes)
                && (!limits.warp_size || !occupancy::evaluate(limits, {1, 32, scratch}).infeasible))
                lo = middle;
            else
                hi = middle - 1;
        }
        if (lo == 0 || program.width().value_or(0) > static_cast<std::size_t>(lo))
            return "CUDA reduction row exceeds target shared memory";
        if (lo < guard.max_width && adjustment.empty())
            adjustment = "smem";
        const auto last = std::ranges::find_if(guard.buckets, [lo](const LaunchBucket& bucket) {
            return std::get<0>(bucket) >= lo;
        });
        std::get<0>(*last) = lo;
        guard.buckets.erase(last + 1, guard.buckets.end());
    }
    if (!adjustment.empty())
        program.vector_buckets = std::move(guard.buckets);
    return {};
}
} // namespace

std::string
fit_launch(
    KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const machine::Target& target,
    bool prelude,
    std::string_view* adjustment
) {
    if (!target.constraints && !target.limits.warp_size && !(target.shared_bytes > 0))
        return {};
    Guard guard = kernels::plan_kernel(program, backend, dtype, semantics, {});
    if (!guard.supported)
        return guard.reason;
    if (target.constraints) {
        const auto& ir = *target.constraints;
        const auto& vendor = ir.architecture().vendor;
        if (vendor == "nvidia") {
            if (std::string reason = kernels::target_restriction(ir.profile(), guard);
                !reason.empty())
                return reason;
            if (dtype == "bf16"
                && ir.profile().device().channels.contains("supports_bf16")
                && !ir.profile().supports("supports_bf16"))
                return "target lacks BF16 execution support";
        } else if (!vendor.empty() && vendor != "unknown" && vendor != "generic")
            return "target uses portable implementation";
    }
    std::string_view first_limit;
    std::string issue =
        program.family == KernelFamily::Gemm
            ? product(program, backend, target, guard, dtype, prelude, first_limit)
            : vector_launch(program, backend, target, std::move(guard), first_limit);
    if (adjustment && issue.empty())
        *adjustment = first_limit;
    return issue;
}
} // namespace proofline::transformation
