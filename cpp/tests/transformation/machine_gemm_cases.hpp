#pragma once

#include "../../src/transformation/machine_tiles.hpp"
#include "proofline/kernels/kernel_catalog.hpp"

#include <cassert>
#include <cmath>
#include <limits>

inline void
test_library_envelope() {
    using namespace proofline;
    using namespace transformation::machine;
    using occupancy::Count;

    Target target;
    target.peak_flops = 1e12;
    target.bandwidth = 1e12;
    target.atom = {"custom", 12, 20, 7};
    target.limits = {32, 18, 8, 224, 120, 16384, 32768, 3, 256, 128, 384, 32512, 49152, true};
    const Tiles domain = tiles(target);
    const auto& space = *domain.library;
    assert(space.minimum_m == 24 && space.minimum_n == 20 && space.minimum_k == 28);

    // Independent forward allocation, including the first rejected
    // stage. The envelope must preserve the best *whole CTA* count at
    // every integer depth, including those between band endpoints.
    const auto& costs = kernels::builtin_gemm_policy().registers;
    const auto& limits = target.limits;
    for (const OutputTile& group : space.outputs) {
        assert(std::fmod(group.m, 12.) == 0. && std::fmod(group.n, 20.) == 0.);
        for (const Panel& panel : group.panels) {
            assert(std::fmod(panel.k, 7.) == 0.);
            const double fragment = (group.m + group.n)
                                    * std::min<double>(panel.k, costs.fragment_k)
                                    * target.element_bytes
                                    / sizeof(float);
            for (Count stage = 1; stage <= panel.bands.back().last + 1; ++stage) {
                Count best = 0;
                for (Count threads = limits.warp_size; threads <= limits.max_threads;
                     threads += limits.warp_size) {
                    const Count registers =
                        costs.base
                        + static_cast<Count>(
                            std::ceil(group.m * group.n / threads) + std::ceil(fragment / threads)
                        );
                    const auto allocation =
                        occupancy::evaluate(limits, {registers, threads, panel.bytes * stage});
                    if (!allocation.infeasible)
                        best = std::max(best, allocation.resident_ctas);
                }
                const auto band =
                    std::ranges::lower_bound(panel.bands, stage, {}, &StageBand::last);
                assert(best == (band == panel.bands.end() ? 0. : band->resident));
            }
        }
    }
    assert(space.outputs.size() > 1 && space.outputs.front().panels.size() > 2);
}

inline void
test_machine_gemm() {
    using namespace proofline::transformation::machine;
    test_library_envelope();

    // Keep only compute as the limiting resource, to isolate tile and
    // grid quantization. One short extra wave can change a chain decision.
    Target target;
    target.peak_flops = 1e12;
    target.bandwidth = 1e30;
    target.shared_bytes = 100 * 1024;
    target.sms = 32;
    const Cost aligned = gemm(target, 512, 512, 512);
    const Cost ragged = gemm(target, 513, 513, 513);
    assert(ragged.work == 2. * 513 * 513 * 513);
    assert(ragged.us / aligned.us > ragged.work / aligned.work);
    // A single K panel cannot be repartitioned across additional CTAs.
    const Cost one = gemm(target, 16, 16, 16);
    const Cost wave = gemm(target, 16, 16, 16, 32);
    const Cost tail = gemm(target, 16, 16, 16, 33);
    assert(wave.us == one.us && tail.us > wave.us);
    assert(one.occupancy < wave.occupancy && tail.occupancy < wave.occupancy);

    // The emitted block shape and arithmetic path are fixed by codegen.
    // Its scalar throughput can be lower than the matrix engine's.
    target.scalar_flops = target.peak_flops / 4.;
    const Cost matrix = tiled_gemm(target, 512, 512, 512, 16, 2, 3, false);
    const Cost scalar = tiled_gemm(target, 512, 512, 512, 16, 2, 3, true);
    assert(matrix.work == scalar.work && scalar.us == matrix.us * 4.);
    assert(scalar.scratch == 2 * 16 * 16 * 3 * target.element_bytes);
    assert(scalar.peak_bytes == 0. && scalar.launches == 1);
    const Cost empty = tiled_gemm(target, 0, 512, 512, 16, 2, 3, true);
    assert(empty.launches == 0 && empty.bytes == 0. && empty.scratch == scalar.scratch);
    assert(tiled_gemm(target, 512, 512, 0, 16, 2, 3, true) == empty);
    const Cost tail_panel = tiled_gemm(target, 16, 7, 16, 16, 2, 3, true);
    assert(tail_panel.launches == 1 && tail_panel.scratch == scalar.scratch);
    const auto panel = emitted_tile(target, 16, 16, 16, 3, 2, PanelStorage::triton("fp32"));
    assert(panel);
    // A one-step kernel only fills its prologue; a longer reduction
    // must also retire at least one group of prefetched panels.
    assert(panel_timing(*panel, 1, 2048, 8192, 1, 32, 1e12).span == 1.);
    assert(panel_timing(*panel, 2, 2048, 8192, 1, 32, 1e12).span == 2.);
    assert(panel_timing(*panel, 3, 2048, 8192, 1, 32, 1e12).span == 2.);
    target.scalar_flops = 0.;

    // On a memory-limited target, reuse reduces off-chip traffic and
    // shrinking the allowed staging area increases L2 requests.
    target.peak_flops = 1e17;
    target.bandwidth = 1e12;
    target.cache_bandwidth = 5e12;
    target.launch_us = 1.;
    const Cost cold = gemm(target, 1024, 1024, 1024);
    target.cache_bytes = 1e9;
    const Cost cached = gemm(target, 1024, 1024, 1024);
    assert(cached.bytes == 3. * 1024 * 1024 * 4);
    assert(cold.bytes > cached.bytes && cold.us > cached.us);
    target.shared_bytes = 12000;
    const Cost tight = gemm(target, 1024, 1024, 1024);
    assert(tight.scratch <= target.shared_bytes && tight.us > cached.us);
    assert(tight.work == cached.work && tight.bytes == cached.bytes);
    target.shared_bytes = 64;
    const Cost unstaged = gemm(target, 1024, 1024, 1024);
    assert(unstaged.scratch == 0 && unstaged.us > tight.us);
    assert(unstaged.work == cached.work && unstaged.bytes == cached.bytes);
    const Cost vector = gemm(target, 1, 1024, 1024);
    assert(vector.scratch == 0 && vector.launches == 1);
    assert(vector.bytes == 4. * (1024 + 1024 * 1024 + 1024));

    assert(!gemm(target, 0, 4, 12).launches);
    assert(!gemm(target, 2, 4, 12, 0).launches);
    const Cost zero = gemm(target, 2, 0, 12);
    assert(zero.work == 0. && zero.bytes == 2 * 12 * 4 && zero.us >= target.launch_us);
    const Cost unknown = gemm(Target{}, 2, 4, 12);
    assert(unknown.work == 192 && unknown.us == 0. && unknown.peak_bytes == 0.);
    target.shared_bytes = 100 * 1024;
    assert(std::isfinite(gemm(target, std::numeric_limits<std::size_t>::max(), 48, 96).us));
    target.shared_bytes = 16 * 1024 * 1024;
    target.atom = {"mxu", 256, 256, 256};
    assert(gemm(target, 256, 256, 256).scratch == 2 * 256 * 256 * 4);

    // Split-K can accelerate even a single output tile. Partial sums
    // count as workspace whether L2 holds them or not.
    Target gpu;
    gpu.peak_flops = 17.5e12;
    gpu.bandwidth = 448e9;
    gpu.sms = 46;
    gpu.dram_seconds = 300e-9;
    gpu.launch_us = 1.;
    gpu.cache_bytes = 4 * 1024 * 1024;
    gpu.shared_bytes = 100 * 1024;
    const Cost tiny = gemm(gpu, 16, 4096, 16);
    const Cost split = gemm(gpu, 16, 4096, 32);
    const Cost fixed = tiled_gemm(gpu, 16, 4096, 32, 16, 2, 3, true);
    assert(tiny.launches == 2 && *tiny.peak_bytes > 0.);
    assert(split.launches == 2 && split.work > tiny.work);
    // The latency/traffic crossover occurs at five partitions, including
    // when the final reduction panel must be masked.
    assert(split.peak_bytes == 16 * 32 * 5 * sizeof(float));
    const Cost masked = gemm(gpu, 16, 4097, 32);
    assert(masked.peak_bytes == split.peak_bytes);
    assert(fixed.launches == 1 && fixed.work == split.work && fixed.us > split.us);
    assert(fixed.peak_bytes == 0.);

    // Every legal partition count is eligible, clipped by physical
    // backing storage. Returning to the original target restores its price.
    Tiles constrained = tiles(gpu);
    constrained.vram_limit = 16 * 32 * 3 * sizeof(float);
    const Cost three = gemm(gpu, constrained, 16, 4096, 32);
    assert(*three.peak_bytes == constrained.vram_limit && three.us > split.us);
    constrained.vram_limit = 16 * 32 * sizeof(float);
    const Cost unsplit = gemm(gpu, constrained, 16, 4096, 32);
    assert(unsplit.launches == 1 && unsplit.us > three.us);
    assert(gemm(gpu, 16, 4096, 32) == split);
    gpu.cache_bytes = 16 * 1024;
    // Four partitions now fit the workspace exactly. The masked tail
    // benefits enough from a fifth to pay for spilling and reloading.
    assert(gemm(gpu, 16, 4096, 32).peak_bytes == 16 * 32 * 4 * sizeof(float));
    const Cost cold_split = gemm(gpu, 16, 4097, 32);
    assert(cold_split.peak_bytes == masked.peak_bytes);
    assert(cold_split.bytes == masked.bytes + 2. * *masked.peak_bytes);
}
