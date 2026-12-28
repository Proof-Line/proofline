#pragma once

#include "../../src/kernels/vector_domain.hpp"
#include "proofline/resources/constraints.hpp"

#include <cassert>

inline void
test_vector_domain() {
    using namespace proofline;
    using kernels::Backend;
    using kernels::KernelFamily;
    using kernels::vector_domain::derive;
    occupancy::Limits limits = resources::builtin_constraints("h100").limits();
    limits.max_threads = 96;
    const auto grid = derive(limits, 132, KernelFamily::Pointwise, Backend::Cuda, 0);
    assert(grid.candidates == 3);
    assert(std::get<1>(grid.buckets.back()) == 96);
    for (const auto& [bound, block, warps] : grid.buckets)
        assert(block == 32 * warps && block <= 96);
    using kernels::KernelProgram;
    using kernels::Op;
    using kernels::vector_domain::derive_rows;
    using occupancy::Count;
    // A logical row can exceed both the single-CTA storage limit and
    // the historical one-pass width. Rebuild the demand at both sides
    // of each mode switch, including merged single-warp buckets.
    static constexpr std::size_t widths[] = {
        17, 33, 960, 1025, 8193, 16384, 24000, 30100, 128256
    };
    const auto verify = [&](Backend backend, int threads, int bytes, KernelFamily family) {
        limits.max_threads = threads;
        limits.smem_per_sm = limits.smem_reservation + bytes;
        const KernelProgram kernel{family, 2, {{Op::Add, {0, 1}}}};
        const auto domain = derive_rows(limits, 132, kernel, backend, 256, widths, 2000.);
        assert(domain.candidates > 0);
        Count previous = 0;
        for (const auto& [bound, block, warps] : domain.buckets) {
            assert(bound > previous && block >= 32 && warps >= 1 && warps * 32 <= threads);
            if (!bytes)
                assert(warps == 1);
            if (backend == Backend::Triton)
                assert(
                    std::has_single_bit(unsigned(block)) && std::has_single_bit(unsigned(warps))
                );
            for (Count width : {previous + 1, Count(block), Count(block + 1), bound}) {
                if (width <= previous || width > bound)
                    continue;
                const bool stream = width > block;
                const bool cuda = backend == Backend::Cuda;
                const Count data = cuda && !stream && width > 32 ? width : 0;
                const Count scratch = 4 * (data + (warps == 1 ? 0 : warps));
                const auto demand = kernels::row_resources(backend, family, width, block, warps);
                assert(demand.streaming == stream);
                assert(Count(demand.shared_bytes) == scratch);
                assert(scratch <= occupancy::capacity(limits).shared_bytes);
                assert(Count(demand.chunks) == (width + block - 1) / block);
                const std::size_t passes = cuda && family != KernelFamily::RmsNorm ? 3 : 2;
                assert(demand.input_passes == (stream ? passes : 1));
                if (cuda && stream)
                    assert(block == 32 * warps);
                const auto grant =
                    std::min<Count>(255, occupancy::register_capacity(limits, warps));
                const auto live =
                    kernels::vector_domain::row_registers(kernel, backend, block, warps, stream);
                const auto allocation = occupancy::evaluate(
                    limits,
                    {std::min(live, grant), 32 * warps, double(scratch)}
                );
                assert(!allocation.infeasible);
            }
            previous = bound;
        }
        assert(previous == kernels::Guard::max_elements);
    };
    for (Backend backend : {Backend::Cuda, Backend::Triton})
        for (const int threads : {32, 96, 352, 1024})
            for (const int bytes : {0, 7, 144, 512, 4096, 65536, 112 * 1024, 228 * 1024})
                for (KernelFamily family :
                     {KernelFamily::Softmax, KernelFamily::LayerNorm, KernelFamily::RmsNorm})
                    verify(backend, threads, bytes, family);
    limits.smem_per_sm = limits.smem_reservation;
    const KernelProgram simple{KernelFamily::Softmax, 1, {}};
    const KernelProgram fused{
        KernelFamily::Softmax,
        4,
        {{Op::Add, {0, 1}}, {Op::Add, {2, 3}}, {Op::Mul, {4, 5}}}
    };
    const auto chunk = [&](const KernelProgram& program) {
        const auto domain = derive_rows(limits, 132, program, Backend::Triton, 256, {}, 2000.);
        return std::get<1>(domain.buckets.back());
    };
    KernelProgram affine{KernelFamily::LayerNorm, 4, {{Op::Add, {0, 1}}, {Op::Silu, {4}}}};
    affine.weight = true;
    affine.bias = true;
    const auto backward = derive_rows(limits, 132, affine, Backend::Triton, 256, {}, 2000., true);
    assert(std::get<1>(backward.buckets.back()) < chunk(affine));
    const int ordinary = chunk(simple);
    limits.max_registers_per_thread = 64;
    assert(chunk(simple) < ordinary && chunk(fused) < chunk(simple));
    --limits.smem_per_sm;
    assert(derive_rows(limits, 132, simple, Backend::Cuda, 0).buckets.empty());
    assert(derive(limits, 132, KernelFamily::Pointwise, Backend::Triton, 0).buckets.empty());

    // FX retains a separately requested multi-pass register grant.
    // Enumerate the legal binary geometry independently of the inverse
    // resource equations. Include non-power thread caps and fragmented
    // register partitions, then walk every dynamic width transition.
    for (const int threads : {32, 96, 352, 1024}) {
        limits.max_threads = threads;
        limits.smem_per_sm = 8 * 1024;
        limits.register_words = 3328;
        std::size_t count = 0;
        for (int block = 32; block <= 8192; block *= 2) {
            for (int team = 1; team * 32 <= block; team *= 2) {
                const double scratch = kernels::triton_row_shared_bytes(team);
                if (!occupancy::evaluate(limits, {1, team * 32, scratch}).infeasible)
                    ++count;
            }
        }
        const auto generated = derive(limits, 132, KernelFamily::RmsNorm, Backend::Triton, 256);
        assert(generated.candidates == count);
        occupancy::Count previous = 0;
        for (const auto& [bound, block, warps] : generated.buckets) {
            assert(bound > previous && block >= bound);
            assert(std::has_single_bit(unsigned(block)) && std::has_single_bit(unsigned(warps)));
            const double scratch = kernels::triton_row_shared_bytes(warps);
            assert(!occupancy::evaluate(limits, {1, warps * 32, scratch}).infeasible);
            previous = bound;
        }
        assert(previous == 8192);
    }
}
