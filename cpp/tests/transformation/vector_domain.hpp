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
    limits.smem_per_sm = limits.smem_reservation + 512;
    const auto row = derive(limits, 132, KernelFamily::Softmax, Backend::Cuda, 0);
    assert(std::get<0>(row.buckets.back()) == 64);
    limits.smem_per_sm = limits.smem_reservation;
    const auto triton = derive(limits, 132, KernelFamily::Softmax, Backend::Triton, 0);
    assert(!triton.buckets.empty());
    for (const auto& [bound, block, warps] : triton.buckets)
        assert(warps == 1 && block >= bound);
    assert(derive(limits, 132, KernelFamily::Softmax, Backend::Cuda, 0).buckets.empty());
    --limits.smem_per_sm;
    assert(derive(limits, 132, KernelFamily::Pointwise, Backend::Triton, 0).buckets.empty());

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
