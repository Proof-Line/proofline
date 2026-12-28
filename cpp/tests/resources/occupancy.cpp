#include "proofline/occupancy.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>
using namespace proofline::occupancy;

namespace {
// Walk the forward relation over a compact machine. Its warp and both
// allocation quanta are deliberately incommensurate, and the final block
// may have a partial warp. Each inverse must yield the entire admitted
// interval, including its endpoint, for every requested residency.
void
compare_domain(const Limits& limits) {
    for (Count resident = 1; resident <= limits.max_ctas + 1; ++resident) {
        const Capacity bounds = capacity(limits, resident);
        assert(bounds.supported);
        Count last_warp = 0;
        Count last_shared = 0;
        for (Count threads = 1; threads <= limits.max_threads + 1; ++threads) {
            const bool whole = threads % limits.warp_size == 0;
            const Count warps = threads / limits.warp_size;
            for (Count budget = 0; budget <= limits.max_registers_per_thread + 1; ++budget) {
                const Count raw = register_capacity_for_threads(limits, threads, resident, budget);
                if (whole)
                    assert(register_capacity(limits, warps, resident, budget) == raw);
                for (Count regs = 1; regs <= limits.max_registers_per_thread + 1; ++regs) {
                    const Result r = evaluate(limits, {regs, threads, 0.});
                    const bool feasible = r.resident_ctas >= resident && r.quantized_regs <= budget;
                    assert(feasible == (regs <= raw));
                }
            }
            if (!whole)
                continue;
            for (Count shared = 0; shared <= limits.smem_per_cta + 1; ++shared) {
                const Result r = evaluate(limits, {1, threads, static_cast<double>(shared)});
                const bool feasible = r.resident_ctas >= resident;
                assert(feasible == (warps <= bounds.warps && shared <= bounds.shared_bytes));
                if (feasible) {
                    last_warp = std::max(last_warp, warps);
                    last_shared = std::max(last_shared, shared);
                }
            }
        }
        assert(last_warp == bounds.warps && last_shared == bounds.shared_bytes);
        if (last_warp)
            assert(shared_capacity(limits, resident) == last_shared);
    }
}
} // namespace

int
main() {
    Limits small{7, 17, 6, 39, 17, 276, 487, 3, 11, 5, 2, 24.5, 55.8, true};
    compare_domain(small);
    small.register_words = 35;
    compare_domain(small);
    small.smem_per_sm = 5.;
    small.smem_reservation = 5;
    compare_domain(small);
    assert(shared_capacity(small) == 0 && shared_capacity(small, 2) == -1);
    small.supported = false;
    small.register_words = 0;
    assert(!capacity(small).supported && capacity(small).warps == 5);
    assert(register_capacity(small, 5) == unbounded_registers);
    assert(register_capacity(small, 5, 1, 23) == 23);
    assert(register_capacity(small, 6) == 0);
    assert(register_capacity_for_threads(small, 39) == unbounded_registers);
    assert(register_capacity_for_threads(small, 40) == 0);

    // The closed-form solution must match a descending search on architectures
    // including non-power-of-two partitions and odd numbers of warps.
    for (const Count partitions : {1, 3, 4}) {
        const Limits limits{
            32,
            64,
            32,
            1024,
            255,
            65536,
            65536,
            partitions,
            256,
            128,
            1024,
            101376,
            102400,
            true
        };
        assert(register_capacity(limits, 1, 1, 255) == 255);
        assert(register_capacity(limits, 1, 1, 254) == 248);
        assert(register_capacity(limits, 1, 1, 7) == 0);
        assert(register_capacity(limits, 1, unbounded_registers) == 0);
        for (const Count threads : {32, 96, 128, 191, 1024, 1025}) {
            for (const double bytes : {0.0, 0.1, 10240.0, 101376.0, 101377.0}) {
                Count prior = 0;
                Count cliff = 0;
                for (Count regs = 1; regs <= 260; ++regs) {
                    const Result r = evaluate(limits, {regs, threads, bytes});
                    if (r.resident_ctas < prior)
                        cliff = regs - 1;
                    if (r.resident_ctas > prior && regs > 1)
                        throw std::logic_error("nonmonotone occupancy");
                    if (r.next_reg_cliff != cliff || primary_limiter(limits, r).empty())
                        throw std::logic_error("incorrect limiter or cliff");
                    prior = r.resident_ctas;
                }
            }
        }
    }
    if (!inflight(2000., 1e12, 200e-9, 100).sufficient)
        throw std::logic_error("inflight boundary");
}
