#include <proofline/kernels/product_space.hpp>

#include <cassert>
#include <limits>

int
main() {
    using namespace proofline;
    using namespace kernels;
    using occupancy::Count;
    const occupancy::Limits device{
        32,
        64,
        32,
        1024,
        255,
        65536,
        65536,
        4,
        256,
        128,
        1024,
        227 * 1024,
        228 * 1024,
        true
    };
    const schedule::RegisterCosts costs{32, 32, 36, 4, 80, 96};
    assert(dot_grain(3) == 24 && dot_grain(64) == 64);
    assert(bounded_doublings(16, 65, 512) == std::vector<Count>({16, 32, 64, 128}));
    assert(bounded_doublings(16, 65, 96) == std::vector<Count>({16, 32, 64}));
    assert(bounded_doublings(16, 1, 15).empty());
    assert(bounded_doublings(3, 0, 24) == std::vector<Count>({3, 6, 12, 24}));
    const Count top = std::numeric_limits<Count>::max();
    assert(bounded_doublings(top, 0, top).size() == 1);

    // Invert the allocation for packed weights at four requested CTAs
    // per SM. Check endpoints with the independent forward allocator.
    for (Count resident = 1; resident <= 4; ++resident) {
        const ProductSpace space(device, {2., .5, costs, 64}, resident);
        const auto cap = space.capacity();
        const auto bytes = [](Count m, Count n, Count k) { return (m * 2. + n * .5) * k + 64; };
        const Count m = space.max_rows(32, 64);
        const Count n = space.max_columns(64, 32);
        const Count k = space.max_depth(32, 64);
        assert(bytes(m, 32, 64) <= cap.shared_bytes && bytes(m + 1, 32, 64) > cap.shared_bytes);
        assert(bytes(64, n, 32) <= cap.shared_bytes && bytes(64, n + 1, 32) > cap.shared_bytes);
        assert(bytes(32, 64, k) <= cap.shared_bytes && bytes(32, 64, k + 1) > cap.shared_bytes);
        for (Count w = 1; w <= cap.warps; ++w) {
            const auto bound = space.window({64, 64, 48, 8}, w);
            assert(bound.stage_bytes == bytes(64, 64, 56));
            const auto fits = [&](Count stages) {
                return occupancy::evaluate(
                           device,
                           {bound.registers, 32 * w, bound.shared_bytes(stages)}
                       )
                           .resident_ctas
                       >= resident;
            };
            if (bound.max_stages)
                assert(fits(bound.max_stages));
            assert(!fits(bound.max_stages + 1));
        }
    }

    const ProductSpace exchange(device, {2., 2., costs, 0, false, 0., 4.});
    const auto window = exchange.window({128, 32, 16}, 4);
    assert(window.shared_bytes(1) == 16384 && window.shared_bytes(4) == 20480);
    assert(exchange.max_columns(128, 16) == 454);
    assert(exchange.window({128, 512, 16}, 8).max_stages == 0);
    const ProductSpace tmem(device, {2., 2., costs, 64, true, 65536.}, 2);
    assert(tmem.max_rows(64, 16) == 128);
    assert(tmem.window({128, 64, 16}, 8, true).registers == costs.specialized_tmem);
    assert(tmem.window({128, 64, 16}, 8, true).max_stages > 0);
    assert(tmem.window({129, 64, 16}, 8, true).max_stages == 0);
    assert(tmem.window({128, 64, 16}, 4, true).max_stages == 0);

    // 2176 / ((16*.1 + 256*.1) * 16) rounds down to 4.999...,
    // while the actual five-stage request fits exactly.
    auto packed = device;
    packed.smem_per_cta = 2176;
    const ProductSpace fraction(packed, {.1, .1, costs});
    const auto exact = fraction.window({16, 256, 16}, 8);
    assert(exact.max_stages == 5 && exact.shared_bytes(5) == 2176.);
    assert(fraction.max_columns(16, 80) == 256 && fraction.max_depth(16, 256) == 80);
}
