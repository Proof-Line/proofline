#include <array>
#include <cassert>
#include <cmath>
#include <proofline/decimal.hpp>
#include <proofline/fleet.hpp>
#include <stdexcept>

int
main() {
    using namespace proofline::fleet;
    // The median of the maximum crosses to the second point for a batch of 3.
    const std::array support{Depth{1, 0.75}, Depth{1000000000, 0.25}};
    const auto single = moments(support, 1);
    const auto batch = moments(support, 3);
    assert(single.expected_max == single.mean && single.p50 == 1);
    assert(batch.p50 == 1000000000);
    assert(batch.expected_max == 1 + 999999999 * (1 - 0.75 * 0.75 * 0.75));

    assert(std::abs(erlang_c(1, 0.8) - 0.8) < 1e-14);
    const auto queue = wait(10, 1, 1, 1, 0.8);
    assert(std::abs(queue.mean - 40.0) < 1e-12 && queue.p50 < queue.p95 && queue.p95 < queue.p99);
    assert(straggler(1, Tail{1, 1, 1}).multiplier == 1);
    assert(straggler(512, Tail{0.01, 0.0001, 0.1}).multiplier > 1);
    assert(std::abs(normal_quantile(0.99) - 2.326347874) < 1e-7);
    assert(
        proofline::decimal::round_scaled(0.5625, 1000) == 0.562
        && proofline::decimal::round_scaled(0.6875, 1000) == 0.688
    );
    const Network network{
        4,
        8,
        4,
        {100, 1, 0},
        {50, 2, 1},
        {50, 3, 2},
        true,
        true,
        false,
        2,
        8,
        2,
        1,
        0,
        0.25,
        0.5,
        0.5,
        1.5,
        0.25,
        1.05,
        0.15
    };
    const auto send = collective(network, Operation::send, 1e6, 2, 8, 1, 1, 0, false, false);
    assert(send.duration_us == 4.5 + 40.0 && send.sms == 8);
    const auto exchange =
        collective(network, Operation::exchange, 1e6, 16, 1, 1, 1, 0, false, true);
    assert(
        exchange.bytes() == 1e6 * 15 / 16 && exchange.local_ranks == 4 && exchange.leaf_ranks == 8
    );
    const auto sync = collective(network, Operation::exchange, 1e6, 16, 1, 1, 1, 0, false, false);
    assert(exchange.duration_us < sync.duration_us);
    const auto local = collective(network, Operation::reduce, 1e6, 4, 1, 1, 1, 0, false, false);
    assert(local.duration_us == 11 && local.sms == 2);

    // Track B: Sound Zero-Bubble & DualPipe pipeline lower bounds (replacing falsified 51.1 < 55.0).
    assert(std::abs(zero_bubble_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.0) - 55.0) < 1e-12);
    assert(std::abs(dualpipe_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.0, true) - 51.0) < 1e-12);
    assert(std::abs(dualpipe_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.0, false) - 57.0) < 1e-12);
    assert(zero_bubble_pipeline_lb(8, 16, 1.0, 1.0, 1.0, 0.5)
           == std::max(16. * 3. + 7. * 1.5, 23. * 2. + 14. * 0.5));

    const Model m{32, 0, 32, 4096., 32., 8., 128., 32000., 0., 0., 0., 0., 1e8, 1e8, 3.3e9, 3.3e9, 2., 2.};
    const Device gpu{132, 1e15, 3e12, 1e-6, 80e9, 50.};
    const Training tr{
        8, 2048, 16, 1, 2, 1.0, 0.5, {1.0, 1.0, 1.0, 1.0}, 12., 4., 2., 1.5,
        0.1, 0.9, 0.5, 2, 16, 8, 10., 0.5, 0.8, 0.5, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5,
        0.45, 0.20, 0.5, 0.5, 0.5, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1
    };
    const Recovery rec{{0.01, 0.0001, 0.1}, 0.05, 0.02, 5.0, 10.0, 1.0, true, std::nullopt, 5.0, 60.0};
    const std::array layouts{
        Layout{1, 1, 8, 1, 1, 0, Pipeline::split_backward, false, false},
        Layout{1, 1, 8, 1, 1, 0, Pipeline::bidirectional, false, false}
    };
    const auto steps = train(m, gpu, network, tr, rec, layouts);
    assert(steps.size() == 2);
    // Zero-Bubble bubble_fraction = 1 - 48/55 = 7/55 (NOT falsified 0.20 * 7 / 23 = 0.0609).
    assert(std::abs(steps[0].bubble_fraction - (7.0 / 55.0)) < 1e-12);
    // Saturated DualPipe (PP=8, M=16 >= 2*PP) matches exact unsplit DualPipe 3/19 (= 1 - 48/57).
    assert(std::abs(steps[1].bubble_fraction - (3.0 / 19.0)) < 1e-12);
}
