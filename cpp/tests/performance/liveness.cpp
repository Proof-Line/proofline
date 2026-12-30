#include <array>
#include <cassert>
#include <proofline/liveness.hpp>

int
main() {
    using namespace proofline::liveness;
    std::array<Allocation, 3> nodes{{
        {42, {17}, 20.0, false, false},
        {17, {9, 9}, 2.0, false, false},
        {9, {}, 3.0, true, false},
    }};
    const Peak peak = peak_live(nodes, {1.0, 100.0, 0.0});
    assert(peak.bytes == 122.0 && peak.node == 42);
    nodes[2].retained = true;
    assert(peak_live(nodes, {1.0, 100.0, 0.0}).bytes == 125.0);
    nodes[2].consumes_inputs = false;
    assert(peak_live(nodes, {1.0, 100.0, 0.0}).bytes == 126.0);
    assert(!peak_live(nodes, {1.0, 100.0, 200.0}).node);
    // Schedule-independent DAG liveness lower bound must always satisfy lb <= peak_live.
    // Boundary fields are {inputs, parameters, outputs}.
    const double lb = min_cut_liveness_lb(nodes, {1.0, 100.0, 0.0});
    assert(lb == 122.0);
    assert(lb <= peak_live(nodes, {1.0, 100.0, 0.0}).bytes);
    const std::array<Allocation, 3> big_step{{
        {1, {}, 40.0, true, false},
        {2, {}, 50.0, false, false},
        {3, {1, 2}, 60.0, false, false},
    }};
    assert(min_cut_liveness_lb(big_step, {10.0, 20.0, 5.0}) == 170.0);
    assert(min_cut_liveness_lb(big_step, {10.0, 20.0, 5.0})
           <= peak_live(big_step, {10.0, 20.0, 5.0}).bytes);
}
