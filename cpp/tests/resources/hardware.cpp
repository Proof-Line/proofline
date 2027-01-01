#include "proofline/hardware.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int
main() {
    using namespace proofline::hardware;
    const RatePlan plan{
        {{"packed", {{"tensor", 2, "native", "", false}, {"scalar", 1, "", "", true}}}}
    };
    Channels channels{{"tensor", 5}, {"scalar", 2}, {"native", 0}};
    assert(plan.evaluate(channels, 3).at("packed") == 3);
    channels["native"] = 1;
    assert(plan.evaluate(channels, 3).at("packed") == 10);
    const std::vector<Demand> demands{{10, 1, 0, 5}, {1, 2, 0, 5}, {0, 0, 4, 5}};
    const auto ordered = rank(demands, 1, 0.25);
    assert(ordered[0].index == 2 && binding(ordered[0].bound) == "serial");
    assert(ordered[1].index == 0 && binding(ordered[1].bound) == "compute");
    assert(ordered[2].relative == 2 && binding(ordered[2].bound) == "memory");
    // The serial cost is a sum of maxima (2 + 2 + 1 seconds here).
    // Overlapping work inside a step is not charged a second time.
    proofline::roofline::SerialDemand sequence;
    for (const auto& d : demands)
        sequence.add(evaluate(d, 1, 0.25), d.work, d.traffic, d.steps);
    assert(sequence.microseconds(5, 1, 0.25) == 5e6);
    const Demand tie{5, 1, 4, 5};
    const auto bound = evaluate(tie, 1, 0.25);
    assert(binding(bound) == "compute");
    sequence.add(bound, tie.work, tie.traffic, tie.steps);
    assert(sequence.microseconds(5, 1, 0.25) == 6e6);

    const std::vector<double> counts{100000000, 100000001, 100000002};
    const std::vector<double> residuals{200000001, 200000003, 200000005};
    const auto fit = fit_dispatch(counts, residuals, 1);
    assert(fit.slope == 2 && fit.intercept == 1);
    const auto result = fit_nonnegative({{1, 1, 0}, {1, 2, 0}, {1, 3, 0}}, {3, 2, 1});
    assert(std::abs(result[0] - 2) < 1e-12 && result[1] == 0 && result[2] == 0);
    const auto dependent = fit_nonnegative({{1, 0, 0}, {1, 1, 2}}, {2, 5});
    assert(std::abs(dependent[0] - 2) < 1e-12);
    assert(std::abs(dependent[1] + 2 * dependent[2] - 3) < 1e-12);
}
