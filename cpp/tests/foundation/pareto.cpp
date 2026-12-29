#include "proofline/pareto.hpp"
#include <array>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Index = std::size_t;
using Vector = std::vector<double>;

std::vector<Index>
all_pairs(const Vector& data, const Vector& eps) {
    std::vector<Index> result;
    const Index width = eps.size();
    for (Index b = 0; b < data.size(); b += width) {
        bool dominated = false;
        for (Index a = 0; a < data.size(); a += width) {
            bool weak = true;
            bool strict = false;
            for (Index i = 0; i < width; ++i) {
                weak &= data[a + i] <= data[b + i] + eps[i];
                strict |= data[a + i] < data[b + i] - eps[i];
            }
            dominated |= weak && strict;
        }
        if (!dominated)
            result.push_back(b / width);
    }
    return result;
}
} // namespace

int
main() {
    using proofline::pareto::frontier;
    std::mt19937 engine(421);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    constexpr std::array values{-infinity, -1.0, -0.5, 0.0, 0.25, 0.75, 1.0, infinity};
    for (Index width = 1; width <= 9; ++width) {
        for (Index count : {1, 23, 24, 25, 48, 49, 99, 193}) {
            Vector data(count * width);
            for (double& value : data)
                value = values[engine() % values.size()];
            Vector eps(width);
            if (frontier(data, width) != all_pairs(data, eps))
                return 1;
            for (double& value : eps)
                value = (engine() % 4) * 0.25;
            if (frontier(data, width, eps) != all_pairs(data, eps))
                return 2;
        }
    }
    try {
        static_cast<void>(frontier(std::array{1.0, 2.0, 3.0}, 2));
        return 3;
    } catch (const std::invalid_argument&) {}

    // Track D: Same-tier interval Pareto frontier (MLA vs GQA strict dominance,
    // H100/MI300X/RTX5090 overlap, and cross-tier mixing rejection).
    using namespace proofline::pareto;
    constexpr int kUncond = 0;
    constexpr int kAlgFamily = 1;
    constexpr int kScheduleClass = 2;
    constexpr int kMeasured = 3;
    const std::vector<IntervalBox> mla_vs_gqa{
        {kAlgFamily, {{1.0, 1.5}, {0.2, 0.3}, {10.0, 12.0}}},
        {kAlgFamily, {{1.6, 2.0}, {0.4, 0.5}, {14.0, 18.0}}}
    };
    const CertifiedFrontierResult r_dom = certified_frontier(mla_vs_gqa);
    if (r_dom.tier_mismatch || r_dom.frontier_indices != std::vector<std::size_t>{0}
        || r_dom.strictly_dominated.size() != 1 || r_dom.strictly_dominated[0].index != 1
        || r_dom.strictly_dominated[0].dominator != 0
        || r_dom.strictly_dominated[0].margins.size() != 3)
        return 4;

    const std::vector<IntervalBox> gpus{
        {kScheduleClass, {{10.0, 14.0}, {100.0, 120.0}}},
        {kScheduleClass, {{11.0, 15.0}, {90.0, 110.0}}},
        {kScheduleClass, {{12.0, 16.0}, {40.0, 50.0}}}
    };
    const CertifiedFrontierResult r_ov = certified_frontier(gpus);
    if (r_ov.tier_mismatch || r_ov.frontier_indices != std::vector<std::size_t>{0, 1, 2}
        || !r_ov.strictly_dominated.empty())
        return 5;

    const std::vector<IntervalBox> mixed_tiers{
        {kUncond, {{1.0, 2.0}}},
        {kMeasured, {{3.0, 4.0}}}
    };
    const CertifiedFrontierResult r_tm = certified_frontier(mixed_tiers);
    if (!r_tm.tier_mismatch || !r_tm.frontier_indices.empty() || r_tm.error.empty())
        return 6;
    return 0;
}
