#include "proofline/planning/parallel.hpp"
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::planning::parallel;
    Target t{
        {4, 400, 40, 1, 3, 1, true, true, true},
        1e8,
        1e7,
        2e6,
        1,
        32e9,
        120,
        8,
        2,
        false,
        0.2,
        0.5,
        0.5,
        0.25
    };
    Search search{8, 16, {0, 1, 2, 3}, {false, true}, {false, true}, 1, Objective::throughput};
    Training module{true, {}};
    for (Count batch : required_batches(search, 4, true)) {
        module.profiles.push_back(
            {batch,
             4,
             2,
             batch * 1e5,
             batch * 1e4,
             batch * 1e8,
             {batch * 1e12, batch * 1e8, batch * 1e7, 1e8, 1e8, 0, 25e6, 6e8, 1e9, 1e9}}
        );
    }
    const Recommendation result = recommend(t, module, search);
    assert(result.best && result.fitting == result.candidates && result.candidates > 100);
    assert(result.protocol_us);
    const Estimate& selected = *result.best;
    assert(selected.latency_us * selected.throughput > 15999999.);
    for (const auto& row : result.frontier)
        assert(row.throughput <= selected.throughput);
    // A linked graph with a static leading extent has no other legal
    // microbatch profiles, including in explanatory alternatives.
    Training locked{true, {module.profiles.front()}};
    locked.profiles.front().samples = 4;
    const auto fixed = recommend_fixed(t, locked, search);
    assert(fixed.best && !fixed.larger && fixed.candidates < result.candidates);
    for (const auto& row : fixed.frontier) {
        assert(row.local_batch == 4);
        assert(row.strategy.dp * row.strategy.microbatches * row.local_batch == search.batch);
    }
    locked.profiles.front().samples = 3;
    assert(recommend_fixed(t, locked, search).candidates == 0);
    Search single = search;
    single.world = 1;
    single.batch = 15;
    const auto accumulated = recommend_fixed(t, locked, single);
    assert(accumulated.best && accumulated.best->strategy.microbatches == 5);
    assert(accumulated.best->local_batch == 3);
    const auto& projection = std::get<ModuleCost>(accumulated.best->cost);
    const double io = locked.profiles.front().module.traffic;
    assert(minimum_hbm_bytes(t, locked, *accumulated.best, io) == projection.rank.traffic);
    assert(minimum_hbm_bytes(t, locked, *accumulated.best, io / 2) < projection.rank.traffic);
    t.usable = 1;
    const Recommendation small = recommend(t, module, search);
    assert(!small.best && !small.fitting && small.least_bytes && *small.least_bytes > t.usable);
}
