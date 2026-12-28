#include "proofline/kernels/attention_search.hpp"
#include <array>
#include <cassert>

int
main() {
    using namespace proofline::kernels;
    const AttentionGrid grid{{{16, 1}, {32, 1}}, {16}, {1, 2}, 1, 64, 8, 2, 12, 32, 2, true};
    const std::vector<AttentionShape> shapes = attention_shapes(grid);
    assert(shapes.size() == 2 && shapes.back().packed == 8 && shapes.back().split == 2);
    const AttentionSearch request{
        {1e12, 1e11, 1e11, 1e10, 0., 4},
        {32, 64, 16, 1024, 255, 65536, 65536, 4, 256, 256, 0, 5000., 65536., true},
        {{1, 2}, {1, 4}, 28., 256., 2, 1, .35, .7, .35, .5, 1., 1.},
        100000.,
        128.,
        true,
        false,
        16,
        16,
        2,
        2,
        65536.,
        1024.,
        8192.,
        512.,
        0.
    };
    const AttentionTasks tasks{1., 1., 1., 4., 4., 1024.};
    const std::array<AttentionPopulation, 1> profile{AttentionPopulation{
        {16, 16, 1, 8, 0., 0., true},
        tasks,
        {},
        2048.,
        32.,
        128.,
        1.,
        256.,
        0.,
        1.,
        0.
    }};
    const AttentionPlan result = search_attention(request, profile, 3);
    assert(result.attempted == 4 && result.feasible == 2 && result.choices.size() == 2);
    assert(result.rejected[1] == 2);
    assert(result.choices.front().allocation.stages == 1);
    assert(result.choices.front().timing.traffic_bytes == 9216.);
    assert(result.choices.front().timing.binding == "hbm_kv_bandwidth");
    const AttentionExtent extent{257, 63, 16, 2, 4, 8, true, false};
    const AttentionPopulation prefill =
        attention_population(extent, {32, 16, 1, 1, 0., 0., true}).value();
    assert(prefill.paired && prefill.active_query_elements == 8 * 65 * 16);
    assert(prefill.valid_keys == 8 * (32 + 63 + 63));
    assert(prefill.issued_pairs == 8 * 10 * 32 * 16);
    const AttentionPopulation sharded =
        attention_population(extent, {32, 16, 4, 1, 0., 0., true}).value();
    assert(!sharded.paired && sharded.merge_rows == 8 * (32 * 2 + 32 * 4 + 4));
    assert(sharded.minimum_merge_per_sm == 128);
    const AttentionExtent wide{1ull << 38, 1ull << 38, 128, 2, 4, 8, true, false};
    assert(!attention_population(wide, {32, 16, 1, 1, 0., 0., true}));
    const AttentionGeometry geometry{
        {1, 64, 16, 2, 8, 4, true, true},
        {16, 32},
        {1, 2},
        {{16, 0., 0., true}},
        12.,
        32.,
        2.
    };
    const auto schedule = schedule_attention(request, geometry, 2);
    assert(schedule && schedule->shapes.size() == 2);
    assert(schedule->plan.attempted == 8 && schedule->plan.feasible == 4);
    assert(schedule->plan.choices.size() == 2);

    // Unknown physical capacity and a caller offering zero bytes have
    // distinct meanings, including for an explicitly replayed grid.
    AttentionSearch budgeted = request;
    budgeted.max_workspace_bytes = 0.;
    const auto single = schedule_attention(budgeted, geometry, 1).value();
    assert(single.shapes.size() == 1 && single.shapes.front().split == 1);
    const std::array split_work{
        attention_population(geometry.extent, {16, 16, 2, 8, 0., 0., true}).value()
    };
    assert(search_attention(budgeted, split_work, 1).feasible == 0);
    budgeted.max_workspace_bytes = 16 * 2 * (16 + 1) * sizeof(float);
    assert(search_attention(budgeted, split_work, 1).feasible == 2);
    budgeted.workspace_bytes = *budgeted.max_workspace_bytes - 1.;
    assert(schedule_attention(budgeted, geometry, 1)->shapes.size() == 1);

    // At 5000 B, Q + P + barrier costs 1280 B for Bc=16. The 1024 B
    // K/V panel fits three times. Four panels split into 1..4 shards
    // give useful depths 3,2,2,1. Bc=32 fits just one stage and has two
    // shards; the two dots occupy at most 2 and 4 warps respectively.
    AttentionSearch physical = request;
    physical.domain.warps.clear();
    physical.domain.stages.clear();
    physical.domain.async_copy = true;
    const AttentionAxes axes = attention_axes(physical, 1, 64, 8, true);
    assert((axes.rows == std::vector<AttentionCount>{16}));
    assert((axes.columns == std::vector<AttentionCount>{16, 32}));
    const AttentionGeometry derived{
        geometry.extent,
        axes.rows,
        {},
        {{16, 0., 0., true}, {32, 0., 0., true}},
        12.,
        32.,
        2.
    };
    const auto full = schedule_attention(physical, derived, 32).value();
    assert(full.shapes.size() == 6 && full.shapes[2].split == 3);
    assert(full.plan.feasible == (3 + 2 + 2 + 1) * 2 + 2 * 3);
    assert(full.plan.attempted == full.plan.feasible && full.plan.domain.max_stages == 3);

    // The CTA cap remains 5000 B. A smaller SM after reservation leaves
    // only 2816 B, dropping Bc=32 and the deeper Bc=16 pipelines together.
    physical.limits.smem_per_sm = 3072.;
    physical.limits.smem_reservation = 256;
    const AttentionAxes narrow = attention_axes(physical, 1, 64, 8, true);
    assert((narrow.columns == std::vector<AttentionCount>{16}));
    const auto tight = schedule_attention(physical, derived, 32).value();
    assert(tight.shapes.size() == 4 && tight.plan.feasible == 8);
    assert(tight.plan.domain.capacity.shared_bytes == 2816 && tight.plan.domain.max_stages == 1);
    physical.register_cap = 40;
    const auto registers = schedule_attention(physical, derived, 32).value();
    assert(registers.plan.feasible == 4);
    for (const AttentionChoice& choice : registers.plan.choices)
        assert(choice.allocation.warps == 2);
    const auto wide_result = schedule_attention(
        request,
        AttentionGeometry{
            {1ull << 38, 1ull << 38, 16, 2, 4, 4, true, false},
            {32},
            {1},
            {{16, 0., 0., true}},
            12.,
            32.,
            2.
        },
        2
    );
    assert(!wide_result);
}
