#include "proofline/kernels/reduction_search.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;
    proofline::nongemm::Count width = 16384;
    ReductionRequest request{
        2.,
        {1e14, 1e13, 1e12, 1e12, 1e-6, 132},
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 256, 1024, 227 * 1024, 228 * 1024, true},
        50e6,
        255,
        1,
        {RowPattern::normalized, 5, 1, 0},
        {{64, 128, 256}, 2048, {1, 2, 4, 8}, 28, 36, 36, 32, 34, 8, .7, .05, .5, .25}
    };
    const ReductionPlan result = schedule_reduction(request, 4, width);
    assert(result.ranked.size() == 1);
    assert(result.alu == 327680);
    assert(result.traffic == 9 * 16384 * 2);
    assert(std::ranges::all_of(result.winners, [](const auto& w) { return w.has_value(); }));
    assert(result.winners[3]->reread);
    request.operation = {RowPattern::scalar_loss, 5, 0, 1};
    const ReductionPlan scalar = schedule_reduction(request, 4, width);
    assert(!scalar.winners[3]->reread);
    assert(scalar.traffic == (2 * 16384 + 8 + 4) * 4);
    width = 4234;
    request.operation = {RowPattern::paired_residual, 10, 3, 3};
    const ReductionPlan paired = schedule_reduction(request, 4, width);
    assert(paired.winners[3]->chunk.value() % 2 == 0);
    request.register_limit = 1;
    const ReductionPlan empty = schedule_reduction(request, 4, width);
    assert(empty.ranked.empty() && empty.attempted == empty.rejections.at("register_cap_exceeded"));
    width = 4235;
    try {
        (void)schedule_reduction(request, 4, width);
        assert(false);
    } catch (const std::invalid_argument&) {}

    // Three processors, one resident block each. A warp shuffle requires
    // no user shared bytes; the block reservation consumes the entire SM.
    request.operation = {RowPattern::normalized, 5, 1, 0};
    request.policy.threads.clear();
    request.policy.splits.clear();
    request.policy.split_min_width = 1;
    request.machine.processors = 3;
    request.limits.max_threads = 32;
    request.limits.smem_per_sm = 1024;
    request.register_limit = 36;
    request.top_k = 64;
    const ReductionPlan narrow = schedule_reduction(request, 1, 64);
    assert(narrow.domain.threads.size() == 1 && narrow.domain.threads.front() == 32);
    assert(narrow.domain.capacity.shared_bytes == 0 && !narrow.winners[1]);
    assert(narrow.domain.splits.size() == 3 && narrow.domain.splits.back() == 3);
    // One register-resident row, two streaming widths, two scalar cuts.
    assert(narrow.attempted == 5 && narrow.feasible == 5);
    assert(narrow.capacity.register_elements == (36 - 28) * 32);
    request.limits.smem_per_sm = 2048;
    const ReductionPlan twice = schedule_reduction(request, 1, 64);
    assert(twice.domain.splits.size() == 6 && twice.feasible == 8);
    // Align cuts to the actual scalar instruction: aligning to the row's
    // maximum 8-wide instruction would strand an empty fifth block.
    const auto five = std::ranges::find(twice.ranked, 5, &ReductionSchedule::split);
    assert(five != twice.ranked.end() && five->vector_elements == 1 && five->chunk == 13);
    const ReductionGrid projected{1, 64, 64, 8, {{2, 32, 1, {1, 32, 1, 0, 1}, 2. / 3}}};
    assert(schedule_reduction(request, projected).feasible == 1);
    request.lowering = RowLowering::streaming;
    assert(schedule_reduction(request, projected).feasible == 0);

    // A one-byte traffic hypothesis leaves the BF16 pointer ABI intact.
    request.element_bytes = 1.;
    request.pointer_bytes = 2;
    const ReductionPlan emitted = schedule_reduction(request, 2, 64);
    assert(emitted.vector_elements == 8 && emitted.traffic == 5 * 64);
    request.lowering = RowLowering::any;
    const ReductionPlan analytical = schedule_reduction(request, 2, 64);
    assert(analytical.vector_elements == 16 && analytical.traffic == emitted.traffic);

    // A compact RMS record consumes one FP32 word. Rebinding an unlisted
    // scalar variant preserves its own cut rather than the widest load's.
    request.lowering = RowLowering::triton;
    request.register_limit = 43;
    request.workspace_capacity_bytes = 20;
    request.trial = {1, 5, 16, 1, 13};
    const ReductionPlan fifth = schedule_reduction(request, 1, 64);
    assert(fifth.feasible == 1 && fifth.ranked.front().register_grant == 40);
    assert(fifth.ranked.front().merge_iteration_elements() == 8);
    request.trial.chunk = 14;
    assert(schedule_reduction(request, 1, 64).feasible == 0);
    request.trial = {};
    request.max_workspace_bytes = 16.;
    assert(schedule_reduction(request, 1, 64).domain.splits.back() == 4);
    assert(request.workspace_capacity_bytes == 20);
    request.max_workspace_bytes = 0.;
    assert(schedule_reduction(request, 1, 64).domain.splits.size() == 1);
    request.workspace_capacity_bytes = 0.;
    assert(request.workspace_split_limit(1) == 0);
    request.max_workspace_bytes = 64.;
    request.workspace_capacity_bytes = 19;
    assert(request.workspace_split_limit(1) == 4);
    assert(schedule_reduction(request, 1, 64).domain.splits.back() == 4);
    request.operation.pattern = RowPattern::centered;
    assert(request.partial_words() == 2 && request.workspace_split_limit(1) == 2);
    request.operation.pattern = RowPattern::scalar_loss;
    assert(request.partial_words() == 3 && request.workspace_split_limit(1) == 1);
    request.lowering = RowLowering::any;
    assert(request.partial_words() == 4 && request.workspace_split_limit(1) == 1);
    request.policy.splits = {2};
    request.register_limit = 255;
    const ReductionPlan forced = schedule_reduction(request, 1, 64);
    assert(forced.feasible == 0 && forced.attempted == 5);
    assert(forced.rejections.at("workspace_cap_exceeded") == forced.attempted);

    // Track C: Multi-pass row-reduction I/O lower bound (`FusionReductionLivenessBounds.lean`).
    // H=131072 BF16 (262144 B/row), M_fast=64 KiB -> 524288 + 196608 = 720896 B (1.375x).
    const double mp_io = row_reduction_multipass_io(1., 131072., 2., 65536., 1., false);
    assert(mp_io == 720896.);
    // Scalar output reductions can stream in 1 pass (zero mandatory re-read).
    assert(row_reduction_multipass_io(4., 131072., 2., 65536., 1., true, 4.) == 4. * (262144. + 4.));

    // Wide batch spilling both CTA fast storage and L2 triggers mandatory_reread_bytes > 0 in plan.
    ReductionRequest spill_req{
        2.,
        {1e14, 1e13, 1e12, 1e12, 1e-6, 132},
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 256, 1024, 227 * 1024, 228 * 1024, true},
        50e6,
        255,
        1,
        {RowPattern::normalized, 5, 1, 0},
        {{64, 128, 256}, 2048, {1}, 28, 36, 36, 32, 34, 8, .7, .05, .5, .25}
    };
    const ReductionPlan spill_plan = schedule_reduction(spill_req, 512, 300000);
    assert(spill_plan.mandatory_reread_bytes > 0.);
    assert(spill_plan.floor_seconds >= (spill_plan.traffic + spill_plan.mandatory_reread_bytes)
                                           / spill_req.machine.bandwidth - 1e-15);
}
