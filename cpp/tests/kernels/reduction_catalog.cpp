#include <proofline/kernels/reduction_catalog.hpp>
#include <proofline/resources/catalog.hpp>

#include <cassert>
#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::kernels;
    const auto& target = proofline::resources::builtin_target("h100");
    ReductionRequest defaults = builtin_reduction(target);
    assert(defaults.operation.pattern == RowPattern::normalized);
    assert(defaults.pointer_bytes == 2);
    assert(defaults.policy.threads.empty() && defaults.policy.splits.empty());
    const auto plan = schedule_reduction(defaults, 4, 16384);
    assert(plan.attempted == plan.feasible && plan.ranked.size() == 3);
    assert(plan.domain.threads.front() == defaults.limits.warp_size);
    assert(plan.domain.splits[2] == 3 && plan.domain.splits.back() > 8);
    const auto& best = plan.ranked.front();
    assert(best.strategy == RowStrategy::shared && best.threads == 256 && best.split == 1);
    assert(std::abs(best.cost.seconds * 1e6 - 1.761) < .00051);
    defaults.policy.splits = {2};
    assert(builtin_reduction(target, "RMSNorm").policy.splits.empty());
    const ReductionRequest legacy =
        builtin_reduction(target, "RMSNorm", "bf16", AxisPolicy::Legacy);
    const ReductionPlan replay = schedule_reduction(legacy, 4, 16384);
    assert(replay.attempted == 105 && replay.feasible == 104);
    assert(replay.ranked.front().cost.seconds == best.cost.seconds);
    ReductionRequest centered = builtin_reduction(target, "LayerNorm", "bf16");
    centered.lowering = RowLowering::triton;
    assert(centered.operation.pattern == RowPattern::centered);
    assert(centered.partial_words() == 2);
    assert(centered.workspace_capacity_bytes == target.usable_vram_bytes());
    const auto loss = schedule_reduction(target, 4, 16384, "cross_entropy", "bf16");
    assert(loss.ranked.front().strategy == RowStrategy::streaming && !loss.ranked.front().reread);
    try {
        (void)builtin_reduction(target, "not_a_row");
        assert(false);
    } catch (const std::invalid_argument&) {}
}
