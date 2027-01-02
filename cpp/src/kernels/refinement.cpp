#include "proofline/kernels/refinement.hpp"
#include "proofline/kernels/tuning.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::kernels::refinement {
namespace {
void
apply(
    Plan& plan,
    Step& step,
    Schedule& schedule,
    const Policy& policy,
    const LaunchReview& launch,
    const Evidence& evidence
) {
    step.before = schedule;
    switch (step.action) {
    case Action::Numerics:
        if (evidence.nondeterministic) {
            plan.deterministic_reduction = true;
            schedule.split_k = 1;
        }
        break;
    case Action::Launch:
        plan.persistent = launch.persistent;
        break;
    case Action::CompiledSpill:
    case Action::LocalSpill:
        schedule.stages = std::max(2, schedule.stages.value_or(3)) - 1;
        if (schedule.rows && *schedule.rows > 16)
            schedule.rows = std::max(16, *schedule.rows / 2);
        [[fallthrough]];
    case Action::Occupancy: {
        const int observed = step.action == Action::LocalSpill
                                 ? policy.register_limit
                                 : evidence.compiled[step.source].registers;
        const int current = std::min(
            schedule.registers.value_or(policy.register_limit),
            observed > 0 ? observed : policy.register_limit
        );
        schedule.registers =
            std::min(current, tuning::lower_registers(current, policy.register_cliffs));
        break;
    }
    // These are directional proposals. The concrete family must admit
    // the resulting geometry before it can enter the trial queue.
    case Action::Pipeline: {
        const int stages = schedule.stages.value_or(2);
        schedule.stages = stages < std::numeric_limits<int>::max() ? stages + 1 : stages;
        break;
    }
    case Action::Split: {
        const int split = std::max(1, schedule.split_k.value_or(1));
        schedule.split_k = split <= std::numeric_limits<int>::max() / 2
                               ? 2 * split
                               : std::numeric_limits<int>::max();
        break;
    }
    default:
        break;
    }
    step.after = schedule;
}
} // namespace

Plan
review_correctness(const Evidence& e) {
    if (e.measured_us && (!std::isfinite(*e.measured_us) || *e.measured_us <= 0))
        throw std::invalid_argument("Refinement timing must be finite and positive");
    Plan plan{};
    const auto flag = [&](Action action, std::size_t source = 0) {
        plan.steps.push_back({action, 1, source, 0., {}, {}});
    };
    for (std::size_t i = 0; i < e.ptx_errors; ++i)
        flag(Action::Ptx, i);
    if (e.verifier_failed && !e.ptx_errors)
        flag(Action::Parse);
    plan.blocked_by_ptx = !plan.steps.empty();
    if (e.diagnosed_error)
        flag(Action::Numerics);
    else if (e.benchmark_failed)
        flag(Action::Locate);
    plan.goal = plan.steps.empty() ? Goal::Measure : Goal::Correctness;
    return plan;
}

Plan
refine(const Evidence& e, const LaunchReview& launch, const Policy& policy, Schedule seed) {
    Plan plan = review_correctness(e);
    const auto add = [&](Action action, int priority, std::size_t source = 0, double saved = 0.) {
        plan.steps.push_back({action, priority, source, saved, {}, {}});
    };
    if (launch.switch_regime && launch.current_us > launch.recommended_us * policy.upgrade_ratio)
        add(Action::Launch,
            launch.current_tax_pct >= policy.launch_tax_pct ? 2 : 3,
            0,
            launch.current_us - launch.recommended_us);
    for (std::size_t i = 0; i < e.compiled.size(); ++i) {
        const CompiledKernel& k = e.compiled[i];
        if (k.spills)
            add(Action::CompiledSpill, 2, i);
        else if (std::ranges::any_of(policy.register_cliffs, [&](int budget) {
                     return budget > 0
                            && budget < std::min(
                                   k.registers,
                                   seed.registers.value_or(policy.register_limit)
                               );
                 }))
            add(Action::Occupancy, 3, i);
    }
    if (e.local_memory)
        add(Action::LocalSpill, 2);
    if (e.vector_share_pct && *e.vector_share_pct < 50.)
        add(Action::Vectorize, 2);
    if (e.bank_conflicts)
        add(Action::Swizzle, 2);
    if (e.sectors && *e.sectors > 4.5)
        add(Action::Coalesce, 2);
    if (e.long_scoreboard_pct && *e.long_scoreboard_pct > 25.)
        add(Action::Pipeline, 3);
    if (e.mio_throttle_pct && *e.mio_throttle_pct > 15.)
        add(Action::FastMath, 3);
    // A lower-priority speed suggestion must not re-enable the very
    // atomics disabled by the diagnostic for nondeterministic reductions.
    if (e.wave_efficiency && *e.wave_efficiency < 0.8 && !(e.diagnosed_error && e.nondeterministic))
        add(Action::Split, 3);
    std::stable_sort(plan.steps.begin(), plan.steps.end(), [](const Step& a, const Step& b) {
        return a.priority == b.priority ? a.saved_us > b.saved_us : a.priority < b.priority;
    });
    for (Step& step : plan.steps)
        apply(plan, step, seed, policy, launch, e);
    if (e.measured_us) {
        plan.efficiency = launch.recommended_us / *e.measured_us;
        if (launch.recommended_us > 0.)
            plan.headroom = *e.measured_us / launch.recommended_us;
    }
    if (plan.goal == Goal::Correctness)
        return plan;
    if (plan.efficiency
        && *plan.efficiency >= policy.target_efficiency
        && (plan.steps.empty() || plan.steps.front().priority > 2))
        plan.goal = Goal::Converged;
    else
        plan.goal = plan.steps.empty() ? Goal::Measure : Goal::Apply;
    return plan;
}
} // namespace proofline::kernels::refinement
