#include "equality_schedules.hpp"

namespace proofline::transformation::equality::detail {
namespace {
// Try all-fused first. Count down only on eligible edges, without a word-size
// bound, recursion, or constructing the Cartesian product up front.
bool
advance(std::vector<std::uint8_t>& mask, const std::vector<Id>& sites) {
    for (Id site : sites) {
        mask[site] ^= 1;
        if (!mask[site])
            return true;
    }
    return false;
}
} // namespace

bool
ScheduleSearch::expired() const {
    const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start_;
    return elapsed.count() >= limits_.timeout_ms;
}

void
ScheduleSearch::start(const Assignment& local, Assessment& incumbent) {
    if (!limits_.schedule_trials)
        return;
    refine(local, incumbent);
    // The DFS can encounter the local assignment again. Its schedules
    // have already competed for the global incumbent.
    local_ = local;
}

void
ScheduleSearch::refine(const Assignment& order, Assessment& incumbent) {
    if (!limits_.schedule_trials
        || stats_.schedule_limit
        || stats_.schedule_deadline
        || order == local_)
        return;

    std::vector<Id> sites;
    for (Id slot = 0; slot < incumbent.steps.size(); ++slot)
        if (incumbent.steps[slot].epilogue_available)
            sites.push_back(slot);
    if (sites.empty())
        return;

    std::vector<std::uint8_t> original(order.size()), mask(order.size());
    for (Id site : sites) {
        original[site] = incumbent.steps[site].action == Action::Epilogue;
        mask[site] = 1;
    }
    do {
        if (mask == original)
            continue;
        if (stats_.schedule_trials == limits_.schedule_trials) {
            stats_.schedule_limit = true;
            return;
        }
        if (expired()) {
            stats_.schedule_deadline = true;
            return;
        }
        ++stats_.schedule_trials;
        Assessment trial = pricing_.evaluate(order, mask);
        if (improves(trial, incumbent)) {
            incumbent = std::move(trial);
            incumbent.rescheduled = true;
        }
    } while (advance(mask, sites));
}
} // namespace proofline::transformation::equality::detail
