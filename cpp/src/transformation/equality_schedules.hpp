#pragma once

#include "equality_pricing.hpp"

#include <chrono>

namespace proofline::transformation::equality::detail {

// Share one physical search budget and deadline across complete root DAGs.
// Subexpression prices cannot decide the fanout at the enclosing root.
class ScheduleSearch {
public:
    ScheduleSearch(DagPricing& pricing, const JointLimits& limits, JointStats& stats)
        : pricing_(pricing),
          limits_(limits),
          stats_(stats) {}

    [[nodiscard]] bool expired() const;
    void start(const Assignment& local, Assessment& incumbent);
    void refine(const Assignment& order, Assessment& incumbent);

private:
    using Clock = std::chrono::steady_clock;
    DagPricing& pricing_;
    const JointLimits& limits_;
    JointStats& stats_;
    Clock::time_point start_{Clock::now()};
    Assignment local_;
};

} // namespace proofline::transformation::equality::detail
