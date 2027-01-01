#pragma once

#include "proofline/foundation/compensated_sum.hpp"

#include <algorithm>

namespace proofline::roofline {

enum class Resource { Compute, Memory, Serial };

// Bound times are in seconds. Callers validate rates once before traversing a graph.
struct Bound {
    double compute;
    double memory;
    double serial;
    double seconds;

    // Pick just one charge on ties, as in hardware::binding.
    [[nodiscard]] constexpr Resource
    binding() const noexcept {
        if (seconds == compute)
            return Resource::Compute;
        return seconds == memory ? Resource::Memory : Resource::Serial;
    }
};

[[nodiscard]] constexpr Bound
evaluate(
    double work,
    double traffic,
    double steps,
    double throughput,
    double bandwidth,
    double step_seconds
) noexcept {
    const double compute = work / throughput;
    const double memory = traffic / bandwidth;
    const double serial = steps * step_seconds;
    return {compute, memory, serial, std::max({compute, memory, serial})};
}

// Sum of per-step maxima on one fixed machine, not a maximum of totals.
// Collect only the demand that binds each step. Dividing once per resource
// keeps an identical byte count at the same price however it is partitioned.
class SerialDemand {
    foundation::CompensatedSum compute_work, memory_bytes, serial_steps;

public:
    void
    add(const Bound& bound, double work, double traffic, double steps) noexcept {
        switch (bound.binding()) {
        case Resource::Compute:
            compute_work.add(work);
            break;
        case Resource::Memory:
            memory_bytes.add(traffic);
            break;
        case Resource::Serial:
            serial_steps.add(steps);
            break;
        }
    }

    void
    add(const SerialDemand& other) noexcept {
        compute_work.add(other.compute_work);
        memory_bytes.add(other.memory_bytes);
        serial_steps.add(other.serial_steps);
    }

    [[nodiscard]] double
    microseconds(double throughput, double bandwidth, double step_seconds) const noexcept {
        foundation::CompensatedSum us;
        us.add(compute_work.value() / throughput * 1e6);
        us.add(memory_bytes.value() / bandwidth * 1e6);
        us.add(serial_steps.value() * (step_seconds * 1e6));
        return us.value();
    }
};

} // namespace proofline::roofline
