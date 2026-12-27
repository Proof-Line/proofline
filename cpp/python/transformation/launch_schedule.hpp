#pragma once

#include "proofline/transformation/launch_fit.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {

inline pybind11::dict
launch_schedule(
    const transformation::LaunchSpace& domain,
    const kernels::MatrixSchedule& schedule,
    std::span<const kernels::LaunchBucket> buckets = {}
) {
    namespace py = pybind11;
    using namespace py::literals;
    py::dict out;
    if (!domain.scope.empty()) {
        py::dict facts(
            "candidates"_a = domain.candidates,
            "max_shared_bytes"_a = domain.max_shared_bytes,
            "max_warps"_a = domain.max_warps,
            "scope"_a = domain.scope
        );
        if (domain.max_registers_per_thread)
            facts["max_registers_per_thread"] = domain.max_registers_per_thread;
        if (!domain.register_limits_by_warps.empty()) {
            py::dict grants;
            for (const auto& [warps, cap] : domain.register_limits_by_warps)
                grants[py::str(std::to_string(warps))] = cap;
            facts["register_limits_by_warps"] = std::move(grants);
        }
        out["domain"] = std::move(facts);
    }
    if (buckets.empty())
        buckets = schedule.buckets;
    py::list launches;
    for (const auto& [limit, block, warps] : buckets)
        launches.append(py::dict("limit"_a = limit, "block"_a = block, "warps"_a = warps));
    out["buckets"] = std::move(launches);
    if (schedule.columns)
        out["columns"] = schedule.columns;
    if (schedule.depth)
        out["depth"] = schedule.depth;
    if (schedule.stages)
        out["stages"] = schedule.stages;
    return out;
}

} // namespace proofline::bindings
