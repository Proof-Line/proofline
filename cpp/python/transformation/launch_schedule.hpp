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
    if (!domain.rows.empty()) {
        py::list rows;
        for (const auto& row : domain.rows) {
            const auto& demand = row.resources;
            py::dict details(
                "width"_a = row.width,
                "block"_a = row.block,
                "warps"_a = row.warps,
                "chunks"_a = demand.chunks,
                "streaming"_a = demand.streaming,
                "input_passes"_a = demand.input_passes,
                "shared_bytes"_a = demand.shared_bytes,
                "estimated_registers_per_thread"_a = row.estimated_registers_per_thread,
                "register_grant"_a = row.register_grant,
                "registers_for_residency"_a = row.registers_for_residency
            );
            details["resident_ctas"] = row.resident_ctas ? py::cast(row.resident_ctas) : py::none();
            if (row.row_count) {
                details["row_count"] = row.row_count;
                details["requested_bytes"] = row.requested_bytes;
            }
            if (domain.rows.size() == 1)
                out["row"] = std::move(details);
            else
                rows.append(std::move(details));
        }
        if (!rows.empty())
            out["rows"] = std::move(rows);
    }
    if (schedule.columns)
        out["columns"] = schedule.columns;
    if (schedule.depth)
        out["depth"] = schedule.depth;
    if (schedule.stages)
        out["stages"] = schedule.stages;
    return out;
}

} // namespace proofline::bindings
