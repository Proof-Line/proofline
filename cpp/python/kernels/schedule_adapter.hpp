#pragma once
#include <proofline/schedule.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings::schedule_adapter {
namespace py = pybind11;
using schedule::Count;
using schedule::Machine;

template <class T>
T
field(py::handle source, const char* name) {
    return source.attr(name).cast<T>();
}

inline Machine
machine(py::handle m) {
    return {
        field<occupancy::Limits>(m, "limits"),
        field<Count>(m, "sms"),
        field<double>(m, "bandwidth"),
        field<double>(m, "dram_latency"),
        field<double>(m, "alu_rate"),
        field<double>(m, "launch")
    };
}

template <typename T>
std::vector<T>
spatial_axis(py::handle policy, const char* name) {
    const py::object values = policy.attr(name);
    if (py::isinstance<py::str>(values) && values.cast<std::string>() == "derive")
        return {};
    return values.cast<std::vector<T>>();
}

inline py::dict
spatial_coverage(const schedule::SpatialCoverage& c) {
    using namespace py::literals;
    return py::dict(
        "axes"_a = py::dict(
            "tiles"_a = c.derive_tiles ? "derive" : "restricted",
            "channels"_a = c.derive_channels ? "derive" : "restricted",
            "warps"_a = c.derive_warps ? "derive" : "restricted"
        ),
        "shared_bytes_per_cta"_a = c.shared_bytes,
        "warp_rule"_a = c.binary_warps ? "power_of_two" : "integer",
        "physical_warp_limit"_a = c.warp_limit,
        "planes_measured"_a = c.planes,
        "fitting_planes"_a = c.fitting_planes,
        "max_channels"_a = c.max_channels,
        "max_warps"_a = c.max_warps,
        "n_feasible"_a = c.feasible,
        "priced"_a = c.scored,
        "n_scored"_a = c.scored
    );
}

// Keep Python allocation proportional to the report. Point and diagnostic
// indices refer to this compact list, never to the full plane envelope.
inline py::list
spatial_shapes(std::span<const schedule::Extent> extents, schedule::Frontier& result) {
    py::list shapes;
    std::map<std::size_t, std::size_t> slots;
    const auto restore = [&](schedule::SpatialTile& tile) {
        const auto [it, fresh] = slots.try_emplace(tile.extent, slots.size());
        if (fresh) {
            const schedule::Extent& e = extents[tile.extent];
            shapes.append(
                py::make_tuple(e.h, e.w, e.required_h, e.required_w, e.registers, e.halo, e.work)
            );
        }
        tile.extent = it->second;
    };
    for (auto& point : result.points)
        restore(point.tile);
    for (auto& tile : result.rejected)
        restore(tile);
    return shapes;
}

inline py::tuple
frontier(const schedule::Frontier& result) {
    py::list points, rejected;
    for (const auto& r : result.points) {
        points.append(
            py::make_tuple(
                r.tile.extent,
                r.tile.channels,
                r.tile.warps,
                r.tile.smem_bytes,
                r.registers,
                r.resident,
                r.ctas,
                r.occupancy,
                r.wave_efficiency,
                r.hiding_ratio,
                r.latency_us
            )
        );
    }
    for (const auto& t : result.rejected) {
        rejected.append(py::make_tuple(t.extent, t.channels, t.warps, t.smem_bytes));
    }
    return py::make_tuple(points, rejected);
}
} // namespace proofline::bindings::schedule_adapter
