#include "proofline/kernels/attention_search.hpp"
#include "proofline/kernels/codegen.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using Layouts = std::vector<std::tuple<AttentionCount, double, double, bool>>;

std::vector<AttentionLayout>
lower(const Layouts& layouts) {
    std::vector<AttentionLayout> result;
    result.reserve(layouts.size());
    for (const auto& [columns, key, value, aligned] : layouts)
        result.push_back({columns, key, value, aligned});
    return result;
}

py::list
present(const std::vector<AttentionShape>& shapes) {
    py::list result;
    for (const AttentionShape& s : shapes)
        result.append(py::make_tuple(s.rows, s.columns, s.split, s.packed));
    return result;
}

py::dict
allocation(const AttentionAllocation& a) {
    using namespace pybind11::literals;
    return py::dict(
        "index"_a = a.population,
        "num_warps"_a = a.warps,
        "num_stages"_a = a.stages,
        "est_regs_per_thread"_a = a.registers,
        "smem_bytes"_a = a.smem_bytes,
        "occupancy_pct"_a = a.occupancy_pct,
        "active_ctas_per_sm"_a = a.resident,
        "next_reg_cliff_down"_a = a.cliff,
        "occupancy_limiter"_a = a.limiter
    );
}

py::tuple
present(const AttentionPlan& plan) {
    py::list choices, rejected;
    for (const AttentionChoice& c : plan.choices) {
        py::dict row = allocation(c.allocation);
        row["paired"] = c.timing.paired;
        row["sfu_mma_overlap_modeled"] = c.timing.overlap;
        row["tensor"] = c.timing.tensor_seconds;
        row["scalar"] = c.timing.scalar_seconds;
        row["traffic"] = c.timing.traffic_bytes;
        row["workspace"] = c.timing.workspace_bytes;
        row["seconds"] = c.timing.seconds;
        row["binding"] = c.timing.binding;
        choices.append(row);
    }
    for (const AttentionRejection& r : plan.examples)
        rejected.append(
            py::make_tuple(static_cast<std::size_t>(r.limit), allocation(r.allocation))
        );
    using namespace pybind11::literals;
    py::list windows;
    for (const AttentionWindow& window : plan.domain.windows) {
        py::list warps, registers;
        for (const AttentionTeam& team : window.teams) {
            warps.append(team.warps);
            registers.append(team.registers);
        }
        windows.append(
            py::dict(
                "Br"_a = window.rows,
                "Bc"_a = window.columns,
                "gqa_packed_heads"_a = window.packed,
                "fixed_shared_bytes"_a = window.fixed_shared_bytes,
                "stage_bytes"_a = window.stage_bytes,
                "storage_stages"_a = window.storage_stages,
                "warps"_a = warps,
                "registers"_a = registers,
                "max_split_kv"_a = window.max_split_kv,
                "max_stages"_a = window.max_stages,
                "launches"_a = window.launches
            )
        );
    }
    const py::dict domain(
        "warps"_a = plan.domain.warps,
        "max_stages"_a = plan.domain.max_stages,
        "shared_bytes_per_cta"_a = plan.domain.capacity.shared_bytes,
        "max_warps_per_cta"_a = plan.domain.capacity.warps,
        "occupancy_supported"_a = plan.domain.capacity.supported,
        "windows"_a = windows
    );
    return py::make_tuple(plan.attempted, plan.feasible, plan.rejected, rejected, choices, domain);
}
} // namespace

void
bind_attention_search(py::module_& module) {
    using namespace proofline::kernels;
    using Axis = std::vector<AttentionCount>;
    module.def("emitted_element_bytes", &emitted_element_bytes);
    module.def(
        "shapes",
        [](const std::vector<std::pair<AttentionCount, double>>& rows,
           const Axis& columns,
           const Axis& splits,
           double queries,
           double keys,
           double group_heads,
           double batch_kv_heads,
           double maximum_base_ctas,
           double oversize_floor,
           double oversize_multiple,
           bool decode) {
            AttentionGrid grid{
                {},
                columns,
                splits,
                queries,
                keys,
                group_heads,
                batch_kv_heads,
                maximum_base_ctas,
                oversize_floor,
                oversize_multiple,
                decode
            };
            for (const auto& [height, blocks] : rows)
                grid.rows.push_back({height, blocks});
            return present(attention_shapes(grid));
        }
    );
    py::class_<AttentionTasks>(module, "Tasks")
        .def(py::init<double, double, double, double, double, double>());
    py::class_<AttentionTile>(module, "Tile")
        .def(
            py::init<
                AttentionCount,
                AttentionCount,
                AttentionCount,
                AttentionCount,
                double,
                double,
                bool
            >()
        );
    py::class_<AttentionPopulation>(module, "Population")
        .def(
            py::init<
                AttentionTile,
                AttentionTasks,
                std::optional<AttentionTasks>,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >()
        );
    py::class_<AttentionSearch>(module, "Search")
        .def(
            py::init([](const nongemm::Machine& machine,
                        const occupancy::Limits& limits,
                        py::object policy,
                        py::object launch,
                        py::object work,
                        std::optional<double> max_workspace_bytes) {
                const bool paged = work.attr("paged").cast<bool>();
                std::optional<AttentionOperands> triton;
                const py::object physical = launch.attr("triton");
                if (!physical.is_none()) {
                    const auto [width, bytes] = physical.cast<std::pair<double, double>>();
                    triton = AttentionOperands{width, width, bytes, bytes};
                }
                const AttentionDomain domain{
                    launch.attr("warps").cast<Axis>(),
                    launch.attr("stages").cast<Axis>(),
                    policy.attr("register_reserve").cast<double>(),
                    launch.attr("barrier").cast<double>(),
                    policy.attr("overlap_min_warps").cast<AttentionCount>(),
                    policy.attr("overlap_min_tiles").cast<AttentionCount>(),
                    policy.attr("exposed_fraction").cast<double>(),
                    policy.attr("kv_cache_fraction").cast<double>(),
                    policy.attr("kv_reload_fraction").cast<double>(),
                    policy.attr("query_cache_fraction").cast<double>(),
                    paged ? policy.attr("aligned_page_factor").cast<double>() : 1.,
                    paged ? policy.attr("unaligned_page_factor").cast<double>() : 1.,
                    launch.attr("atom_k").cast<occupancy::Count>(),
                    launch.attr("async_copy").cast<bool>(),
                    launch.attr("derived_geometry").cast<bool>()
                };
                return AttentionSearch{
                    machine,
                    limits,
                    domain,
                    launch.attr("l2_bytes").cast<double>(),
                    launch.attr("register_cap").cast<double>(),
                    launch.attr("overlap").cast<bool>(),
                    work.attr("latent").cast<bool>(),
                    work.attr("query_width").cast<double>(),
                    work.attr("value_width").cast<double>(),
                    work.attr("query_bytes").cast<double>(),
                    work.attr("kv_bytes").cast<double>(),
                    work.attr("mma_work").cast<double>(),
                    work.attr("useful_pairs").cast<double>(),
                    work.attr("compulsory_kv").cast<double>(),
                    work.attr("output_bytes").cast<double>(),
                    work.attr("floor").cast<double>(),
                    triton,
                    launch.attr("workspace_bytes").cast<double>(),
                    max_workspace_bytes,
                };
            }),
            py::arg("machine"),
            py::arg("limits"),
            py::arg("policy"),
            py::arg("launch"),
            py::arg("work"),
            py::pos_only(),
            py::arg("max_workspace_bytes") = py::none()
        )
        .def(
            "axes",
            [](const AttentionSearch& request,
               py::object batch,
               const Axis& rows,
               const Axis& columns) {
                const AttentionAxes axes = attention_axes(
                    request,
                    batch.attr("queries").cast<double>(),
                    batch.attr("keys").cast<double>(),
                    batch.attr("group_heads").cast<double>(),
                    batch.attr("decode").cast<bool>(),
                    rows,
                    columns
                );
                return py::make_tuple(axes.rows, axes.columns, axes.minimum_unpadded_shared_bytes);
            }
        )
        .def(
            "shapes",
            [](const AttentionSearch& request,
               py::object batch,
               const std::vector<std::pair<AttentionCount, double>>& rows,
               const Axis& splits,
               const Layouts& layouts,
               py::object policy) {
                AttentionGrid grid{
                    {},
                    {},
                    splits,
                    batch.attr("queries").cast<double>(),
                    batch.attr("keys").cast<double>(),
                    batch.attr("group_heads").cast<double>(),
                    batch.attr("batch_kv_heads").cast<double>(),
                    policy.attr("max_split_waves").cast<double>() * request.machine.processors,
                    policy.attr("oversize_floor").cast<double>(),
                    policy.attr("oversize_multiple").cast<double>(),
                    batch.attr("decode").cast<bool>(),
                    batch.attr("causal").cast<bool>()
                };
                for (const auto& [height, blocks] : rows) {
                    // The clipped tail survives even when Q exceeds 64 bits.
                    const auto tail =
                        batch.attr("queries").attr("__mod__")(height).cast<AttentionCount>();
                    grid.rows.push_back(
                        {height, blocks, (blocks - 1.) * height + (tail ? tail : height)}
                    );
                }
                const std::vector<AttentionLayout> native_layouts = lower(layouts);
                for (const AttentionLayout& layout : native_layouts)
                    grid.columns.push_back(layout.columns);
                return present(attention_shapes(request, grid, native_layouts));
            }
        )
        .def(
            "schedule",
            [](const AttentionSearch& request,
               py::object batch,
               const Axis& rows,
               const Axis& splits,
               const Layouts& layouts,
               py::object policy,
               std::size_t top_k) -> py::object {
                const AttentionExtent extent{
                    batch.attr("queries").cast<AttentionCount>(),
                    batch.attr("keys").cast<AttentionCount>(),
                    batch.attr("width").cast<AttentionCount>(),
                    batch.attr("batch_kv_heads").cast<AttentionCount>(),
                    batch.attr("group_heads").cast<AttentionCount>(),
                    batch.attr("processors").cast<AttentionCount>(),
                    batch.attr("causal").cast<bool>(),
                    batch.attr("decode").cast<bool>()
                };
                AttentionGeometry geometry{
                    extent,
                    rows,
                    splits,
                    lower(layouts),
                    policy.attr("max_split_waves").cast<double>() * extent.processors,
                    policy.attr("oversize_floor").cast<double>(),
                    policy.attr("oversize_multiple").cast<double>()
                };
                std::optional<AttentionSchedule> result;
                {
                    py::gil_scoped_release release;
                    result = schedule_attention(request, geometry, top_k);
                }
                if (!result)
                    return py::none();
                return py::make_tuple(present(result->shapes), present(result->plan));
            }
        )
        .def(
            "search",
            [](const AttentionSearch& request,
               const std::vector<AttentionPopulation>& populations,
               std::size_t top_k) {
                AttentionPlan plan;
                {
                    py::gil_scoped_release release;
                    plan = search_attention(request, populations, top_k);
                }
                return present(plan);
            }
        );
}
} // namespace proofline::bindings
