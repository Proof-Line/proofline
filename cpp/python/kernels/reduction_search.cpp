#include "proofline/kernels/reduction_search.hpp"
#include "proofline/kernels/codegen.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;

template <typename Count>
std::vector<Count>
axis(py::handle value) {
    if (py::isinstance<py::str>(value) && value.cast<std::string>() == "derive")
        return {};
    return value.cast<std::vector<Count>>();
}

RowPattern
pattern(const std::string& value) {
    if (value == "normalized")
        return RowPattern::normalized;
    if (value == "centered")
        return RowPattern::centered;
    if (value == "paired_residual")
        return RowPattern::paired_residual;
    if (value == "exponential")
        return RowPattern::exponential;
    if (value == "scalar_loss")
        return RowPattern::scalar_loss;
    throw py::value_error("unknown reduction pattern: " + value);
}

ReductionRequest
request(
    const nongemm::Machine& machine,
    const occupancy::Limits& limits,
    py::handle operation,
    py::handle policy,
    double element_bytes,
    double l2_bytes,
    occupancy::Count register_limit,
    std::size_t top_k,
    const std::string& lowering,
    const std::string& dtype,
    double workspace_capacity_bytes,
    const std::array<nongemm::Count, 5>& coordinates,
    std::optional<double> max_workspace_bytes
) {
    using Count = nongemm::Count;
    using Size = occupancy::Count;
    if (lowering != "any" && lowering != "streaming" && lowering != "triton")
        throw py::value_error("unknown reduction lowering: " + lowering);
    return {
        element_bytes,
        machine,
        limits,
        l2_bytes,
        register_limit,
        top_k,
        {pattern(operation.attr("pattern").cast<std::string>()),
         operation.attr("alu_per_element").cast<double>(),
         operation.attr("parameter_vectors").cast<double>(),
         operation.attr("saved_vectors").cast<double>()},
        {axis<Size>(policy.attr("threads")),
         policy.attr("split_min_width").cast<Count>(),
         axis<Count>(policy.attr("splits")),
         policy.attr("register_reserve").cast<Size>(),
         policy.attr("shared_reserve").cast<Size>(),
         policy.attr("online_reserve").cast<Size>(),
         policy.attr("looped_reserve").cast<Size>(),
         policy.attr("split_reserve").cast<Size>(),
         policy.attr("fast_vector_bytes").cast<Count>(),
         policy.attr("narrow_bandwidth_fraction").cast<double>(),
         policy.attr("bandwidth_floor_fraction").cast<double>(),
         policy.attr("cache_fraction").cast<double>(),
         policy.attr("cache_traffic_fraction").cast<double>(),
         py::getattr(policy, "scratch_floor_bytes", py::int_(0)).cast<Count>()},
        lowering == "streaming" ? RowLowering::streaming
        : lowering == "triton"  ? RowLowering::triton
                                : RowLowering::any,
        emitted_element_bytes(dtype),
        workspace_capacity_bytes,
        {coordinates[0], coordinates[1], coordinates[2], coordinates[3], coordinates[4]},
        max_workspace_bytes
    };
}
} // namespace

void
bind_reduction_search(py::module_& m) {
    using namespace proofline::kernels;
    using Row = ReductionSchedule;
    using Plan = ReductionPlan;
    py::class_<Row>(m, "Schedule")
        .def_property_readonly(
            "strategy",
            [](const Row& x) { return static_cast<int>(x.strategy); }
        )
        .def_readonly("threads", &Row::threads)
        .def_readonly("split", &Row::split)
        .def_readonly("chunk", &Row::chunk)
        .def_readonly("vector", &Row::vector_elements)
        .def_property_readonly("iteration_elements", &Row::iteration_elements)
        .def_property_readonly("merge_iteration_elements", &Row::merge_iteration_elements)
        .def_readonly("shared_bytes", &Row::shared_bytes)
        .def_readonly("registers", &Row::registers)
        .def_readonly("register_grant", &Row::register_grant)
        .def_readonly("reread", &Row::reread)
        .def_readonly("cache_hit", &Row::cache_hit)
        .def_property_readonly("ctas", [](const Row& x) { return x.occupancy.resident_ctas; })
        .def_property_readonly("occupancy", [](const Row& x) { return x.occupancy.occupancy_pct; })
        .def_property_readonly("cliff", [](const Row& x) { return x.occupancy.next_reg_cliff; })
        .def_property_readonly("seconds", [](const Row& x) { return x.cost.seconds; })
        .def_property_readonly("binding", [](const Row& x) { return x.cost.binding; })
        .def("limiter", [](const Row& x, const occupancy::Limits& limits) {
            return occupancy::primary_limiter(limits, x.occupancy);
        });
    py::class_<Plan>(m, "Plan")
        .def_property_readonly(
            "domain",
            [](const Plan& p) {
                const ReductionDomain& d = p.domain;
                py::dict result;
                result["threads"] = d.threads;
                result["splits"] = d.splits;
                result["shared_bytes_per_cta"] = d.capacity.shared_bytes;
                result["max_warps_per_cta"] = d.capacity.warps;
                return result;
            }
        )
        .def_readonly("ranked", &Plan::ranked)
        .def_readonly("winners", &Plan::winners)
        .def_readonly("vector", &Plan::vector_elements)
        .def_readonly("attempted", &Plan::attempted)
        .def_readonly("feasible", &Plan::feasible)
        .def_readonly("rejections", &Plan::rejections)
        .def_readonly("traffic", &Plan::traffic)
        .def_readonly("avoided_bytes", &Plan::avoided_bytes)
        .def_readonly("alu", &Plan::alu)
        .def_readonly("first_scalar", &Plan::first_scalar)
        .def_readonly("second_scalar", &Plan::second_scalar)
        .def_readonly("floor_seconds", &Plan::floor_seconds)
        .def_readonly("mandatory_reread_bytes", &Plan::mandatory_reread_bytes)
        .def_property_readonly("capacity", [](const Plan& p) {
            return std::pair{p.capacity.register_elements, p.capacity.shared_elements};
        });
    m.def(
        "row_reduction_multipass_io",
        &row_reduction_multipass_io,
        py::arg("rows"),
        py::arg("width"),
        py::arg("elem_bytes"),
        py::arg("fast_mem_bytes"),
        py::arg("barriers") = 1.0,
        py::arg("scalar_out") = false,
        py::arg("scalar_out_bytes") = 4.0,
        "Machine-checked multi-pass row-reduction I/O lower bound."
    );
    py::class_<ReductionRequest>(m, "Request")
        .def(
            py::init(&request),
            py::arg("machine"),
            py::arg("limits"),
            py::arg("operation"),
            py::arg("policy"),
            py::arg("element_bytes"),
            py::arg("l2_bytes"),
            py::arg("register_limit"),
            py::arg("top_k"),
            py::arg("lowering") = "any",
            py::arg("dtype") = "",
            py::arg("workspace_capacity_bytes") = 0.,
            py::arg("coordinates") = std::array<nongemm::Count, 5>{},
            py::arg("max_workspace_bytes") = py::none()
        )
        .def_property_readonly("operand_bytes", &ReductionRequest::operand_bytes)
        .def_property_readonly("partial_words", &ReductionRequest::partial_words)
        .def("workspace_split_limit", &ReductionRequest::workspace_split_limit)
        .def("partitions", &reduction_partitions, py::call_guard<py::gil_scoped_release>())
        .def(
            "search",
            [](const ReductionRequest& r, nongemm::Count rows, nongemm::Count width) {
                py::gil_scoped_release release;
                return schedule_reduction(r, rows, width);
            }
        )
        .def(
            "projected",
            [](const ReductionRequest& r,
               double rows,
               double width,
               double elements,
               nongemm::Count vector,
               const std::vector<std::tuple<
                   nongemm::Count,
                   std::optional<nongemm::Count>,
                   nongemm::Count,
                   nongemm::WaveShape,
                   double
               >>& shards) {
                py::gil_scoped_release release;
                ReductionGrid grid{rows, width, elements, vector, {}};
                for (const auto& [split, chunk, v, geometry, parallel] : shards)
                    grid.shards.push_back({split, chunk, v, geometry, parallel});
                return schedule_reduction(r, grid);
            }
        );
}
} // namespace proofline::bindings
