#include "proofline/application/semantic_cost.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_semantic_cost(py::module_& module) {
    using namespace application::semantic_cost;
    using resources::ConstraintIR;
    py::class_<Workload>(module, "Workload")
        .def(py::init<Count, Count, Count, std::optional<Count>>());
    py::class_<Projection>(module, "Projection")
        .def(
            py::init<const application::semantic_graph::Program&, Workload>(),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            py::init<const application::serving::Model&, Workload>(),
            py::call_guard<py::gil_scoped_release>()
        )
        .def_property_readonly("name", [](const Projection& p) { return p.fragment().name; })
        .def_property_readonly("origins", &Projection::origins)
        .def_property_readonly(
            "resources",
            [](const Projection& p) { return p.fragment().resources; }
        )
        .def_property_readonly("stages", [](const Projection& p) { return p.fragment().stages; })
        .def_property_readonly("metrics", [](const Projection& p) { return p.fragment().metrics; })
        .def_property_readonly(
            "constraints",
            [](const Projection& p) { return p.fragment().constraints; }
        )
        .def(
            "fields",
            [](const Projection& projection,
               const ConstraintIR& ir,
               Count count,
               double price,
               planning::deployment::Encoding encoding,
               inference::Coefficients costs,
               inference::Routing routing) {
                return projection.fields({ir, count, price}, std::move(encoding), costs, routing);
            },
            py::call_guard<py::gil_scoped_release>()
        );
    module.def(
        "machine_fields",
        [](const ConstraintIR& ir, Count count, double price, const std::string& format) {
            return machine_fields({ir, count, price}, format);
        }
    );
}
} // namespace proofline::bindings
