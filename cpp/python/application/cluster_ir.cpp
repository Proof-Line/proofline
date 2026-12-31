#include "proofline/application/cluster_ir.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_cluster_ir(py::module_& module) {
    using namespace application::cluster;
    py::class_<Projection>(module, "Projection")
        .def_readonly("model", &Projection::model)
        .def_readonly("device", &Projection::device)
        .def_readonly("backbone_bytes", &Projection::backbone_bytes)
        .def_readonly("expert_bytes", &Projection::expert_bytes)
        .def_readonly("resident_extra_bytes", &Projection::resident_extra_bytes)
        .def_property_readonly("vocabulary_delta", &Projection::vocabulary_delta)
        .def_readonly("kv_per_token", &Projection::kv_per_token)
        .def_readonly("constraint_revision", &Projection::constraint_revision)
        .def_property_readonly(
            "total_params",
            [](const Projection& p) { return p.model.total_params; }
        )
        .def_property_readonly("usable_bytes", [](const Projection& p) {
            return p.device.vram_bytes;
        });
    module.def(
        "project",
        &project,
        py::arg("model"),
        py::arg("target"),
        py::arg("encoding"),
        py::arg("reserve_gib") = 0.,
        py::arg("min_host_gbs") = 0.
    );
}
} // namespace proofline::bindings
