#include "tensor_expression.hpp"

#include <proofline/application/semantic_graph.hpp>
#include <proofline/transformation/semantic_search.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_semantic_search(py::module_& m) {
    using namespace transformation::semantic_search;
    namespace eq = transformation::equality;
    py::class_<Contraction>(m, "Contraction")
        .def_readonly("equation", &Contraction::equation)
        .def_readonly("dimensions", &Contraction::dimensions)
        .def_readonly("operands", &Contraction::operands)
        .def_readonly("bias_epilogue", &Contraction::bias_epilogue);
    py::class_<Projection>(m, "Projection")
        .def(py::init([](py::sequence terms, py::sequence metadata, eq::Id root) {
            Projection result;
            result.expression = lower_expression(terms, metadata, root);
            for (const eq::Value& v : result.expression.values)
                if (!v.term.symbol.empty())
                    result.labels.emplace(v.term.symbol, v.term.symbol);
            return result;
        }))
        .def_readonly("sites", &Projection::sites)
        .def_readonly("boundaries", &Projection::boundaries)
        .def_readonly("labels", &Projection::labels)
        .def_property_readonly("root", [](const Projection& p) { return p.expression.root; })
        .def_property_readonly(
            "terms",
            [](const Projection& projection) {
                py::list terms;
                for (const eq::Value& v : projection.expression.values)
                    terms.append(
                        py::make_tuple(
                            v.term.op,
                            py::tuple(py::cast(v.term.inputs)),
                            v.term.symbol,
                            py::tuple(py::cast(v.shape)),
                            v.constant
                        )
                    );
                return terms;
            }
        )
        .def("contract", &contract)
        .def(
            "discover",
            [](const Projection& projection,
               const eq::SearchPolicy& policy,
               const eq::ErrorBudget& budget,
               bool precompute,
               std::size_t max_nodes,
               double throughput,
               double bandwidth,
               double element_bytes,
               const kernels::LaunchTarget& target,
               const kernels::LaunchPolicy& launch,
               std::optional<double> weight_bytes) {
                py::gil_scoped_release release;
                return eq::discover(
                    projection.expression,
                    policy,
                    {throughput, bandwidth, element_bytes, target, launch},
                    budget,
                    precompute,
                    max_nodes,
                    weight_bytes.value_or(element_bytes)
                );
            },
            py::arg("policy"),
            py::arg("budget"),
            py::arg("precompute"),
            py::arg("max_nodes"),
            py::arg("throughput"),
            py::arg("bandwidth"),
            py::arg("element_bytes"),
            py::arg("target"),
            py::arg("launch"),
            py::arg("weight_bytes") = py::none(),
            py::pos_only()
        );
    py::class_<Space>(m, "Space")
        .def(
            py::init([](const application::semantic_graph::Program& program,
                        const performance::Dimensions& dimensions) {
                py::gil_scoped_release release;
                return Space(program.evaluate(dimensions));
            })
        )
        .def("candidates", &Space::candidates)
        .def("project", &Space::project);
}
} // namespace proofline::bindings
