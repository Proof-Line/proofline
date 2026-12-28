#pragma once

#include <proofline/transformation/equality.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

inline transformation::equality::TensorExpression
lower_expression(py::sequence terms, py::sequence metadata, transformation::equality::Id root) {
    using namespace transformation::equality;
    if (terms.size() != metadata.size())
        throw std::invalid_argument("Expected one shape per tensor");
    TensorExpression expression{{}, root};
    expression.values.reserve(terms.size());
    for (Id i = 0; i < terms.size(); ++i) {
        const py::object node = terms[i];
        const py::object meta = metadata[i];
        Term term{
            node.attr("op").cast<std::string>(),
            node.attr("children").cast<std::vector<Id>>()
        };
        for (const py::handle item : node.attr("attrs")) {
            const auto pair = py::cast<py::tuple>(item);
            const std::string name = pair[0].cast<std::string>();
            if (name == "alg_tag")
                term.algorithm = pair[1].cast<std::string>();
            else if (name == "name")
                term.symbol = pair[1].cast<std::string>();
            else
                term.attributes.emplace(name, pair[1].cast<double>());
        }
        expression.values.push_back(
            {std::move(term), meta.attr("shape").cast<Shape>(), meta.attr("is_const").cast<bool>()}
        );
    }
    return expression;
}
} // namespace proofline::bindings
