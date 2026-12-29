#include "proofline/pareto.hpp"
#include <algorithm>
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>

namespace proofline::bindings {
namespace py = pybind11;

namespace {

struct Matrix {
    std::vector<double> data;
    std::size_t width = 0;
};

Matrix
unpack(const py::sequence& rows, std::size_t tolerance_size) {
    Matrix matrix;
    // Take one contiguous snapshot before releasing the GIL, including for
    // mutable exporters. NumPy itself is not a dependency.
    if (py::isinstance<py::buffer>(rows)) {
        const py::buffer_info info = py::reinterpret_borrow<py::buffer>(rows).request();
        if (info.ndim != 2)
            throw py::value_error("Pareto rows must be two-dimensional");
        if (info.item_type_is_equivalent_to<double>()
            && info.strides[1] == info.itemsize
            && info.strides[0] == info.itemsize * info.shape[1]) {
            matrix.width = static_cast<std::size_t>(info.shape[1]);
            matrix.data.resize(static_cast<std::size_t>(info.size));
            if (!matrix.data.empty())
                std::memcpy(matrix.data.data(), info.ptr, matrix.data.size() * sizeof(double));
            return matrix;
        }
    }
    const std::size_t count = rows.size();
    if (count == 0) {
        matrix.width = std::max<std::size_t>(1, tolerance_size);
        return matrix;
    }
    for (const py::handle row : rows) {
        if (!py::isinstance<py::sequence>(row) || py::isinstance<py::str>(row))
            throw py::value_error("Pareto rows must be numeric sequences");
        const py::sequence values = py::reinterpret_borrow<py::sequence>(row);
        if (values.empty())
            throw py::value_error("Pareto rows must have positive width");
        if (matrix.width == 0) {
            matrix.width = values.size();
            matrix.data.reserve(count * matrix.width);
        }
        if (matrix.width != values.size())
            throw py::value_error("Pareto rows must have the same number of columns");
        for (const py::handle item : values) {
            try {
                matrix.data.push_back(py::cast<double>(item));
            } catch (const py::cast_error&) {
                throw py::type_error(
                    "Expected number in Pareto row "
                    + std::to_string(matrix.data.size() / matrix.width)
                    + ", column "
                    + std::to_string(matrix.data.size() % matrix.width)
                );
            }
        }
    }
    return matrix;
}

} // namespace

void
bind_pareto(py::module_& m) {
    m.def(
        "frontier",
        [](const py::sequence& rows, const std::vector<double>& tolerance) {
            const Matrix matrix = unpack(rows, tolerance.size());
            py::gil_scoped_release release;
            return pareto::frontier(matrix.data, matrix.width, tolerance);
        },
        py::arg("rows"),
        py::arg("tolerance") = py::tuple(),
        "Indices of undominated rows in input order. Minimize each column with optional absolute "
        "tolerances."
    );

    py::class_<pareto::Interval>(m, "Interval")
        .def(py::init<double, double>(), py::arg("lower"), py::arg("upper"))
        .def_readonly("lower", &pareto::Interval::lower)
        .def_readonly("upper", &pareto::Interval::upper)
        .def("valid", &pareto::Interval::valid);

    const auto extract_tier = [](py::handle h) -> int {
        if (py::hasattr(h, "value"))
            return py::cast<int>(h.attr("value"));
        return py::cast<int>(h);
    };

    py::class_<pareto::IntervalBox>(m, "IntervalBox")
        .def(
            py::init([extract_tier](py::handle tier, const py::sequence& objectives) {
                const int box_tier = extract_tier(tier);
                std::vector<pareto::Interval> out;
                out.reserve(objectives.size());
                for (const py::handle item : objectives) {
                    if (py::isinstance<pareto::Interval>(item)) {
                        out.push_back(py::cast<pareto::Interval>(item));
                    } else if (py::hasattr(item, "lower") && py::hasattr(item, "upper")) {
                        if (py::hasattr(item, "tier") && extract_tier(item.attr("tier")) != box_tier)
                            throw py::value_error("Objective interval tier does not match IntervalBox tier");
                        out.push_back(pareto::Interval{
                            py::cast<double>(py::float_(item.attr("lower"))),
                            py::cast<double>(py::float_(item.attr("upper")))
                        });
                    } else if (py::isinstance<py::sequence>(item) && py::len(item) == 2) {
                        const py::sequence pair = py::reinterpret_borrow<py::sequence>(item);
                        out.push_back(pareto::Interval{
                            py::cast<double>(py::float_(pair[0])),
                            py::cast<double>(py::float_(pair[1]))
                        });
                    } else {
                        throw py::type_error(
                            "Expected Interval, IntervalReading, or (lower, upper) pair"
                        );
                    }
                }
                return pareto::IntervalBox{box_tier, std::move(out)};
            }),
            py::arg("tier"),
            py::arg("objectives")
        )
        .def_readonly("tier", &pareto::IntervalBox::tier)
        .def_readonly("objectives", &pareto::IntervalBox::objectives);

    py::class_<pareto::DominatedEntry>(m, "DominatedEntry")
        .def_readonly("index", &pareto::DominatedEntry::index)
        .def_readonly("dominator", &pareto::DominatedEntry::dominator)
        .def_readonly("margins", &pareto::DominatedEntry::margins);

    py::class_<pareto::CertifiedFrontierResult>(m, "CertifiedFrontierResult")
        .def_readonly("frontier_indices", &pareto::CertifiedFrontierResult::frontier_indices)
        .def_readonly("strictly_dominated", &pareto::CertifiedFrontierResult::strictly_dominated)
        .def_readonly("tier_mismatch", &pareto::CertifiedFrontierResult::tier_mismatch)
        .def_readonly("error", &pareto::CertifiedFrontierResult::error);

    m.def(
        "certified_frontier",
        [](const std::vector<pareto::IntervalBox>& candidates) {
            py::gil_scoped_release release;
            return pareto::certified_frontier(candidates);
        },
        py::arg("candidates"),
        "Certified same-tier interval Pareto frontier (all objectives minimized)."
    );
}
} // namespace proofline::bindings
