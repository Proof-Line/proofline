#include "proofline/launch.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
template <typename Record, size_t N>
std::vector<Record>
decode(const std::vector<std::array<double, N>>& rows) {
    std::vector<Record> out;
    out.reserve(rows.size());
    for (const auto& row : rows)
        out.push_back(std::make_from_tuple<Record>(row));
    return out;
}

using Batch = std::vector<std::array<double, 5>>;
using Options = std::tuple<double, double, double, double, int>;
} // namespace

void
bind_launch(py::module_& m) {
    using namespace launch;
    using Unlocked = py::call_guard<py::gil_scoped_release>;
    m.def(
        "neighbor",
        [](const std::array<double, 6>& problem,
           const std::array<double, 5>& machine,
           const std::array<double, 5>& dispatch,
           const std::array<double, 6>& efficiency) {
            const Factors costs = neighbor(
                std::make_from_tuple<Problem>(problem),
                std::make_from_tuple<Machine>(machine),
                std::make_from_tuple<Dispatch>(dispatch),
                std::make_from_tuple<Efficiency>(efficiency)
            );
            return std::make_tuple(costs[0], costs[1], costs[2], costs[3]);
        }
    );
    m.def(
        "chain_costs",
        [](double kernel_us, double count, const Batch& rows) {
            std::vector<double> out;
            out.reserve(rows.size());
            for (const Timing& timing : chains(kernel_us, count, decode<Chain>(rows)))
                out.push_back(timing.overhead);
            return out;
        },
        Unlocked{}
    );
    m.def(
        "stack_costs",
        [](double count, const std::vector<std::array<double, 4>>& rows) {
            std::vector<std::tuple<double, double, double>> out;
            out.reserve(rows.size());
            for (const Timing& timing : stacks(count, decode<Stack>(rows)))
                out.emplace_back(timing.body, timing.overlap, timing.wall);
            return out;
        },
        Unlocked{}
    );
    m.def(
        "stack_lower_bounds",
        [](double count, const std::vector<std::array<double, 4>>& rows) {
            std::vector<std::tuple<double, double, double>> out;
            out.reserve(rows.size());
            for (const Timing& timing : stacks_lower_bound(count, decode<Stack>(rows)))
                out.emplace_back(timing.body, timing.overlap, timing.wall);
            return out;
        },
        Unlocked{}
    );
    m.def(
        "serial_chain_max_plus_lb",
        [](double dispatch_us, const std::vector<double>& durations_us) {
            return serial_chain_max_plus_lb(dispatch_us, durations_us);
        },
        py::arg("dispatch_us"),
        py::arg("durations_us")
    );
    m.def(
        "launch_dag_lb",
        [](double dispatch_us,
           const std::vector<double>& durations_us,
           double crit_path_us,
           std::size_t num_graphs,
           double graph_dispatch_us,
           double hw_node_us) {
            return launch_dag_lb(
                dispatch_us, durations_us, crit_path_us, num_graphs, graph_dispatch_us, hw_node_us
            );
        },
        py::arg("dispatch_us"),
        py::arg("durations_us"),
        py::arg("crit_path_us") = -1.0,
        py::arg("num_graphs") = std::size_t{0},
        py::arg("graph_dispatch_us") = 0.0,
        py::arg("hw_node_us") = 0.0
    );
    m.def("predict", [](const Factors& factors, const Factors& features) {
        return predict(factors, {features[0], features[1], features[2], features[3], 0.0});
    });
    m.def(
        "fit",
        [](const Batch& rows, const Options& options) {
            const Fit result = fit(decode<Sample>(rows), std::make_from_tuple<Solver>(options));
            return std::make_tuple(
                result.factors,
                result.objective,
                result.iterations,
                result.converged
            );
        },
        Unlocked{}
    );
    m.def(
        "loo_mape",
        [](const Batch& rows, const Options& options) {
            return leave_one_out(decode<Sample>(rows), std::make_from_tuple<Solver>(options));
        },
        Unlocked{}
    );
}
} // namespace proofline::bindings
