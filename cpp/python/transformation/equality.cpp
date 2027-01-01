#include "tensor_expression.hpp"

#include "proofline/transformation/equality.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::equality;

py::dict
dag(const TensorExpression& expression) {
    py::list terms;
    for (const Value& value : expression.values) {
        const Term& term = value.term;
        py::dict item;
        item["op"] = term.op;
        item["inputs"] = term.inputs;
        item["symbol"] = term.symbol;
        item["shape"] = value.shape;
        item["constant"] = value.constant;
        if (!term.algorithm.empty())
            item["algorithm"] = term.algorithm;
        if (!term.attributes.empty())
            item["attributes"] = term.attributes;
        terms.append(item);
    }
    py::dict result;
    result["root"] = expression.root;
    result["terms"] = terms;
    return result;
}

Amplification
amplification(py::handle row) {
    return {
        row.attr("formula").cast<Formula>(),
        row.attr("overflow_when").cast<Formula>(),
        row.attr("overflow_formats").cast<std::set<std::string>>(),
        row.attr("storage_sensitive").cast<bool>()
    };
}

SearchPolicy
compile_policy(py::dict rules, py::dict costs, py::dict models) {
    SearchPolicy policy{
        {rules["enabled_rules"].cast<std::set<std::string, std::less<>>>(),
         rules["max_iterations"].cast<std::size_t>(),
         rules["strassen_min_size"].cast<double>(),
         rules["fft_min_kernel"].cast<double>(),
         rules["strassen_leaf_size"].cast<double>(),
         rules["min_launch_us"].cast<double>(),
         rules["slower_ratio"].cast<double>()},
        {},
        {}
    };
    if (rules.contains("max_joint_trials"))
        policy.joint.trials = rules["max_joint_trials"].cast<std::size_t>();
    if (rules.contains("max_schedule_trials"))
        policy.joint.schedule_trials = rules["max_schedule_trials"].cast<std::size_t>();
    if (rules.contains("max_joint_visits"))
        policy.joint.visits = rules["max_joint_visits"].cast<std::size_t>();
    if (rules.contains("joint_timeout_ms"))
        policy.joint.timeout_ms = rules["joint_timeout_ms"].cast<std::size_t>();
    for (const auto& [key, row] : costs) {
        std::vector<Formula> bindings;
        for (const py::handle binding : row.attr("bindings"))
            bindings.push_back(binding[py::int_(1)].cast<Formula>());
        policy.costs.emplace(
            key.cast<std::string>(),
            OperatorCost{
                row.attr("algorithm").cast<std::string>(),
                row.attr("inputs").cast<std::vector<std::string>>(),
                std::move(bindings),
                row.attr("work").cast<Formula>(),
                row.attr("traffic").cast<Formula>(),
                row.attr("kernels").cast<Formula>()
            }
        );
    }
    for (const auto& [key, row] : models)
        policy.amplification.emplace(key.cast<std::string>(), amplification(row));
    return policy;
}

const char*
label(Action action) {
    switch (action) {
    case Action::Input:
        return "input";
    case Action::Precompute:
        return "precompute";
    case Action::View:
        return "view";
    case Action::Compute:
        return "compute";
    case Action::Inline:
        return "inline";
    case Action::Epilogue:
        return "epilogue";
    }
    throw std::logic_error("Unknown execution action");
}

py::list
steps(const Assessment& cost) {
    py::list result;
    for (const Step& step : cost.steps) {
        py::dict row;
        row["action"] = label(step.action);
        row["element_bytes"] = step.element_bytes;
        row["epilogue_available"] = step.epilogue_available;
        row["flops"] = step.work;
        row["hbm_bytes"] = step.traffic;
        row["kernels"] = py::int_(py::float_(step.kernels));
        result.append(row);
    }
    return result;
}

const char*
label(JointStop stop) {
    switch (stop) {
    case JointStop::Unique:
        return "unique";
    case JointStop::Disabled:
        return "disabled";
    case JointStop::Exhausted:
        return "exhausted";
    case JointStop::TrialLimit:
        return "trial_limit";
    case JointStop::VisitLimit:
        return "visit_limit";
    case JointStop::Deadline:
        return "deadline";
    }
    throw std::logic_error("Unknown extraction termination");
}
} // namespace

void
bind_equality(py::module_& m) {
    using namespace proofline::transformation::equality;
    py::class_<ErrorBudget>(m, "ErrorBudget")
        .def(py::init<double, double, double, double, double, double, double, std::string>())
        .def_readonly("storage_epsilon", &ErrorBudget::storage_epsilon)
        .def_readonly("tolerance", &ErrorBudget::tolerance)
        .def_readonly("format", &ErrorBudget::format);
    py::class_<Stability>(m, "Stability")
        .def_readonly("algorithm", &Stability::algorithm)
        .def_readonly("amplification", &Stability::amplification)
        .def_readonly("relative_error", &Stability::relative_error)
        .def_readonly("overflow", &Stability::overflow)
        .def_readonly("stable", &Stability::stable);
    m.def(
        "assess",
        [](py::handle model,
           const std::string& algorithm,
           const ErrorBudget& budget,
           double leaf_size) { return amplification(model).assess(algorithm, budget, leaf_size); }
    );
    py::class_<Assessment>(m, "Assessment")
        .def_property_readonly("steps", &steps)
        .def_readonly("rescheduled", &Assessment::rescheduled)
        .def_readonly("work", &Assessment::work)
        .def_readonly("traffic", &Assessment::traffic)
        .def_readonly("kernels", &Assessment::kernels)
        .def_readonly("wall_us", &Assessment::wall_us)
        .def_readonly("kernel_us", &Assessment::kernel_us)
        .def_readonly("launch_overhead_us", &Assessment::launch_overhead_us)
        .def_property_readonly(
            "regime",
            [](const Assessment& a) -> std::optional<int> {
                if (!a.regime)
                    return std::nullopt;
                return static_cast<int>(*a.regime);
            }
        )
        .def_readonly("stability", &Assessment::stability);
    py::class_<Rejected>(m, "Rejected")
        .def_readonly("op", &Rejected::op)
        .def_property_readonly(
            "unstable",
            [](const Rejected& item) { return item.reason == Rejection::Unstable; }
        )
        .def_readonly("assessment", &Rejected::assessment);
    py::class_<JointStats>(m, "JointStats")
        .def_property_readonly("stop", [](const JointStats& s) { return label(s.stop); })
        .def_readonly("trials", &JointStats::trials)
        .def_readonly("scored", &JointStats::scored)
        .def_readonly("visits", &JointStats::visits)
        .def_readonly("cycles", &JointStats::cycles)
        .def_readonly("peak_depth", &JointStats::peak_depth)
        .def_readonly("improved_local", &JointStats::improved_local)
        .def_readonly("schedule_trials", &JointStats::schedule_trials)
        .def_readonly("schedule_limit", &JointStats::schedule_limit)
        .def_readonly("schedule_deadline", &JointStats::schedule_deadline);
    py::class_<Discovery>(m, "Discovery")
        .def_readonly("joint", &Discovery::joint)
        .def_readonly("rounds", &Discovery::rounds)
        .def_readonly("node_limit_hit", &Discovery::node_limit_hit)
        .def_readonly("fixed_point", &Discovery::fixed_point)
        .def_readonly("retained_input", &Discovery::retained_input)
        .def_readonly("candidate", &Discovery::candidate)
        .def_readonly("baseline", &Discovery::baseline)
        .def_property_readonly(
            "baseline_dag",
            [](const Discovery& d) { return dag(d.baseline_dag); }
        )
        .def_property_readonly("selected_dag", [](const Discovery& d) { return dag(d.selected); })
        .def_readonly("rejected", &Discovery::rejected)
        .def_readonly("classes", &Discovery::classes)
        .def_readonly("nodes", &Discovery::nodes)
        .def_readonly("applications", &Discovery::applications)
        .def_property_readonly("root", [](const Discovery& d) { return d.selected.root; })
        .def_property_readonly("terms", [](const Discovery& d) {
            py::list terms;
            for (const Value& v : d.selected.values)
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
        });
    py::class_<SearchPolicy>(m, "SearchPolicy")
        .def(py::init(&compile_policy))
        .def(
            "discover",
            [](const SearchPolicy& policy,
               py::sequence terms,
               py::sequence metadata,
               Id root,
               const ErrorBudget& budget,
               bool precompute,
               std::size_t max_nodes,
               double throughput,
               double bandwidth,
               double element_bytes,
               const kernels::LaunchTarget& target,
               const kernels::LaunchPolicy& launch) {
                const TensorExpression expression = lower_expression(terms, metadata, root);
                py::gil_scoped_release release;
                return discover(
                    expression,
                    policy,
                    {throughput, bandwidth, element_bytes, target, launch},
                    budget,
                    precompute,
                    max_nodes
                );
            }
        );
}
} // namespace proofline::bindings
