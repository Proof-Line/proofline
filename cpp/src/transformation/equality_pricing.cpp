#include "equality_pricing.hpp"

#include "proofline/roofline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace proofline::transformation::equality {

Stability
Amplification::assess(
    const std::string& algorithm,
    const ErrorBudget& budget,
    double leaf_size
) const {
    const std::array<double, 5> frame{
        budget.matrix_size,
        budget.condition,
        budget.mean_to_std,
        budget.max_finite,
        leaf_size
    };
    const double factor = formula.evaluate(frame);
    if (!(factor >= 0) || !std::isfinite(factor))
        throw std::invalid_argument("Invalid amplification for " + algorithm);
    const bool overflow =
        overflow_formats.contains(budget.format) && overflow_when.evaluate(frame) != 0;
    const double error =
        factor * (storage_sensitive ? budget.storage_epsilon : budget.accumulator_epsilon);
    return {algorithm, factor, error, overflow, !overflow && error <= budget.tolerance};
}

namespace detail {
namespace {
double
volume(std::span<const std::uint64_t> shape) {
    return std::accumulate(shape.begin(), shape.end(), 1., std::multiplies<>{});
}

void
accumulate(Assessment& total, const Assessment& item) {
    total.work += item.work;
    total.traffic += item.traffic;
    total.kernels += item.kernels;
    // Stability is a per-operation budget: retain the worst reachable
    // verdict (and prioritize a violation over any passing estimate).
    if (total.stability.algorithm.empty()
        || (total.stability.stable && !item.stability.stable)
        || (total.stability.stable == item.stability.stable
            && total.stability.relative_error < item.stability.relative_error))
        total.stability = item.stability;
}

} // namespace

double
CostModel::width(const EquivalenceClass& group) const {
    if (!group.constant)
        return target.element_bytes;
    // Precomputed weights are read in their physical storage format.
    // During training, materialized intermediates are activations.
    if (precompute || std::ranges::any_of(group.nodes, [](const Term& term) {
            return term.op == "param" || term.op == "transpose";
        }))
        return weight_bytes;
    return target.element_bytes;
}

Assessment
CostModel::price(const EGraph& graph, Id id, const Term& term) const {
    const auto& group = graph[id];
    const Shape& shape = group.shape;
    const std::string& op = term.op;
    const bool folded =
        precompute
        && group.constant
        && (op == "matmul" || op == "add" || op == "scale" || op == "scale_rows" || op == "concat");
    if (op == "var" || op == "param" || op == "scalar" || op == "transpose" || folded)
        return {0, 0, 0, 0, stability("direct", budget)};

    const OperatorCost& recipe = policy.costs.at(op);
    const std::string& algorithm = term.algorithm.empty() ? recipe.algorithm : term.algorithm;
    ErrorBudget scope = budget;
    std::map<std::string, double> values = term.attributes;
    values["out"] = volume(shape);
    values["width"] = shape.back();
    values["item"] = target.element_bytes;
    if (!term.inputs.empty())
        values["lhs_item"] = width(graph[term.inputs.front()]);
    if (term.inputs.size() > 1)
        values["rhs_item"] = width(graph[term.inputs[1]]);
    if (op == "matmul" || op == "strassen_matmul") {
        const Shape& lhs = graph[term.inputs[0]].shape;
        const Shape& rhs = graph[term.inputs[1]].shape;
        if (shape.size() < 2 || rhs.size() < 2 || lhs.back() != rhs[rhs.size() - 2])
            throw std::invalid_argument("Incompatible tensor product dimensions");
        values["batch"] = volume(std::span(shape).first(shape.size() - 2));
        values["m"] = lhs.size() == 1 ? 1 : lhs[lhs.size() - 2];
        values["k"] = lhs.back();
        values["n"] = rhs.back();
        values["left"] = volume(lhs);
        values["right"] = volume(rhs);
        values["leaf_size"] = policy.rewrites.leaf_size;
        scope.matrix_size = std::max({values["m"], values["k"], values["n"]});
    } else if (op == "bias_add") {
        values["fused"] = precompute && graph[term.inputs[1]].constant;
    } else if (op == "rmsnorm" || op == "layernorm") {
        values["affine"] = term.inputs.size() > 1;
    } else if (op == "kronecker_dense" || op == "kronecker_vec_fast") {
        const Shape& a = graph[term.inputs[0]].shape;
        const Shape& b = graph[term.inputs[1]].shape;
        values["p"] = a.at(0);
        values["q"] = a.at(1);
        values["r"] = b.at(0);
        values["s"] = b.at(1);
        scope.matrix_size = op == "kronecker_dense"
                                ? std::max(values["p"] * values["r"], values["q"] * values["s"])
                                : std::max({values["p"], values["q"], values["r"], values["s"]});
    } else if (op == "woodbury_dense_solve" || op == "woodbury_factored_solve") {
        scope.matrix_size = values.at("d");
        scope.condition = values.at("kappa");
    } else if (op.starts_with("conv2d_") && term.attributes.contains("h")) {
        const double area = values.at("h") * values.at("w");
        scope.matrix_size = op == "conv2d_fft" ? std::max(area, 4.) : area;
    } else if (op.starts_with("variance_") && term.attributes.contains("mean_to_std_ratio")) {
        scope.mean_to_std = values.at("mean_to_std_ratio");
    }
    std::vector<double> frame;
    frame.reserve(recipe.inputs.size() + recipe.bindings.size());
    for (const std::string& name : recipe.inputs)
        frame.push_back(values.at(name));
    for (const Formula& binding : recipe.bindings)
        frame.push_back(binding.evaluate(frame));
    const double work = recipe.work.evaluate(frame);
    const double traffic = recipe.traffic.evaluate(frame);
    const double kernels = recipe.kernels.evaluate(frame);
    if (!(work >= 0 && traffic >= 0 && kernels >= 0 && kernels == std::floor(kernels)))
        throw std::invalid_argument(
            algorithm + ": expected nonnegative costs and whole kernel count"
        );
    return {work, traffic, kernels, 0, stability(algorithm, scope)};
}

Stability
CostModel::stability(const std::string& algorithm, const ErrorBudget& scope) const {
    const auto& models = policy.amplification;
    return models.at(models.contains(algorithm) ? algorithm : "generic")
        .assess(algorithm, scope, policy.rewrites.leaf_size);
}

DagPricing::DagPricing(const EGraph& graph, const CostModel& model)
    : costs_(graph.size()),
      model_(model) {
    for (Id id = 0; id < graph.size(); ++id)
        for (const auto& term : graph[id].nodes)
            costs_[id].push_back(model.price(graph, id, term));
}

bool
DagPricing::stable(Id id, Id index) const {
    return costs_[id][index].stability.stable;
}

Assessment
DagPricing::evaluate(const Assignment& order) const {
    Assessment cost{};
    for (const auto& [id, index] : order)
        accumulate(cost, costs_[id][index]);
    const auto& target = model_.target;
    if (cost.kernels == 0)
        return cost;
    const double body =
        roofline::evaluate(cost.work, cost.traffic, 0, target.throughput, target.bandwidth, 0)
            .seconds
        * 1e6;
    cost.kernel_us = std::max(body / cost.kernels, model_.policy.rewrites.min_launch_us);
    const auto choice =
        kernels::plan_launch(target.launch, target.policy, {cost.kernel_us, cost.kernels})
            .recommended();
    cost.regime = choice.regime;
    cost.launch_overhead_us = choice.overhead_us;
    cost.wall_us = choice.wall_us;
    return cost;
}
} // namespace detail
} // namespace proofline::transformation::equality
