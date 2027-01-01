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

TermCost
CostModel::prepare(const EGraph& graph, Id id, const Term& term) const {
    TermCost node;
    const auto& group = graph[id];
    const Shape& shape = group.shape;
    const std::string& op = term.op;
    const bool folded =
        precompute
        && group.constant
        && (op == "matmul" || op == "add" || op == "scale" || op == "scale_rows" || op == "concat");
    if (op == "var" || op == "param" || op == "scalar" || op == "transpose" || folded) {
        if (op == "transpose")
            node.output = TermCost::Output::View;
        else if (folded || (group.constant && (op == "param" || (precompute && op == "scalar"))))
            node.output = TermCost::Output::Weight;
        node.item.stability = stability("direct", budget);
        return node;
    }

    const OperatorCost& recipe = policy.costs.at(op);
    const std::string& algorithm = term.algorithm.empty() ? recipe.algorithm : term.algorithm;
    ErrorBudget scope = budget;
    std::map<std::string, double> values = term.attributes;
    values["out"] = volume(shape);
    values["width"] = shape.back();
    values["item"] = target.element_bytes;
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
    node.recipe = &recipe;
    node.item.stability = stability(algorithm, scope);
    node.frame.reserve(recipe.inputs.size() + recipe.bindings.size());
    node.frame.resize(recipe.inputs.size());
    for (Id i = 0; i < recipe.inputs.size(); ++i) {
        const auto& name = recipe.inputs[i];
        if (name == "lhs_item")
            node.lhs_slot = i;
        else if (name == "rhs_item")
            node.rhs_slot = i;
        else
            node.frame[i] = values.at(name);
    }
    return node;
}

const Assessment&
TermCost::bind(Ports ports) {
    if (!recipe || bound == ports)
        return item;
    if (lhs_slot)
        frame[*lhs_slot] = ports.lhs_item;
    if (rhs_slot)
        frame[*rhs_slot] = ports.rhs_item;
    frame.resize(recipe->inputs.size());
    for (const Formula& binding : recipe->bindings)
        frame.push_back(binding.evaluate(frame));
    item.work = recipe->work.evaluate(frame);
    item.traffic = recipe->traffic.evaluate(frame);
    item.kernels = recipe->kernels.evaluate(frame);
    if (!(item.work >= 0
          && item.traffic >= 0
          && item.kernels >= 0
          && item.kernels == std::floor(item.kernels)))
        throw std::invalid_argument(
            item.stability.algorithm + ": expected nonnegative costs and whole kernel count"
        );
    bound = ports;
    return item;
}

Stability
CostModel::stability(const std::string& algorithm, const ErrorBudget& scope) const {
    const auto& models = policy.amplification;
    return models.at(models.contains(algorithm) ? algorithm : "generic")
        .assess(algorithm, scope, policy.rewrites.leaf_size);
}

DagPricing::DagPricing(const EGraph& graph, const CostModel& model)
    : graph_(graph),
      costs_(graph.size()),
      widths_(graph.size()),
      model_(model) {
    for (Id id = 0; id < graph.size(); ++id)
        for (const auto& term : graph[id].nodes)
            costs_[id].push_back(model.prepare(graph, id, term));
}

bool
DagPricing::stable(Id id, Id index) const {
    return costs_[id][index].item.stability.stable;
}

Assessment
DagPricing::evaluate(const Assignment& order) {
    const auto& target = model_.target;
    Assessment cost{};
    for (const auto& [id, index] : order) {
        const auto& inputs = graph_[id].nodes[index].inputs;
        Ports ports{};
        if (!inputs.empty())
            ports.lhs_item = widths_[inputs.front()];
        if (inputs.size() > 1)
            ports.rhs_item = widths_[inputs[1]];

        auto& node = costs_[id][index];
        switch (node.output) {
        case TermCost::Output::Activation:
            widths_[id] = target.element_bytes;
            break;
        case TermCost::Output::Weight:
            widths_[id] = model_.weight_bytes;
            break;
        case TermCost::Output::View:
            widths_[id] = ports.lhs_item;
            break;
        }
        accumulate(cost, node.bind(ports));
    }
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
