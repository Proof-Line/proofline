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
observe_stability(Assessment& total, const Assessment& item) {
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
    node.element_bytes = target.element_bytes;
    const auto& group = graph[id];
    const Shape& shape = group.shape;
    const std::string& op = term.op;
    const bool folded = precompute
                        && group.constant
                        && (op == "matmul"
                            || op == "add"
                            || op == "bias_add"
                            || op == "scale"
                            || op == "scale_rows"
                            || op == "concat");
    if (op == "var" || op == "param" || op == "scalar" || op == "transpose" || folded) {
        node.action = folded ? Action::Precompute : Action::Input;
        if (op == "transpose")
            node.action = Action::View;
        else if (folded || (group.constant && (op == "param" || (precompute && op == "scalar"))))
            node.element_bytes = weight_bytes;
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
        // Absorbing an affine map can give each batch its own bias row.
        values["bias_elements"] = volume(graph[term.inputs[1]].shape);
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
        else if (name == "fused")
            node.fused_slot = i;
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
    if (fused_slot)
        frame[*fused_slot] = ports.fused;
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
      outputs_(graph.size()),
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
DagPricing::evaluate(const Assignment& order, std::span<const std::uint8_t> fuse) {
    // Count uses in this assignment only. A child priced in isolation may
    // have a second consumer when we reach the common parent.
    for (const auto& [id, index] : order) {
        outputs_[id] = {};
        for (Id input : graph_[id].nodes[index].inputs)
            ++outputs_[input].uses;
    }

    Assessment cost{};
    steps_.clear();
    for (const auto& [id, index] : order) {
        const Term& term = graph_[id].nodes[index];
        const auto& inputs = term.inputs;
        Ports ports{};
        if (!inputs.empty())
            ports.lhs_item = outputs_[inputs.front()].item_bytes;
        if (inputs.size() > 1)
            ports.rhs_item = outputs_[inputs[1]].item_bytes;
        auto& node = costs_[id][index];
        const bool eligible = term.op == "bias_add"
                              && node.fused_slot
                              && model_.precompute
                              && graph_[inputs[1]].constant
                              && outputs_[inputs[0]].can_fuse_bias;
        if (eligible)
            ports.fused = fuse.empty() ? outputs_[inputs[0]].uses == 1 : fuse[steps_.size()] != 0;
        const Assessment& item = node.bind(ports);
        Output& out = outputs_[id];
        observe_stability(cost, item);
        out.slot = steps_.size();
        out.item_bytes = node.action == Action::View ? ports.lhs_item : node.element_bytes;
        out.can_fuse_bias = term.op == "matmul" && item.kernels == 1;
        Step step{node.action, out.item_bytes, item.work, item.traffic, item.kernels, eligible};
        if (ports.fused) {
            auto& source = outputs_[inputs[0]];
            Step& product = steps_[source.slot];
            step.action = Action::Epilogue;
            step.work += product.work;
            step.traffic += product.traffic;
            step.kernels += product.kernels;
            // Each epilogue evaluates the product. Elide its original
            // computation only when *all* uses were redirected.
            if (--source.uses == 0)
                product = {Action::Inline, product.element_bytes};
        }
        steps_.push_back(step);
    }
    model_.quote(cost, steps_);
    // Local subgraphs are numerous. Only complete root candidates need to
    // retain the execution trace alongside the frozen assignment.
    if (order.back().first == graph_.root())
        cost.steps = steps_;
    return cost;
}

void
CostModel::quote(Assessment& cost, std::span<const Step> steps) const {
    for (const auto& step : steps) {
        cost.work += step.work;
        cost.traffic += step.traffic;
        cost.kernels += step.kernels;
    }
    if (cost.kernels == 0)
        return;
    const double body =
        roofline::evaluate(cost.work, cost.traffic, 0, target.throughput, target.bandwidth, 0)
            .seconds
        * 1e6;
    cost.kernel_us = std::max(body / cost.kernels, policy.rewrites.min_launch_us);
    const auto choice =
        kernels::plan_launch(target.launch, target.policy, {cost.kernel_us, cost.kernels})
            .recommended();
    cost.regime = choice.regime;
    cost.launch_overhead_us = choice.overhead_us;
    cost.wall_us = choice.wall_us;
}
} // namespace detail
} // namespace proofline::transformation::equality
