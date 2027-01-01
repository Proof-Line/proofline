#include "equivalence.hpp"

#include "proofline/roofline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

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

namespace {
using detail::EGraph;
using detail::EquivalenceClass;

double
volume(std::span<const std::uint64_t> shape) {
    return std::accumulate(shape.begin(), shape.end(), 1., std::multiplies<>{});
}

class Pricing {
public:
    const EGraph& graph;
    const SearchPolicy& policy;
    const Target& target;
    ErrorBudget budget;
    bool precompute;
    double weight_bytes;

    double
    width(Id operand) const {
        const auto& group = graph[operand];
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
    price(Id id, const Term& term) const {
        const auto& group = graph[id];
        const Shape& shape = group.shape;
        const std::string& op = term.op;
        const bool folded = precompute
                            && group.constant
                            && (op == "matmul"
                                || op == "add"
                                || op == "scale"
                                || op == "scale_rows"
                                || op == "concat");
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
            values["lhs_item"] = width(term.inputs.front());
        if (term.inputs.size() > 1)
            values["rhs_item"] = width(term.inputs[1]);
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
            scope.matrix_size =
                op == "kronecker_dense"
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

    void
    quote(Assessment& cost) const {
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

private:
    Stability
    stability(const std::string& algorithm, const ErrorBudget& scope) const {
        const auto& models = policy.amplification;
        return models.at(models.contains(algorithm) ? algorithm : "generic")
            .assess(algorithm, scope, policy.rewrites.leaf_size);
    }
};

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

struct Choice {
    Id index;
    Assessment total;
    std::vector<std::pair<Id, Id>> dependencies;
};

TensorExpression
materialize(const EGraph& graph, const Choice& selection) {
    TensorExpression output;
    std::vector<Id> slots(graph.size());
    for (const auto& [id, chosen] : selection.dependencies) {
        const EquivalenceClass& group = graph[id];
        Term term = group.nodes[chosen];
        for (Id& operand : term.inputs)
            operand = slots[operand];
        slots[id] = output.values.size();
        output.values.push_back({std::move(term), group.shape, group.constant});
    }
    output.root = slots[graph.root()];
    return output;
}

// Snapshot the interned DAG before any rewrites. Source occurrences can
// already share an identical term; unused declarations are not charged.
Choice
baseline(const Pricing& pricing) {
    const EGraph& graph = pricing.graph;
    Choice result{};
    std::vector<std::pair<Id, Id>> stack{{graph.root(), 0}};
    std::vector<bool> seen(graph.size());
    while (!stack.empty()) {
        auto& [id, next] = stack.back();
        const Term& term = graph[id].nodes.front();
        if (next < term.inputs.size()) {
            const Id child = term.inputs[next++];
            if (!seen[child])
                stack.emplace_back(child, 0);
        } else {
            seen[id] = true;
            result.dependencies.emplace_back(id, 0);
            accumulate(result.total, pricing.price(id, term));
            stack.pop_back();
        }
    }
    pricing.quote(result.total);
    return result;
}

bool
improves(const Assessment& a, const Assessment& b) {
    return std::tie(a.wall_us, a.work) < std::tie(b.wall_us, b.work);
}

class Extraction {
public:
    explicit Extraction(const Pricing& pricing)
        : pricing_(pricing),
          graph_(pricing.graph),
          best_(graph_.size()),
          seen_(graph_.size()),
          candidates_(graph_.size()) {
        costs_.resize(graph_.size());
        for (Id id = 0; id < graph_.size(); ++id)
            for (const Term& term : graph_[id].nodes)
                costs_[id].push_back(pricing_.price(id, term));
    }

    void
    run(Discovery& result) {
        std::set<std::pair<Id, std::string>> rejected;
        for (std::size_t iteration = 0; iteration < result.classes + 6; ++iteration) {
            bool changed = false;
            for (Id id = 0; id < graph_.size(); ++id) {
                const auto& nodes = graph_[id].nodes;
                for (Id index = 0; index < nodes.size(); ++index) {
                    std::optional<Choice> current = evaluate(id, index);
                    if (!current)
                        continue;
                    if (!current->total.stability.stable) {
                        if (rejected.emplace(id, nodes[index].op).second)
                            result.rejected.push_back(
                                {nodes[index].op, Rejection::Unstable, current->total}
                            );
                    } else if (!best_[id] || improves(current->total, best_[id]->total)) {
                        best_[id] = std::move(current);
                        changed = true;
                    }
                }
            }
            if (!changed)
                break;
        }
        if (result.nodes > result.classes)
            joint_search(result.joint);
        const Id root = graph_.root();
        if (!best_[root])
            return;
        const Choice& selection = *best_[root];
        if (!result.baseline.stability.stable || !improves(result.baseline, selection.total)) {
            result.candidate = selection.total;
            result.selected = materialize(graph_, selection);
            result.retained_input = false;
        }
        const auto& nodes = graph_[root].nodes;
        for (Id i = 0; i < nodes.size(); ++i) {
            if (i == selection.index)
                continue;
            const std::optional<Choice> other = evaluate(root, i);
            if (other
                && other->total.stability.stable
                && other->total.wall_us
                       > result.candidate.wall_us * pricing_.policy.rewrites.slower_ratio)
                result.rejected.push_back({nodes[i].op, Rejection::Slower, other->total});
        }
    }

private:
    // Merge child DAGs in postorder. Mark by class, not by occurrence: two
    // references to a single intermediate generate just one kernel.
    std::optional<Choice>
    evaluate(Id id, Id index) {
        const Term& term = graph_[id].nodes[index];
        Choice current{index, {}, {}};
        ++generation_;
        // A later relaxation may change a child's current best term without
        // improving the entire parent. Freeze each candidate's full choice
        // vector so that the emitted DAG is always the one we priced.
        for (Id input : term.inputs) {
            if (!best_[input])
                return std::nullopt;
            for (const auto& [dependency, chosen] : best_[input]->dependencies) {
                if (dependency == id)
                    return std::nullopt;
                if (seen_[dependency] == generation_) {
                    if (candidates_[dependency] != chosen)
                        return std::nullopt;
                    continue;
                }
                seen_[dependency] = generation_;
                candidates_[dependency] = chosen;
                current.dependencies.emplace_back(dependency, chosen);
                accumulate(current.total, costs_[dependency][chosen]);
            }
        }
        current.dependencies.emplace_back(id, index);
        accumulate(current.total, costs_[id][index]);
        pricing_.quote(current.total);
        return current;
    }

    // Enumerate reachable assignments, not the Cartesian product of *all*
    // classes. The local solution remains an incumbent, never a constraint.
    // A class is assigned once on first visit; subsequent uses share it.
    void
    joint_search(JointStats& stats) {
        const JointLimits& limits = pricing_.policy.joint;
        if (!limits.trials) {
            stats.stop = JointStop::Disabled;
            return;
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto expired = [&] {
            const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
            return elapsed.count() >= limits.timeout_ms;
        };
        const Id n = graph_.size();
        std::vector<Id> parent(n, n);
        std::vector<bool> shared(n);
        for (Id id = 0; id < n; ++id) {
            for (const Term& term : graph_[id].nodes) {
                for (Id child : term.inputs) {
                    if (parent[child] != n && parent[child] != id)
                        shared[child] = true;
                    parent[child] = id;
                }
            }
        }
        // Try opportunities to share non-leaf work early, even when that
        // alternative is more expensive in isolation. Never prune by this hint.
        std::vector<std::vector<Id>> order(n);
        for (Id id = 0; id < n; ++id) {
            const auto& nodes = graph_[id].nodes;
            auto& choices = order[id];
            for (Id i = 0; i < nodes.size(); ++i)
                if (costs_[id][i].stability.stable)
                    choices.push_back(i);
            if (choices.size() <= 1)
                continue;
            if (best_[id]) {
                const auto local = std::ranges::find(choices, best_[id]->index);
                std::rotate(choices.begin(), local, local + 1);
            }
            std::stable_partition(choices.begin(), choices.end(), [&](Id i) {
                return std::ranges::any_of(nodes[i].inputs, [&](Id child) {
                    return shared[child] && !graph_[child].nodes.front().inputs.empty();
                });
            });
        }

        struct Frame {
            Id id;
            Id next{};
        };
        enum class Mark { New, Visiting, Done };
        std::vector<Mark> marks(n);
        std::vector<Id> position(n), decisions;
        std::vector<Frame> stack;
        auto& winner = best_[graph_.root()];
        Choice trial{};
        for (;;) {
            if (stats.trials >= limits.trials) {
                stats.stop = JointStop::TrialLimit;
                return;
            }
            if (expired()) {
                stats.stop = JointStop::Deadline;
                return;
            }
            ++stats.trials;
            std::ranges::fill(marks, Mark::New);
            decisions.clear();
            trial.dependencies.clear();
            trial.total = {};
            stack.clear();
            stack.push_back({graph_.root()});
            while (!stack.empty()) {
                if (stats.visits >= limits.visits) {
                    stats.stop = JointStop::VisitLimit;
                    return;
                }
                if (++stats.visits % 128 == 0 && expired()) {
                    stats.stop = JointStop::Deadline;
                    return;
                }
                stats.peak_depth = std::max(stats.peak_depth, stack.size());
                auto& [id, next] = stack.back();
                if (order[id].empty())
                    break; // No stable realization of this input.
                if (marks[id] == Mark::New) {
                    marks[id] = Mark::Visiting;
                    if (order[id].size() > 1)
                        decisions.push_back(id);
                }
                const Id index = order[id][position[id]];
                const auto& inputs = graph_[id].nodes[index].inputs;
                if (next < inputs.size()) {
                    const Id child = inputs[next++];
                    if (marks[child] == Mark::Visiting) {
                        ++stats.cycles;
                        break;
                    }
                    if (marks[child] == Mark::New)
                        stack.push_back({child});
                } else {
                    marks[id] = Mark::Done;
                    trial.dependencies.emplace_back(id, index);
                    accumulate(trial.total, costs_[id][index]);
                    stack.pop_back();
                }
            }
            if (stack.empty()) {
                ++stats.scored;
                trial.index = trial.dependencies.back().second;
                pricing_.quote(trial.total);
                if (!winner || improves(trial.total, winner->total)) {
                    winner = trial;
                    stats.improved_local = true;
                }
            }
            // Backtrack over the current DFS prefix. Reset every abandoned
            // choice, including branches that disappear after the next pivot.
            while (!decisions.empty()) {
                const Id id = decisions.back();
                if (++position[id] < order[id].size())
                    break;
                position[id] = 0;
                decisions.pop_back();
            }
            if (decisions.empty()) {
                stats.stop = JointStop::Exhausted;
                return;
            }
        }
    }

    const Pricing& pricing_;
    const EGraph& graph_;
    std::vector<std::vector<Assessment>> costs_;
    std::vector<std::optional<Choice>> best_;
    std::vector<std::size_t> seen_;
    std::vector<Id> candidates_;
    std::size_t generation_{};
};
} // namespace

Discovery
discover(
    const TensorExpression& expression,
    const SearchPolicy& policy,
    const Target& target,
    const ErrorBudget& budget,
    bool precompute_constants,
    std::size_t max_nodes
) {
    return discover(
        expression,
        policy,
        target,
        budget,
        precompute_constants,
        max_nodes,
        target.element_bytes
    );
}

Discovery
discover(
    const TensorExpression& expression,
    const SearchPolicy& policy,
    const Target& target,
    const ErrorBudget& budget,
    bool precompute_constants,
    std::size_t max_nodes,
    double weight_bytes
) {
    if (!(target.throughput > 0
          && target.bandwidth > 0
          && target.element_bytes > 0
          && weight_bytes > 0))
        throw std::invalid_argument(
            "Discovery needs positive throughput, bandwidth, and element size"
        );
    EGraph graph(expression, max_nodes);
    Pricing pricing{graph, policy, target, budget, precompute_constants, weight_bytes};
    Discovery result{};
    const Choice input = baseline(pricing);
    result.baseline = input.total;
    result.baseline_dag = materialize(graph, input);
    // If every candidate violates the precision budget, return the actual
    // reference, including its worst failing verdict, as diagnostic evidence.
    result.candidate = result.baseline;
    result.selected = result.baseline_dag;
    result.applications = graph.saturate(policy.rewrites, precompute_constants);
    const detail::Statistics counts = graph.stats();
    result.classes = counts.classes;
    result.nodes = counts.nodes;
    result.rounds = counts.rounds;
    result.node_limit_hit = counts.node_limit_hit;
    result.fixed_point = counts.fixed_point;
    Extraction(pricing).run(result);
    return result;
}
} // namespace proofline::transformation::equality
