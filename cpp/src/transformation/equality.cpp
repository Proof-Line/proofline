#include "equality_pricing.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::equality {
namespace {
using detail::CostModel;
using detail::DagPricing;
using detail::EGraph;
using detail::EquivalenceClass;

struct Choice {
    Id index;
    Assessment total;
    detail::Assignment dependencies;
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
baseline(const EGraph& graph, const CostModel& model) {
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
            stack.pop_back();
        }
    }
    result.total = DagPricing(graph, model).evaluate(result.dependencies);
    return result;
}

bool
improves(const Assessment& a, const Assessment& b) {
    return std::tie(a.wall_us, a.work) < std::tie(b.wall_us, b.work);
}

class Extraction {
public:
    Extraction(const EGraph& graph, const CostModel& model)
        : graph_(graph),
          policy_(model.policy),
          pricing_(graph, model),
          best_(graph.size()),
          seen_(graph.size()),
          candidates_(graph.size()) {}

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
                && other->total.wall_us > result.candidate.wall_us * policy_.rewrites.slower_ratio)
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
            }
        }
        current.dependencies.emplace_back(id, index);
        current.total = pricing_.evaluate(current.dependencies);
        return current;
    }

    // Enumerate reachable assignments, not the Cartesian product of *all*
    // classes. The local solution remains an incumbent, never a constraint.
    // A class is assigned once on first visit; subsequent uses share it.
    void
    joint_search(JointStats& stats) {
        const JointLimits& limits = policy_.joint;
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
                if (pricing_.stable(id, i))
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
                    stack.pop_back();
                }
            }
            if (stack.empty()) {
                ++stats.scored;
                trial.index = trial.dependencies.back().second;
                trial.total = pricing_.evaluate(trial.dependencies);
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

    const EGraph& graph_;
    const SearchPolicy& policy_;
    DagPricing pricing_;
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
    const CostModel model{policy, target, budget, precompute_constants, weight_bytes};
    Discovery result{};
    const Choice input = baseline(graph, model);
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
    Extraction(graph, model).run(result);
    return result;
}
} // namespace proofline::transformation::equality
