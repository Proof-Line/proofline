#pragma once

#include "../../src/transformation/equivalence.hpp"

#include <cassert>
#include <cmath>
#include <limits>

namespace joint_cases {
namespace eq = proofline::transformation::equality;

// Test-only oracle: take the full product over the *same* saturated classes,
// even unreachable ones. Rebuild each reachable DAG and independently reprice
// it as a source expression with all rewrites disabled.
inline double
oracle(
    const eq::TensorExpression& input,
    eq::SearchPolicy policy,
    const eq::Target& target,
    const eq::ErrorBudget& budget
) {
    eq::detail::EGraph graph(input, 200);
    graph.saturate(policy.rewrites, false);
    policy.rewrites.iterations = 0;
    std::vector<eq::Id> choices(graph.size());
    double best = std::numeric_limits<double>::infinity();
    std::size_t trials = 0;
    const auto enumerate = [&](auto& self, eq::Id next) -> void {
        if (next < graph.size()) {
            const auto count = graph[next].nodes.size();
            for (eq::Id i = 0; i < std::max<std::size_t>(count, 1); ++i) {
                choices[next] = i;
                self(self, next + 1);
            }
            return;
        }
        assert(++trials <= 1024);
        eq::TensorExpression forced{};
        std::map<eq::Id, eq::Id> slots;
        std::set<eq::Id> active;
        const auto visit = [&](auto& recurse, eq::Id id) -> eq::Id {
            if (slots.contains(id))
                return slots.at(id);
            assert(active.insert(id).second); // acyclic product fixtures only
            auto term = graph[id].nodes.at(choices[id]);
            for (auto& child : term.inputs)
                child = recurse(recurse, child);
            active.erase(id);
            slots[id] = forced.values.size();
            forced.values.push_back({term, graph[id].shape, graph[id].constant});
            return slots.at(id);
        };
        forced.root = visit(visit, graph.root());
        const auto cost = eq::discover(forced, policy, target, budget, false, 200).baseline;
        if (cost.stability.stable)
            best = std::min(best, cost.wall_us);
    };
    enumerate(enumerate, 0);
    return best;
}

inline void
check_schedules(
    eq::SearchPolicy epilogue,
    const eq::Target& target,
    const eq::ErrorBudget& budget,
    const eq::Formula& one
) {
    // The same bias term can have a single-use product locally and a shared
    // one in the full assignment. Rebind the formula, including its cache key.
    using proofline::expression::Instruction;
    const eq::Formula split(
        "1 - fused",
        {"fused"},
        std::vector<Instruction>{{"literal", 1}, {"load", 0}, {"-", 0}}
    );
    epilogue.costs.emplace(
        "bias_add",
        eq::OperatorCost{"direct", {"fused"}, {}, one, split, split}
    );
    eq::TensorExpression biased{
        {{{"var", {}, "X"}, {4, 4}, false},
         {{"param", {}, "W"}, {4, 4}, true},
         {{"matmul", {0, 1}}, {4, 4}, false},
         {{"param", {}, "b"}, {4}, true},
         {{"bias_add", {2, 3}}, {4, 4}, false},
         {{"add", {2, 4}}, {4, 4}, false}},
        4
    };
    const auto single = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(single.baseline.kernels == 1 && single.candidate.kernels == 1);
    biased.root = 5;
    const auto both = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(both.baseline.kernels == 3 && both.candidate.kernels == 3);

    biased.values.pop_back();
    biased.values.push_back({{"param", {}, "c"}, {4}, true});
    biased.values.push_back({{"bias_add", {2, 5}}, {4, 4}, false});
    biased.values.push_back({{"add", {4, 6}}, {4, 4}, false});
    biased.root = 7;
    epilogue.joint.schedule_trials = 1;
    const auto partial = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(partial.joint.schedule_trials == 1 && partial.joint.schedule_limit);
    assert(partial.baseline.kernels == 4 && partial.candidate.kernels == 3);
    assert(partial.candidate.rescheduled && partial.candidate.work == partial.baseline.work + 64);
    assert(partial.candidate.steps[2].action == eq::Action::Inline);
    assert(partial.candidate.steps[4].action == eq::Action::Epilogue);
    assert(partial.candidate.steps[6].action == eq::Action::Epilogue);
    epilogue.joint.schedule_trials = 3;
    const auto full = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(full.joint.schedule_trials == 3 && !full.joint.schedule_limit);
    assert(full.candidate.wall_us == partial.candidate.wall_us);
    epilogue.joint.timeout_ms = 0;
    const auto timeout = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(timeout.joint.schedule_deadline && !timeout.joint.schedule_trials);
    assert(timeout.candidate.wall_us == timeout.baseline.wall_us);
}

inline void
check(
    eq::SearchPolicy policy,
    const eq::Target& target,
    const eq::ErrorBudget& budget,
    const eq::Amplification& unstable
) {
    policy.costs.emplace("softmax", policy.costs.at("add"));
    policy.costs.emplace("outputs", policy.costs.at("add"));
    eq::TensorExpression x{
        {{{"var", {}, "A"}, {384, 256}, false},
         {{"var", {}, "B"}, {256, 256}, false},
         {{"var", {}, "C"}, {256, 256}, false},
         {{"var", {}, "D"}, {256, 256}, false},
         {{"matmul", {1, 2}}, {256, 256}, false},
         {{"matmul", {0, 4}}, {384, 256}, false},
         {{"matmul", {1, 3}}, {256, 256}, false},
         {{"matmul", {0, 6}}, {384, 256}, false},
         {{"softmax", {7}}, {384, 256}, false},
         {{"add", {5, 8}}, {384, 256}, false}},
        9
    };
    const auto solve = [&] { return eq::discover(x, policy, target, budget, false, 200); };
    const auto optimum = oracle(x, policy, target, budget);
    const auto result = solve();
    assert(result.joint.stop == eq::JointStop::Exhausted);
    assert(result.joint.improved_local && !result.retained_input);
    assert(result.joint.scored == 9 && result.joint.trials == 9);
    assert(result.candidate.wall_us == optimum && optimum < result.baseline.wall_us);
    assert(result.candidate.kernels == 5 && result.selected.values.size() == 9);
    assert(
        eq::discover(result.selected, policy, target, budget, false, 200).baseline.wall_us
        == optimum
    );

    policy.joint.trials = 0;
    const auto local = solve();
    assert(local.joint.stop == eq::JointStop::Disabled && local.candidate.wall_us > optimum);
    policy.joint.trials = 1;
    const auto partial = solve();
    assert(partial.joint.stop == eq::JointStop::TrialLimit && partial.joint.trials == 1);
    assert(partial.candidate.wall_us == optimum); // shared alternatives ordered first
    policy.joint.visits = 1;
    const auto cut = solve();
    assert(cut.joint.stop == eq::JointStop::VisitLimit && cut.joint.visits == 1);
    assert(!cut.joint.scored && cut.candidate.wall_us == local.candidate.wall_us);
    policy.joint.timeout_ms = 0;
    assert(solve().joint.stop == eq::JointStop::Deadline);
    policy.joint = {};

    // A synthetic tuple root keeps dissimilar outputs and a repeated value
    // reachable. Only one consistent realization of the repeated class is legal.
    x.values.back().term = {"outputs", {5, 8, 5}};
    x.values[3].shape.back() = x.values[6].shape.back() = 240;
    x.values[7].shape.back() = x.values[8].shape.back() = 240;
    const auto multi = solve();
    assert(multi.candidate.wall_us == oracle(x, policy, target, budget));
    const auto& tuple = multi.selected.values[multi.selected.root].term.inputs;
    assert(tuple.front() == tuple.back());
    policy.amplification.emplace("matmul_reassoc", unstable);
    const auto blocked = solve();
    assert(blocked.candidate.wall_us == oracle(x, policy, target, budget));
    assert(blocked.candidate.wall_us == blocked.baseline.wall_us);
    assert(!blocked.rejected.empty() && blocked.joint.scored == 1);
}
} // namespace joint_cases
