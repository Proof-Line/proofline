#pragma once

#include "proofline/compiler.hpp"

#include <algorithm>
#include <limits>

namespace proofline::transformation::product_frontier {
using compiler::Index;

// Every implementation of a subproduct leaves the same size result.
// Alternatives occupy a contiguous range in the arena; its first n slots
// are the resident inputs. The common final output is outside the budget.
struct Range {
    Index begin{}, end{};
    double output{};
};

enum class Order { LeftFirst, RightFirst };

// Score must be additive and ordered, with a zero default value.
template <class Score>
struct State {
    double peak{};
    Score score{};
    Index first{}, second{}; // Evaluation order, not operand order.
    Order order{Order::LeftFirst};
};

// Increasing peak, strictly decreasing score. Ties keep the earlier split.
template <class Score>
void
offer(std::vector<State<Score>>& frontier, State<Score> candidate) {
    const auto at = std::lower_bound(
        frontier.begin(),
        frontier.end(),
        candidate.peak,
        [](const State<Score>& state, double peak) { return state.peak < peak; }
    );
    if (at != frontier.begin() && (at - 1)->score <= candidate.score)
        return;
    if (at != frontier.end() && at->peak == candidate.peak && at->score <= candidate.score)
        return;
    if (at == frontier.end() || at->score < candidate.score) {
        frontier.insert(at, candidate);
        return;
    }
    *at = candidate;
    auto next = at + 1;
    while (next != frontier.end() && next->score >= candidate.score)
        ++next;
    frontier.erase(at + 1, next);
}

template <class Score>
void
join(
    std::vector<State<Score>>& frontier,
    const std::vector<State<Score>>& arena,
    Range left,
    Range right,
    double output,
    std::pair<Score, double> price,
    Order order = Order::LeftFirst
) {
    const auto& [score, workspace] = price;
    if (order == Order::RightFirst)
        std::swap(left, right);
    Index l = left.begin, r = right.begin;
    double peak = std::max(
        {arena[l].peak,
         left.output + arena[r].peak,
         left.output + right.output + output + workspace}
    );
    // At a fixed parent budget each child independently chooses its fastest
    // affordable state. Keep the first result alive throughout the second child.
    // Sweep their breakpoints once instead of enumerating all pairs.
    for (;;) {
        while (l + 1 < left.end && arena[l + 1].peak <= peak)
            ++l;
        while (r + 1 < right.end && left.output + arena[r + 1].peak <= peak)
            ++r;
        offer(frontier, {peak, arena[l].score + arena[r].score + score, l, r, order});
        if (l + 1 == left.end && r + 1 == right.end)
            return;
        constexpr double infinity = std::numeric_limits<double>::infinity();
        peak = std::min(
            l + 1 < left.end ? arena[l + 1].peak : infinity,
            r + 1 < right.end ? left.output + arena[r + 1].peak : infinity
        );
    }
}

template <class Score>
std::vector<compiler::Edge>
schedule(const std::vector<State<Score>>& arena, Index factors, Index root) {
    std::vector<compiler::Edge> steps;
    steps.reserve(factors - 1);

    struct Visit {
        Index node;
        bool emit;
    };

    std::vector<Visit> pending{{root, false}};
    std::vector<Index> slots;
    while (!pending.empty()) {
        const auto [node, emit] = pending.back();
        pending.pop_back();
        if (node < factors) {
            slots.push_back(node);
        } else if (emit) {
            const Index second = slots.back();
            slots.pop_back();
            auto& [lhs, rhs] = steps.emplace_back(slots.back(), second);
            if (arena[node].order == Order::RightFirst)
                std::swap(lhs, rhs);
            slots.back() = factors + steps.size() - 1;
        } else {
            pending.push_back({node, true});
            pending.push_back({arena[node].second, false});
            pending.push_back({arena[node].first, false});
        }
    }
    return steps;
}
} // namespace proofline::transformation::product_frontier
