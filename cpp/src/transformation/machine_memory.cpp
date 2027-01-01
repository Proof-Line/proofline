#include "machine_memory.hpp"
#include "product_frontier.hpp"

#include <stdexcept>

namespace proofline::transformation::machine {
std::vector<MemoryOrder>
memory_orders(compiler::Index factors, const Storage& bytes, const Price& price) {
    using compiler::Index;
    using Interval = product_frontier::Range;
    using State = product_frontier::State<double>;
    if (factors == 0)
        return {};
    if (factors > std::vector<Interval>().max_size() / factors)
        throw std::length_error("matrix product interval table exceeds addressable size");
    std::vector<Interval> table(factors * factors);
    const auto interval = [&](Index i, Index j) -> Interval& { return table[i * factors + j - 1]; };
    std::vector<State> arena(factors);
    std::vector<State> frontier;
    for (Index i = 0; i < factors; ++i)
        interval(i, i + 1) = {i, i + 1, 0};
    for (Index length = 2; length <= factors; ++length) {
        for (Index i = 0; i + length <= factors; ++i) {
            const Index j = i + length;
            const double output = length == factors ? 0 : bytes(i, j);
            frontier.clear();
            for (Index k = i + 1; k < j; ++k)
                join(frontier, arena, interval(i, k), interval(k, j), output, price(i, k, j));
            interval(i, j) = {arena.size(), arena.size() + frontier.size(), output};
            arena.insert(arena.end(), frontier.begin(), frontier.end());
        }
    }
    const Interval root = interval(0, factors);
    std::vector<MemoryOrder> orders;
    orders.reserve(root.end - root.begin);
    for (Index index = root.begin; index < root.end; ++index) {
        const auto& state = arena[index];
        orders.push_back(
            {product_frontier::schedule(arena, factors, index), state.peak, state.score}
        );
    }
    return orders;
}
} // namespace proofline::transformation::machine
