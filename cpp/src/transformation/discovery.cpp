#include "proofline/discovery.hpp"
#include "product_frontier.hpp"
#include "proofline/foundation/compensated_sum.hpp"
#include "proofline/liveness.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace proofline::discovery {
namespace {
using Axes = std::uint64_t;
using Subset = std::size_t;
enum class Objective { Work, Latency };

struct Tensor {
    Axes axes;
    double bytes;
    std::string order;
};

struct Operand {
    Tensor tensor;
    std::size_t id;
};

std::size_t
position(const std::vector<Operand>& live, std::size_t id) {
    const auto it = std::ranges::find(live, id, &Operand::id);
    if (it == live.end())
        throw std::invalid_argument("Contraction input is not live");
    return static_cast<std::size_t>(it - live.begin());
}

// At the launch floor many trees tie on time. Break ties on traffic
// and then work, not on the grouping of the floating-point additions.
auto
latency_key(const Cost& cost) {
    return std::tuple{cost.wall_us, cost.traffic, cost.work};
}

// Keep the low-order parts across subtree merges, including when the
// public Cost of a child would round them away. Fold replay uses the
// same accumulator for the emitted step order.
struct Total {
    foundation::CompensatedSum work, traffic;
    roofline::SerialDemand active;
    const Machine* machine{}; // All nonempty totals belong to one Contractions instance.

    Total() = default;

    Total(const Machine& rates, double flops, double bytes)
        : machine(&rates) {
        work.add(flops);
        traffic.add(bytes);
        const auto bound = roofline::evaluate(
            flops,
            bytes,
            1,
            rates.throughput,
            rates.bandwidth,
            rates.step_seconds
        );
        active.add(bound, flops, bytes, 1);
    }

    Cost
    value() const {
        if (!machine)
            return {};
        const auto us =
            active.microseconds(machine->throughput, machine->bandwidth, machine->step_seconds);
        if (!std::isfinite(us) || !std::isfinite(work.value()) || !std::isfinite(traffic.value()))
            throw std::overflow_error("Non-finite contraction cost");
        return {work.value(), traffic.value(), us};
    }

    auto
    operator<=>(const Total& other) const {
        return latency_key(value()) <=> latency_key(other.value());
    }

    friend Total
    operator+(Total a, const Total& b) {
        if (!a.machine)
            return b;
        a.work.add(b.work);
        a.traffic.add(b.traffic);
        a.active.add(b.active);
        return a;
    }
};

struct State {
    Total total;
    Subset left{};
};

struct Cell {
    Tensor tensor;
    std::array<State, 2> optima;
};

bool
improves(const Cost& trial, const Cost& incumbent, Objective objective) {
    if (objective == Objective::Latency)
        return latency_key(trial) < latency_key(incumbent);
    return trial.work < incumbent.work
           || (trial.work == incumbent.work && trial.wall_us < incumbent.wall_us);
}

// Fix the lowest operand on the left. Descending submask order is
// the final tie break for identical objective tuples.
template <class Visit>
void
splits(Subset set, Visit visit) {
    const Subset first = set & (~set + 1);
    for (Subset left = (set - 1) & set; left != 0; left = (left - 1) & set)
        if (left & first)
            visit(left, set ^ left);
}

class Contractions {
    Machine machine;
    std::array<Axes, 256> symbols{};
    std::array<double, 52> extents{};
    std::string order;
    std::vector<Tensor> inputs;
    Tensor target{};

    Axes
    bit(char axis) const {
        return symbols[static_cast<unsigned char>(axis)];
    }

    double
    elements(Axes mask) const {
        double result = 1;
        while (mask != 0) {
            result *= extents[std::countr_zero(mask)];
            mask &= mask - 1;
        }
        return result;
    }

    // Axis order matters for generated code. Keep it out of the exponential
    // search loop: only ordered reconstruction needs actual strings.
    std::string
    project(Axes mask, std::string_view names) const {
        std::string result;
        for (char name : names) {
            if ((mask & bit(name)) != 0) {
                result += name;
                mask &= ~bit(name);
            }
        }
        return result;
    }

    Total
    pair(const Tensor& a, const Tensor& b, const Tensor& out) const {
        const Axes axes = a.axes | b.axes;
        const double work = elements(axes) * (axes == out.axes ? 1 : 2);
        return {machine, work, a.bytes + b.bytes + out.bytes};
    }

    struct Selection {
        std::size_t lhs, rhs;
        Tensor result;
        Total total;
    };

    Selection
    select_pair(
        const std::vector<Operand>& active,
        std::optional<Objective> greedy,
        const Join* join
    ) const {
        // An axis referenced three or more times always survives a binary
        // contraction. With two references, it can disappear only if both
        // belong to this pair and it is not an output axis.
        Axes seen = 0, twice = 0, always = target.axes;
        for (const Operand& operand : active) {
            always |= twice & operand.tensor.axes;
            twice |= seen & operand.tensor.axes;
            seen |= operand.tensor.axes;
        }
        const auto evaluate = [&](std::size_t i, std::size_t j) {
            const Tensor& a = active[i].tensor;
            const Tensor& b = active[j].tensor;
            const Axes axes = (a.axes | b.axes) & (always | (twice & (a.axes ^ b.axes)));
            const Tensor out{axes, elements(axes) * machine.element_bytes, {}};
            return Selection{i, j, out, pair(a, b, out)};
        };
        if (join) {
            if (join->lhs == join->rhs)
                throw std::invalid_argument("A join requires two distinct live inputs");
            return evaluate(position(active, join->lhs), position(active, join->rhs));
        }
        Selection best = evaluate(0, 1);
        if (!greedy)
            return best;

        for (std::size_t i = 0; i < active.size(); ++i) {
            for (std::size_t j = i + 1; j < active.size(); ++j) {
                const auto trial = evaluate(i, j);
                // Greedy work search retains its first minimum.
                const bool better = *greedy == Objective::Work
                                        ? trial.total.work.value() < best.total.work.value()
                                        : trial.total < best.total;
                if (better)
                    best = trial;
            }
        }
        return best;
    }

    void
    record(Path& path, Step step, Axes axes) const {
        path.width = std::max(path.width, std::popcount(axes) - 1);
        path.intermediate_bytes = std::max(path.intermediate_bytes, step.temporary_bytes);
        path.steps.push_back(std::move(step));
    }

    void
    measure_peak(Path& path) const {
        // Reuse the DAG last-use rule on the emitted schedule. Only steps
        // allocate temporaries; the prepared operands are outside this cut.
        std::vector<liveness::Allocation> nodes;
        nodes.reserve(path.steps.size());
        for (const Step& step : path.steps) {
            const auto index = static_cast<graph::Id>(nodes.size());
            nodes.push_back({index, {}, step.temporary_bytes, false, false});
            for (const auto id : {std::optional{step.lhs}, step.rhs})
                if (id && *id >= inputs.size())
                    nodes.back().parents.push_back(static_cast<graph::Id>(*id - inputs.size()));
        }
        const auto peak = liveness::peak_live(nodes, {});
        path.peak_live_bytes = peak.bytes;
        path.peak_live_step = peak.node;
    }

    std::size_t
    reconstruct(
        Path& path,
        const std::vector<Cell>& table,
        Subset set,
        std::size_t objective
    ) const {
        const Cell& entry = table[set];
        const State& state = entry.optima[objective];
        const Tensor& result = entry.tensor;
        if (state.left == 0) {
            const std::size_t id = std::countr_zero(set);
            const Cost unary = state.total.value();
            if (unary.work == 0) {
                return id;
            }
            record(path, {id, std::nullopt, result.order, unary, result.bytes}, inputs[id].axes);
        } else {
            const Subset right = set ^ state.left;
            const std::size_t lhs = reconstruct(path, table, state.left, objective);
            const std::size_t rhs = reconstruct(path, table, right, objective);
            const Tensor& a = table[state.left].tensor;
            const Tensor& b = table[right].tensor;
            const bool last = set + 1 == table.size();
            const std::string name = last ? target.order : project(result.axes, a.order + b.order);
            record(
                path,
                {lhs, rhs, name, pair(a, b, result).value(), last ? 0 : result.bytes},
                a.axes | b.axes
            );
        }
        return inputs.size() + path.steps.size() - 1;
    }

    std::vector<Axes>
    referenced_axes() const {
        if (inputs.size() >= std::numeric_limits<Subset>::digits) {
            throw std::length_error("Too many operands for subset DP; lower exact_operand_limit");
        }
        const Subset all = (Subset{1} << inputs.size()) - 1;
        std::vector<Axes> referenced(all + 1);
        for (Subset set = 1; set <= all; ++set) {
            const Subset first = set & (~set + 1);
            referenced[set] = referenced[set ^ first] | inputs[std::countr_zero(set)].axes;
        }
        return referenced;
    }

    // Subproducts expose exactly the axes needed by the complement or
    // target. Binary-only search keeps original leaves until their join.
    Tensor
    subproduct(Subset set, std::span<const Axes> referenced) const {
        const Subset all = referenced.size() - 1;
        const Axes live = referenced[set] & (target.axes | referenced[all ^ set]);
        return {live, elements(live) * machine.element_bytes, project(live, order)};
    }

public:
    Contractions(
        const std::vector<std::string>& operands,
        const std::string& output,
        const std::unordered_map<char, double>& dimensions,
        Machine rates,
        std::span<const double> operand_bytes
    )
        : machine(rates) {
        if (operands.empty()
            || !(rates.throughput > 0)
            || !(rates.bandwidth > 0)
            || !(rates.element_bytes > 0)
            || !(rates.step_seconds >= 0)) {
            throw std::invalid_argument("Invalid contraction inputs or machine rates");
        }
        if (!operand_bytes.empty() && operand_bytes.size() != operands.size())
            throw std::invalid_argument("Expected one element width per contraction operand");
        for (const std::string& sub : operands) {
            Axes mask = 0;
            double volume = 1;
            for (char name : sub) {
                if (bit(name) == 0) {
                    if (order.size() >= extents.size() || !dimensions.contains(name)) {
                        throw std::invalid_argument("Unknown or excessive einsum axis");
                    }
                    const double extent = dimensions.at(name);
                    if (extent <= 0 || !std::isfinite(extent) || std::trunc(extent) != extent) {
                        throw std::invalid_argument("Expected a positive integral dimension");
                    }
                    symbols[static_cast<unsigned char>(name)] = Axes{1} << order.size();
                    extents[order.size()] = extent;
                    order += name;
                }
                mask |= bit(name);
                volume *= dimensions.at(name);
            }
            // Read the entire operand even when extracting a diagonal.
            const double width =
                operand_bytes.empty() ? machine.element_bytes : operand_bytes[inputs.size()];
            if (!(width > 0 && std::isfinite(width)))
                throw std::invalid_argument("Invalid contraction operand width");
            inputs.push_back({mask, volume * width, sub});
        }
        for (char name : output) {
            if (bit(name) == 0 || (target.axes & bit(name)) != 0) {
                throw std::invalid_argument("Unknown or repeated output axis");
            }
            target.axes |= bit(name);
        }
        target.order = output;
        target.bytes = elements(target.axes) * machine.element_bytes;
    }

    std::array<Path, 2>
    exact() const {
        const auto referenced = referenced_axes();
        const Subset all = referenced.size() - 1;
        std::vector<Cell> table(all + 1);
        for (Subset set = 1; set <= all; ++set) {
            Cell& cell = table[set];
            cell.tensor = subproduct(set, referenced);
            Tensor& sub = cell.tensor;
            if (std::has_single_bit(set)) {
                const Tensor& original = inputs[std::countr_zero(set)];
                if (original.axes != sub.axes || original.order.size() != sub.order.size()) {
                    const Total unary{machine, elements(original.axes), original.bytes + sub.bytes};
                    cell.optima.fill({unary, 0});
                } else {
                    sub = original;
                }
                continue;
            }

            splits(set, [&](Subset left, Subset right) {
                const Cell& a = table[left];
                const Cell& b = table[right];
                const Total local = pair(a.tensor, b.tensor, sub);
                for (std::size_t i = 0; i != cell.optima.size(); ++i) {
                    const Total total = a.optima[i].total + b.optima[i].total + local;
                    State& best = cell.optima[i];
                    if (best.left == 0
                        || improves(total.value(), best.total.value(), static_cast<Objective>(i))) {
                        best = {total, left};
                    }
                }
            });
        }
        std::array<Path, 2> paths;
        for (std::size_t i = 0; i < paths.size(); ++i) {
            paths[i].total = table[all].optima[i].total.value();
            reconstruct(paths[i], table, all, i);
            measure_peak(paths[i]);
        }
        return paths;
    }

    std::vector<Path>
    frontier() const {
        namespace pf = transformation::product_frontier;
        if (inputs.size() < 2)
            throw std::invalid_argument("A binary frontier requires at least two operands");

        const auto referenced = referenced_axes();
        const Subset all = referenced.size() - 1;
        std::vector<Tensor> factors(all + 1);
        std::vector<pf::Range> table(all + 1);
        std::vector<pf::State<Total>> arena(inputs.size()), choices;
        for (Subset set = 1; set <= all; ++set) {
            if (std::has_single_bit(set)) {
                const std::size_t id = std::countr_zero(set);
                factors[set] = inputs[id];
                table[set] = {id, id + 1, 0};
                continue;
            }
            factors[set] = subproduct(set, referenced);
            const double bytes = set == all ? 0 : factors[set].bytes;
            choices.clear();
            splits(set, [&](Subset left, Subset right) {
                const auto a = table[left], b = table[right];
                const Total local = pair(factors[left], factors[right], factors[set]);
                // Only logical factors are budgeted, not kernel workspace.
                const auto price = std::pair{local, 0.};
                pf::join(choices, arena, a, b, bytes, price);
                if (a.output && b.output)
                    pf::join(choices, arena, a, b, bytes, price, pf::Order::RightFirst);
            });
            table[set] = {arena.size(), arena.size() + choices.size(), bytes};
            arena.insert(arena.end(), choices.begin(), choices.end());
        }

        // Rebind the winning schedules through the same live-factor check,
        // axis ordering and cost replay as a hand-specified plan.
        std::vector<Path> paths;
        for (std::size_t i = table[all].begin; i < table[all].end; ++i) {
            std::vector<Join> joins;
            for (const auto& [a, b] : pf::schedule(arena, inputs.size(), i))
                joins.push_back({a, b, std::nullopt});
            paths.push_back(fold(std::nullopt, std::span<const Join>(joins)));
        }
        return paths;
    }

    Path
    fold(
        std::optional<Objective> greedy,
        std::optional<std::span<const Join>> prescribed = std::nullopt
    ) const {
        if (prescribed && prescribed->size() != inputs.size() - 1)
            throw std::invalid_argument("Expected a complete binary contraction order");
        Path path;
        if (inputs.size() == 1) {
            const Total unary{machine, elements(inputs[0].axes), inputs[0].bytes + target.bytes};
            path.total = unary.value();
            record(path, {0, std::nullopt, target.order, path.total}, inputs[0].axes);
            return path;
        }

        Total total;
        std::vector<Operand> active;
        for (const Tensor& tensor : inputs) {
            active.push_back({tensor, active.size()});
        }
        while (active.size() > 1) {
            const Join* join = prescribed ? &(*prescribed)[path.steps.size()] : nullptr;
            auto [lhs, rhs, result, best] = select_pair(active, greedy, join);
            const Operand& a = active[lhs];
            const Operand& b = active[rhs];
            const bool last = active.size() == 2;
            result.order = last && !greedy ? target.order
                                           : project(result.axes, a.tensor.order + b.tensor.order);
            if (join && join->output) {
                const auto& requested = *join->output;
                if (requested.size() != result.order.size()
                    || project(result.axes, requested) != requested
                    || (last && requested != target.order))
                    throw std::invalid_argument("Invalid contraction output order");
                result.order = requested;
            }
            total = total + best;
            record(
                path,
                {a.id, b.id, result.order, best.value(), last ? 0 : result.bytes},
                a.tensor.axes | b.tensor.axes
            );
            const std::size_t id = inputs.size() + path.steps.size() - 1;
            active.erase(active.begin() + std::max(lhs, rhs));
            if (greedy || join) {
                active.erase(active.begin() + std::min(lhs, rhs));
                active.push_back({std::move(result), id});
            } else {
                active[0] = {std::move(result), id};
            }
        }
        path.total = total.value();
        if (active.front().tensor.order != target.order) {
            Step view{active.front().id, std::nullopt, target.order, {}};
            view.modeled_launches = 0;
            path.steps.push_back(std::move(view));
        }
        measure_peak(path);
        return path;
    }
};
} // namespace

std::array<Path, 3>
contract(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact
) {
    return contract_with_widths(operands, output, dimensions, machine, exact, {});
}

std::array<Path, 3>
contract_with_widths(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact,
    std::span<const double> operand_bytes
) {
    const Contractions problem(operands, output, dimensions, machine, operand_bytes);
    Path baseline = problem.fold(std::nullopt);
    if (operands.size() <= 2) {
        return {baseline, baseline, baseline};
    }
    if (exact) {
        auto [arithmetic, latency] = problem.exact();
        return {std::move(baseline), std::move(arithmetic), std::move(latency)};
    }
    return {std::move(baseline), problem.fold(Objective::Work), problem.fold(Objective::Latency)};
}

Path
price_joins(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    const std::vector<double>& operand_bytes,
    const std::vector<Join>& joins
) {
    const Contractions problem(operands, output, dimensions, machine, operand_bytes);
    return problem.fold(std::nullopt, std::span<const Join>(joins));
}

std::vector<Path>
binary_frontier(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    std::span<const double> operand_bytes
) {
    return Contractions(operands, output, dimensions, machine, operand_bytes).frontier();
}

std::vector<double>
balance_tiles(
    std::vector<double> tiles,
    const std::vector<double>& limits,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<double>& budgets,
    std::size_t fill_rounds,
    std::size_t balance_rounds,
    double tolerance
) {
    if (tiles.size() != limits.size() || projections.size() != budgets.size()) {
        throw std::invalid_argument("Mismatched dimension or projection limits");
    }
    std::vector<std::vector<std::size_t>> consumers(tiles.size());
    for (std::size_t j = 0; j < projections.size(); ++j) {
        for (std::size_t axis : projections[j]) {
            consumers.at(axis).push_back(j);
        }
    }
    const auto slack = [&](std::size_t dst, std::size_t src) {
        double value = limits[dst] - tiles[dst];
        for (std::size_t j : consumers[dst]) {
            double used = 0;
            bool neutral = false;
            for (std::size_t axis : projections[j]) {
                used += tiles[axis];
                neutral |= axis == src;
            }
            if (!neutral) {
                value = std::min(value, budgets[j] - used);
            }
        }
        return value;
    };
    for (std::size_t round = 0; round < fill_rounds; ++round) {
        bool changed = false;
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            const double growth = slack(i, tiles.size());
            if (growth > tolerance) {
                tiles[i] += growth;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }
    for (std::size_t round = 0; round < balance_rounds; ++round) {
        bool changed = false;
        for (std::size_t src = 0; src < tiles.size(); ++src) {
            for (std::size_t dst = 0; dst < tiles.size(); ++dst) {
                const double half = (tiles[src] - tiles[dst]) * 0.5;
                if (half <= tolerance) {
                    continue;
                }
                const double delta = std::min(half, slack(dst, src));
                if (delta > tolerance) {
                    tiles[src] -= delta;
                    tiles[dst] += delta;
                    changed = true;
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    return tiles;
}
} // namespace proofline::discovery
