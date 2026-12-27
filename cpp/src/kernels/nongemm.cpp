#include "proofline/nongemm.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::nongemm {
namespace {
Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

// A resource gets credit only for stages where it was the bottleneck.
// Resolving ties by first win preserves the report's stable ordering.
template <std::size_t N>
class Attribution {
    std::array<double, N> totals{};
    std::array<std::size_t, N> first{};
    std::size_t ordinal{};

public:
    template <std::size_t Width>
    double
    add(const std::array<double, Width>& terms, std::size_t offset = 0) {
        const auto best = std::max_element(terms.begin(), terms.end());
        const std::size_t index = static_cast<std::size_t>(best - terms.begin()) + offset;
        if (first[index] == 0)
            first[index] = ++ordinal;
        totals[index] += *best;
        return *best;
    }

    [[nodiscard]] std::size_t
    winner() const {
        std::size_t best = 0;
        for (std::size_t j = 1; j < N; ++j) {
            if (totals[j] > totals[best]
                || (totals[j] == totals[best]
                    && first[j] != 0
                    && (first[best] == 0 || first[j] < first[best])))
                best = j;
        }
        return best;
    }
};
} // namespace

Capacity
capacity(
    const occupancy::Limits& limits,
    occupancy::Count threads,
    occupancy::Count register_limit,
    occupancy::Count reserve,
    occupancy::Count shared_registers,
    double scratch,
    double bytes_per_element
) {
    using Size = occupancy::Count;
    constexpr Size maximum = std::numeric_limits<Size>::max();
    if (threads <= 0
        || register_limit < 0
        || reserve < 0
        || shared_registers <= 0
        || !(bytes_per_element > 0)
        || !(scratch >= 0))
        throw std::invalid_argument("invalid row capacity inputs");
    // The row query budgets raw registers; the allocator independently
    // quantizes whole warps, including the final partially populated one.
    const Size registers =
        std::min(register_limit, occupancy::register_capacity_for_threads(limits, threads));
    const Size shared = occupancy::shared_capacity(limits);
    if (!registers || scratch > limits.smem_per_cta)
        return {};
    // Fractional custom caps apply before rounding the allocation. In the
    // one-byte gap above the integral ceiling, only scratch can fit.
    if (scratch > shared && occupancy::evaluate(limits, {registers, threads, scratch}).infeasible)
        return {};
    const Size per_thread = std::max<Size>(0, registers - reserve);
    if (per_thread > maximum / threads)
        throw std::overflow_error("row register capacity exceeds 64-bit count");
    // The shared path can always issue scalar loads. Scratch and staged
    // data share one allocation, with integral bytes for the staged data.
    if (shared_registers > registers || scratch >= shared)
        return {per_thread * threads, 0};
    double payload = std::floor(shared - scratch);
    // Fractional custom CTA caps apply before SM rounding. At the single
    // boundary byte, the rounded SM allocation decides which side wins.
    if (scratch != std::floor(scratch)
        && scratch + payload + 1 <= limits.smem_per_cta
        && !occupancy::evaluate(limits, {shared_registers, threads, scratch + payload + 1})
                .infeasible)
        ++payload;
    const double elements = payload / bytes_per_element;
    if (elements >= static_cast<double>(maximum))
        throw std::overflow_error("row shared capacity exceeds 64-bit count");
    Size staged = static_cast<Size>(elements);
    // For non-binary storage prices the quotient and the forward product
    // can round in opposite directions at an integral element boundary.
    if (staged * bytes_per_element > payload)
        --staged;
    else if ((staged + 1) * bytes_per_element <= payload)
        ++staged;
    return {per_thread * threads, staged};
}

std::optional<LowerBound>
causal_floor(
    Count query,
    Count keys,
    Count rows,
    Count columns,
    Count splits,
    Count groups,
    Count processors
) {
    if (!query || !keys || !rows || !columns || !splits || !groups || !processors)
        throw std::invalid_argument("attention geometry must be positive");
    const Count blocks = divide_up(query, rows);
    const Count tiles = divide_up(keys, columns);
    // Compare the conservative product bound without ever computing an overflowing product.
    Count room = std::numeric_limits<Count>::max();
    if (columns == room)
        return std::nullopt;
    for (const Count factor :
         {blocks, splits, groups, divide_up(tiles, splits), rows, columns + 1}) {
        if (factor > room)
            return std::nullopt;
        room /= factor;
    }
    LowerBound best{};
    // A shard has >= t tiles iff it includes its (t-1)-th round-robin key.
    // Invert the causal mask per key threshold, rather than scan the query blocks.
    Count level = 0;
    Count shards = 0;
    for (Count col = 0; col < tiles; ++col) {
        const Count remaining = keys - col * columns;
        const Count masked = query > remaining ? (query - remaining) / rows : 0;
        shards += blocks - masked;
        if ((col + 1) % splits == 0 || col + 1 == tiles) {
            ++level;
            const Count waves = divide_up(shards * groups, processors);
            best.tiles = std::max(best.tiles, waves * level);
            best.scalar_ops =
                std::max(best.scalar_ops, waves * rows * (level * columns + level - 1));
            shards = 0;
        }
    }
    return best;
}

Overlap
overlap(const Machine& machine, const WorkOrder& order) {
    const double mma = std::max(
        order.tensor_work / machine.tensor_rate / order.efficiency * order.imbalance,
        order.per_processor_tensor / (machine.tensor_rate / machine.processors)
    );
    const double scalar = std::max(
        order.scalar_work / machine.scalar_rate / order.efficiency * order.imbalance,
        order.per_processor_scalar / (machine.scalar_rate / machine.processors)
    );
    return {std::max(mma, scalar) + order.exposed_fraction * std::min(mma, scalar), mma, scalar};
}

Sequence
grouped(
    const Machine& machine,
    std::span<const Projection> projections,
    std::span<const std::size_t> order,
    double up_weight_bytes,
    double down_weight_bytes
) {
    Attribution<3> attribution;
    Sequence result{};
    result.durations.reserve(2 * order.size());
    double issued = 0.0;
    double slots = 0.0;
    for (const std::size_t id : order) {
        if (id >= projections.size())
            throw std::invalid_argument("expert index outside work table");
        const Projection& p = projections[id];
        const double up = attribution.add(
            std::array{
                (up_weight_bytes + p.activation_bytes) / machine.bandwidth,
                p.up_slot_flops / machine.tensor_rate,
                machine.launch
            }
        );
        const double down = attribution.add(
            std::array{
                (down_weight_bytes + p.activation_bytes) / machine.bandwidth,
                p.down_slot_flops / machine.tensor_rate,
                machine.launch
            }
        );
        result.durations.push_back(up);
        result.durations.push_back(down);
        issued += p.up_flops + p.down_flops;
        slots += p.up_slot_flops + p.down_slot_flops;
    }
    result.efficiency = slots > 0 ? issued / slots : 0;
    result.binding = attribution.winner();
    return result;
}

double
WaveShape::floor(double per_element, double per_block) const {
    const double long_work = long_waves * (long_width * per_element + per_block);
    const double tail_work =
        tail_width > 0 ? active_waves * (tail_width * per_element + per_block) : 0;
    return std::max({long_work, tail_work, all_waves * per_block});
}

Duration
reduction(
    const Machine& machine,
    const WaveShape& geometry,
    const Work& local,
    const std::optional<Work>& merge,
    bool scalar_output
) {
    Attribution<8> attribution;
    const auto charge = [&](const Work& work, bool independent) {
        const double mem = work.bytes / machine.bandwidth / work.memory_efficiency;
        const double alu = std::max(
            work.alu / machine.alu_rate / work.compute_efficiency,
            geometry.floor(work.alu_per_element, work.alu_per_block)
                / (machine.alu_rate / machine.processors)
        );
        const double sfu = std::max(
            work.scalar / machine.scalar_rate / work.compute_efficiency,
            geometry.floor(work.scalar_per_element, work.scalar_per_block)
                / (machine.scalar_rate / machine.processors)
        );
        if (independent)
            return attribution.add(std::array{mem, alu, sfu, machine.launch}, 4);
        return attribution.add(std::array{mem, sfu, alu, machine.launch});
    };
    double duration = charge(local, false);
    if (merge)
        duration += charge(*merge, scalar_output);
    return {duration, attribution.winner()};
}
} // namespace proofline::nongemm
