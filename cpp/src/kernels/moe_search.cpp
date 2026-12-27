#include "moe_geometry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <proofline/kernels/codegen.hpp>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
using Count = nongemm::Count;

// Preserve small tails when many short expert launches follow a long projection.
// Compress into a non-overlapping floating-point expansion, then round the sum
// to nearest-even, as in the original math.fsum timing contract.
double
total(std::vector<double>& terms) {
    std::size_t used = 0;
    for (double x : terms) {
        std::size_t next = 0;
        for (std::size_t j = 0; j < used; ++j) {
            double y = terms[j];
            if (std::abs(x) < std::abs(y))
                std::swap(x, y);
            const double sum = x + y;
            const double residual = y - (sum - x);
            if (residual != 0.)
                terms[next++] = residual;
            x = sum;
        }
        if (!std::isfinite(x))
            throw std::invalid_argument("MoE projection duration exceeds float64 range");
        used = next;
        terms[used++] = x;
    }
    double sum = 0.;
    while (used > 0) {
        const double x = sum;
        const double y = terms[--used];
        sum = x + y;
        const double residual = y - (sum - x);
        if (residual == 0.)
            continue;
        if (used && std::signbit(terms[used - 1]) == std::signbit(residual)) {
            const double twice = 2 * residual;
            const double adjusted = sum + twice;
            if (adjusted - sum == twice)
                sum = adjusted;
        }
        break;
    }
    return sum;
}

// Counts can be wider than the signed physical quantities. Clip only
// the search envelope; work and wave accounting remain exact.
using Limit = occupancy::Count;
constexpr Limit largest = std::numeric_limits<Limit>::max();

Limit
clip(Count value) {
    return static_cast<Limit>(std::min<Count>(largest, value));
}
} // namespace

MoeDomain
moe::domain(const MoeSearch& q, const ProductSpace& space, Count rows, Count columns, Count depth) {
    if (q.register_reserve < 0 || q.atom_k < 1)
        throw std::invalid_argument("invalid MoE search domain");
    for (const auto* axis : {&q.block_m, &q.block_n, &q.block_k, &q.warps, &q.stages})
        if (std::ranges::find(*axis, 0) != axis->end())
            throw std::invalid_argument("MoE tile dimensions and launch counts must be positive");
    for (const double v :
         {q.machine.bandwidth, q.machine.tensor_rate, q.activation_bytes, q.weight_bytes})
        if (!(std::isfinite(v) && v > 0))
            throw std::invalid_argument("MoE rates and element widths must be positive");

    MoeDomain out;
    out.capacity = space.capacity();
    if (q.triton_bytes == 0)
        return out;
    const auto axis =
        [&](const std::vector<Count>& supplied, Limit grain, Count demand, Limit cap) {
            if (!supplied.empty()) {
                if (!q.triton_bytes)
                    return supplied;
                std::vector<Count> valid;
                for (const Count value : supplied)
                    if (std::has_single_bit(value) && value >= static_cast<Count>(grain))
                        valid.push_back(value);
                return valid;
            }
            const auto values = bounded_doublings(grain, clip(demand), cap);
            return std::vector<Count>(values.begin(), values.end());
        };
    // A single CTA shape serves the two differently oriented products.
    // The minimum K panel must hold both mixed-width operands. The M,N
    // dimensions describe warp-level dots, including masked expert tails.
    const double width = q.triton_bytes ? *q.triton_bytes : q.activation_bytes;
    const Limit grain_k = dot_grain(q.atom_k, width == 1. ? 32 : 16);
    if (q.triton_bytes && !std::has_single_bit(static_cast<Count>(grain_k)))
        return out;
    const Limit k_min = q.block_k.empty() ? grain_k : clip(std::ranges::min(q.block_k));
    const Limit m_min = q.block_m.empty() ? 16 : clip(std::ranges::min(q.block_m));
    const Limit n_min = q.block_n.empty() ? 16 : clip(std::ranges::min(q.block_n));
    out.block_m = axis(q.block_m, 16, rows, space.max_rows(n_min, k_min));
    out.block_n = axis(q.block_n, 16, columns, space.max_columns(m_min, k_min));
    out.block_k = axis(q.block_k, grain_k, depth, space.max_depth(m_min, n_min));
    out.warps = axis(q.warps, 1, 0, out.capacity.warps);
    return out;
}

// Warps and stages affect admission alone. Count every legal choice but
// evaluate occupancy only for the first witness of the stable price tie.
std::optional<MoeChoice>
moe::admit(
    const MoeSearch& q,
    const ProductSpace& space,
    Count m,
    Count n,
    std::span<const Count> depths,
    Count depth,
    MoePlan& plan
) {
    const occupancy::Limits& l = q.limits;
    MoeDomain& domain = plan.domain;
    std::optional<MoeChoice> first;
    constexpr std::size_t strategies = 3;
    const Count k = depths.front();
    const ProductPanel panel{clip(m), clip(n), clip(k)};
    Count count = q.stages.size();
    Count accepted_depths = 1;
    Count peak_stages = 0;
    if (q.stages.empty()) {
        // Batch K intervals only when register demand is K-independent.
        // For Triton the caller visits each K with its full operand cost.
        const Count budget = static_cast<Count>(space.max_depth(panel.m, panel.n));
        accepted_depths = 0;
        for (const Count bk : depths) {
            const Count panels = q.async_copy ? 1 + (depth - 1) / bk : 1;
            const Count end = std::min(panels, budget / bk);
            if (!end)
                break;
            ++accepted_depths;
            count += end;
            peak_stages = std::max(peak_stages, end);
        }
        if (!count)
            return {};
    }
    for (const Count warps : domain.warps) {
        if (warps > static_cast<Count>(l.max_threads / l.warp_size))
            continue;
        // The dyadic warp-dot family assigns at least one 16x8 output
        // fragment to every warp. Explicit launch axes retain their own ABI.
        if ((q.triton_bytes || q.warps.empty())
            && warps > static_cast<Count>(dot_warp_limit(panel.m, panel.n)))
            continue;
        const ProductWindow window = space.window(
            panel,
            static_cast<Limit>(warps),
            false,
            q.triton_bytes ? q.register_cap : occupancy::unbounded_registers
        );
        const auto threads = static_cast<Limit>(warps) * l.warp_size;
        const Limit registers = window.registers;
        if (registers > std::min(q.register_cap, l.max_registers_per_thread)) {
            plan.register_rejections += strategies * count;
            continue;
        }
        const auto record = [&](Count stages, Count multiplicity) {
            const double bytes = std::ceil(window.shared_bytes(clip(stages)));
            if (bytes > l.smem_per_cta) {
                plan.shared_rejections += strategies * multiplicity;
                return;
            }
            if (stages > static_cast<Count>(window.max_stages)) {
                plan.residency_rejections += strategies * multiplicity;
                return;
            }
            plan.feasible += strategies * multiplicity;
            domain.max_stages = std::max(domain.max_stages, std::max(stages, peak_stages));
            if (!first) {
                domain.admitted_tiles += accepted_depths;
                const occupancy::Result r = occupancy::evaluate(l, {registers, threads, bytes});
                first = MoeChoice{
                    m,
                    n,
                    k,
                    MoeStrategy::Grouped,
                    warps,
                    stages,
                    registers,
                    r.resident_ctas,
                    bytes,
                    r.occupancy_pct,
                    0,
                    0,
                    0,
                    0
                };
            }
        };
        if (q.stages.empty())
            record(1, count);
        else
            for (const Count stages : q.stages)
                record(stages, 1);
    }
    return first;
}

MoePlan
moe::select(const MoeSearch& q, Work work, std::size_t top_k) {
    if (!top_k || work.expert_order.empty())
        throw std::invalid_argument("invalid MoE search domain");
    for (const double v : {q.machine.launch, work.up_weight_bytes, work.down_weight_bytes})
        if (!(std::isfinite(v) && v >= 0))
            throw std::invalid_argument("invalid MoE launch or projection weights");

    MoePlan plan = std::move(work.plan);
    plan.useful_flops = work.useful_flops;
    plan.weight_bytes = work.expert_order.size() * (work.up_weight_bytes + work.down_weight_bytes);
    plan.compulsory_bytes = plan.weight_bytes + work.activation_bytes + work.activation_bytes;
    plan.floor_seconds = std::max(
        {work.useful_flops / q.machine.tensor_rate,
         plan.compulsory_bytes / q.machine.bandwidth,
         2 * q.machine.launch}
    );
    if (!std::isfinite(plan.floor_seconds))
        throw std::invalid_argument("MoE resource floor exceeds float64 range");

    std::vector<MoeChoice> ranked;
    const std::array<std::size_t, 1> single{0};
    for (const Population& p : work.populations) {
        const auto batch = [&](const nongemm::Projection& projection) {
            return nongemm::grouped(
                q.machine,
                {&projection, 1},
                single,
                work.expert_order.size() * work.up_weight_bytes,
                work.expert_order.size() * work.down_weight_bytes
            );
        };
        double grouped_time = 0;
        const auto price = [&](MoeStrategy strategy, nongemm::Sequence timing, double waste) {
            MoeChoice c = p.allocation;
            c.strategy = strategy;
            c.seconds = total(timing.durations);
            c.efficiency = timing.efficiency;
            c.binding = timing.binding;
            c.waste = waste;
            // Padded and serial assignments issue at least as many wave slots.
            if (strategy == MoeStrategy::Grouped)
                grouped_time = c.seconds;
            else if (c.seconds < grouped_time - std::max(1e-18, 1e-12 * grouped_time))
                throw std::invalid_argument("MoE work violates grouped schedule dominance");
            c.seconds = std::max(grouped_time, c.seconds);
            ranked.push_back(c);
        };
        price(MoeStrategy::Grouped, batch(p.grouped), p.grouped_waste);
        price(MoeStrategy::Padded, batch(p.padded), p.padded_waste);
        price(
            MoeStrategy::Loop,
            nongemm::grouped(
                q.machine,
                p.expert_work,
                work.expert_order,
                work.up_weight_bytes,
                work.down_weight_bytes
            ),
            p.grouped_waste
        );
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const MoeChoice& a, const MoeChoice& b) {
        return std::tie(a.seconds, a.waste, a.strategy) < std::tie(b.seconds, b.waste, b.strategy);
    });
    std::set<std::tuple<MoeStrategy, Count, Count>> seen;
    for (const MoeChoice& c : ranked) {
        auto& winner = plan.best_by_strategy[static_cast<std::size_t>(c.strategy)];
        if (!winner)
            winner = c;
        if (plan.choices.size() < top_k && seen.emplace(c.strategy, c.block_m, c.block_n).second)
            plan.choices.push_back(c);
    }
    return plan;
}

namespace {
struct Natural {
    Count n;

    explicit Natural(Count value)
        : n(value) {}

    bool
    operator<(Natural rhs) const {
        return n < rhs.n;
    }

    Natural
    operator+(Natural rhs) const {
        if (rhs.n > std::numeric_limits<Count>::max() - n)
            throw std::overflow_error("MoE assignments exceed uint64");
        return Natural(n + rhs.n);
    }

    Natural
    operator-(Natural rhs) const {
        return Natural(n - rhs.n);
    }

    Natural
    operator*(Natural rhs) const {
        if (n && rhs.n > std::numeric_limits<Count>::max() / n)
            throw std::overflow_error("MoE projection exceeds uint64");
        return Natural(n * rhs.n);
    }

    Natural
    ceil(Count d) const {
        return Natural(n / d + (n % d != 0));
    }

    Count
    bounded() const {
        return n;
    }

    double
    real() const {
        return static_cast<double>(n);
    }

    double
    ratio(Natural rhs) const {
        return real() / rhs.real();
    }
};
} // namespace

MoePlan
search_moe(const MoeSearch& q, const MoeProblem& problem, std::size_t top_k) {
    const std::vector<Natural> counts(problem.routed.begin(), problem.routed.end());
    return moe::select(
        q,
        moe::project(
            q,
            Natural(problem.hidden),
            Natural(problem.ffn),
            problem.gated,
            counts,
            top_k
        ),
        top_k
    );
}
} // namespace proofline::kernels
