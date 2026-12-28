#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <proofline/kernels/moe_search.hpp>
#include <proofline/kernels/product_space.hpp>
#include <stdexcept>

namespace proofline::kernels::moe {
using Count = nongemm::Count;

struct Population {
    MoeChoice allocation;
    nongemm::Projection grouped, padded;
    std::vector<nongemm::Projection> expert_work;
    double grouped_waste, padded_waste;
};

struct Work {
    double up_weight_bytes, down_weight_bytes, useful_flops, activation_bytes;
    std::vector<std::size_t> expert_order;
    std::vector<Population> populations;
    MoePlan plan;
};

MoePlan select(const MoeSearch& request, Work work, std::size_t top_k);

MoeDomain domain(const MoeSearch&, const ProductSpace&, Count rows, Count columns, Count depth);

struct Team {
    Count warps;
    occupancy::Count register_limit;
    bool counted{};
};

std::vector<Team> teams(const MoeSearch&, const MoeDomain&);
std::optional<MoeChoice> admit(
    const MoeSearch&,
    const ProductSpace&,
    Count m,
    Count n,
    std::span<Team> teams,
    Count k,
    Count depth,
    MoePlan&
);

// The integer backend affects only the exact discrete geometry, never admission,
// pricing, or ranking. Fall back to the host's arbitrary-width integers if a
// shape, wave count, or product exceeds the native counting range.
template <class Integer>
Work
project(
    const MoeSearch& q,
    Integer hidden,
    Integer ffn,
    bool gated,
    const std::vector<Integer>& counts,
    std::size_t top_k
) {
    if (!(q.machine.processors >= 1
          && q.machine.processors < 0x1p64
          && std::floor(q.machine.processors) == q.machine.processors)
        || hidden < Integer(1)
        || ffn < Integer(1))
        throw std::invalid_argument("invalid MoE machine or projection dimensions");
    const Count processors = static_cast<Count>(q.machine.processors);
    const Integer outputs = gated ? ffn * Integer(2) : ffn;
    Work work{};
    work.up_weight_bytes = (hidden * outputs).real() * q.weight_bytes;
    work.down_weight_bytes = (hidden * ffn).real() * q.weight_bytes;

    std::map<Integer, std::size_t> dictionary;
    std::vector<Integer> unique;
    Integer assigned(0);
    for (const Integer& count : counts) {
        if (count < Integer(0))
            throw std::invalid_argument("routed counts must be nonnegative");
        if (count < Integer(1))
            continue;
        assigned = assigned + count;
        const auto [loc, added] = dictionary.try_emplace(count, unique.size());
        if (added)
            unique.push_back(count);
        work.expert_order.push_back(loc->second);
    }
    if (unique.empty())
        throw std::invalid_argument("MoE requires at least one active expert");
    const auto activation = [&](const Integer& tokens) {
        return (tokens * (hidden + ffn)).real() * q.activation_bytes;
    };
    // Paired up and gate projections write one intermediate, consumed by the
    // down projection. The activation is fused into the first epilogue.
    const double active = activation(assigned);
    work.activation_bytes = active;
    const Integer core = Integer(2) * assigned * hidden;
    work.useful_flops = (core * outputs).real() + (core * ffn).real();

    const Count depth = std::max(hidden, ffn).bounded();
    // In the analytical model, operand fragments are in the reserve.
    // The emitted tl.dot keeps a complete K panel live and redistributes
    // its output through shared storage after the reduction.
    ProductLayout layout{q.activation_bytes, q.weight_bytes, {.base = q.register_reserve}};
    if (q.triton_bytes.value_or(0)) {
        layout.left_bytes = layout.right_bytes = layout.exchange_bytes = *q.triton_bytes;
        layout.registers.fragment_k = occupancy::unbounded_registers;
    }
    const ProductSpace space(q.limits, layout);
    MoeDomain& axes = work.plan.domain;
    axes = domain(
        q,
        space,
        dictionary.rbegin()->first.bounded(),
        std::max(outputs, hidden).bounded(),
        depth
    );
    // For dyadic axes, doubling M or N can at best halve the CTA count
    // and therefore at best halve its ceiling in waves. Each slot then
    // does twice the work. Neither padded traffic nor waste can improve.
    // Count earlier *admitted* (M,N) pairs in the lower rectangle: each is
    // an independent witness for each strategy under the stable tie rule.
    const bool monotone = q.block_m.empty() && q.block_n.empty() && q.block_k.empty();
    std::vector<std::size_t> prefix(axes.block_n.size());
    std::vector<Team> candidates = teams(q, axes);
    const bool derive = q.block_k.empty() && q.stages.empty();
    const std::size_t visits =
        derive ? std::min<std::size_t>(1, axes.block_k.size()) : axes.block_k.size();
    for (const Count m : axes.block_m) {
        Integer grouped(0);
        std::vector<Integer> per_expert;
        for (const Integer& count : unique)
            per_expert.push_back(count.ceil(m));
        for (const auto id : work.expert_order)
            grouped = grouped + per_expert[id];
        const Integer padded =
            dictionary.rbegin()->first.ceil(m) * Integer(work.expert_order.size());
        const auto waste = [&](const Integer& rows) {
            const Integer issued = rows * Integer(m);
            return 100. * (issued - assigned).ratio(issued);
        };
        const double grouped_waste = waste(grouped);
        const double padded_waste = waste(padded);
        const double padded_bytes = active * (padded * Integer(m)).ratio(assigned);
        std::size_t admitted = 0;
        for (std::size_t i = 0; i < axes.block_n.size(); ++i) {
            const Count n = axes.block_n[i];
            const bool dominated = monotone && prefix[i] + admitted >= top_k;
            bool seen = false;
            if (!derive)
                for (auto& team : candidates)
                    team.counted = false;
            for (std::size_t j = 0; j < visits; ++j) {
                const auto allocation =
                    admit(q, space, m, n, candidates, axes.block_k[j], depth, work.plan);
                if (!allocation)
                    continue;
                const Count k = allocation->block_k;
                // Doubling K can only increase the padded work of either
                // projection. All other price terms and the M,N signature
                // are unchanged, so the first admitted K wins also on ties.
                if (seen && q.block_k.empty())
                    continue;
                seen = true;
                if (dominated)
                    continue;
                ++axes.priced_tiles;
                const Integer up_columns = outputs.ceil(n);
                const Integer down_columns = hidden.ceil(n);
                const Integer tile = Integer(2) * Integer(m) * Integer(n) * Integer(k);
                const Integer up_work = tile * hidden.ceil(k);
                const Integer down_work = tile * ffn.ceil(k);
                const auto projection = [&](const Integer& rows, double bytes) {
                    const Integer up = rows * up_columns;
                    const Integer down = rows * down_columns;
                    return nongemm::Projection{
                        (up * up_work).real(),
                        (down * down_work).real(),
                        (up.ceil(processors) * Integer(processors) * up_work).real(),
                        (down.ceil(processors) * Integer(processors) * down_work).real(),
                        bytes
                    };
                };
                Population population{
                    *allocation,
                    projection(grouped, active),
                    projection(padded, padded_bytes),
                    {},
                    grouped_waste,
                    padded_waste
                };
                population.expert_work.reserve(unique.size());
                for (std::size_t id = 0; id < unique.size(); ++id)
                    population.expert_work.push_back(
                        projection(per_expert[id], activation(unique[id]))
                    );
                work.populations.push_back(std::move(population));
            }
            admitted += seen;
            prefix[i] += admitted;
        }
    }
    return work;
}
} // namespace proofline::kernels::moe
