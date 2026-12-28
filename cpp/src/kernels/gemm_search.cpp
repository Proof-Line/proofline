#include "gemm_family.hpp"
#include "gemm_selection.hpp"
#include <proofline/kernels/bank_repair.hpp>
#include <proofline/kernels/workspace.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::kernels {
namespace gemm_family {
using layout::Bytes;
using schedule::InnerTile;
using schedule::Strategy;

double
loop_efficiency(const GemmPolicy& policy, Count k, double width) {
    for (const auto& [bytes, value] : policy.loop_by_bytes)
        if (k * width < bytes)
            return value;
    return 1.;
}

BankAudit
audit_bank_layout(Count k, const GemmTarget& target, const BankPolicy& policy) {
    if (k <= 0 || !policy.phase_lane_bytes || !policy.alignment)
        throw std::invalid_argument("Positive reduction tile and bank geometry required");
    const Bytes element = static_cast<Bytes>(std::ceil(target.element_bytes));
    const Bytes cols = static_cast<Bytes>(k);
    const Bytes width = layout::vector_width(
        element,
        std::min(policy.max_vector_bytes, policy.alignment),
        cols * element
    );
    const Bytes warp = static_cast<Bytes>(target.machine.limits.warp_size);
    const Bytes phase = bank_phase_lanes(warp, width, policy.phase_lane_bytes);
    const layout::Banks banks{target.banks, target.bank_width, warp, phase};
    layout::Swizzle swizzle{};
    Bytes padding = std::max<Bytes>(1, policy.alignment / element);
    std::string mode;
    for (const auto& [name, candidate] : policy.permutations) {
        if (candidate.base < 64
            && candidate.bits < 64 - candidate.base
            && (Bytes{1} << candidate.base) == policy.alignment
            && (cols * element) % (Bytes{1} << (candidate.base + candidate.bits)) == 0) {
            mode = name;
            swizzle = candidate;
            padding = 0;
            break;
        }
    }
    if (padding)
        mode = "PAD_+" + std::to_string(padding) + "_ELEMS";
    const auto conflicts = [&](Bytes stride, layout::Swizzle permutation) {
        return layout::bank_conflicts(
                   {32, cols, element, stride, width},
                   layout::Axis::column,
                   banks,
                   permutation
        )
            .degree;
    };
    return {
        k,
        std::move(mode),
        static_cast<Count>(padding),
        width,
        conflicts(cols, {}),
        conflicts(cols + padding, swizzle)
    };
}

Strategy
strategy(
    const GemmTarget& target,
    const GemmPolicy& policy,
    Kind kind,
    Count factor,
    Count warps,
    Count depth
) {
    const bool deep = depth >= policy.pipeline_min_stages;
    double efficiency = 1.;
    if (kind != Kind::specialized) {
        if (target.grouped_mma)
            efficiency = deep ? policy.group_deep_efficiency : policy.group_shallow_efficiency;
        else if ((target.async_copy || target.tma) && !deep)
            efficiency = policy.async_efficiency;
    }
    return {kind, factor, warps, depth, efficiency, target.grouped_mma ? efficiency : 1.};
}

struct Selection {
    GemmPlan& plan;
    selection::Shortlist shortlist;
    selection::Certificate* certificate;

    void
    add(const schedule::Candidate& row, std::size_t index) {
        if (certificate)
            certificate->add(row, plan.ranking.candidates);
        else if (index)
            shortlist.add(row, index);
        else
            plan.ranking.candidates.push_back(row);
    }
};

// The full-domain count, stage windows and stable order are obtained
// directly from the range. Exact ranking can skip dominated launches;
// a request for all rows still materializes every point in that order.
struct Pricing {
    const Family& family;
    Selection& selection;
    const Block& block;
    const Grid& grid;
    const InnerTile& tile;
    const Reduction& r;
    const std::vector<Count> frontier;

    [[nodiscard]] double
    strip_wait(Count resident, Count depth) const {
        // Every strip has a cooperative load, a join, and a reuse
        // barrier. Independent CTAs overlap; consecutive strips of
        // the same CTA cannot overlap their memory round trips.
        const auto& machine = family.target.machine;
        const double hit = family.target.l2_latency;
        const double latency = hit < 0. ? machine.dram_latency
                                        : std::lerp(machine.dram_latency, hit, grid.reuse.ratio);
        const Count rounds = ceil_div(ceil_div(grid.ctas, machine.sms), resident);
        return latency * rounds * ceil_div(r.iterations, depth);
    }

    [[nodiscard]] schedule::gemm::Launch
    launch(const ProductWindow& bounds, const Strategy& s) const {
        const auto& machine = family.target.machine;
        const Count w = s.warps, depth = s.stages;
        const double shared = bounds.shared_bytes(depth);
        const auto allocation = occupancy::evaluate(
            machine.limits,
            {bounds.registers, w * machine.limits.warp_size, shared}
        );
        auto rates = schedule::gemm::launch(
            family.work,
            machine,
            family.domain,
            block,
            tile,
            s,
            grid,
            r.iterations,
            allocation,
            shared,
            bounds.tmem_bytes
        );
        if (family.q.backend == GemmBackend::Cuda) {
            rates.sequential_loads = strip_wait(rates.resident, depth);
            // A flat team rounds the number of accumulator slots up
            // to a whole iteration of every lane in the CTA.
            const double lanes = w * machine.limits.warp_size;
            const double items = double(block.m) * block.n / lanes;
            rates.compute *= std::ceil(items) / items;
        }
        return rates;
    }

    [[nodiscard]] schedule::Candidate
    cost(const Strategy& s, const schedule::gemm::Launch& rates) const {
        return schedule::gemm::price(
            family.work,
            family.target.machine,
            family.domain,
            grid,
            {block.m, block.n, tile.k, s},
            r.iterations,
            r.parts,
            rates
        );
    }

    // One scalar CUDA strip has one output owner. Its signature is fixed
    // by this block, so keep only the best strip across all K and teams.
    void
    strip(Count w, const ProductWindow& bounds, std::optional<schedule::gemm::Winner>& best) const {
        using schedule::Candidate;
        using schedule::gemm::Winner;
        auto& out = selection.plan.ranking;
        auto& stats = selection.plan.domain;
        const auto& limits = family.target.machine.limits;
        const auto& ranking = family.policy.ranking;
        const bool raw = !family.q.top_k && !selection.certificate;
        const auto price = [&](Count depth) {
            const Strategy s{Kind::data, 1, w, depth, 1., 1.};
            ++stats.priced;
            return cost(s, launch(bounds, s));
        };
        const auto record = [&](Count depth, bool first, Count count) {
            out.feasible += count;
            stats.windows += first;
            stats.max_warps = std::max(stats.max_warps, w);
            stats.max_stages = std::max(stats.max_stages, depth);
            stats.max_split_k = 1;
        };
        const auto submit = [&](const Candidate& row, std::size_t index) {
            if (family.q.top_k) {
                if (!best || schedule::gemm::better(row, best->row, ranking))
                    best = Winner{row, index};
            } else {
                selection.add(row, 0);
            }
        };
        if (raw || !family.derived_stages()) {
            family.stages(Kind::data, bounds, r.iterations, [&](Count depth, bool first) {
                record(depth, first, 1);
                submit(price(depth), out.feasible);
            });
            return;
        }
        const Count last = std::min(bounds.max_stages, r.iterations);
        const auto base = out.feasible;
        record(last, true, last);
        if (best && last > 1) {
            // Even an ideal strip cannot have more residency than the
            // smallest strip, greater bandwidth than the target or fewer
            // sequential round trips than the largest strip. This price
            // is only a lower bound; it never becomes a recommendation.
            const Strategy first{Kind::data, 1, w, 1, 1., 1.};
            auto ideal = launch(bounds, first);
            ideal.sequential_loads = strip_wait(ideal.resident, last);
            ideal.bandwidth = std::max(ideal.bandwidth, family.target.machine.bandwidth);
            ++stats.price_bounds;
            if (!schedule::gemm::better(cost(first, ideal), best->row, ranking))
                return;
        }
        const bool latency = selection.certificate || contains(ranking, schedule::Metric::latency);
        selection::select_strips(
            limits,
            bounds,
            last,
            latency,
            selection.certificate,
            price,
            [&](Candidate first, Candidate final) {
                if (best && !schedule::gemm::better(final, best->row, ranking))
                    return;
                // Keep the first optimum, even when a launch floor or a
                // quantized bandwidth makes many depths tie.
                if (first.latency_us == final.latency_us || !latency) {
                    submit(first, base + first.tile.strategy.stages);
                    return;
                }
                Count lo = first.tile.strategy.stages, hi = final.tile.strategy.stages;
                while (hi - lo > 1) {
                    const Count mid = lo + (hi - lo) / 2;
                    const auto probe = price(mid);
                    if (probe.latency_us == final.latency_us) {
                        hi = mid;
                        final = probe;
                    } else {
                        lo = mid;
                    }
                }
                submit(final, base + hi);
            }
        );
    }

    void
    team(Kind mode, Count w, const ProductWindow& bounds) const {
        auto& out = selection.plan.ranking;
        auto& stats = selection.plan.domain;
        const bool split = mode == Kind::split;
        const bool dense = split && family.policy.derived.split_k;
        const bool reduce = family.q.top_k > 0;
        const bool by_depth = family.derived_stages();
        const Count useful = r.useful(mode, split ? 2 : 1);
        bool saturated = false;
        family.stages(mode, bounds, useful, [&](Count depth, bool first) {
            const Count last = split ? r.last_split(by_depth ? depth : 1) : 1;
            const auto& fixed = family.policy.split_k;
            std::size_t count = 1;
            Count maximum = last;
            if (split) {
                count = 0;
                maximum = 0;
                if (dense) {
                    count = last - 1;
                    maximum = last;
                } else {
                    for (Count factor : fixed)
                        if (factor >= 2 && factor <= last) {
                            ++count;
                            maximum = std::max(maximum, factor);
                        }
                }
            }
            if (!count)
                return;
            const auto ordinal = out.feasible;
            out.feasible += count;
            if (first)
                stats.windows += count;
            stats.max_stages = std::max(stats.max_stages, depth);
            stats.max_warps = std::max(stats.max_warps, w);
            stats.max_split_k = std::max(stats.max_split_k, maximum);

            if (saturated)
                return;
            Strategy s = strategy(family.target, family.policy, mode, 1, w, depth);
            const auto rates = launch(bounds, s);
            // Beyond the last issue transition, full bandwidth and
            // declining residency jointly dominate every deeper stage.
            // All their splits already exist at this depth.
            if (reduce
                && by_depth
                && depth >= family.policy.pipeline_min_stages
                && rates.ratio >= 1.)
                saturated = true;
            const auto price = [&](Count factor) {
                s.split = factor;
                ++stats.priced;
                return cost(s, rates);
            };
            if (!split) {
                selection.add(price(1), reduce ? ordinal + 1 : 0);
            } else if (!dense) {
                std::size_t index = ordinal;
                for (Count factor : fixed)
                    if (factor >= 2 && factor <= last)
                        selection.add(price(factor), reduce ? ++index : 0);
            } else if (reduce) {
                for (Count factor : frontier) {
                    if (factor > last)
                        break;
                    selection.add(price(factor), ordinal + factor - 1);
                }
            } else if (selection.certificate) {
                selection.certificate->interval(r.iterations, last, price, out.candidates);
            } else {
                for (Count factor = 2; factor <= last; ++factor)
                    out.candidates.push_back(price(factor));
            }
        });
    }
};

void
Family::enumerate(GemmPlan& plan, selection::Certificate* certificate) const {
    auto& out = plan.ranking;
    Selection sink{plan, selection::Shortlist(q.top_k, policy.ranking), certificate};
    std::vector<InnerTile> inner;
    Count min_k = std::numeric_limits<Count>::max();
    for (auto tile : domain.inner) {
        if (!legal_k(tile.k))
            continue;
        if (q.backend != GemmBackend::Model)
            tile.padding = 0;
        min_k = std::min(min_k, tile.k + tile.padding);
        inner.push_back(tile);
    }
    if (inner.empty())
        return;

    const bool prune_splits = q.top_k
                              && enabled(Kind::split)
                              && policy.derived.split_k
                              && contains(policy.modes, Kind::split);
    blocks(min_k, [&](const Block& block) {
        const auto& machine = target.machine;
        const auto grid = schedule::gemm::grid(work, machine, domain, block);
        const Count max_k = space.max_depth(block.m, block.n);
        const auto ordinary = teams(block, Kind::data);
        const auto grouped =
            enabled(Kind::specialized) ? teams(block, Kind::specialized) : std::vector<Count>{};
        std::optional<schedule::gemm::Winner> strip;
        for (const InnerTile& tile : inner) {
            if (tile.k + tile.padding > max_k) {
                if (policy.derived.block_k && tile.k > max_k)
                    break;
                continue;
            }
            const auto before = out.feasible;
            const auto r = reduction(block, tile.k, grid);
            const ProductPanel panel{block.m, block.n, tile.k, tile.padding};
            const Pricing pricing{
                *this,
                sink,
                block,
                grid,
                tile,
                r,
                prune_splits ? selection::split_frontier(
                                   grid.ctas,
                                   machine.sms,
                                   r.iterations,
                                   r.max_split,
                                   q.top_k
                               )
                             : std::vector<Count>{}
            };
            for (Kind mode : policy.modes) {
                if (!enabled(mode))
                    continue;
                if ((mode == Kind::split && r.max_split < 2)
                    || (mode == Kind::stream
                        && (!r.stream_steps || r.stream_bytes > domain.workspace_limit_bytes)))
                    continue;
                for (Count w : mode == Kind::specialized ? grouped : ordinary) {
                    if (!derives_teams(mode) && !legal_team(block, mode, w))
                        continue;
                    const ProductWindow bounds = window(panel, w, mode);
                    if (!bounds.max_stages)
                        continue;
                    if (q.backend == GemmBackend::Cuda)
                        pricing.strip(w, bounds, strip);
                    else
                        pricing.team(mode, w, bounds);
                }
            }
            plan.domain.panels += out.feasible != before;
        }
        if (strip)
            sink.add(strip->row, strip->index);
    });
    out.attempted = out.feasible;
    out.selected = out.feasible;
    if (q.top_k)
        sink.shortlist.finish(out);
}
} // namespace gemm_family

namespace {
using namespace gemm_family;

Count
reference_block(const GemmPolicy::Pairs& choices, Count extent, Count fallback) {
    for (const auto& [limit, value] : choices)
        if (extent <= limit)
            return value;
    return fallback;
}

std::vector<schedule::Strategy>
strategies(const GemmTarget& target, const GemmPolicy& policy) {
    const bool async = target.async_copy || target.tma;
    const auto& stages = async ? policy.async_stages : policy.sync_stages;
    std::vector<schedule::Strategy> result;
    for (const Kind kind : policy.modes) {
        const bool specialized = kind == Kind::specialized;
        if (specialized && !(target.grouped_mma && target.dynamic_registers))
            continue;
        const auto append = [&](Count factor) {
            for (const Count warps : specialized ? policy.specialized_warps : policy.warps) {
                if (warps > target.machine.limits.max_warps)
                    continue;
                for (const Count depth : stages) {
                    if (specialized && depth < policy.specialize_min_stages)
                        continue;
                    result.push_back(strategy(target, policy, kind, factor, warps, depth));
                }
            }
        };
        if (kind == Kind::split) {
            for (const Count factor : policy.split_k)
                append(factor);
        } else {
            append(1);
        }
    }
    return result;
}

std::optional<std::pair<std::size_t, std::size_t>>
split_witness(const schedule::Search& ranking, const GemmPolicy& policy) {
    if (policy.ranking.empty() || policy.ranking.front() != schedule::Metric::latency)
        return {};
    const auto& rows = ranking.candidates;
    const auto first = [&](Kind kind) {
        return std::find_if(rows.begin(), rows.end(), [&](const schedule::Candidate& row) {
            return row.tile.strategy.kind == kind;
        });
    };
    const auto data = first(Kind::data);
    const auto split = first(Kind::split);
    if (data != rows.end()
        && split != rows.end()
        && data->latency_us < split->latency_us - policy.dominance_epsilon_us)
        return std::pair{data - rows.begin(), split - rows.begin()};
    return {};
}

GemmDomain
witness(
    schedule::Search results,
    const GemmTarget& target,
    const GemmRequest& request,
    const GemmConstraints& limits
) {
    const auto& hardware = target.machine.limits;
    const Count register_limit = std::min(hardware.max_registers_per_thread, request.max_registers);
    GemmDomain result{std::move(results), {}};
    const auto& points = result.enumeration.candidates;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& row = points[i];
        if (row.occupancy >= limits.minimum_occupancy_pct
            && row.smem_bytes <= hardware.smem_per_cta
            && row.registers <= register_limit
            && row.latency_us >= limits.floor_us
            && (!limits.target_us || row.latency_us <= *limits.target_us)
            && (!result.witness || selection::faster(row, points[*result.witness])))
            result.witness = i;
    }
    return result;
}
} // namespace

bool
GemmAxes::any() const noexcept {
    return tiles || block_k || sync_stages || async_stages || warps || specialized_warps || split_k;
}

GemmPlanner::GemmPlanner(GemmTarget target, GemmPolicy policy, const BankPolicy& layout)
    : target_(target),
      policy_(std::move(policy)),
      banks_(layout) {
    const auto [am, an, ak] = target_.atom;
    if (!(target_.element_bytes > 0
          && target_.element_bytes < static_cast<double>(std::numeric_limits<Count>::max()))
        || target_.machine.limits.warp_size <= 0
        || am <= 0
        || an <= 0
        || ak <= 0
        || policy_.oversize_multiple <= 0
        || policy_.registers.producer_warps <= 0
        || policy_.specialize_n_cap <= 0
        || policy_.specialize_min_stages <= 0
        || !(target_.workspace_bytes >= 0.))
        throw std::invalid_argument("Invalid GEMM target or tile policy");
    auto& axes = policy_.derived;
    axes.tiles &= policy_.tiles.empty();
    axes.block_k &= policy_.block_k.empty();
    axes.sync_stages &= policy_.sync_stages.empty();
    axes.async_stages &= policy_.async_stages.empty();
    axes.warps &= policy_.warps.empty();
    axes.specialized_warps &= policy_.specialized_warps.empty();
    axes.split_k &= policy_.split_k.empty();
    if (!axes.any())
        strategies_ = strategies(target_, policy_);
    Count min_m = 16, min_n = 16;
    for (const auto& [m, n] : policy_.tiles) {
        if (m <= 0 || n <= 0)
            throw std::invalid_argument("GEMM tiles must be positive");
        min_m = std::min(min_m, m);
        min_n = std::min(min_n, n);
        const double efficiency = issue_efficiency(policy_, m, n);
        blocks_.push_back(
            {m, n, efficiency, m >= am && n >= std::min(an, policy_.specialize_n_cap)}
        );
    }
    // Cache one bank analysis per reachable stride. The bound here is
    // target-wide; each concrete panel solves its own tighter inequality.
    auto depths = policy_.block_k;
    if (axes.block_k) {
        ProductLayout abi = layout_for(target_, policy_, GemmBackend::Model);
        if (target_.pointer_bytes > 0.)
            abi.left_bytes = abi.right_bytes = std::min(abi.left_bytes, target_.pointer_bytes);
        abi.barrier_bytes = 0;
        const ProductSpace space(target_.machine.limits, abi);
        depths = bounded_doublings(dot_grain(ak), 0, space.max_depth(min_m, min_n));
    }
    for (const Count k : depths) {
        if (k <= 0)
            throw std::invalid_argument("GEMM reduction tile must be positive");
        if (k % ak)
            continue;
        audits_.push_back(audit_bank_layout(k, target_, layout));
        inner_.push_back(
            {k, audits_.back().padding, loop_efficiency(policy_, k, target_.element_bytes)}
        );
    }
}

BankAudit
GemmPlanner::cuda_audit(Count k) const {
    const Bytes width = static_cast<Bytes>(operand_bytes(target_, GemmBackend::Cuda));
    const Bytes cols = static_cast<Bytes>(k);
    const Bytes warp = static_cast<Bytes>(target_.machine.limits.warp_size);
    const layout::Banks banks{target_.banks, target_.bank_width, warp, warp};
    const auto degree =
        layout::bank_conflicts({warp, cols, width, cols, width}, layout::Axis::column, banks, {})
            .degree;
    const auto contiguous =
        layout::bank_conflicts({1, warp, width, warp, width}, layout::Axis::row, banks, {}).degree;
    return {k, "ROW_MAJOR", 0, width, degree, contiguous};
}

schedule::Gemm
GemmPlanner::problem(const GemmRequest& q) const {
    return {
        q.m,
        q.n,
        q.k,
        q.batch,
        target_.element_bytes,
        q.backend == GemmBackend::Cuda ? target_.machine.alu_rate : target_.mma_rate,
        target_.l2_rate,
        target_.l2_bytes,
        target_.tmem_per_sm,
        q.backend != GemmBackend::Cuda && target_.tmem
    };
}

schedule::Domain
GemmPlanner::domain(const GemmRequest& q) const {
    const GemmPolicy& policy = policy_;
    // An undersized problem still admits a masked tile. Keep only declared
    // choices, including the first legal K tile and all ties in proof mode.
    const auto large = [&](Count tile, Count extent) {
        return !policy.derived.any()
               && q.backend == GemmBackend::Model
               && !q.exhaustive
               && tile > policy.oversize_floor
               && (tile - 1) / policy.oversize_multiple >= extent;
    };
    schedule::Domain domain{};
    for (const auto& block : blocks_)
        if (!large(block.m, q.m) && !large(block.n, q.n))
            domain.blocks.push_back(block);
    if (domain.blocks.empty())
        domain.blocks = blocks_;
    if (q.backend == GemmBackend::Cuda) {
        const double width = operand_bytes(target_, q.backend);
        if (width > 0.) {
            const ProductSpace space(
                target_.machine.limits,
                layout_for(target_, policy, q.backend)
            );
            const auto depths = policy.derived.block_k
                                    ? bounded_doublings(1, q.k, space.max_depth(1, 1))
                                    : policy.block_k;
            for (const Count k : depths)
                domain.inner.push_back({k, 0, loop_efficiency(policy, k, width)});
        }
    } else {
        for (const auto& tile : inner_)
            if (domain.inner.empty() || !large(tile.k, q.k))
                domain.inner.push_back(tile);
    }
    for (const auto& s : strategies_) {
        if ((s.kind == Kind::split && !q.split)
            || (s.kind == Kind::stream && !q.stream)
            || (s.kind == Kind::specialized && !q.specialize))
            continue;
        domain.strategies.push_back(s);
    }
    domain.ranking = policy.ranking;
    domain.locality = policy.locality;
    domain.registers = policy.registers;
    domain.max_registers = q.max_registers;
    domain.max_split_waves =
        policy.max_split_waves ? policy.max_split_waves : std::numeric_limits<Count>::max();
    domain.barrier_bytes =
        target_.tma && q.backend == GemmBackend::Model ? policy.barrier_bytes : 0;
    domain.bandwidth_floor = policy.bandwidth_floor;
    domain.workspace_fraction = policy.workspace_fraction;
    domain.workspace_limit_bytes = workspace_limit(target_.workspace_bytes, q.max_workspace_bytes);
    domain.reject_limit = policy.reject_limit;
    domain.exhaustive = q.exhaustive;
    return domain;
}

GemmPlan
GemmPlanner::solve(
    const GemmRequest& q,
    bool fp8_epilogue,
    std::optional<schedule::GemmWidths> widths,
    const GemmConstraints* certificate,
    std::array<double, 3> walls_us
) const {
    schedule::gemm::Problem work(problem(q));
    if (widths)
        work.bytes = *widths;
    const auto axes = domain(q);
    GemmPlan plan{};
    plan.reference_m = reference_block(policy_.reference_m, q.m, policy_.default_m);
    plan.reference_n = reference_block(policy_.reference_n, q.n, policy_.default_n);
    plan.reference =
        schedule::gemm::reference(work, target_.machine, plan.reference_m, plan.reference_n);
    if (!(work.l2_rate > 0. && policy_.bandwidth_floor > 0.) || q.max_registers < 0)
        throw std::invalid_argument("Invalid GEMM cache rate, bandwidth floor or register budget");
    const auto& limits = target_.machine.limits;
    const double width = operand_bytes(target_, q.backend);
    plan.domain = {
        policy_.derived,
        occupancy::capacity(limits),
        grains(target_, q.backend, width),
        width,
        target_.workspace_bytes
    };
    plan.domain.unavailable_reason = restriction(target_, q.backend);
    if (!width || (q.backend != GemmBackend::Model && !plan.domain.unavailable_reason.empty()))
        return plan;
    std::optional<selection::Certificate> proof;
    if (certificate)
        proof.emplace(limits, q.max_registers, *certificate, walls_us);
    if (q.backend != GemmBackend::Model || policy_.derived.any()) {
        const auto generator = family(target_, policy_, q, work, axes, banks_, fp8_epilogue);
        generator.enumerate(plan, proof ? &*proof : nullptr);
    } else {
        // Fully explicit model queries deliberately replay the caller's
        // ordered Cartesian grid, including its original rejection log.
        plan.ranking =
            schedule::gemm::search(work, target_.machine, axes, q.top_k, nullptr, work.bytes);
        if (proof) {
            auto rows = std::move(plan.ranking.candidates);
            plan.ranking.candidates.clear();
            for (const auto& row : rows)
                proof->add(row, plan.ranking.candidates);
        }
    }
    if (q.top_k)
        plan.dominated_split = split_witness(plan.ranking, policy_);
    return plan;
}

GemmPlan
GemmPlanner::search(const GemmRequest& q) const {
    return solve(q, false, {}, nullptr, {});
}

GemmPlan
GemmPlanner::search(const GemmRequest& q, schedule::GemmWidths widths) const {
    return solve(q, false, widths, nullptr, {});
}

GemmSlice
GemmPlanner::inspect(
    const GemmRequest& q,
    Count m,
    Count n,
    Count k,
    Count w,
    Kind mode,
    Count split
) const {
    return inspect(q, m, n, k, w, mode, split, {});
}

GemmSlice
GemmPlanner::inspect(
    const GemmRequest& q,
    Count m,
    Count n,
    Count k,
    Count w,
    Kind mode,
    Count split,
    std::optional<schedule::GemmWidths> widths
) const {
    if (std::min({q.m, q.n, q.k, q.batch, m, n, k, w, split}) <= 0)
        throw std::invalid_argument("Expected a positive GEMM shape, tile, warp and split");
    if (q.backend != GemmBackend::Model
        && (!operand_bytes(target_, q.backend) || !restriction(target_, q.backend).empty())) {
        GemmSlice missing{};
        missing.status = operand_bytes(target_, q.backend) ? "instruction" : "operand";
        return missing;
    }
    schedule::gemm::Problem work(problem(q));
    if (widths)
        work.bytes = *widths;
    const auto axes = domain(q);
    const auto generator = family(target_, policy_, q, work, axes, banks_, false);
    auto slice = generator.slice(m, n, k, w, mode, split);
    if (q.backend == GemmBackend::Model && !policy_.derived.any()) {
        // Explicit domains also apply the archived recommendation trims
        // and may contain intentional duplicates or oversized launches.
        auto all = q;
        all.top_k = 0;
        const auto full = widths ? search(all, *widths) : search(all);
        slice.stages.clear();
        for (const auto& row : full.ranking.candidates) {
            const auto& t = row.tile;
            if (t.m == m
                && t.n == n
                && t.k == k
                && t.strategy.warps == w
                && t.strategy.kind == mode
                && t.strategy.split == split)
                slice.stages.push_back(t.strategy.stages);
        }
        if (!slice.stages.empty())
            slice.status = "feasible";
        else if (slice.status == "feasible")
            slice.status = "policy";
    }
    return slice;
}

std::optional<schedule::Candidate>
GemmPlanner::triton_candidate(GemmRequest request, bool fp8_epilogue, double traffic_bytes) const {
    request.split = request.stream = request.specialize = false;
    request.backend = GemmBackend::Triton;
    request.top_k = 1;
    std::optional<schedule::GemmWidths> widths;
    if (traffic_bytes > 0.)
        widths = schedule::GemmWidths{traffic_bytes, traffic_bytes, traffic_bytes};
    const auto result = solve(request, fp8_epilogue, widths, nullptr, {});
    if (result.ranking.candidates.empty())
        return {};
    return result.ranking.candidates.front();
}

std::optional<schedule::Tile>
GemmPlanner::triton_tile(GemmRequest request, bool fp8_epilogue, double traffic_bytes) const {
    const auto selected = triton_candidate(request, fp8_epilogue, traffic_bytes);
    if (!selected)
        return {};
    return selected->tile;
}

GemmDomain
GemmPlanner::feasibility(GemmRequest request, const GemmConstraints& limits) const {
    request.top_k = 0;
    request.exhaustive = true;
    return witness(search(request).ranking, target_, request, limits);
}

GemmDomain
GemmPlanner::certificate(
    GemmRequest request,
    const GemmConstraints& limits,
    std::array<double, 3> walls_us
) const {
    return certificate(request, limits, walls_us, {});
}

GemmDomain
GemmPlanner::certificate(
    GemmRequest request,
    const GemmConstraints& limits,
    std::array<double, 3> walls_us,
    std::optional<schedule::GemmWidths> widths
) const {
    request.top_k = 0;
    request.exhaustive = true;
    return witness(
        solve(request, false, widths, &limits, walls_us).ranking,
        target_,
        request,
        limits
    );
}
} // namespace proofline::kernels
