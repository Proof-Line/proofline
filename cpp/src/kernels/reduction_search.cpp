#include "proofline/kernels/reduction_search.hpp"
#include "proofline/decimal.hpp"
#include "proofline/kernels/emission.hpp"
#include "proofline/kernels/workspace.hpp"
#include "proofline/layout.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
using nongemm::Count;
using nongemm::Work;
using Size = occupancy::Count;

Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

Count
vector_elements(Count rows, Count width, Count bytes) {
    // A single row needs only base alignment. For many rows, the low
    // bits of the stride determine alignment even when its byte count wraps.
    const Count limit =
        bytes > 16 || width > 16 / bytes ? std::max<Count>(16, bytes) : width * bytes;
    return layout::vector_width(bytes, limit, rows > 1 ? width * bytes : 0) / bytes;
}

using Shard = ReductionShard;

double
waves(Count rows, Count pieces, Count sms) {
    if (!pieces)
        return 0.;
    if (rows <= std::numeric_limits<Count>::max() / pieces)
        return static_cast<double>(divide_up(rows * pieces, sms));
    return std::ceil(static_cast<double>(rows) * pieces / sms);
}

double
efficiency(Count rows, Count pieces, Count sms) {
    return std::max(1e-6, static_cast<double>(rows) * pieces / (waves(rows, pieces, sms) * sms));
}

std::optional<Shard>
shard(const ReductionRequest& r, Count rows, Count width, Count split, Count vector, Count bytes) {
    const bool paired = r.operation.pattern == RowPattern::paired_residual;
    const Count align = paired ? std::max<Count>(2, vector) : vector;
    Count chunk = divide_up(width, split);
    if (split > 1 && chunk % align) {
        const Count rounded = divide_up(chunk, align) * align;
        if (rounded < width)
            chunk = rounded;
        else if (paired) {
            chunk = divide_up(chunk, 2) * 2;
            if (chunk >= width)
                return {};
        }
    }
    const Count full = std::min(split, width / chunk);
    const Count tail = width - full * chunk;
    const Count active = full + (tail > 0 && full < split);
    const Count sms = static_cast<Count>(r.machine.processors);
    return Shard{
        split,
        chunk,
        std::min(vector, vector_elements(split, chunk, bytes)),
        {waves(rows, full, sms),
         static_cast<double>(chunk),
         waves(rows, active, sms),
         static_cast<double>(tail),
         waves(rows, split, sms)},
        efficiency(rows, split, sms)
    };
}

struct RowCosts {
    double rows, width, read, write, parameters, live, elements;
    bool scalar, exponential, paired;
};

RowCosts
account(const ReductionRequest& r, const ReductionGrid& grid, ReductionPlan& plan) {
    const RowOperation& op = r.operation;
    const double rows = grid.rows;
    const double width = grid.width;
    const bool scalar = op.pattern == RowPattern::scalar_loss;
    const bool exponential = op.pattern == RowPattern::exponential;
    const bool paired = op.pattern == RowPattern::paired_residual;
    const double vector = width * r.element_bytes;
    const double elements = grid.elements;
    const double read = (paired ? 2 : 1) * vector + (scalar ? 8 : 0);
    const double write = scalar ? 4 : read;
    const double parameters = op.parameter_vectors * vector;
    const double per_row = exponential ? width : scalar ? width + 1 : 1;
    plan.traffic = rows * (read + write) + parameters;
    // Track C (`FusionReductionLivenessBounds.lean` `row_reduction_total_io_lower_bound`):
    // Non-scalar barrier-separated row reductions must re-read at least max(0, row_bytes - M_fast)
    // per row after the statistics barrier. Against the HBM interface, conservatively shelter by
    // both on-chip CTA storage and aggregate L2 cache so L2-resident rows are never over-charged.
    double mandatory_reread = 0.;
    if (!scalar) {
        const double on_chip_cta =
            std::max(0., r.limits.smem_per_cta)
            + static_cast<double>(
                  std::max<Size>(0, std::min(r.limits.register_words, r.limits.max_registers_per_cta))
              )
                  * 4.0;
        const double on_chip_sm =
            std::max({0., r.limits.smem_per_sm, r.limits.smem_per_cta})
            + static_cast<double>(std::max<Size>(0, r.limits.register_words)) * 4.0;
        const double per_row_spill =
            on_chip_cta > 0. ? std::max(0., vector - on_chip_cta) : 0.;
        if (per_row_spill > 0.) {
            const double aggregate_shelter =
                std::max(0., r.l2_bytes)
                + std::max(1.0, r.machine.processors) * on_chip_sm;
            const double hbm_spill = std::max(0., rows * vector - aggregate_shelter);
            mandatory_reread = std::min(rows * per_row_spill, hbm_spill);
        }
    }
    plan.mandatory_reread_bytes = mandatory_reread;
    plan.avoided_bytes = op.saved_vectors * elements * r.element_bytes;
    plan.alu = elements * op.alu_per_element;
    plan.first_scalar = rows * per_row;
    plan.second_scalar = rows * ((exponential ? 2 : 1) * per_row);
    plan.floor_seconds = std::max(
        {(plan.traffic + mandatory_reread) / r.machine.bandwidth,
         plan.alu / r.machine.alu_rate,
         plan.first_scalar / r.machine.scalar_rate,
         r.machine.launch}
    );
    return {
        rows,
        width,
        read,
        write,
        parameters,
        rows * vector,
        elements,
        scalar,
        exponential,
        paired
    };
}

void
price(
    const ReductionRequest& r,
    const ReductionPlan& plan,
    const RowCosts& row,
    const Shard& part,
    Count bytes,
    ReductionSchedule& c
) {
    const ReductionPolicy& p = r.policy;
    const double lanes = part.parallel;
    const double factor =
        c.vector_elements * bytes >= p.fast_vector_bytes ? 1. : p.narrow_bandwidth_fraction;
    const double bandwidth = std::max(p.bandwidth_floor_fraction, lanes * factor);
    const double cache = p.cache_fraction * r.l2_bytes;
    const double rows = row.rows;
    const double split = static_cast<double>(part.split);
    const double workspace = rows * split * r.partial_words() * sizeof(float);
    Work local{};
    std::optional<Work> merge;
    if (part.split == 1) {
        const double resident =
            std::min(rows, r.machine.processors * std::max<Size>(1, c.occupancy.resident_ctas));
        c.cache_hit = c.reread && resident * row.width * r.operand_bytes() <= cache;
        const double reload = c.cache_hit ? p.cache_traffic_fraction : 1.;
        local = {
            plan.traffic + (c.reread ? row.live * reload : 0.),
            plan.alu,
            c.reread ? plan.second_scalar : plan.first_scalar,
            bandwidth,
            lanes,
            0,
            0,
            0,
            0
        };
    } else if (row.scalar) {
        // A loss merge launches one CTA per row, regardless of split count.
        local = {
            rows * (row.read + (r.lowering == RowLowering::triton ? 8 * (split - 1) : 0))
                + workspace,
            plan.alu,
            row.elements,
            bandwidth,
            lanes,
            plan.alu / row.elements,
            0,
            1,
            0
        };
        const double fill =
            efficiency(static_cast<Count>(rows), 1, static_cast<Count>(r.machine.processors));
        merge = Work{
            workspace + rows * row.write,
            rows * (4 * split + 2),
            rows * (split + 1),
            std::max(p.bandwidth_floor_fraction, fill),
            fill,
            0,
            0,
            0,
            0
        };
    } else {
        // The row-preserving second launch repeats the merge in each output CTA.
        c.cache_hit = row.elements * r.operand_bytes() <= cache;
        const double reload = c.cache_hit ? p.cache_traffic_fraction : 1.;
        const double first = rows * row.read + (row.paired ? row.live : 0) + workspace;
        const double second = split * workspace + row.live * reload + row.parameters + row.live;
        const double exp = row.exponential ? 1. : 0.;
        const double half = .5 * (plan.alu / row.elements);
        local = {first, .5 * plan.alu, exp * row.elements, bandwidth, lanes, half, 0, exp, 0};
        merge = Work{
            second,
            .5 * plan.alu + rows * split * split * 4.,
            row.exponential ? row.elements + rows * split * split : rows * split,
            bandwidth,
            lanes,
            half,
            split * 4,
            exp,
            row.exponential ? split : 1.
        };
    }
    c.cost = nongemm::reduction(r.machine, part.geometry, local, merge, row.scalar);
}

// A reduction keeps two FP32 statistics live through the exchange (e.g.
// maximum and normalizer). One warp can exchange both with shuffles.
double
scratch(const ReductionRequest& r, Size warps) {
    // Archived exchanges kept a shared slot even on a single wavefront.
    // The Triton pair of kernels exchanges statistics sequentially.
    const Size fields = r.lowering == RowLowering::any ? 2 : 1;
    return std::max<double>(r.policy.scratch_floor_bytes, fields * triton_row_shared_bytes(warps));
}

Size
register_limit(const ReductionRequest& r) {
    return std::min(r.register_limit, r.limits.max_registers_per_thread);
}

Size
team_registers(const ReductionRequest& r, Size warps) {
    // Assembly grants constrain quantized register words, whereas the
    // analytical row query historically budgets raw per-thread estimates.
    if (r.lowering != RowLowering::any)
        return occupancy::register_capacity(r.limits, warps, 1, register_limit(r));
    return std::min(register_limit(r), occupancy::register_capacity(r.limits, warps));
}

Size
loop_reserve(const ReductionRequest& r, bool split) {
    if (r.operation.pattern == RowPattern::scalar_loss)
        return r.policy.online_reserve;
    return split ? r.policy.split_reserve : r.policy.looped_reserve;
}

// This split lowering fills an underpopulated row grid up to one resident
// fleet. A target with unknown occupancy still exposes one task per SM.
Count
fill_limit(Count rows, Count sms, const occupancy::Result& occupancy) {
    const Count ctas = static_cast<Count>(std::max<Size>(1, occupancy.resident_ctas));
    if (sms <= std::numeric_limits<Count>::max() / ctas)
        return divide_up(sms * ctas, rows);
    const long double bound = std::ceil(static_cast<long double>(sms) * ctas / rows);
    return bound >= std::numeric_limits<Count>::max() ? std::numeric_limits<Count>::max()
                                                      : static_cast<Count>(bound);
}

struct SplitGrant {
    Count vector, max_split;
    Size registers;
    occupancy::Result allocation;
};

struct Team {
    Size threads, registers;
    double scratch;
    nongemm::Capacity storage;
    std::vector<SplitGrant> grants;
    std::optional<ReductionSchedule> best{};
    bool used{};
};

Count
vector_limit(Count vector, Size registers, Size reserve, bool staged) {
    if (registers <= reserve)
        return 0;
    const Count free = static_cast<Count>(registers - reserve);
    // Shared rows stage at most eight elements per lane. Streaming keeps
    // both the current and next vector resident.
    const Count limit = staged ? (free >= 8 ? vector : free) : free / 2;
    while (vector > limit)
        vector /= 2;
    return vector;
}

// A split streams its shard. Invert the register formula once per team;
// each granted vector then owns its occupancy-limited split range.
std::vector<SplitGrant>
split_grants(
    const ReductionRequest& r,
    Count rows,
    Count vector,
    Size threads,
    Size registers,
    double exchange
) {
    std::vector<SplitGrant> grants;
    const Size reserve = loop_reserve(r, true);
    // The merge folds at most one FP32 record per lane at a time; the
    // output loop then reuses those registers for two input vectors.
    const Size record =
        r.lowering == RowLowering::triton ? static_cast<Size>(r.partial_words()) : 0;
    if (registers - reserve < record)
        return grants;
    const Count vectors = vector_limit(vector, registers, reserve, false);
    grants.reserve(std::bit_width(vectors));
    for (Count v = vectors; v; v /= 2) {
        const Size pressure = reserve + std::max(record, static_cast<Size>(2 * v));
        const occupancy::Result allocation =
            occupancy::evaluate(r.limits, {pressure, threads, exchange});
        const Count limit =
            r.policy.splits.empty()
                ? fill_limit(rows, static_cast<Count>(r.machine.processors), allocation)
                : std::numeric_limits<Count>::max();
        grants.push_back({v, limit, pressure, allocation});
    }
    return grants;
}

std::vector<Team>
teams(const ReductionRequest& r, const ReductionGrid& grid, ReductionPlan& plan) {
    const ReductionPolicy& p = r.policy;
    const occupancy::Capacity physical = occupancy::capacity(r.limits);
    plan.domain.capacity = physical;
    const Size warp = r.limits.warp_size;
    const Size cap = register_limit(r);
    const bool splitting =
        r.lowering != RowLowering::streaming
        && grid.rows < r.machine.processors
        && std::ranges::any_of(grid.shards, [](const Shard& part) { return part.split > 1; });
    std::vector<Team> result;
    const auto append = [&](Size threads) {
        const Size warps = threads / warp;
        if (r.trial.warps && r.trial.warps != static_cast<Count>(warps))
            return;
        const double bytes = scratch(r, warps);
        const Size registers = bytes <= physical.shared_bytes ? team_registers(r, warps) : 0;
        const nongemm::Capacity storage = nongemm::capacity(
            r.limits,
            threads,
            cap,
            p.register_reserve,
            p.shared_reserve + 1,
            bytes,
            r.operand_bytes()
        );
        plan.capacity.register_elements =
            std::max(plan.capacity.register_elements, storage.register_elements);
        plan.capacity.shared_elements =
            std::max(plan.capacity.shared_elements, storage.shared_elements);
        Team& team = result.emplace_back(Team{threads, registers, bytes, storage, {}});
        if (splitting)
            team.grants = split_grants(
                r,
                static_cast<Count>(grid.rows),
                grid.vector,
                threads,
                registers,
                bytes
            );
    };
    if (p.threads.empty()) {
        // Triton layouts have binary warp teams. Both the physical warp
        // ceiling and the exchange allocation bound their construction.
        for (Size w = 1; w <= physical.warps && scratch(r, w) <= physical.shared_bytes; w *= 2) {
            append(w * warp);
            if (w > physical.warps / 2)
                break;
        }
    } else {
        for (const Size threads : p.threads)
            if (threads > 0
                && threads <= r.limits.max_threads
                && threads % warp == 0
                && (r.lowering == RowLowering::any
                    || std::has_single_bit(static_cast<Count>(threads / warp))))
                append(threads);
    }
    return result;
}

auto
key(const ReductionSchedule& c) {
    return std::tuple{
        c.cost.seconds,
        c.reread,
        -decimal::round_scaled(c.occupancy.occupancy_pct, 10.)
    };
}

// Keep only displayed signatures, plus one winner for every strategy.
// An ordinal preserves exact ties without sorting every generated vector.
class Ranking {
    struct Entry {
        ReductionSchedule row;
        std::size_t order;
    };

    static bool
    before(const Entry& a, const Entry& b) {
        return std::pair{key(a.row), a.order} < std::pair{key(b.row), b.order};
    }

    std::vector<Entry> heap;
    std::set<std::tuple<RowStrategy, Size, Count>> seen;
    std::size_t limit, order{};
    bool explicit_query;

public:
    explicit Ranking(const ReductionRequest& r)
        : limit(r.top_k),
          explicit_query(!r.policy.splits.empty() || !r.policy.threads.empty()) {}

    void
    collect(Team& team, ReductionPlan& plan) {
        if (!team.best)
            return;
        const ReductionSchedule candidate = *team.best;
        team.best.reset();
        auto& winner = plan.winners[static_cast<std::size_t>(candidate.strategy)];
        if (!winner || key(candidate) < key(*winner))
            winner = candidate;
        if (heap.size() == limit && !(key(candidate) < key(heap.front().row)))
            return;
        if (explicit_query
            && !seen.emplace(candidate.strategy, candidate.threads, candidate.split).second)
            return;
        if (heap.size() == limit) {
            std::pop_heap(heap.begin(), heap.end(), before);
            heap.pop_back();
        }
        heap.push_back({candidate, order++});
        std::push_heap(heap.begin(), heap.end(), before);
    }

    void
    finish(ReductionPlan& plan) {
        std::sort_heap(heap.begin(), heap.end(), before);
        plan.ranked.reserve(heap.size());
        for (const Entry& entry : heap)
            plan.ranked.push_back(entry.row);
    }
};

void
search_shard(
    const ReductionRequest& r,
    const RowCosts& row,
    const Shard& part,
    std::vector<Team>& teams,
    Count bytes,
    Ranking& ranking,
    ReductionPlan& plan
) {
    const ReductionPolicy& p = r.policy;
    const bool split = part.split > 1;
    const bool explicit_query = !p.threads.empty() || !p.splits.empty();
    const bool over_workspace =
        split && part.split > r.workspace_split_limit(static_cast<Count>(row.rows));
    if (over_workspace && p.splits.empty())
        return;
    // Splits with the same vector bandwidth class issue identical local
    // and merge work. Only occupancy changes when their team changes.
    std::array<std::optional<nongemm::Duration>, 2> prices;
    const std::size_t before = plan.feasible;
    const bool generated = split && !explicit_query;
    const Count last_working_lane =
        part.chunk ? (*part.chunk - 1) / part.vector : std::numeric_limits<Count>::max();
    for (Team& team : teams) {
        const Size threads = team.threads;
        // Every warp in a derived team must own some work on the longest
        // shard. Invert chunk > (threads - warp_size) * vector.
        Count useful = part.vector;
        if (generated) {
            // Increasing binary teams form a prefix at this vector width.
            if (static_cast<Count>(threads - r.limits.warp_size) > last_working_lane)
                break;
        } else if (p.threads.empty() && part.chunk && threads > r.limits.warp_size) {
            const Count limit = (*part.chunk - 1) / (threads - r.limits.warp_size);
            while (useful > limit)
                useful /= 2;
            if (!useful)
                continue;
        }
        // Explicit studies retain their historical rejection accounting.
        // Count widths excluded by each inverse, without constructing them.
        const auto rejected = [&](Count requested, Count raw, Count physical, double shared) {
            if (!explicit_query)
                return;
            const int reg = std::bit_width(requested) - std::bit_width(raw);
            const int storage = std::bit_width(raw) - std::bit_width(physical);
            if (reg)
                plan.rejections["register_cap_exceeded"] += reg;
            if (storage)
                plan.rejections
                    [shared > r.limits.smem_per_cta ? "smem_cap_exceeded"
                                                    : "occupancy_infeasible"] += storage;
            plan.attempted += reg + storage;
        };
        const auto emit = [&](RowStrategy strategy,
                              Count v,
                              Size registers,
                              double shared,
                              const occupancy::Result& occupancy) {
            const bool reread = !row.scalar && (strategy == RowStrategy::streaming || split);
            ReductionSchedule c{
                strategy,
                threads,
                part.split,
                part.chunk,
                v,
                shared,
                registers,
                occupancy,
                reread,
                false,
                {}
            };
            c.register_grant = team.registers;
            const RowTrial& trial = r.trial;
            if ((trial.iteration && c.iteration_elements() != trial.iteration)
                || (trial.vector && trial.vector != v)
                || (trial.chunk && part.chunk != trial.chunk))
                return;
            ++plan.attempted;
            if (over_workspace) {
                ++plan.rejections["workspace_cap_exceeded"];
                return;
            }
            ++plan.feasible;
            team.used = true;
            if (split) {
                auto& cached = prices[v * bytes >= p.fast_vector_bytes];
                if (!cached) {
                    price(r, plan, row, part, bytes, c);
                    cached = c.cost;
                } else {
                    c.cost = *cached;
                    c.cache_hit =
                        !row.scalar
                        && row.elements * r.operand_bytes() <= p.cache_fraction * r.l2_bytes;
                }
            } else {
                price(r, plan, row, part, bytes, c);
            }
            if (team.best && team.best->strategy != strategy)
                ranking.collect(team, plan);
            if (!team.best || key(c) < key(*team.best))
                team.best = c;
        };
        if (split) {
            const Size reserve = loop_reserve(r, true);
            const auto issue = [&](const SplitGrant& grant) {
                emit(
                    RowStrategy::split,
                    grant.vector,
                    grant.registers,
                    team.scratch,
                    grant.allocation
                );
            };
            if (p.splits.empty()) {
                // A derived partition identifies its load width exactly.
                if (team.grants.empty() || part.vector > team.grants.front().vector) {
                    if (generated)
                        break;
                    continue;
                }
                const int slot =
                    std::bit_width(team.grants.front().vector) - std::bit_width(part.vector);
                const SplitGrant& grant = team.grants[slot];
                if (part.split <= grant.max_split)
                    issue(grant);
                else if (generated)
                    break;
            } else {
                // Explicit split replay fixes the cuts first and allows
                // narrower instructions on exactly those same cuts.
                Count first = 0;
                for (const SplitGrant& grant : team.grants) {
                    if (grant.vector > useful)
                        continue;
                    if (!first)
                        first = grant.vector;
                    issue(grant);
                }
                rejected(
                    useful,
                    vector_limit(useful, register_limit(r), reserve, false),
                    first,
                    team.scratch
                );
            }
            continue;
        }
        // Persistent-register residency is exact; only promote the vector
        // width when doing so requires no padding registers.
        if (r.lowering == RowLowering::any
            && part.chunk
            && *part.chunk <= static_cast<Count>(team.storage.register_elements)) {
            const Count lane = divide_up(*part.chunk, threads);
            Count v = useful;
            while (v > 1 && (lane % v || *part.chunk % v))
                v /= 2;
            const Size registers = p.register_reserve + static_cast<Size>(lane);
            emit(
                RowStrategy::registers,
                v,
                registers,
                team.scratch,
                occupancy::evaluate(r.limits, {registers, threads, team.scratch})
            );
        } else if (r.lowering == RowLowering::any && explicit_query) {
            const Size room = register_limit(r) - p.register_reserve;
            const bool fits = room > 0
                              && part.chunk
                              && divide_up(*part.chunk, threads) <= static_cast<Count>(room);
            rejected(1, fits, 0, team.scratch);
        }
        for (const RowStrategy strategy : {RowStrategy::shared, RowStrategy::streaming}) {
            const bool staged = strategy == RowStrategy::shared;
            if (staged && r.lowering != RowLowering::any)
                continue;
            const Size reserve = staged ? p.shared_reserve : loop_reserve(r, false);
            const double shared =
                team.scratch
                + (staged ? std::ceil(part.geometry.long_width * r.operand_bytes()) : 0.);
            const bool fits =
                !staged
                || (part.chunk && *part.chunk <= static_cast<Count>(team.storage.shared_elements));
            const Count vectors = fits ? vector_limit(useful, team.registers, reserve, staged) : 0;
            rejected(
                useful,
                vector_limit(useful, register_limit(r), reserve, staged),
                vectors,
                shared
            );
            for (Count v = vectors; v; v /= 2) {
                const Size registers =
                    reserve + static_cast<Size>(staged ? std::min<Count>(8, v) : 2 * v);
                emit(
                    strategy,
                    v,
                    registers,
                    shared,
                    occupancy::evaluate(r.limits, {registers, threads, shared})
                );
            }
        }
        ranking.collect(team, plan);
    }
    if (plan.feasible > before
        && (plan.domain.splits.empty() || plan.domain.splits.back() != part.split))
        plan.domain.splits.push_back(part.split);
}

void
validate(const ReductionRequest& r) {
    const ReductionPolicy& p = r.policy;
    const auto valid_rate = [](double n) { return std::isfinite(n) && n > 0; };
    if (!r.top_k
        || r.register_limit < 1
        || r.limits.warp_size < 1
        || !(r.element_bytes > 0. && r.element_bytes < 0x1p64)
        || !(r.operand_bytes() >= 1. && r.operand_bytes() < 0x1p64)
        || !(r.machine.processors >= 1. && r.machine.processors < 0x1p64)
        || std::floor(r.machine.processors) != r.machine.processors
        || !valid_rate(r.machine.alu_rate)
        || !valid_rate(r.machine.scalar_rate)
        || !valid_rate(r.machine.bandwidth)
        || !(p.bandwidth_floor_fraction > 0.)
        || p.register_reserve < 0
        || p.shared_reserve < 0
        || p.shared_reserve == std::numeric_limits<Size>::max()
        || p.online_reserve < 0
        || p.looped_reserve < 0
        || p.split_reserve < 0)
        throw std::invalid_argument("invalid row reduction domain");
}
} // namespace

Count
ReductionRequest::partial_words() const noexcept {
    // The analytical model uses its original four-word exchange envelope.
    // The concrete kernels write only the fields needed by their merge.
    if (lowering == RowLowering::any)
        return 4;
    switch (operation.pattern) {
    case RowPattern::normalized:
    case RowPattern::paired_residual:
        return 1; // sum of squares
    case RowPattern::centered:
    case RowPattern::exponential:
        return 2; // mean and M2, or maximum and rescaled denominator
    case RowPattern::scalar_loss:
        return 3; // online normalizer and target logit
    }
    return 0;
}

Count
ReductionRequest::workspace_split_limit(Count rows) const {
    if (!rows)
        throw std::invalid_argument("workspace requires positive rows");
    const double physical = workspace_capacity_bytes > 0 ? workspace_capacity_bytes
                                                         : std::numeric_limits<double>::infinity();
    const double available = workspace_limit(physical, max_workspace_bytes);
    const double slots = std::floor(available / (partial_words() * sizeof(float)));
    if (slots >= 0x1p64)
        return std::numeric_limits<Count>::max();
    return static_cast<Count>(slots) / rows;
}

Count
ReductionSchedule::iteration_elements() const {
    // Bound a padded tl.arange tile by the live vector per lane, even
    // when the symbolic row is wider than a native integer.
    const Count lanes = static_cast<Count>(threads);
    const Count tile = std::bit_floor(lanes * vector_elements);
    return chunk && *chunk < tile ? std::bit_ceil(*chunk) : tile;
}

Count
ReductionSchedule::merge_iteration_elements() const {
    if (split == 1)
        return 0;
    const Count tile = std::bit_floor(static_cast<Count>(threads));
    return split < tile ? std::bit_ceil(split) : tile;
}

std::vector<std::pair<Count, Count>>
reduction_partitions(const ReductionRequest& r, Count rows, Count width, Count vector) {
    validate(r);
    if (!rows || !width || !vector || vector > 16)
        throw std::invalid_argument("invalid row projection dimensions");
    const ReductionPolicy& p = r.policy;
    const Count sms = static_cast<Count>(r.machine.processors);
    const Count workspace_limit = r.workspace_split_limit(rows);
    const bool underfilled = r.lowering != RowLowering::streaming
                             && rows < sms
                             && width >= p.split_min_width
                             && r.trial.split != 1;
    std::vector<std::pair<Count, Count>> result;
    if (!p.splits.empty()) {
        for (const Count split : p.splits) {
            if (!split)
                throw std::invalid_argument("row split count must be positive");
            // A forced split retains its historical points and an explicit
            // workspace rejection. Generated cuts stop at the byte ceiling.
            if ((!r.trial.split || split == r.trial.split) && (split == 1 || underfilled))
                result.emplace_back(split, vector);
        }
        return result;
    }
    if (r.trial.split <= 1)
        result.emplace_back(1, vector);
    if (!underfilled || workspace_limit < 2)
        return result;

    // For a fixed vector, residency decreases monotonically with team size.
    // The smallest eligible team bounds that vector's partition geometries;
    // each concrete grant tightens this envelope in search_shard.
    const Size warp = r.limits.warp_size;
    Size threads = warp;
    if (!p.threads.empty()) {
        threads = 0;
        for (const Size t : p.threads)
            if (t > 0 && t <= r.limits.max_threads && t % warp == 0 && (!threads || t < threads))
                threads = t;
        if (!threads)
            return result;
    }
    const double exchange = scratch(r, threads / warp);
    if (exchange > occupancy::shared_capacity(r.limits))
        return result;
    const Size registers = team_registers(r, threads / warp);

    struct Cuts {
        Count vector, units, upper, next;
    };

    std::vector<Cuts> cuts;
    for (const SplitGrant& grant : split_grants(r, rows, vector, threads, registers, exchange)) {
        // A 64-element row admits five scalar shards of 13 elements but
        // five 8-wide shards would leave the last CTA empty. Each load
        // width therefore owns its own aligned partition sequence.
        const Count v = grant.vector;
        if (r.trial.vector && v != r.trial.vector)
            continue;
        const Count alignment =
            r.operation.pattern == RowPattern::paired_residual ? std::max<Count>(2, v) : v;
        const Count units = divide_up(width, alignment);
        const Count upper = std::min({units, grant.max_split, workspace_limit});
        if (r.trial.split > 1) {
            // Directly invert the nonempty-cut condition for an edited
            // point instead of reconstructing the recommendation list.
            const Count split = r.trial.split;
            if (split <= upper && divide_up(units, divide_up(units, split)) == split)
                result.emplace_back(split, v);
        } else if (upper > 1)
            cuts.push_back({v, units, upper, 2});
    }
    // Merge the short list of vector streams in (split, descending load)
    // order. For q = ceil(units / split), all counts through
    // floor((units - 1) / (q - 1)) issue exactly that same chunk. Only the
    // first has no empty trailing CTAs. Jump between quotient boundaries.
    for (Count split = 2, next; split; split = next) {
        next = 0;
        for (Cuts& cut : cuts) {
            if (cut.next == split) {
                result.emplace_back(split, cut.vector);
                const Count q = divide_up(cut.units, split);
                cut.next = q == 1 ? 0 : (cut.units - 1) / (q - 1) + 1;
                if (cut.next > cut.upper)
                    cut.next = 0;
            }
            if (cut.next && (!next || cut.next < next))
                next = cut.next;
        }
    }
    return result;
}

ReductionPlan
schedule_reduction(const ReductionRequest& r, Count rows, Count width) {
    validate(r);
    if (!rows || !width)
        throw std::invalid_argument("row dimensions must be positive");
    if (r.operation.pattern == RowPattern::paired_residual && width % 2)
        throw std::invalid_argument("adjacent rotation pairs require even hidden_dim");
    const Count bytes = static_cast<Count>(decimal::round_scaled(r.operand_bytes(), 1.));
    const Count vector = vector_elements(rows, width, bytes);
    ReductionGrid grid{
        static_cast<double>(rows),
        static_cast<double>(width),
        static_cast<double>(rows) * width,
        vector,
        {}
    };
    const std::vector<std::pair<Count, Count>> partitions =
        reduction_partitions(r, rows, width, vector);
    grid.shards.reserve(partitions.size());
    for (const auto& [split, load] : partitions) {
        const std::optional<Shard> part = shard(r, rows, width, split, load, bytes);
        if (!part)
            continue;
        grid.shards.push_back(*part);
    }
    return schedule_reduction(r, grid);
}

ReductionPlan
schedule_reduction(const ReductionRequest& r, const ReductionGrid& grid) {
    validate(r);
    const Count bytes = static_cast<Count>(decimal::round_scaled(r.operand_bytes(), 1.));
    ReductionPlan plan{};
    if (!(grid.rows > 0 && grid.width > 0 && grid.elements > 0 && std::isfinite(grid.elements))
        || !grid.vector
        || grid.vector > 16)
        throw std::invalid_argument("invalid row projection dimensions");
    plan.vector_elements = grid.vector;
    const RowCosts row = account(r, grid, plan);
    std::vector<Team> admitted = teams(r, grid, plan);
    Ranking ranking(r);
    Count previous = 0;
    for (const ReductionShard& part : grid.shards) {
        // A projected population can be shared by several emitters.
        if (r.trial.split && r.trial.split != part.split)
            continue;
        if (part.split > 1 && r.lowering == RowLowering::streaming)
            continue;
        if ((part.split > 1 && grid.rows >= r.machine.processors)
            || !part.split
            || !part.vector
            || part.vector > grid.vector
            || !(part.parallel > 0)
            || part.chunk == 0)
            throw std::invalid_argument("invalid row projection");
        if (previous > 1 && part.split != previous)
            for (Team& team : admitted)
                ranking.collect(team, plan);
        search_shard(r, row, part, admitted, bytes, ranking, plan);
        previous = part.split;
    }
    for (Team& team : admitted) {
        ranking.collect(team, plan);
        if (team.used)
            plan.domain.threads.push_back(team.threads);
    }
    ranking.finish(plan);
    return plan;
}

double
row_reduction_multipass_io(
    double rows,
    double width,
    double elem_bytes,
    double fast_mem_bytes,
    double barriers,
    bool scalar_out,
    double scalar_out_bytes
) noexcept {
    if (!(std::isfinite(rows) && rows > 0. && std::isfinite(width) && width > 0.
          && std::isfinite(elem_bytes) && elem_bytes > 0.))
        return 0.;
    const double row_bytes = width * elem_bytes;
    if (scalar_out) {
        const double out_b =
            (std::isfinite(scalar_out_bytes) && scalar_out_bytes > 0.) ? scalar_out_bytes : 0.;
        return rows * (row_bytes + out_b);
    }
    const double fast_cap =
        (std::isfinite(fast_mem_bytes) && fast_mem_bytes > 0.) ? fast_mem_bytes : 0.;
    const double num_barriers =
        (std::isfinite(barriers) && barriers > 0.) ? barriers : 0.;
    const double reread = std::max(0., row_bytes - fast_cap);
    return rows * (2. * row_bytes + num_barriers * reread);
}
} // namespace proofline::kernels
