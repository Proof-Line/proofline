#include "proofline/kernels/attention_search.hpp"
#include "proofline/decimal.hpp"
#include "proofline/kernels/codegen.hpp"
#include "proofline/kernels/product_space.hpp"
#include "proofline/kernels/workspace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
struct Stage {
    double seconds;
    std::string_view binding;
};

// Stage attribution follows resource order on ties; a launch barrier shared
// by both stages wins both or neither comparison with any other single winner.
Stage
stage(
    double memory,
    double compute,
    double launch,
    std::string_view traffic,
    std::string_view arithmetic
) {
    if (memory >= compute && memory >= launch)
        return {memory, traffic};
    if (compute >= launch)
        return {compute, arithmetic};
    return {launch, "launch_latency"};
}

// One FP32 partial value vector and one FP32 log-sum-exp per active row.
double
partial_row_bytes(const AttentionSearch& request) {
    return sizeof(float) * (request.value_width + 1.);
}

AttentionTiming
price(const AttentionSearch& request, const AttentionPopulation& work, bool warp_overlap) {
    const AttentionDomain& domain = request.domain;
    const nongemm::Machine& m = request.machine;
    const AttentionTile& tile = work.tile;
    const AttentionOperands staged = request.staged();
    const double width = staged.query_width + staged.value_width;
    const double tile_work = 2. * tile.rows * tile.columns * width;
    const double quantization = std::max(1., work.issued_pairs / request.useful_pairs);
    const double padded = width / (request.query_width + request.value_width);
    const auto evaluate_order = [&](const AttentionTasks& tasks) {
        const bool overlap = warp_overlap && tasks.largest_tiles >= domain.overlap_tiles;
        return nongemm::overlap(
            m,
            {request.mma_work * quantization * padded,
             work.issued_pairs + work.rescale_ops,
             tasks.minimum_tiles_per_sm * tile_work,
             tasks.minimum_scalar_per_sm,
             std::max(1e-6, std::min(tasks.efficiency, tasks.fill)),
             tasks.imbalance,
             overlap ? 0. : domain.exposed_fraction}
        );
    };
    nongemm::Overlap compute = evaluate_order(work.standard);
    bool paired = false;
    if (work.paired) {
        const nongemm::Overlap alternative = evaluate_order(*work.paired);
        if (alternative.seconds < compute.seconds) {
            paired = true;
            compute = alternative;
        }
    }
    const AttentionTasks& selected = paired ? *work.paired : work.standard;
    const double scale = request.compulsory_kv_bytes <= domain.kv_cache_fraction * request.l2_bytes
                             ? 1.
                             : std::min(
                                   work.sharing_groups,
                                   1. + domain.kv_reload_fraction * (work.sharing_groups - 1.)
                               );
    const double kv_width = request.query_width + (request.latent ? 0. : request.value_width);
    const double kv = std::min(
                          work.valid_keys * (kv_width * request.kv_bytes),
                          request.compulsory_kv_bytes * scale
                      )
                      * (tile.aligned ? domain.aligned_factor : domain.unaligned_factor);
    const double queries = work.active_query_elements * request.query_bytes;
    const bool split = tile.split > 1;
    const double workspace = work.merge_rows * partial_row_bytes(request);
    const double uncached = work.merge_rows * request.query_width * request.query_bytes;
    const double q_load = !split ? queries
                          : queries <= domain.query_cache_fraction * request.l2_bytes
                              ? std::min(queries, uncached)
                              : uncached;
    const double bytes = q_load + kv + (split ? workspace : request.output_bytes);
    const Stage first = stage(
        bytes / m.bandwidth,
        compute.seconds,
        m.launch,
        "hbm_kv_bandwidth",
        compute.scalar > compute.tensor ? "sfu_exp2" : "tensor_core_mma"
    );
    AttentionTiming timing{
        paired,
        warp_overlap && selected.largest_tiles >= domain.overlap_tiles,
        compute.tensor,
        compute.scalar,
        bytes,
        workspace,
        first.seconds,
        first.binding
    };
    if (split) {
        const double alu = 2. * request.value_width + 4.;
        const double floor = std::max(
            {work.merge_rows * alu / m.alu_rate / work.merge_parallelism,
             work.merge_rows / m.scalar_rate / work.merge_parallelism,
             work.minimum_merge_per_sm * alu / (m.alu_rate / m.processors),
             work.minimum_merge_per_sm / (m.scalar_rate / m.processors)}
        );
        const double merge_bytes = workspace + request.output_bytes;
        const Stage merge = stage(
            merge_bytes / m.bandwidth,
            floor,
            m.launch,
            "split_kv_merge_workspace_hbm",
            "split_kv_merge_compute"
        );
        timing.seconds += merge.seconds;
        timing.traffic_bytes += merge_bytes;
        if (merge.seconds > first.seconds)
            timing.binding = merge.binding;
    }
    if (!std::isfinite(timing.seconds))
        throw std::invalid_argument("attention latency exceeds floating-point range");
    if (timing.seconds + 1e-12 * std::max(1., request.lower_bound) < request.lower_bound)
        throw std::logic_error("attention schedule violates model floor");
    return timing;
}

struct Ranked {
    AttentionChoice choice;
    std::size_t order;

    [[nodiscard]] auto
    key() const {
        return std::tuple{
            choice.timing.seconds,
            choice.timing.workspace_bytes,
            -choice.allocation.occupancy_pct,
            order
        };
    }

    [[nodiscard]] bool
    operator<(const Ranked& rhs) const {
        return key() < rhs.key();
    }
};

using Count = AttentionCount;
using Limit = occupancy::Count;
constexpr Limit row_grain = 16;

Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

// Wide-count problems may exceed the launch integer range. Saturation is
// confined to upper bounds; their task and wave counts remain exact.
Limit
bound(double value) {
    constexpr Limit largest = std::numeric_limits<Limit>::max();
    return value >= static_cast<double>(largest) ? largest
                                                 : static_cast<Limit>(std::max(0., value));
}

std::vector<Count>
axis(std::span<const Count> supplied, Limit grain, double demand, double available) {
    if (!supplied.empty())
        return {supplied.begin(), supplied.end()};
    const std::vector<Limit> values = bounded_doublings(grain, bound(demand), bound(available));
    return {values.begin(), values.end()};
}

struct TileWindow {
    double fixed_bytes, panel_bytes;
    Count max_stages;

    struct Team {
        Count warps;
        Limit registers;
        std::optional<AttentionAllocation> first_stage{};
    };

    std::vector<Team> teams;
};

struct LaunchSpace {
    const AttentionSearch& request;
    occupancy::Capacity capacity;
    double workspace;
    bool derived;

    struct Budget {
        Count warps;
        double registers;
    };

    std::vector<Budget> budgets;

    explicit LaunchSpace(const AttentionSearch& q)
        : request(q),
          capacity(occupancy::capacity(q.limits)),
          workspace(workspace_limit(
              q.workspace_bytes > 0. ? q.workspace_bytes : std::numeric_limits<double>::infinity(),
              q.max_workspace_bytes
          )),
          derived(
              q.triton
              || q.domain.derived_geometry
              || q.domain.warps.empty()
              || q.domain.stages.empty()
          ) {
        for (const Count warps : axis(q.domain.warps, 1, 0., capacity.warps)) {
            if (!warps || warps > static_cast<Count>(q.limits.max_threads / q.limits.warp_size))
                continue;
            if (q.triton && !std::has_single_bit(warps))
                continue;
            const Limit raw = occupancy::register_capacity(q.limits, static_cast<Limit>(warps));
            budgets.push_back({warps, std::min(q.register_cap, static_cast<double>(raw))});
        }
    }

    [[nodiscard]] TileWindow
    window(const AttentionTile& tile) const {
        const AttentionDomain& domain = request.domain;
        const AttentionOperands staged = request.staged();
        const double rows = static_cast<double>(tile.rows);
        const double cols = static_cast<double>(tile.columns);
        // Q and the softmax scratch live across the loop. Each pipeline
        // slot holds one padded K/V panel; MLA shares K's latent storage.
        const double fixed =
            rows * (staged.query_width + cols) * staged.query_bytes + domain.barrier_bytes;
        const double panel = cols
                             * (staged.query_width
                                + tile.key_padding
                                + (request.latent ? 0. : staged.value_width + tile.value_padding))
                             * staged.kv_bytes;
        const Count slots = static_cast<Count>(bound((capacity.shared_bytes - fixed) / panel));
        TileWindow result{fixed, panel, slots, {}};
        if (derived && !slots)
            return result;
        if (request.triton
            && (!std::has_single_bit(tile.rows)
                || !std::has_single_bit(tile.columns)
                || cols < dot_grain(domain.atom_k, staged.query_bytes == 1. ? 32 : 16)))
            return result;
        // A warp can own one m16n8 accumulator fragment of either dot.
        // More warps than both products have fragments would be idle.
        // Triton redistributes both dots across the same team, so both need
        // a distinct fragment for every warp, including on masked tails.
        const double fragments =
            request.triton
                ? dot_warp_limit(bound(rows), bound(std::min(cols, staged.value_width)))
                : std::ceil(rows / row_grain) * std::ceil(std::max(cols, staged.value_width) / 8.);
        result.teams.reserve(budgets.size());
        for (const auto& [warps, registers] : budgets) {
            if ((request.triton || domain.warps.empty()) && warps > fragments)
                continue;
            const double threads = static_cast<double>(warps) * request.limits.warp_size;
            const double output = std::ceil(rows * staged.value_width / threads);
            const double softmax = 2. * std::ceil(rows / (8. * warps)) + domain.reserve;
            const double scores = std::ceil(rows * cols / threads);
            const double demand = output + softmax + scores;
            if (derived && demand > registers)
                continue;
            // Archived grids reported a saturating pressure estimate.
            result.teams.push_back({warps, bound(derived ? demand : std::min(512., demand))});
        }
        return result;
    }
};

// A population has at least ceil(n / SMs) waves at every threshold
// reached by n tasks. Equal loads may be aggregated before sorting.
struct TaskLoads {
    std::vector<std::pair<Count, Count>> levels;
    Count count{};

    void
    add(Count work, Count frequency = 1) {
        if (!work || !frequency)
            return;
        count += frequency;
        // Zigzag pairing yields at most two sums on the regular interior
        // (ceil(a) + ceil(b) with a + b constant), plus the two end cases.
        if (!levels.empty() && levels.back().first == work)
            levels.back().second += frequency;
        else if (levels.size() > 1 && levels[levels.size() - 2].first == work)
            levels[levels.size() - 2].second += frequency;
        else
            levels.emplace_back(work, frequency);
    }

    Count
    floor(Count groups, Count processors) {
        std::ranges::sort(levels, std::greater<>{});
        Count bound = 0, issued = 0;
        for (const auto& [work, frequency] : levels) {
            issued += frequency * groups;
            bound = std::max(bound, divide_up(issued, processors) * work);
        }
        return bound;
    }
};

AttentionTasks
task_summary(
    Count count,
    Count groups,
    Count processors,
    Count tiles,
    bool penalize,
    Count largest,
    nongemm::LowerBound floor
) {
    const Count ctas = count * groups;
    const double mean = static_cast<double>(tiles) / count;
    return {
        static_cast<double>(ctas) / (divide_up(ctas, processors) * static_cast<double>(processors)),
        std::min(1., static_cast<double>(ctas) / processors),
        penalize ? std::max(1., largest / mean) : 1.,
        static_cast<double>(largest),
        static_cast<double>(floor.tiles),
        static_cast<double>(floor.scalar_ops)
    };
}

struct TileLoads {
    TaskLoads tensor, scalar;

    void
    add(Count rows, Count columns, Count tiles, Count blocks, Count frequency) {
        if (!tiles || !frequency)
            return;
        tensor.add(tiles, frequency);
        scalar.add(rows * (tiles * columns + tiles - blocks), frequency);
    }

    AttentionTasks
    tasks(Count groups, Count processors, Count tiles, bool penalize) {
        const nongemm::LowerBound floor{
            tensor.floor(groups, processors),
            scalar.floor(groups, processors)
        };
        return task_summary(
            tensor.count,
            groups,
            processors,
            tiles,
            penalize,
            tensor.levels.front().first,
            floor
        );
    }
};
} // namespace

std::optional<AttentionPopulation>
attention_population(const AttentionExtent& extent, const AttentionTile& tile) {
    const Count rows = tile.rows, columns = tile.columns, split = tile.split;
    const Count queries = extent.queries, keys = extent.keys;
    if (!queries
        || !keys
        || !rows
        || !columns
        || !split
        || !tile.packed
        || !extent.query_width
        || !extent.processors
        || !extent.group_heads
        || !extent.batch_kv_heads
        || tile.packed > extent.group_heads)
        throw std::invalid_argument("invalid attention extent or tile");
    const Count blocks = divide_up(queries, rows), last = divide_up(keys, columns);
    const Count masked = extent.causal && queries > keys ? (queries - keys) / rows : 0;
    const Count active = blocks - masked;
    // Keep the explicit histogram bounded. Beyond this envelope the adapter
    // supplies the same population via periodic arbitrary-integer algebra.
    constexpr Count maximum = std::numeric_limits<Count>::max();
    if ((extent.causal && split > 1 && active > 4096) || columns == maximum)
        return std::nullopt;
    Count room = maximum;
    for (const Count factor : {extent.batch_kv_heads, extent.group_heads, rows, active}) {
        if (factor > room)
            return std::nullopt;
        room /= factor;
    }
    if (extent.query_width > room || last > room / (columns + 1))
        return std::nullopt;
    const Count groups_per_head = divide_up(extent.group_heads, tile.packed);
    const Count groups = groups_per_head * extent.batch_kv_heads;
    const Count heads = extent.batch_kv_heads * extent.group_heads;
    const auto tiles_at = [&](Count block) {
        if (!extent.causal || block == blocks - 1)
            return last;
        return divide_up(keys - (queries - (block + 1) * rows), columns);
    };
    const Count sm = extent.processors;
    const Count active_rows = queries - masked * rows;
    const Count tail_rows = queries - (blocks - 1) * rows;
    TileLoads paired;
    Count tiles = 0, positions = 0, merge_rows = 0, merge_floor = 0, shards = active;
    AttentionTasks standard{};
    const bool try_pair = extent.causal && !extent.decode && split == 1 && active >= 2;
    nongemm::LowerBound direct{};
    const auto charge = [&](Count waves, Count n) {
        if (!waves || !n)
            return;
        direct.tiles = std::max(direct.tiles, waves * n);
        direct.scalar_ops = std::max(direct.scalar_ops, waves * rows * (n * (columns + 1) - 1));
    };
    if (!extent.causal || active == 1) {
        // Every active row sees the same KV range. Only the longer shards
        // and the entire population can set an indivisible-task floor.
        const Count per_row = std::min(split, last);
        tiles = last * active;
        positions = keys * active;
        shards = per_row * active;
        charge(divide_up(groups * shards, sm), last / split);
        charge(divide_up(groups * active * (last % split), sm), last / split + 1);
        standard = task_summary(shards, groups, sm, tiles, false, divide_up(last, split), direct);
        if (split > 1) {
            merge_rows = active_rows * per_row;
            merge_floor = std::max(
                              divide_up(heads * active, sm) * tail_rows,
                              divide_up(heads * (active - 1), sm) * rows
                          )
                          * per_row;
        }
    } else if (split == 1) {
        // The clipped final query block need not follow the interior slope.
        const Count interior = active - 1;
        tiles = last;
        positions = keys;
        charge(divide_up(groups, sm), last);
        // On each residue, shift by a whole number of both KV panels and
        // SM waves. The tile count rises linearly as the suffix waves fall.
        const Count panel_period = columns / std::gcd(rows, columns);
        const Count wave_period = sm / std::gcd(sm, groups * panel_period);
        const Count step =
            wave_period > interior / panel_period ? interior : panel_period * wave_period;
        for (Count i = 0; i < step; ++i) {
            const Count n = tiles_at(masked + i);
            const Count waves = divide_up(groups * (active - i), sm);
            const Count end = (interior - 1 - i) / step;
            if (!end) {
                tiles += n;
                positions += std::min(n * columns, keys);
                charge(waves, n);
                continue;
            }
            const Count rise = rows * step / columns;
            const Count fall = groups * step / sm;
            const Count final = n + end * rise;
            const Count sum = (n + final) * (end + 1) / 2;
            tiles += sum;
            positions += sum * columns - (final == last ? last * columns - keys : 0);
            // Both bounds are concave quadratics in the progression index.
            // The scalar vertex is shifted by 1/(2*rise*(columns+1)) from
            // the tensor vertex, so the same two adjacent integers suffice.
            const Count k = waves * rise <= fall * n
                                ? 0
                                : std::min(end, (waves * rise - fall * n) / (2 * rise * fall));
            charge(waves - k * fall, n + k * rise);
            if (k < end)
                charge(waves - (k + 1) * fall, n + (k + 1) * rise);
        }
        standard = task_summary(active, groups, sm, tiles, try_pair, last, direct);
        if (try_pair) {
            // Opposite interior rows gain and lose the same number of
            // panels per period. The first pair contains the clipped tail.
            paired.add(rows, columns, tiles_at(masked) + last, 2, 1);
            const Count inside = active / 2 - 1;
            for (Count i = 1; i <= std::min(inside, panel_period); ++i) {
                const Count work = tiles_at(masked + i) + tiles_at(blocks - 1 - i);
                paired.add(rows, columns, work, 2, 1 + (inside - i) / panel_period);
            }
            if (active % 2)
                paired.add(rows, columns, tiles_at(masked + active / 2), 1, 1);
        }
    } else {
        TileLoads ordinary;
        TaskLoads merge;
        for (Count i = 0; i < active; ++i) {
            const Count n = tiles_at(masked + i);
            tiles += n;
            positions += std::min(n * columns, keys);
            // Round-robin shards contain either floor(n/split) or one more tile.
            if (n >= split)
                ordinary.add(rows, columns, n / split, 1, split - n % split);
            ordinary.add(rows, columns, n / split + 1, 1, n % split);
            const Count height = i + 1 == active ? tail_rows : rows;
            const Count work = height * std::min(n, split);
            merge.add(work);
            merge_rows += work;
        }
        merge_floor = merge.floor(heads, sm);
        shards = ordinary.tensor.count;
        standard = ordinary.tasks(groups, sm, tiles, false);
    }
    const Count merge_ctas = heads * active;
    const double parallelism =
        static_cast<double>(merge_ctas) / (static_cast<double>(divide_up(merge_ctas, sm)) * sm);
    return AttentionPopulation{
        tile,
        standard,
        try_pair ? std::optional{paired.tasks(groups, sm, tiles, true)} : std::nullopt,
        static_cast<double>(groups * tiles * rows * columns),
        static_cast<double>(groups * (tiles - shards) * rows),
        static_cast<double>(groups * positions),
        static_cast<double>(groups_per_head * active),
        static_cast<double>(heads * active_rows * extent.query_width),
        static_cast<double>(heads * merge_rows),
        std::max(1e-6, parallelism),
        static_cast<double>(merge_floor)
    };
}

AttentionAxes
attention_axes(
    const AttentionSearch& request,
    double queries,
    double keys,
    double group_heads,
    bool decode,
    std::span<const Count> rows,
    std::span<const Count> columns
) {
    if (!(queries >= 1.
          && keys >= 1.
          && group_heads >= 1.
          && request.query_width >= 1.
          && request.value_width >= 1.
          && request.query_bytes > 0.
          && request.kv_bytes > 0.))
        throw std::invalid_argument("invalid attention shape or element width");
    const AttentionDomain& d = request.domain;
    const AttentionOperands staged = request.staged();
    const double shared = occupancy::capacity(request.limits).shared_bytes - d.barrier_bytes;
    // The same Bc is the N axis of QK and the reduction axis of PV. A
    // warp-level dot can serve decode even on a warp-group architecture.
    const Limit grain = dot_grain(d.atom_k, staged.query_bytes == 1. ? 32 : 16);
    const double min_column = columns.empty() ? grain : std::ranges::min(columns);
    const double kv =
        (staged.query_width + (request.latent ? 0. : staged.value_width)) * staged.kv_bytes;
    const double slots = d.stages.empty() ? 1. : std::ranges::min(d.stages);
    const double row_cap = (shared - slots * min_column * kv)
                           / ((staged.query_width + min_column) * staged.query_bytes);
    AttentionAxes result;
    const double least_rows =
        rows.empty() ? std::max<double>(row_grain, decode ? queries : 1.) : std::ranges::min(rows);
    result.minimum_unpadded_shared_bytes = std::ceil(
        d.barrier_bytes
        + least_rows * (staged.query_width + min_column) * staged.query_bytes
        + slots * min_column * kv
    );
    result.rows = axis(rows, row_grain, decode ? queries * group_heads : queries, row_cap);
    if (decode && rows.empty())
        std::erase_if(result.rows, [queries](Count height) { return height < queries; });
    if (result.rows.empty())
        return result;
    const double min_row = std::ranges::min(result.rows);
    const double column_cap = (shared - min_row * staged.query_width * staged.query_bytes)
                              / (slots * kv + min_row * staged.query_bytes);
    result.columns = axis(columns, grain, keys, column_cap);
    return result;
}

namespace {
// A causal block with h output rows and n KV panels contributes
// h*min(n,split) FP32 rows to the merge. Invert this monotone function,
// consuming a saturated prefix of the staircase. Head packing changes
// parallelism, never the number of logical outputs in the workspace.
double
workspace_splits(
    const LaunchSpace& space,
    const AttentionGrid& grid,
    const AttentionRow& group,
    Count columns,
    double upper
) {
    if (upper <= 1. || !std::isfinite(space.workspace))
        return upper;
    const double row_bytes =
        partial_row_bytes(space.request) * grid.batch_kv_heads * grid.group_heads;
    double budget = std::floor(space.workspace / row_bytes);
    const double rows = group.active_rows > 0. ? group.active_rows : grid.queries;
    if (budget < rows)
        return 1.; // A split must store at least one partial for every active row.
    // Measure the saturated prefix from zero. Subtracting a single tile
    // directly from an arbitrary-width Q can leave its binary64 value unchanged.
    for (double covered = 0.; covered < rows; covered += group.rows) {
        const double remaining = rows - covered;
        const double fit = std::floor(budget / remaining);
        if (fit >= upper)
            return upper;
        const double height = std::min<double>(group.rows, remaining);
        const double panels = std::ceil((grid.keys - rows + covered + height) / columns);
        if (!grid.causal || fit < panels)
            return std::max(1., fit); // No intermediate buffer for a single shard.
        budget -= height * panels;
    }
    return upper;
}

std::vector<AttentionShape>
shapes(
    const AttentionGrid& grid,
    const LaunchSpace* space,
    std::span<const AttentionLayout> layouts
) {
    if (!(grid.keys > 0 && grid.queries > 0 && grid.group_heads >= 1 && grid.batch_kv_heads >= 1))
        throw std::invalid_argument("invalid attention grid");
    if (grid.rows.empty() || grid.columns.empty())
        return {};
    const AttentionCount shortest =
        std::ranges::min_element(grid.rows, {}, &AttentionRow::rows)->rows;
    const bool derived = space && space->derived;
    std::vector<AttentionShape> shapes;
    for (const AttentionRow& group : grid.rows) {
        const Count row = group.rows;
        const double blocks = group.active_blocks;
        if (!row || !(blocks >= 1.))
            throw std::invalid_argument("invalid attention tile height");
        if (grid.decode && grid.queries * grid.group_heads < shortest && row != shortest)
            continue;
        const double packed =
            grid.decode ? std::min(grid.group_heads, std::max(1., std::floor(row / grid.queries)))
                        : 1.;
        const double groups = grid.batch_kv_heads * std::ceil(grid.group_heads / packed);
        const AttentionCount heads =
            packed >= static_cast<double>(row) ? row : static_cast<AttentionCount>(packed);
        const double base = blocks * groups;
        for (std::size_t i = 0; i < grid.columns.size(); ++i) {
            const Count column = grid.columns[i];
            if (!column)
                throw std::invalid_argument("invalid attention tile width");
            if (!derived
                && column > std::max(grid.oversize_floor, grid.keys * grid.oversize_multiple))
                continue;
            double max_split = std::ceil(grid.keys / column);
            if (grid.splits.empty()) {
                // One CTA per non-empty query block and packed group per
                // shard. Cover the requested SM waves or exhaust the panels.
                const double waves = std::max(1., std::ceil(grid.maximum_base_ctas / base));
                max_split = std::min(max_split, waves);
            } else if (!derived && base >= grid.maximum_base_ctas)
                max_split = 1.;
            if (derived) {
                const AttentionLayout& layout = layouts[i];
                const TileWindow window = space->window(
                    {row,
                     column,
                     1,
                     heads,
                     layout.key_padding,
                     layout.value_padding,
                     layout.aligned}
                );
                const auto& stages = space->request.domain.stages;
                const Count minimum = stages.empty() ? 1 : std::ranges::min(stages);
                if (window.teams.empty() || minimum > window.max_stages)
                    continue;
                // ceil(panels/split) >= s iff (s-1)*split < panels.
                if (minimum > 1)
                    max_split = std::floor((max_split - 1.) / (minimum - 1));
            }
            if (space)
                max_split = workspace_splits(*space, grid, group, column, max_split);
            if (grid.splits.empty()) {
                const Count last = static_cast<Count>(bound(max_split));
                for (Count split = 1; split <= last; ++split)
                    shapes.push_back({row, column, split, heads});
                continue;
            }
            for (const Count split : grid.splits) {
                if (!split)
                    throw std::invalid_argument("invalid attention split");
                if (split > max_split)
                    continue;
                shapes.push_back({row, column, split, heads});
            }
        }
    }
    return shapes;
}
} // namespace

std::vector<AttentionShape>
attention_shapes(const AttentionGrid& grid) {
    return shapes(grid, nullptr, {});
}

std::vector<AttentionShape>
attention_shapes(
    const AttentionSearch& request,
    const AttentionGrid& grid,
    std::span<const AttentionLayout> layouts
) {
    if (layouts.size() != grid.columns.size())
        throw std::invalid_argument("attention columns and layouts disagree");
    const LaunchSpace space(request);
    return shapes(grid, &space, layouts);
}

AttentionPlan
search_attention(
    const AttentionSearch& request,
    std::span<const AttentionPopulation> populations,
    std::size_t top_k
) {
    const occupancy::Limits& limits = request.limits;
    const AttentionDomain& domain = request.domain;
    const nongemm::Machine& m = request.machine;
    if (!(m.tensor_rate > 0
          && m.alu_rate > 0
          && m.scalar_rate > 0
          && m.processors > 0
          && m.bandwidth > 0
          && request.useful_pairs > 0
          && limits.warp_size > 0
          && limits.max_threads > 0
          && domain.reserve >= 0))
        throw std::invalid_argument("invalid attention machine or work");
    const LaunchSpace space(request);
    AttentionPlan plan;
    plan.domain.capacity = space.capacity;
    for (const auto& budget : space.budgets)
        plan.domain.warps.push_back(budget.warps);
    const auto reject =
        [&](const AttentionAllocation& allocation, AttentionLimit limit, Count count) {
            plan.rejected[static_cast<std::size_t>(limit)] += count;
            if (plan.examples.size() < 8)
                plan.examples.push_back({allocation, limit});
        };
    const double cap =
        std::min(request.register_cap, static_cast<double>(limits.max_registers_per_thread));
    // Keep the stable ordering of an exhaustive sort using O(top_k) storage.
    // In particular, split counts grow with SM count and KV length.
    std::vector<Ranked> closest;
    std::size_t order = 0;
    const auto retain = [&](const AttentionAllocation& allocation, const AttentionTiming& timing) {
        if (!top_k)
            return;
        Ranked entry{{allocation, timing}, order++};
        if (closest.size() == top_k) {
            if (!(entry < closest.front()))
                return;
            std::pop_heap(closest.begin(), closest.end());
            closest.back() = entry;
        } else {
            closest.push_back(entry);
        }
        std::push_heap(closest.begin(), closest.end());
    };
    const AttentionTile* previous = nullptr;
    TileWindow window{};
    AttentionWindow* coverage = nullptr;
    for (std::size_t index = 0; index < populations.size(); ++index) {
        const AttentionPopulation& work = populations[index];
        const AttentionTile& tile = work.tile;
        // The SDK also accepts externally counted populations that have
        // not passed through the split generator.
        if (work.merge_rows * partial_row_bytes(request) > space.workspace)
            continue;
        if (!previous
            || tile.rows != previous->rows
            || tile.columns != previous->columns
            || tile.packed != previous->packed
            || tile.key_padding != previous->key_padding
            || tile.value_padding != previous->value_padding) {
            window = space.window(tile);
            previous = &tile;
            coverage = nullptr;
        }
        const std::size_t before = plan.feasible;
        Count depth = 0;
        const Count panels = static_cast<Count>(bound(work.standard.largest_tiles));
        const Count stage_limit = std::min(window.max_stages, panels);
        std::array<std::optional<AttentionTiming>, 2> timings;
        for (auto& [warps, registers, first_stage] : window.teams) {
            const occupancy::Count threads =
                static_cast<occupancy::Count>(warps) * limits.warp_size;
            std::optional<AttentionAllocation> best;
            const auto consider = [&](Count stages, Count count) {
                plan.attempted += count;
                AttentionAllocation a{index, warps, stages, registers, 0., -1., 0, 0, {}};
                if (!space.derived && registers > cap) {
                    reject(a, AttentionLimit::Registers, count);
                    return;
                }
                a.smem_bytes = std::ceil(window.fixed_bytes + stages * window.panel_bytes);
                if (a.smem_bytes > limits.smem_per_cta) {
                    reject(a, AttentionLimit::Shared, count);
                    return;
                }
                const occupancy::Result r =
                    occupancy::evaluate(limits, {registers, threads, a.smem_bytes});
                a.limiter = occupancy::primary_limiter(limits, r);
                if (r.infeasible) {
                    reject(a, AttentionLimit::Residency, count);
                    return;
                }
                plan.feasible += count;
                depth = std::max(depth, stages + count - 1);
                if (limits.supported) {
                    a.occupancy_pct = decimal::round_scaled(r.occupancy_pct, 10.);
                    a.resident = r.resident_ctas;
                    a.cliff = r.next_reg_cliff;
                }
                if (!best || best->occupancy_pct < a.occupancy_pct)
                    best = a;
            };
            if (domain.stages.empty()) {
                // Every depth in this interval fits. More panels cannot
                // improve residency; pricing uses task work, not depth.
                // Count all legal allocations and evaluate the first tie.
                const Count count =
                    domain.async_copy ? stage_limit : std::min<Count>(1, stage_limit);
                if (!count)
                    continue;
                if (first_stage) {
                    // A change in the KV split changes the upper bound but
                    // leaves this allocation and its occupancy unchanged.
                    plan.attempted += count;
                    plan.feasible += count;
                    depth = std::max(depth, count);
                    best = first_stage;
                    best->population = index;
                } else {
                    consider(1, count);
                    first_stage = best;
                }
            } else {
                for (const Count stages : domain.stages)
                    if (!space.derived || stages <= stage_limit)
                        consider(stages, 1);
            }
            if (best) {
                if (!coverage)
                    coverage = &plan.domain.windows.emplace_back(
                        tile.rows,
                        tile.columns,
                        tile.packed,
                        window.fixed_bytes,
                        window.panel_bytes,
                        window.max_stages
                    );
                if (!coverage->launches)
                    coverage->teams.push_back({warps, registers});
                const bool overlap = request.overlap_supported && warps >= domain.overlap_warps;
                std::optional<AttentionTiming>& timing = timings[overlap];
                if (!timing)
                    timing = price(request, work, overlap);
                retain(*best, *timing);
            }
        }
        if (coverage && depth) {
            coverage->launches += plan.feasible - before;
            coverage->max_stages = std::max(coverage->max_stages, depth);
            coverage->max_split_kv = std::max(coverage->max_split_kv, tile.split);
            plan.domain.max_stages = std::max(plan.domain.max_stages, depth);
        }
    }
    std::sort_heap(closest.begin(), closest.end());
    plan.choices.reserve(closest.size());
    for (const Ranked& candidate : closest)
        plan.choices.push_back(candidate.choice);
    return plan;
}

std::optional<AttentionSchedule>
schedule_attention(
    const AttentionSearch& request,
    const AttentionGeometry& geometry,
    std::size_t top_k
) {
    const AttentionExtent& e = geometry.extent;
    if (e.query_width != request.query_width || e.processors != request.machine.processors)
        throw std::invalid_argument("attention workload and target disagree with geometry");
    const Count masked = e.causal && e.queries > e.keys ? e.queries - e.keys : 0;
    AttentionGrid grid{
        {},
        {},
        geometry.splits,
        static_cast<double>(e.queries),
        static_cast<double>(e.keys),
        static_cast<double>(e.group_heads),
        static_cast<double>(e.batch_kv_heads),
        geometry.maximum_base_ctas,
        geometry.oversize_floor,
        geometry.oversize_multiple,
        e.decode,
        e.causal
    };
    for (const Count row : geometry.rows) {
        if (!row)
            throw std::invalid_argument("invalid attention tile height");
        grid.rows.push_back(
            {row,
             static_cast<double>(divide_up(e.queries, row) - masked / row),
             static_cast<double>(e.queries - masked / row * row)}
        );
    }
    for (const AttentionLayout& layout : geometry.layouts)
        grid.columns.push_back(layout.columns);
    std::vector<AttentionShape> shapes = attention_shapes(request, grid, geometry.layouts);
    std::vector<AttentionPopulation> populations;
    populations.reserve(shapes.size());
    for (const AttentionShape& shape : shapes) {
        const auto layout =
            std::ranges::find(geometry.layouts, shape.columns, &AttentionLayout::columns);
        const AttentionTile tile{
            shape.rows,
            shape.columns,
            shape.split,
            shape.packed,
            layout->key_padding,
            layout->value_padding,
            layout->aligned
        };
        const std::optional<AttentionPopulation> profile = attention_population(e, tile);
        if (!profile)
            return std::nullopt;
        populations.push_back(*profile);
    }
    return AttentionSchedule{std::move(shapes), search_attention(request, populations, top_k)};
}
} // namespace proofline::kernels
