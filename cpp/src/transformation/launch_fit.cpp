#include "proofline/transformation/launch_fit.hpp"
#include "../kernels/vector_domain.hpp"
#include "launch_cache.hpp"

#include "machine_tiles.hpp"
#include "product_inventory.hpp"
#include "proofline/kernels/kernel_catalog.hpp"
#include "proofline/kernels/product_space.hpp"
#include "vector_domain.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

namespace proofline::transformation {
namespace {
using kernels::Backend;
using kernels::Guard;
using kernels::KernelFamily;
using kernels::KernelProgram;
using kernels::MatrixSchedule;
using kernels::ProductSpace;
using machine::Tile;
using occupancy::Count;

// The launch API specializes M at dispatch. Columns, panel depth, and
// pipeline stages are constants of the compiled function. Calls with the
// same M therefore share one choice even if N or K differ.
struct Observation {
    LaunchSample sample;
    machine::FixedProduct price;
};

struct Row {
    Count m;
    std::vector<Observation> observations;
};

// Unknown dimensions stay open: compare panel requests per useful product
// instead of inventing a time sample. Known tails still pay for padded work.
double
structural(const Tile& tile, const LaunchSample& shape, double partitions) {
    const auto fill = [](double extent, double block) {
        return extent > 0. ? extent / (std::ceil(extent / block) * block) : 1.;
    };
    const double utilization =
        fill(shape.m, tile.m) * fill(shape.n, tile.n) * fill(shape.k, tile.k);
    // More independent resident groups can overlap latency. A CTA can
    // issue at most one warp per partition in a cycle. Charge requests per
    // useful product across independent issue groups.
    const double groups = tile.resident * std::min(tile.warps, partitions);
    return (1. / tile.m + 1. / tile.n + 1. / tile.k) / (utilization * tile.efficiency * groups);
}

struct Score {
    double time{}, work{}, scratch{}, warps{};
    auto operator<=>(const Score&) const = default;
};

struct RankedTile {
    Score score;
    Tile tile;

    [[nodiscard]] ProductCandidate
    candidate() const {
        return {
            std::size_t(tile.m),
            std::size_t(tile.n),
            std::size_t(tile.k),
            std::size_t(tile.warps),
            std::size_t(tile.stages),
            std::size_t(tile.scratch),
            score.time
        };
    }
};

Score
score(const Tile& launch, const Row& row, double partitions) {
    Score result;
    result.scratch = launch.scratch;
    result.warps = launch.warps;
    for (const auto& observation : row.observations) {
        const auto& shape = observation.sample;
        if (shape.m && shape.n && shape.k)
            result.time += observation.price.score(launch) * shape.weight;
        result.work += structural(launch, shape, partitions) * shape.weight;
    }
    return result;
}

class ProductChoices {
    double partitions_;
    std::vector<Row> requests_;
    std::vector<Tile> best_;
    MatrixSchedule schedule_;
    Score optimum_{std::numeric_limits<double>::infinity()};

public:
    // Axis extent zero leaves it bounded by the hardware and emitter alone.
    Count m{}, n{}, k{};
    std::size_t candidates{};
    bool priced{};

    ProductChoices(
        const machine::Target& target,
        bool scalar,
        std::span<const LaunchSample> workload
    )
        : partitions_(std::max<Count>(1, target.limits.partitions)) {
        std::map<Count, std::size_t> index;
        bool open_m = false, open_n = false, open_k = false;
        const bool rates = (target.peak_flops > 0. || (scalar && target.scalar_flops > 0.))
                           && target.bandwidth > 0.
                           && target.element_bytes;
        const auto observe = [&](LaunchSample shape) {
            priced |= rates && shape.m && shape.n && shape.k;
            open_m |= !shape.m;
            open_n |= !shape.n;
            open_k |= !shape.k;
            m = std::max<Count>(m, shape.m);
            n = std::max<Count>(n, shape.n);
            k = std::max<Count>(k, shape.k);
            const auto [it, fresh] = index.try_emplace(shape.m, requests_.size());
            if (fresh)
                requests_.push_back({Count(shape.m), {}});
            requests_[it->second].observations.push_back(
                {shape, machine::FixedProduct(target, shape.m, shape.k, shape.n, scalar)}
            );
        };
        for (const LaunchSample& sample : workload)
            if (sample.weight > 0.)
                observe(sample);
        if (requests_.empty())
            observe({});
        if (open_m)
            m = 0;
        if (open_n)
            n = 0;
        if (open_k)
            k = 0;
    }

    void
    consider(Count columns, Count depth, Count stages, const std::vector<Tile>& options) {
        candidates += options.size();
        if (options.empty())
            return;
        Score total;
        for (const auto& row : requests_) {
            Score lowest{std::numeric_limits<double>::infinity()};
            for (const Tile& launch : options)
                lowest = std::min(lowest, score(launch, row, partitions_));
            total.time += lowest.time;
            total.work += lowest.work;
            total.scratch += lowest.scratch;
            total.warps += lowest.warps;
        }
        if (total < optimum_) {
            optimum_ = total;
            best_ = options;
            schedule_.columns = columns;
            schedule_.depth = depth;
            schedule_.stages = stages;
        }
    }

    [[nodiscard]] bool
    compact_pipelines() const {
        return !priced;
    }

    [[nodiscard]] Score
    single_shape_score(const Tile& tile) const {
        return score(tile, requests_.front(), partitions_);
    }

    bool
    install(KernelProgram& program, const Tile* observed = nullptr) {
        if (best_.empty())
            return false;
        // Exact observations have priority. Between them and in the tail,
        // use the actual row tile boundaries of the winning frame, including
        // launches for row counts that were never observed.
        std::map<Count, const Tile*> selections;
        if (observed)
            selections[requests_.front().m] = observed;
        else
            for (const auto& row : requests_) {
                const auto choice = std::ranges::min_element(best_, {}, [&](const Tile& launch) {
                    return score(launch, row, partitions_);
                });
                selections[row.m ? row.m : Guard::max_elements] = &*choice;
            }
        for (const auto& option : best_) {
            const auto edge = static_cast<Count>(option.m);
            if (selections.contains(edge))
                continue;
            const auto choice = std::ranges::min_element(best_, {}, [&](const Tile& launch) {
                return Score{
                    0.,
                    structural(
                        launch,
                        {std::size_t(edge), std::size_t(n), std::size_t(k)},
                        partitions_
                    ),
                    launch.scratch,
                    double(launch.warps)
                };
            });
            selections[edge] = &*choice;
        }
        auto& table = schedule_.buckets;
        for (const auto& [bound, launch] : selections) {
            const int block = static_cast<int>(launch->m);
            const int warps = static_cast<int>(launch->warps);
            if (!table.empty()
                && std::get<1>(table.back()) == block
                && std::get<2>(table.back()) == warps)
                std::get<0>(table.back()) = bound;
            else
                table.emplace_back(bound, block, warps);
        }
        std::get<0>(table.back()) = Guard::max_elements;
        program.matrix = std::move(schedule_);
        return true;
    }
};

// Separate sinks for production selection and an explicit inventory keep
// the normal search free of tracing, allocation and per-frame branches.
struct ProductInventory : ProductChoices {
    using ProductChoices::ProductChoices;
    std::vector<RankedTile> rows;

    [[nodiscard]] static constexpr bool
    compact_pipelines() {
        return false;
    }

    void
    consider(Count, Count, Count, const std::vector<Tile>& options) {
        for (const Tile& launch : options)
            rows.push_back({single_shape_score(launch), launch});
    }
};

void
cuda_products(
    const machine::Target& target,
    bool transpose,
    const LaunchSpace& space,
    ProductChoices& plans
) {
    // CUDA statically allocates two FP32 tiles. NVRTC requires dynamic
    // opt-in to cross 48 KiB. Eight thread rows each cover one full width.
    constexpr Count static_limit = 48 * 1024;
    const Count storage = std::min(space.max_shared_bytes, static_limit);
    const Count cells = storage / (2 * sizeof(float));
    const Count maximum = std::min<Count>(std::sqrt(double(cells)), space.max_warps * 4);
    std::vector<Tile> options;
    for (Count edge = 8; edge <= maximum; edge += 8) {
        const auto panel = machine::PanelStorage::cuda(edge, transpose);
        if (panel.fixed_bytes > std::size_t(storage))
            break;
        const Count warps = edge / 4;
        if (const auto tile = machine::emitted_tile(target, edge, edge, edge, 1, warps, panel))
            options.push_back(*tile);
    }
    plans.consider(0, 0, 1, options);
}

void
triton_products(
    const occupancy::Limits& limits,
    std::string_view dtype,
    std::size_t lhs_panels,
    auto& plans
) {
    // A direct tl.dot operates on power-of-two extents starting at 16.
    // A target's representative WGMMA atom is not the scalar launch ABI.
    constexpr Count grain = 16;
    constexpr Count tail = Guard::tail_margin;
    auto registers = kernels::builtin_gemm_policy().registers;
    registers.fragment_k = occupancy::unbounded_registers;
    const double element = kernels::emitted_element_bytes(dtype);
    const auto layout = [&](std::size_t inputs) {
        return kernels::ProductLayout{element * inputs, element, registers, 0, false, 0., element};
    };
    const ProductSpace single(limits, layout(1));
    const ProductSpace pipeline(limits, layout(lhs_panels));

    // A team's registers are invariant throughout its pipeline interval.
    // Recompute residence only when shared allocation crosses a CTA cliff.
    struct Range {
        Count m, warps, stages, last{};
        kernels::ProductWindow window;
        double resident{1.}, occupancy{1.}, rate{};

        Tile
        at(const occupancy::Limits& limits, Count n, Count k, Count s) {
            const double scratch = window.shared_bytes(s);
            if (s > last) {
                last = stages;
                if (limits.supported) {
                    const auto allocation = occupancy::evaluate(
                        limits,
                        {window.registers, warps * limits.warp_size, scratch}
                    );
                    resident = allocation.resident_ctas;
                    occupancy = resident * warps / limits.max_warps;
                    last = std::min<Count>(
                        last,
                        occupancy::shared_capacity(limits, allocation.resident_ctas)
                            / window.stage_bytes
                    );
                }
            }
            return {
                double(m),
                double(n),
                double(k),
                rate,
                scratch,
                resident,
                occupancy,
                double(s),
                double(warps)
            };
        }
    };

    std::vector<Range> ranges;
    std::vector<Tile> options;
    const auto axis = [tail](Count demand, Count cap) {
        return kernels::bounded_doublings(grain, demand, std::min(tail, cap));
    };
    for (Count n : axis(plans.n, single.max_columns(grain, grain))) {
        for (Count k : axis(plans.k, single.max_depth(grain, n))) {
            const Count steps = plans.k ? 1 + (plans.k - 1) / k : 1 + (Guard::max_elements - 1) / k;
            Count depth = 0;
            ranges.clear();
            options.clear();
            for (Count m : axis(plans.m, single.max_rows(n, k))) {
                const Count teams =
                    std::min<Count>(single.capacity().warps, kernels::dot_warp_limit(m, n));
                const double one_rate = machine::tile_efficiency(double(m) * n, k * element, false);
                const double pipeline_rate =
                    machine::tile_efficiency(double(m) * n, k * element, true);
                for (Count warps = 1; warps <= teams; warps *= 2) {
                    const auto window = single.window({m, n, k}, warps);
                    if (!window.max_stages)
                        continue;
                    Range range{m, warps, std::min(window.max_stages, steps), 0, window};
                    range.rate = one_rate;
                    options.push_back(range.at(limits, n, k, 1));
                    if (range.stages < 2)
                        continue;
                    if (lhs_panels > 1) {
                        range.window = pipeline.window({m, n, k}, warps);
                        range.stages = std::min(range.window.max_stages, steps);
                        range.last = 0;
                        if (range.stages < 2)
                            continue;
                    }
                    // For a structural workload every pipelined point has
                    // the same issue rate at fixed geometry. A longer pipe
                    // can only raise scratch and reduce residency. Thus
                    // the entire s>=2 frame is dominated by its first point.
                    if (plans.compact_pipelines()) {
                        plans.candidates += range.stages - 2;
                        range.stages = 2;
                    }
                    range.rate = pipeline_rate;
                    ranges.push_back(range);
                    depth = std::max(depth, range.stages);
                }
            }
            plans.consider(n, k, 1, options);
            // One frame fixes the three launch constants shared by all row
            // buckets. Each team contributes exactly its feasible interval.
            for (Count s = 2; s <= depth; ++s) {
                options.clear();
                for (Range& range : ranges)
                    if (s <= range.stages)
                        options.push_back(range.at(limits, n, k, s));
                plans.consider(n, k, s, options);
            }
        }
    }
}
} // namespace

RowLaunch
row_launch(
    const KernelProgram& program,
    Backend backend,
    const machine::Target& target,
    std::size_t width,
    int block,
    int warps,
    bool training
) {
    const auto resources = kernels::row_resources(backend, program.family, width, block, warps);
    const auto estimated = kernels::vector_domain::row_registers(
        program,
        backend,
        block,
        warps,
        resources.streaming,
        training
    );
    const auto limits = launch_limits(target);
    RowLaunch result{width, block, warps, resources, estimated, 0};
    if (limits.supported) {
        const Count grant = kernels::vector_domain::row_register_grant(limits, warps);
        result.register_grant = grant;
        result.registers_for_residency = std::min(grant, estimated);
        if (grant > 0)
            result.resident_ctas = occupancy::evaluate(
                                       limits,
                                       {*result.registers_for_residency,
                                        warps * limits.warp_size,
                                        double(resources.shared_bytes)}
            )
                                       .resident_ctas;
    }
    return result;
}

static std::string
launch_issue(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const machine::Target& target
) {
    Guard guard = kernels::kernel_requirements(program, backend, dtype, semantics);
    if (!guard.supported)
        return guard.reason;
    if (target.constraints) {
        const auto& ir = *target.constraints;
        const auto& vendor = ir.architecture().vendor;
        if (vendor == "nvidia") {
            if (std::string reason = kernels::target_restriction(ir.profile(), guard);
                !reason.empty())
                return reason;
            if (dtype == "bf16"
                && ir.profile().device().channels.contains("supports_bf16")
                && !ir.profile().supports("supports_bf16"))
                return "target lacks BF16 execution support";
        } else if (!vendor.empty() && vendor != "unknown" && vendor != "generic")
            return "target uses portable implementation";
    }
    return {};
}

std::string
ProductCandidate::trial(
    std::string_view dtype,
    const LaunchSample& shape,
    std::size_t lhs_panels
) const {
    using std::to_string;
    return std::string(dtype)
           + ":"
           + to_string(shape.m)
           + ","
           + to_string(shape.n)
           + ","
           + to_string(shape.k)
           + ":"
           + to_string(lhs_panels)
           + ":"
           + to_string(bm)
           + ","
           + to_string(bn)
           + ","
           + to_string(bk)
           + ","
           + to_string(warps)
           + ","
           + to_string(stages);
}

std::vector<ProductCandidate>
triton_product_candidates(
    const KernelProgram& program,
    const machine::Target& target,
    std::string_view dtype,
    const LaunchSample& shape,
    std::size_t lhs_panels
) {
    kernels::check_program(program);
    if (program.family != KernelFamily::Gemm)
        throw std::invalid_argument("Expected a GEMM program");
    if (!lhs_panels)
        throw std::invalid_argument("A product needs at least one left operand panel");
    const auto [m, n, k, weight] = shape;
    if (!m
        || !n
        || !k
        || m > Guard::max_elements / k
        || k > Guard::max_elements / n
        || m > Guard::max_elements / n)
        throw std::invalid_argument("Expected positive M, N, K within the kernel indexing domain");
    if (const auto issue = launch_issue(program, Backend::Triton, dtype, "numerical", target);
        !issue.empty())
        throw std::invalid_argument(issue);
    const auto limits = launch_limits(target);
    if (kernels::emitted_register_limit(limits, 1) < 0)
        return {};
    const LaunchSample workload[] = {{m, n, k}};
    ProductInventory plans(target, dtype == "fp32", workload);
    triton_products(limits, dtype, lhs_panels, plans);
    auto& inventory = plans.rows;
    // Both production minima retain the first encountered exact tie.
    // Here a frame and a row each contribute one score, so stable order
    // reproduces their nested minimum without a second selection policy.
    std::ranges::stable_sort(inventory, {}, &RankedTile::score);
    std::vector<ProductCandidate> result;
    result.reserve(inventory.size());
    for (const auto& row : inventory)
        result.push_back(row.candidate());
    return result;
}

static void
bind_registers(
    KernelProgram& program,
    LaunchSpace& space,
    const occupancy::Limits& limits,
    std::span<const kernels::LaunchBucket> buckets
) {
    auto& table = space.register_limits_by_warps;
    if (table.empty()) {
        for (const auto& [bound, block, warps] : buckets) {
            const int cap = static_cast<int>(kernels::emitted_register_limit(limits, warps));
            if (cap != space.max_registers_per_thread
                && std::ranges::find(table, std::pair{warps, cap}) == table.end())
                table.emplace_back(warps, cap);
        }
    }
    program.register_limit = space.max_registers_per_thread;
    program.register_limits_by_warps = table;
}

bool
install_product_trial(
    KernelProgram& program,
    LaunchSpace& space,
    const machine::Target& target,
    std::string_view dtype,
    const LaunchSample& shape,
    std::size_t lhs_panels,
    std::string_view trial
) {
    if (!shape.m || !shape.n || !shape.k)
        return false;
    const auto limits = launch_limits(target);
    const LaunchSample workload[] = {shape};
    ProductInventory plans(target, dtype == "fp32", workload);
    triton_products(limits, dtype, lhs_panels, plans);
    const auto selected = std::ranges::find_if(plans.rows, [&](const RankedTile& row) {
        return row.candidate().trial(dtype, shape, lhs_panels) == trial;
    });
    if (selected == plans.rows.end())
        return false;
    // Keep every feasible team of the requested frame in traversal order.
    // The observed shape is pinned; unobserved M values (e.g. decode in
    // the same function as prefill) use the ordinary structural minima.
    const Tile& hit = selected->tile;
    std::vector<Tile> options;
    for (const auto& row : plans.rows) {
        const auto& tile = row.tile;
        if (tile.n == hit.n && tile.k == hit.k && tile.stages == hit.stages)
            options.push_back(tile);
    }
    plans.ProductChoices::consider(Count(hit.n), Count(hit.k), Count(hit.stages), options);
    if (!plans.install(program, &hit))
        return false;
    space.register_limits_by_warps.clear();
    bind_registers(program, space, limits, program.matrix.buckets);
    return true;
}

std::string
fit_launch(
    KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const machine::Target& target,
    bool prelude,
    std::string_view* adjustment,
    std::span<const LaunchSample> workload,
    LaunchSpace* domain,
    std::size_t lhs_panels,
    LaunchCache* cache,
    bool training
) {
    if (!has_launch_limits(&target))
        return {};
    if (auto issue = launch_issue(program, backend, dtype, semantics, target); !issue.empty())
        return issue;
    const auto limits = launch_limits(target);
    const auto capacity = occupancy::capacity(limits);
    LaunchSpace derived{};
    auto& space = domain ? *domain : derived;
    space = {};
    space.max_shared_bytes = capacity.shared_bytes;
    space.max_warps = capacity.warps;
    const bool product = program.family == KernelFamily::Gemm;
    const bool open =
        workload.empty() || std::ranges::any_of(workload, [product](const LaunchSample& s) {
            return !s.m || !s.k || (product && !s.n);
        });
    space.scope = open ? "open" : workload.size() == 1 ? "shape" : "workload";
    // Check the machine-wide per-thread ceiling separately from each
    // geometry's modeled occupancy. PTXAS must receive the directive too:
    // live register allocation can exceed a fragment-pressure estimate.
    const auto ceiling = capacity.warps ? kernels::emitted_register_limit(limits, 1) : 0;
    if (ceiling < 0) {
        space.max_registers_per_thread = static_cast<int>(occupancy::register_capacity(limits, 1));
        space.max_warps = 0;
        return "CUDA compiler cannot enforce a register ceiling below the ABI minimum of "
               + std::to_string(kernels::cuda_register_floor)
               + " registers per thread";
    }
    space.max_registers_per_thread = static_cast<int>(ceiling);
    const auto finish = [&](std::string issue) {
        if (!issue.empty())
            return issue;
        const auto& buckets = product ? program.matrix.buckets : program.vector_buckets;
        bind_registers(program, space, limits, buckets);
        if (!product && program.family != KernelFamily::Pointwise) {
            const auto capture = [&](std::size_t width, std::size_t rows) {
                if (!width
                    || width > Guard::max_elements
                    || rows > Guard::max_elements / width
                    || std::ranges::any_of(space.rows, [&](const RowLaunch& row) {
                           return row.width == width && row.row_count == rows;
                       }))
                    return;
                for (const auto& [limit, block, warps] : buckets) {
                    if (width <= std::size_t(limit)) {
                        auto row =
                            row_launch(program, backend, target, width, block, warps, training);
                        row.row_count = rows;
                        row.requested_bytes = row_requests(
                            program,
                            row.resources.input_passes,
                            double(rows) * width,
                            kernels::emitted_element_bytes(dtype),
                            row_statistics(program.family, backend, training, rows)
                        );
                        space.rows.push_back(row);
                        break;
                    }
                }
            };
            const auto fixed = program.width();
            for (const auto& sample : workload) {
                const auto width = fixed.value_or(sample.k);
                if (!(sample.weight > 0.)
                    || !width
                    || !sample.k
                    || sample.m > Guard::max_elements / sample.k)
                    continue;
                const auto total = sample.m * sample.k;
                if (total % width == 0)
                    capture(width, total / width);
            }
            if (space.rows.empty() && fixed)
                capture(*fixed, 0);
        }
        return issue;
    };
    if (!product) {
        if (program.family != KernelFamily::Pointwise)
            kernels::check_program(program);
        auto* slot =
            cache && program.family == KernelFamily::Pointwise ? &cache->pointwise : nullptr;
        if (slot && !slot->buckets.empty() && slot->backend == backend && slot->limits == limits) {
            space.candidates = slot->candidates;
            program.vector_buckets = slot->buckets;
            if (adjustment)
                *adjustment = slot->adjustment;
            return finish({});
        }
        std::string_view reason;
        auto issue = derive_vectors(
            program,
            backend,
            target,
            reason,
            space.candidates,
            workload,
            dtype,
            training
        );
        if (slot && issue.empty())
            *slot = {limits, backend, program.vector_buckets, space.candidates, reason};
        if (adjustment)
            *adjustment = reason;
        return finish(std::move(issue));
    }
    LaunchCache::Selection* pending{};
    if (cache) {
        LaunchCache::Key key{
            &target,
            backend,
            std::string(dtype),
            program.transpose_b,
            prelude ? lhs_panels : 1,
            std::vector<LaunchSample>(workload.begin(), workload.end())
        };
        const auto [it, fresh] = cache->products.try_emplace(std::move(key));
        if (!fresh) {
            space = it->second.domain;
            if (it->second.issue.empty())
                program.matrix = it->second.matrix;
            return finish(it->second.issue);
        }
        pending = &it->second;
    }
    ProductChoices plans(target, backend == Backend::Cuda || dtype == "fp32", workload);
    if (backend == Backend::Cuda)
        cuda_products(target, program.transpose_b, space, plans);
    else
        triton_products(limits, dtype, prelude ? lhs_panels : 1, plans);
    space.candidates = plans.candidates;
    std::string issue;
    if (!plans.install(program))
        issue = "No generated GEMM tile fits the target shared memory, registers and thread limits";
    issue = finish(std::move(issue));
    if (pending)
        *pending = {program.matrix, space, issue};
    return issue;
}
} // namespace proofline::transformation
