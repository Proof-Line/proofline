#include "machine_tiles.hpp"

#include "proofline/graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace proofline::transformation::machine {
namespace {

schedule::GemmWidths
uniform(const Target& target) {
    const double width = target.element_bytes;
    return {width, width, width};
}

double
cache_bound_for(
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch,
    schedule::GemmWidths widths,
    double capacity
) {
    if (!(capacity > 0.))
        return std::numeric_limits<double>::infinity();
    return graph::gemm_io_exact(
        {.m = double(m),
         .n = double(n),
         .k = double(k),
         .batch = double(batch),
         .b_a = widths.left,
         .b_b = widths.right,
         .b_c = widths.output},
        capacity
    );
}

// Geometry generation has already solved the allocation problem. A shape
// clips each residency band at the actual number of reduction panels.
// Single-stage issue has its own rate, even within a wider band.
template <class Offer>
void
pipelines(const OutputTile& output, const Panel& panel, double steps, Offer offer) {
    const auto candidate = [&](const StageBand& band, double stages) {
        return offer(
            Tile{
                output.m,
                output.n,
                panel.k,
                output.efficiency * (stages == 1. ? 1. : panel.pipelined_efficiency),
                stages * panel.bytes,
                band.resident,
                band.occupancy,
                stages
            }
        );
    };
    if (candidate(panel.bands.front(), 1.) || steps <= 1.)
        return;
    for (const auto& band : panel.bands) {
        if (band.last > 1. && candidate(band, std::min(band.last, steps)))
            break;
        if (steps <= band.last)
            break;
    }
}

template <bool calibrated>
Cost
evaluate(
    const Target& target,
    const Tiles& candidates,
    double peak,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch,
    schedule::GemmWidths widths,
    double bias_bytes
) {
    if (!m || !n || !batch)
        return {.peak_bytes = 0.};
    const double work = 2. * batch * m * k * n;
    // A broadcast bias is read by the output epilogue once per call. In a
    // split-K plan it belongs to the final reduction, not each partial.
    const double a = widths.left * batch * m * k, b = widths.right * batch * k * n,
                 c = widths.output * batch * m * n + bias_bytes;
    const double compulsory = a + b + c;
    Cost best{.work = work, .bytes = compulsory, .launches = 1, .peak_bytes = 0.};
    if (!(peak > 0 && target.bandwidth > 0 && target.element_bytes))
        return best;

    const auto* library = candidates.library.get();
    const double scalar_rate = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    const double cache_bound =
        cache_bound_for(m, k, n, batch, widths, candidates.cache_capacity) + bias_bytes;
    const auto base_regime = target.eager ? calibration::LaunchRegime::EagerHost
                                          : calibration::LaunchRegime::GraphReplay;
    resources::MemoryHierarchy hierarchy;
    calibration::CalibratedProfile cal;
    calibration::ProgramDemand program;
    if constexpr (calibrated) {
        hierarchy = resolved_hierarchy(target);
        cal = resolved_calibration(target);
        program.steps.resize(1);
    }
    const auto serial = [&](double compute_us, double requested, double dram) {
        return calibration::step_from_hierarchy(
            hierarchy,
            compute_us,
            requested,
            requested,
            requested,
            0.,
            1.,
            target.launch_us,
            0.,
            1.,
            1.,
            dram,
            0.,
            0.,
            base_regime,
            target.cache_regime
        );
    };
    if (m == 1 || n == 1 || k <= 1 || !library || library->outputs.empty()) {
        // Without staging, independent dots fetch both inputs for each
        // output. A vector product has one pass through its inputs.
        const bool streaming = m == 1 || n == 1 || k <= 1;
        const double requested = streaming ? compulsory : a * n + b * m + c;
        best.bytes = std::min(requested, cache_bound);
        if constexpr (calibrated) {
            program.steps[0] = serial(1e6 * (work / scalar_rate), requested, best.bytes);
            const auto pred = calibration::predict(cal, program);
            best.us = pred.us;
            best.log_sigma = pred.log_sigma;
            best.demand = std::move(program);
        } else {
            const double seconds = std::max(
                {work / scalar_rate,
                 best.bytes / target.bandwidth,
                 streaming ? 0. : requested / candidates.cache_rate}
            );
            best.us = target.launch_us + 1e6 * seconds;
        }
        return best;
    }

    const double sms = std::max<std::size_t>(1, target.sms);
    const double bytes_per_sm = target.bandwidth * target.dram_seconds / sms;
    const double outputs = double(batch) * m * n;
    double fastest = std::numeric_limits<double>::infinity();
    // Each partition owns at least one (possibly masked) K panel.
    // Once every grid reaches a wave and every additional split ceases
    // to increase flight capacity, a constant ceil(I/s) interval can only
    // increase padded work and reduction traffic. Dyadic panel depths
    // coarsen those intervals; the smallest depth supplies all breakpoints.
    const std::size_t iterations = 1 + (k - 1) / std::size_t(library->minimum_k);
    const double min_panel = batch * (widths.left * m + widths.right * n) * library->minimum_k;
    const double saturated = std::max(sms / batch, bytes_per_sm * sms / min_panel);
    const double issue_floor = work / peak;
    const double transfer_floor = compulsory / target.bandwidth;
    const double first_reduction = target.launch_us * 1e-6 + c / target.bandwidth;
    const double min_area = library->minimum_m * library->minimum_n;
    const double grid_ctas =
        double(batch) * std::ceil(m / library->minimum_m) * std::ceil(n / library->minimum_n);
    const double output_minimum = grid_ctas * min_area;
    const double split_floor = std::max(
        {2. * output_minimum * k / peak + first_reduction, transfer_floor + target.launch_us * 1e-6}
    );
    const bool monotone_latency =
        !calibrated
        || target.cache_regime == resources::CacheRegime::Cold
        || std::ranges::is_sorted(hierarchy.tiers, {}, &resources::MemoryTier::latency_s);
    const double compute_scale = calibrated ? 1e6 * std::exp(cal.theta[0]) : 1.;
    const double launch_floor = calibrated ? target.launch_us * std::exp(cal.theta[3]) : 0.;
    const auto next = [&](std::size_t count) {
        if (count < 2 || count < saturated || !monotone_latency)
            return count + 1;
        const std::size_t remaining = (iterations - 1) / count;
        return remaining ? 1 + (iterations - 1) / remaining : iterations + 1;
    };
    for (std::size_t count = 1; count <= iterations; count = next(count)) {
        const double split = double(count);
        double workspace = 0., spill = 0., reduction = 0.;
        if (split > 1.) {
            if constexpr (!calibrated)
                if (split_floor >= fastest)
                    break;
            workspace =
                outputs * split * std::max<std::size_t>(sizeof(float), target.element_bytes);
            if (candidates.vram_limit > 0. && workspace > candidates.vram_limit)
                break;
            spill = workspace > candidates.workspace_limit ? workspace : 0.;
            if constexpr (calibrated) {
                program.steps.resize(1);
                program.steps[0] =
                    serial(1e6 * (outputs * (split - 1.) / scalar_rate), workspace + c, c + spill);
                reduction = calibration::step_price_us(cal, program.steps.front());
                // Both the reduction and best possible main step have
                // nondecreasing traffic as more partitions are added.
                // All ports active and zero span give a lower bound,
                // including warm and heterogeneous memory hierarchies.
                if (reduction + launch_floor + compute_scale * issue_floor >= fastest)
                    break;
                const double ws = compulsory + workspace;
                const auto floor = calibration::step_from_hierarchy(
                    hierarchy,
                    1e6 * issue_floor,
                    a + b + workspace,
                    ws,
                    ws,
                    0.,
                    1.,
                    target.launch_us,
                    0.,
                    1.,
                    1.,
                    a + b + spill,
                    0.,
                    0.,
                    base_regime,
                    target.cache_regime
                );
                if (reduction + calibration::step_price_us(cal, floor) >= fastest)
                    break;
                program.steps.push_back(program.steps.front());
            } else {
                reduction = target.launch_us * 1e-6
                            + std::max(
                                {outputs * (split - 1.) / scalar_rate,
                                 (c + spill) / target.bandwidth,
                                 (workspace + c) / candidates.cache_rate}
                            );
                const double main_floor = std::max(
                    {issue_floor,
                     (a + b + spill) / target.bandwidth,
                     (a + b + workspace) / candidates.cache_rate}
                );
                if (main_floor + reduction >= fastest)
                    break;
            }
        }
        const double shortest = std::ceil(k / (split * library->minimum_k));
        if constexpr (!calibrated) {
            if (count > 1) {
                // In units of the minimum tile, padding a coarser output
                // grid is bounded below by rounding its wave to a multiple
                // of that tile's area. This single envelope covers all
                // asymmetric output tiles and every dyadic panel depth.
                const double base = std::ceil(grid_ctas * split / sms);
                double units = std::numeric_limits<double>::infinity();
                for (const WaveFloor& band : library->wave_floors)
                    units = std::min(
                        units,
                        std::ceil(base / band.multiple) * band.multiple / band.efficiency
                    );
                if (2. * sms * min_area * shortest * library->minimum_k * units / peak + reduction
                    > fastest)
                    continue;
            }
        }
        for (const OutputTile& group : library->outputs) {
            const double bm = group.m, bn = group.n;
            if ((bm > library->minimum_m && bm * .5 >= m)
                || (bn > library->minimum_n && bn * .5 >= n))
                continue;
            const double rows = std::ceil(m / bm), cols = std::ceil(n / bn);
            const double grid = batch * rows * cols / sms;
            const double blocks = grid * split;
            const double waves = std::ceil(batch * rows * cols * split / sms);
            const double requested = a * cols + b * rows + c;
            const double req = split > 1. ? requested - c + workspace : requested;
            const double dram = std::min(requested, cache_bound);
            const double outer = split > 1. ? std::max(0., dram - c + spill) : dram;
            const double l2 = req / candidates.cache_rate;
            const double compute_unit = (2. * sms * waves * bm * bn / peak);
            const double span_unit = target.dram_seconds / std::max(1., grid);
            const double compute_floor =
                compute_unit * shortest * library->minimum_k / group.efficiency;
            const double lower = std::max({l2, outer / target.bandwidth, span_unit, compute_floor});
            if constexpr (!calibrated)
                if (lower + reduction >= fastest)
                    continue;
            const double panel_unit = m / rows * widths.left + n / cols * widths.right;
            const double floor = candidates.bandwidth_floor * std::min(1., blocks);
            calibration::StepDemand step;
            if constexpr (calibrated) {
                if (compute_scale * compute_floor + launch_floor + reduction >= fastest)
                    continue;
                const double ws = compulsory + workspace;
                step = calibration::step_from_hierarchy(
                    hierarchy,
                    1e6 * compute_floor,
                    req,
                    ws,
                    ws,
                    std::min(sms, batch * rows * cols * split),
                    1.,
                    target.launch_us,
                    1.,
                    1.,
                    std::max(1., grid),
                    outer,
                    0.,
                    0.,
                    base_regime,
                    target.cache_regime
                );
                if (calibration::step_price_us(cal, step) + reduction >= fastest)
                    continue;
            }

            const auto offer = [&](const Tile& tile, double steps) {
                const double compute = compute_unit * steps * tile.k / tile.efficiency;
                const double streams = tile.stages;
                const double span = steps * span_unit / streams;
                if (compute * compute_scale + launch_floor + reduction >= fastest)
                    return;
                if constexpr (!calibrated)
                    if (span + reduction >= fastest)
                        return;
                double fill = 1.;
                if (bytes_per_sm > 0.) {
                    const double panel = panel_unit * std::min<double>(k, tile.k);
                    fill = std::clamp(
                        tile.stages * panel * std::min(blocks, tile.resident) / bytes_per_sm,
                        floor,
                        1.
                    );
                }
                if constexpr (calibrated) {
                    auto& main = program.steps.front();
                    main = step;
                    main.t_compute_us = 1e6 * compute;
                    main.t_span_us *= steps / streams;
                    if (fill > 0. && fill < 1.)
                        main.tier_t_us[2] /= fill;
                    const double us = calibration::step_price_us(cal, main) + reduction;
                    if (us >= fastest)
                        return;
                    fastest = us;
                    best.demand = program;
                } else {
                    double execution = std::max({compute, l2, span});
                    const double seconds =
                        std::max(execution, outer / (target.bandwidth * fill)) + reduction;
                    if (seconds >= fastest)
                        return;
                    fastest = seconds;
                }
                best.bytes = dram + 2. * spill;
                best.scratch = tile.scratch;
                best.occupancy = tile.occupancy * (blocks / waves);
                best.launches = split > 1. ? 2 : 1;
                best.peak_bytes = workspace;
            };
            for (const auto& panel : group.panels) {
                if (panel.k > library->minimum_k && panel.k / 2. >= k)
                    break;
                if (split > 1. && panel.k * (split - 1.) >= k)
                    break;
                const double steps = std::ceil(k / (split * panel.k));
                // With a larger dyadic depth, padded K can only grow.
                if constexpr (!calibrated) {
                    const double compute = compute_unit * steps * panel.k / group.efficiency;
                    if (std::max(compute, lower) + reduction >= fastest)
                        break;
                }
                pipelines(group, panel, steps, [&](const Tile& tile) {
                    offer(tile, steps);
                    if constexpr (!calibrated)
                        return lower + reduction >= fastest;
                    return false;
                });
            }
        }
    }
    if constexpr (calibrated)
        if (best.demand)
            best.log_sigma = calibration::predict(cal, *best.demand).log_sigma;
    best.us = calibrated ? fastest : target.launch_us + 1e6 * fastest;
    return best;
}

// A matrix-chain cut, a packed projection and a decode block often ask
// the same physical question. Cache only the scalar model: calibrated
// programs also carry hierarchy, coefficient and posterior state.
// The immutable geometry is interned by value in tiles(); retaining it
// prevents its address being recycled while a quote is live.
struct PriceBook {
    std::shared_ptr<const LibrarySpace> domain;
    double peak, scalar, bandwidth, launch, latency, cache_capacity, cache_rate, bandwidth_floor,
        vram_limit, workspace_limit;
    std::size_t sms, width;
    bool operator==(const PriceBook&) const = default;
};

struct Shape {
    std::size_t m, k, n, batch;
    // A chain alternates learned leaves and materialized intermediates.
    // These are shape-local prices, not a change of machine generation.
    double left, right, output, bias;
    bool operator==(const Shape&) const = default;

    [[nodiscard]] std::uint64_t
    hash() const {
        // Use the high product bits: power-of-two dimensions have few
        // distinguishing bits in the low end of their representation.
        constexpr std::uint64_t mix = 0x9e3779b97f4a7c15ULL;
        return (((m * mix + k) * mix + n) * mix + batch) * mix;
    }
};

struct Quote {
    std::size_t generation{};
    Shape shape;
    Cost value;
};

struct Memo {
    PriceBook book{};
    std::size_t generation{};
    // Lazily back groups of nearby slots. A session pricing a single
    // projection need not construct a chain-sized table of Cost objects.
    static constexpr unsigned bits = 10;
    using Page = std::array<Quote, 16>;
    std::array<std::unique_ptr<Page>, (1u << bits) / std::tuple_size_v<Page>> pages{};

    Quote&
    lookup(const PriceBook& current, const Shape& shape) {
        if (book != current) {
            book = current;
            if (++generation == 0) {
                pages = {};
                ++generation;
            }
        }
        const std::size_t slot = shape.hash() >> (64 - bits);
        auto& page = pages[slot / std::tuple_size_v<Page>];
        if (!page)
            page = std::make_unique<Page>();
        return (*page)[slot % page->size()];
    }
};

} // namespace

Cost
gemm(
    const Target& target,
    const Tiles& candidates,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch,
    std::optional<schedule::GemmWidths> layout,
    double bias_bytes
) {
    const auto widths = layout.value_or(uniform(target));
    if (uses_ktier(target))
        return evaluate<true>(
            target,
            candidates,
            target.peak_flops,
            m,
            k,
            n,
            batch,
            widths,
            bias_bytes
        );
    if (!candidates.library || m <= 1 || n <= 1 || k <= 1 || !batch)
        return evaluate<false>(
            target,
            candidates,
            target.peak_flops,
            m,
            k,
            n,
            batch,
            widths,
            bias_bytes
        );
    thread_local Memo memo;
    const Shape shape{m, k, n, batch, widths.left, widths.right, widths.output, bias_bytes};
    const PriceBook book{
        candidates.library,
        target.peak_flops,
        target.scalar_flops,
        target.bandwidth,
        target.launch_us,
        target.dram_seconds,
        candidates.cache_capacity,
        candidates.cache_rate,
        candidates.bandwidth_floor,
        candidates.vram_limit,
        candidates.workspace_limit,
        target.sms,
        target.element_bytes
    };
    Quote& row = memo.lookup(book, shape);
    if (row.generation != memo.generation || row.shape != shape) {
        row.value = evaluate<false>(
            target,
            candidates,
            target.peak_flops,
            m,
            k,
            n,
            batch,
            widths,
            bias_bytes
        );
        row.shape = shape;
        row.generation = memo.generation;
    }
    return row.value;
}

FixedProduct::FixedProduct(
    const Target& target,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    bool scalar_alu,
    std::optional<schedule::GemmWidths> widths,
    double bias_bytes
)
    : target_(target),
      m_(m),
      k_(k),
      n_(n),
      scalar_(scalar_alu),
      memory_(target),
      widths_(widths.value_or(uniform(target))),
      peak_(scalar_ && target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops),
      sms_(std::max<std::size_t>(1, target.sms)),
      a_(widths_.left * m * k),
      b_(widths_.right * k * n),
      c_(widths_.output * m * n + bias_bytes),
      compulsory_(a_ + b_ + c_),
      cache_bound_(cache_bound_for(m, k, n, 1, widths_, memory_.cache_capacity) + bias_bytes),
      inflight_(target.bandwidth * target.dram_seconds / sms_),
      wrapper_us_(target.eager ? target.triton_wrapper_us : 0.) {
    if (uses_ktier(target)) {
        hierarchy_ = resolved_hierarchy(target);
        calibration_ = resolved_calibration(target);
    }
}

double
FixedProduct::price(const Tile& tile, Cost* details) const {
    if (!m_ || !n_ || !(peak_ > 0 && target_.bandwidth > 0 && target_.element_bytes))
        return 0.;
    const double rows = std::ceil(m_ / tile.m), cols = std::ceil(n_ / tile.n);
    const double grid = rows * cols / sms_, waves = std::ceil(grid);
    const double requested = a_ * cols + b_ * rows + c_;
    const double dram = std::min(requested, cache_bound_);
    const double steps = std::ceil(k_ / tile.k);
    const double stages = std::min(tile.stages, std::max(1., steps));
    const double issue = issue_factor(target_.limits, grid, tile.resident, tile.warps);
    const double compute =
        2. * sms_ * waves * tile.m * tile.n * steps * tile.k * issue / (peak_ * tile.efficiency);
    // Filling the first panel precedes its first dot. The remaining panels
    // can overlap arithmetic and each other; surplus stages reserve storage
    // but do not manufacture independent loads in a short reduction.
    const double panel =
        (m_ / rows * widths_.left + n_ / cols * widths_.right) * std::min<double>(k_, tile.k);
    const auto [span, startup] =
        panel_timing(tile, steps, panel, inflight_, grid, sms_, memory_.cache_rate);
    const double fill = inflight_ > 0. ? std::clamp(
                                             std::min(stages, tile.warps + 1.)
                                                 * panel
                                                 * std::min(grid, tile.resident)
                                                 / inflight_,
                                             memory_.bandwidth_floor * std::min(1., grid),
                                             1.
                                         )
                                       : 1.;
    if (details) {
        details->bytes = dram;
        details->occupancy = tile.occupancy * (grid / waves);
    }
    if (calibration_) {
        const auto regime = wrapper_us_ > 0.
                                ? calibration::LaunchRegime::EagerTritonPython
                                : (target_.eager ? calibration::LaunchRegime::EagerHost
                                                 : calibration::LaunchRegime::GraphReplay);
        auto step = calibration::step_from_hierarchy(
            *hierarchy_,
            1e6 * compute,
            requested,
            compulsory_,
            compulsory_,
            std::min(sms_, rows * cols),
            1.,
            target_.launch_us,
            span,
            1.,
            1.,
            dram,
            1e6 * startup,
            wrapper_us_,
            regime,
            target_.cache_regime
        );
        if (fill > 0. && fill < 1.)
            step.tier_t_us[2] /= fill;
        if (scalar_) {
            step.t_compute_us += step.t_span_us + step.tier_t_us[1];
            step.t_span_us = step.tier_t_us[1] = 0.;
        }
        if (!details)
            return calibration::step_price_us(*calibration_, step);
        calibration::ProgramDemand program;
        program.steps.push_back(step);
        const auto pred = calibration::predict(*calibration_, program);
        details->log_sigma = pred.log_sigma;
        details->demand = std::move(program);
        return pred.us;
    }
    const double feed = requested / (memory_.cache_rate * std::min(1., grid));
    const double exposed = target_.dram_seconds * span;
    const double execution = scalar_ ? compute + exposed + feed : std::max(compute, feed) + exposed;
    return target_.launch_us
           + wrapper_us_
           + 1e6 * (startup + std::max(execution, dram / (target_.bandwidth * fill)));
}

Cost
FixedProduct::cost(const Tile& tile) const {
    if (!m_ || !n_)
        return {.scratch = tile.scratch, .peak_bytes = 0.};
    Cost result{.work = 2. * m_ * k_ * n_, .bytes = compulsory_, .launches = 1, .peak_bytes = 0.};
    result.us = price(tile, &result);
    result.scratch = tile.scratch;
    return result;
}

double
FixedProduct::score(const Tile& tile) const {
    return price(tile, nullptr);
}

Cost
tiled_gemm(
    const Target& target,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t block,
    std::size_t warps,
    std::size_t max_stages,
    bool scalar_alu,
    std::size_t columns,
    std::size_t depth,
    std::optional<PanelStorage> storage,
    std::optional<schedule::GemmWidths> widths,
    double bias_bytes
) {
    const auto tile = emitted_tile(
        target,
        block,
        columns ? columns : block,
        depth ? depth : block,
        max_stages,
        warps,
        storage.value_or(PanelStorage{target.element_bytes})
    );
    if (!tile)
        return {.us = std::numeric_limits<double>::infinity(), .peak_bytes = 0.};
    return FixedProduct(target, m, k, n, scalar_alu, widths, bias_bytes).cost(*tile);
}

Cost
gemm(const Target& target, std::size_t m, std::size_t k, std::size_t n, std::size_t batch) {
    return gemm(target, tiles(target), m, k, n, batch);
}

} // namespace proofline::transformation::machine
