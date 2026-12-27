#pragma once

#include "proofline/kernels/emission.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <tuple>

namespace proofline::kernels::vector_domain {
using occupancy::Count;

struct Domain {
    std::vector<LaunchBucket> buckets;
    std::size_t candidates{};
    std::string_view adjustment{};

    void
    append(Count limit, int block, int warps) {
        if (!buckets.empty()
            && std::get<1>(buckets.back()) == block
            && std::get<2>(buckets.back()) == warps)
            std::get<0>(buckets.back()) = limit;
        else
            buckets.emplace_back(limit, block, warps);
    }
};

// The emitter initially loads all data ports. Keep the high-water mark
// of live SSA values after each source's final use. The affine loads
// enter only in the output pass. This models pressure, not a legality
// requirement: PTXAS can rematerialize, reuse registers or spill.
struct RowPressure {
    Count scalar, vector, carry;

    [[nodiscard]] Count
    registers(Backend backend, int block, int threads, bool streaming) const {
        const Count serial = backend == Backend::Cuda ? 1 : 1 + (block - 1) / threads;
        return scalar + serial * vector + (streaming ? carry : 0);
    }
};

[[nodiscard]] inline RowPressure
row_pressure(const KernelProgram& program, bool training = false) {
    const std::size_t inputs = program.input_count;
    const std::size_t affine = program.affine_inputs();
    std::vector<std::size_t> uses(inputs + program.program.size());
    for (const Instruction& ins : program.program)
        for (const auto slot : ins.inputs)
            ++uses.at(slot);
    Count live = Count(inputs) - Count(affine);
    Count peak = live;
    for (const Instruction& ins : program.program) {
        for (const auto slot : ins.inputs)
            if (!--uses[slot])
                --live;
        peak = std::max(peak, ++live);
    }
    // Account for offsets, one vector per reduction and live SSA data.
    // Additional pointers use pairs of 32-bit words. Streaming carries
    // a 64-bit offset and one or two FP32 statistics across iterations.
    Count vector =
        2 + std::max(peak, Count(1 + affine)) + (program.family != KernelFamily::RmsNorm);
    if (training) {
        // The adjoint retains dy and the projected gradient. A norm
        // replays its prefix, keeps the normalized value and its
        // gradient, and updates an FP32 partial per affine port. Model
        // each masked update as address, load, product and result. A
        // centered norm additionally carries a second projection.
        vector += 2;
        if (program.family != KernelFamily::Softmax) {
            vector += peak + 2 + 4 * (1 + affine);
            if (program.family == KernelFamily::LayerNorm)
                vector += 4;
        }
    }
    return {
        cuda_register_floor + 2 * (Count(inputs) - 1),
        vector,
        program.family == KernelFamily::RmsNorm ? 3 : 4
    };
}

[[nodiscard]] inline Count
row_register_grant(const occupancy::Limits& limits, Count warps) {
    return std::min(occupancy::register_capacity(limits, warps), cuda_register_ceiling);
}

[[nodiscard]] inline Count
row_registers(
    const KernelProgram& program,
    Backend backend,
    int block,
    int warps,
    bool streaming,
    bool training = false
) {
    return row_pressure(program, training).registers(backend, block, warps * 32, streaming);
}

// A CUDA lane iterates through a dynamically allocated shared row. A
// Triton lane owns a vector of registers in a binary tile. The same
// (block, warps) pair streams whenever the logical width exceeds block.
[[nodiscard]] inline Domain
derive_rows(
    const occupancy::Limits& limits,
    std::size_t sms,
    const KernelProgram& program,
    Backend backend,
    std::size_t rows,
    std::span<const std::size_t> observations = {},
    double window = 0.,
    bool training = false
) {
    constexpr int lanes = 32;
    const bool cuda = backend == Backend::Cuda;
    const occupancy::Capacity capacity = occupancy::capacity(limits);
    // The CUDA row payload and reduction partials are both dynamic.
    // The driver opts this function into the admitted bytes at launch.
    const Count storage = capacity.shared_bytes;
    const Count words = std::min<Count>(Guard::max_elements, storage / Count(sizeof(float)));
    const Count partials = std::max<Count>(1, words);
    const Count teams = std::min<Count>(capacity.warps, lanes);
    const int maximum = static_cast<int>(std::min(teams, partials));
    if (!maximum)
        return {};
    Domain result;
    if (partials < teams
        || (cuda
            && std::ranges::any_of(
                observations,
                [&](std::size_t width) { return width > 32 && Count(width) > words; }
            )))
        result.adjustment = "smem";
    else if (limits.max_threads < lanes * lanes)
        result.adjustment = "thread_hw_limit";

    const auto pressure = row_pressure(program, training);
    const auto ceil_div = [](Count n, Count d) { return 1 + (n - 1) / d; };
    const Count partitions = std::max<Count>(1, limits.partitions);
    const Count local = rows ? ceil_div(rows, std::max<std::size_t>(1, sms)) : 1;

    // Inline each occupancy plateau. The widths are visited in order,
    // so only crossing a dynamic shared allocation boundary reopens
    // the forward allocator; a streamed tile has constant scratch.
    struct Allocation {
        Count spill{}, registers{}, inflight{}, resident{}, shared_limit{-1};
    };

    struct Tile {
        int block, warps;
        Allocation resident, stream;
    };

    std::vector<Tile> tiles;
    std::vector<Count> edges;
    const auto add = [&](int block, int warps, Count grant) {
        const auto allocation = [&](bool stream) {
            const Count live = pressure.registers(backend, block, lanes * warps, stream);
            const Count available = grant - pressure.scalar - (stream ? pressure.carry : 0);
            const Count inflight = lanes * warps * std::max<Count>(1, available / pressure.vector);
            return Allocation{std::max<Count>(0, live - grant), std::min(live, grant), inflight};
        };
        tiles.push_back({block, warps, allocation(false), allocation(true)});
        edges.push_back(block);
    };
    for (int w = 1; w <= maximum; w = cuda ? w + 1 : w * 2) {
        const Count grant = row_register_grant(limits, w);
        if (grant < cuda_register_floor)
            continue;
        const int threads = lanes * w;
        if (cuda) {
            // One shuffle-only warp is always available, even when the
            // SM reservation consumes all storage. A larger team can
            // still stream if its first load would exceed the row budget.
            const int resident = std::max(lanes, int(words) - (w > 1 ? w : 0));
            add(threads, w, grant);
            if (resident > threads)
                add(resident, w, grant);
            continue;
        }
        // Beyond the capacity of even one FP32 data vector, a repeated
        // smaller chunk avoids compulsory spill traffic. Keep at least
        // one lane group even under a minimal register grant.
        const Count extent = threads * std::max<Count>(1, grant - pressure.scalar);
        for (int block = threads; block <= extent; block *= 2)
            add(block, w, grant);
    }
    if (tiles.empty())
        return {};
    result.candidates = tiles.size();
    if (cuda)
        for (Count edge = maximum * lanes * 2; edge <= words; edge *= 2)
            edges.push_back(edge);
    for (const std::size_t extent : observations)
        if (extent && extent <= Guard::max_elements)
            edges.push_back(Count(extent));
    edges.push_back(Guard::max_elements);
    std::ranges::sort(edges);
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    // Work in issue rounds. A resident row visits each source once;
    // strip mining repeats the expression and adds one carry exchange
    // per chunk on Triton. CUDA accumulates per lane before shuffling.
    const Count passes = program.family == KernelFamily::RmsNorm ? 1 : 2;
    const Count arithmetic = program.program.size() + program.input_count + passes;
    using Rank = std::tuple<double, Count, int, int>;
    for (const Count width : edges) {
        Rank best{};
        int block = 0, warps = 0;
        for (Tile& tile : tiles) {
            const int threads = lanes * tile.warps;
            if (threads > lanes && width <= threads - lanes)
                continue;
            const auto demand =
                row_resources(backend, program.family, width, tile.block, tile.warps);
            if (Count(demand.shared_bytes) > storage)
                continue;
            // Padded Triton blocks above the first binary cover do no
            // useful work. CUDA streams in one lane group per loop trip.
            if (cuda ? tile.block != threads && (demand.streaming || width <= threads)
                     : width <= tile.block / 2 && tile.block > lanes)
                continue;
            Allocation& state = demand.streaming ? tile.stream : tile.resident;
            if (Count(demand.shared_bytes) > state.shared_limit) {
                state.resident = limits.supported
                                     ? occupancy::evaluate(
                                           limits,
                                           {state.registers, threads, double(demand.shared_bytes)}
                                       )
                                           .resident_ctas
                                     : 1;
                if (!state.resident)
                    continue;
                state.resident = std::min(local, state.resident);
                state.shared_limit = occupancy::shared_capacity(limits, state.resident);
            }
            const Count serial = cuda ? ceil_div(width, threads) : tile.block / threads;
            const Count loops = cuda ? 1 : Count(demand.chunks);
            const Count shuffle =
                5 + (tile.warps > 1 ? 1 + std::bit_width(unsigned(tile.warps - 1)) : 0);
            // Only values simultaneously held in registers can hide
            // memory latency. Count spill stores and reloads as traffic,
            // not useful in-flight data. Without rates, rank by issue.
            const Count inputs = program.input_count - program.affine_inputs();
            const Count panel =
                std::min<Count>({width, cuda ? threads : tile.block, state.inflight});
            const double delay = std::max(0., window / (state.resident * panel * inputs) - 1.);
            // A resident CUDA lane stores and reloads one shared value
            // per pass. LayerNorm also reads the row to form its mean.
            // In the streaming loop, each compensated sum instead adds
            // three subtractions (delta and the two error terms). Only
            // LayerNorm has two sums; Softmax's first reduction is max.
            const bool centered = program.family == KernelFamily::LayerNorm;
            const Count lane_ops = !cuda || width <= lanes ? 0
                                   : demand.streaming      ? 3 * (1 + centered)
                                                           : 2 * passes + centered;
            const double work =
                serial * ((arithmetic + delay * inputs) * demand.input_passes + lane_ops)
                + passes * shuffle
                + 2 * state.spill * (1. + delay);
            const Count waves = ceil_div(local, state.resident);
            const Count active = state.resident * tile.warps;
            const Count issue = ceil_div(active, partitions);
            // CUDA's serial accumulation and shared reads form dependent
            // chains. Other ready warps hide those stalls, just as on the
            // pointwise path. Triton instead holds a vector per lane.
            const double rounds = double(waves) * issue * loops / (cuda ? active : 1);
            const Rank score{rounds * work, state.spill, tile.warps, tile.block};
            if (!block || score < best) {
                best = score;
                block = tile.block;
                warps = tile.warps;
            }
        }
        if (!block)
            return {};
        result.append(width, block, warps);
    }
    return result;
}

// FX prices its own multi-pass reduction at the selected extent and
// register override. A pointwise grid permits arbitrary masked tails.
[[nodiscard]] inline Domain
derive(
    const occupancy::Limits& limits,
    std::size_t sms,
    KernelFamily family,
    Backend backend,
    std::size_t rows,
    std::size_t row_limit = Guard::tail_margin
) {
    Domain result;
    constexpr int lanes = 32; // CUDA shuffle width and the NVRTC partial array size.
    constexpr int tail = Guard::tail_margin;
    const bool cuda = backend == Backend::Cuda;
    const bool reduction = family != KernelFamily::Pointwise;
    const occupancy::Capacity capacity = occupancy::capacity(limits);
    const Count cta_warps = cuda ? capacity.warps * limits.warp_size / lanes : capacity.warps;
    int warp_cap = static_cast<int>(std::min<Count>(lanes, cta_warps));
    if (!warp_cap || !row_limit)
        return result;
    const int width = cuda ? lanes : static_cast<int>(std::min<Count>(limits.warp_size, tail));
    int max_row = static_cast<int>(std::min<std::size_t>(tail, row_limit));
    if (reduction) {
        if (cuda)
            return derive_rows(limits, sms, KernelProgram{family, 1, {}}, backend, rows);
        const Count partials = std::max<Count>(1, capacity.shared_bytes / sizeof(float));
        if (partials < warp_cap) {
            warp_cap = static_cast<int>(partials);
            result.adjustment = "smem";
        }
    }
    if (result.adjustment.empty() && limits.max_threads < lanes * lanes)
        result.adjustment = "thread_hw_limit";

    if (cuda) {
        result.buckets.reserve(warp_cap);
        for (int w = 1; w <= warp_cap; ++w)
            result.append(w == warp_cap ? Guard::max_elements : w * lanes, w * lanes, w);
        result.candidates = warp_cap;
        return result;
    }

    const Count partitions = std::max<Count>(1, limits.partitions);
    const Count processors = static_cast<Count>(std::max<std::size_t>(1, sms));
    const auto ceil_div = [](Count n, Count d) { return 1 + (n - 1) / d; };
    const Count local = rows ? ceil_div(static_cast<Count>(rows), processors) : 1;
    std::array<Count, lanes + 1> team_capacity;
    for (int warps = 1; warps <= warp_cap; warps *= 2)
        team_capacity[warps] = occupancy::register_capacity(limits, warps);
    // Triton maps all elements of the padded vector to a fixed warp team.
    // Charge register pressure to each team before comparing issue rounds.
    // Assuming two FP32 inputs, address and result live concurrently is a
    // throughput model. Larger rows may spill; they remain legal launches.
    using Rank = std::tuple<double, Count, int>;
    const auto rank = [&](int block, int warps) -> Rank {
        const Count threads = width * warps;
        const Count serial = ceil_div(block, threads);
        const Count words = team_capacity[warps];
        if (!words)
            return {0., 0, 0};
        const Count live = 4 * serial;
        const Count spill = std::max<Count>(0, live - words);
        const Count scratch = reduction ? triton_row_shared_bytes(warps) : 0;
        const Count residency =
            limits.supported
                ? occupancy::evaluate(limits, {std::min(live, words), threads, double(scratch)})
                      .resident_ctas
                : 1;
        if (!residency)
            return {0., 0, 0};
        const Count rounds = serial + 1 + spill * 2;
        if (!reduction) {
            // Compare useful throughput of one SM. A stalled lane can be
            // covered by other resident warps up to the occupancy ceiling.
            const Count active = residency * warps;
            return {
                double(rounds) * ceil_div(active, partitions) / residency / active,
                -residency,
                warps
            };
        }
        const Count waves = ceil_div(local, residency);
        const Count shuffle = std::bit_width(unsigned(width - 1))
                              + (warps > 1 ? 1 + std::bit_width(unsigned(warps - 1)) : 0);
        const Count issue = ceil_div(std::min(local, residency) * warps, partitions);
        return {double(waves) * issue * (rounds + shuffle), serial, warps};
    };

    // tl.arange and Triton warp layouts are binary. Teams above the
    // tile's useful lane count add no parallelism.
    Rank best{};
    int best_block = 0, best_warps = 0;
    const int last = reduction ? max_row : tail;
    result.buckets.reserve(std::bit_width(unsigned(last)));
    for (int block = int(std::bit_ceil(unsigned(width)));; block *= 2) {
        const int boundary = std::min(block, last);
        const int bound = std::min<int>(warp_cap, int(ceil_div(block, width)));
        int selected = 0;
        Rank score{};
        for (int w = 1; w <= bound; w *= 2) {
            const Rank trial = rank(block, w);
            if (!std::get<2>(trial))
                continue;
            ++result.candidates;
            if (!selected || trial < score) {
                score = trial;
                selected = w;
            }
        }
        if (!selected)
            return {};
        if (reduction) {
            result.append(boundary, block, selected);
        } else if (!best_block || std::get<0>(score) * best_block < std::get<0>(best) * block) {
            best_block = block;
            best_warps = selected;
            best = score;
            result.append(boundary, block, selected);
        }
        if (boundary == last)
            break;
    }
    if (!reduction)
        result.append(Guard::max_elements, best_block, best_warps);
    return result;
}
} // namespace proofline::kernels::vector_domain
