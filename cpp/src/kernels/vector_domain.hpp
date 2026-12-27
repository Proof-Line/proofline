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

// Triton keeps the padded row on chip and exchanges one FP32 partial per warp.
// CUDA streams through a shared row, using separate partial arrays. A grid
// of pointwise blocks instead permits an arbitrary number of masked tails.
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
        if (cuda) {
            const Count free = capacity.shared_bytes - Count(cuda_row_shared_bytes(family, 0));
            if (free < Count(sizeof(float)))
                return result;
            max_row = static_cast<int>(std::min<Count>(max_row, free / Count(sizeof(float))));
            if (max_row < tail)
                result.adjustment = "smem";
        } else {
            // A single warp reduces by shuffles even at zero user bytes.
            const Count partials = std::max<Count>(1, capacity.shared_bytes / sizeof(float));
            if (partials < warp_cap) {
                warp_cap = static_cast<int>(partials);
                result.adjustment = "smem";
            }
        }
    }
    if (result.adjustment.empty() && limits.max_threads < lanes * lanes)
        result.adjustment = "thread_hw_limit";

    if (cuda) {
        // CUDA maps each lane to one element per loop trip. At W whole
        // warps the first W*32 elements require one load instruction per
        // lane; smaller teams need another trip. The final team uses a
        // loop for a long row, or more CTAs for a large pointwise grid.
        const int teams = reduction ? std::min(warp_cap, (max_row + lanes - 1) / lanes) : warp_cap;
        result.buckets.reserve(teams);
        for (int w = 1; w <= teams; ++w) {
            const bool final = w == teams;
            const int block = final && reduction ? max_row : w * lanes;
            result.append(final && !reduction ? Guard::max_elements : block, block, w);
        }
        result.candidates = teams;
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
