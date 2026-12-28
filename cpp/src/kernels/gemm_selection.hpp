#pragma once

#include "gemm_cost.hpp"
#include <proofline/kernels/gemm_search.hpp>

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace proofline::kernels::selection {

using schedule::Candidate;
using schedule::gemm::Winner;

inline bool
faster(const Candidate& a, const Candidate& b) {
    return a.latency_us < b.latency_us
           || (a.latency_us == b.latency_us && a.occupancy > b.occupancy);
}

// For fixed panel and launch, a smaller split factor has lower workspace,
// no more fixup traffic and the same residency. If its padded rectangle
// also fits in no more wave-steps, it weakly dominates the larger factor
// for every supported objective and wins a tie by order. Keep a prefix
// skyline of width k: k earlier *distinct* signatures suffice. A deeper
// pipeline can only shorten this prefix, so one skyline serves every CTA.
inline std::vector<GemmSize>
split_frontier(GemmSize ctas, GemmSize sms, GemmSize iterations, GemmSize last, std::size_t k) {
    std::vector<GemmSize> result;
    if (last < 2)
        return result;
    if (last > std::numeric_limits<GemmSize>::max() / ctas)
        throw std::overflow_error("Split-K work grid exceeds the native tile count");
    const GemmSize floor = iterations > std::numeric_limits<GemmSize>::max() / ctas
                               ? 0
                               : 1 + (ctas * iterations - 1) / sms;
    std::priority_queue<double> best;
    for (GemmSize factor = 2; factor <= last;) {
        const GemmSize steps = 1 + (iterations - 1) / factor;
        const GemmSize waves = 1 + (ctas * factor - 1) / sms;
        const double cost = schedule::gemm::split_cost(waves, steps);
        if (best.size() < k || cost < best.top()) {
            if (best.size() == k)
                best.pop();
            best.push(cost);
            result.push_back(factor);
            if (best.size() == k && best.top() <= double(floor))
                break;
            ++factor;
        } else {
            // Until the next change of ceil(iterations / factor), the
            // number of waves only grows. Jump over all dominated splits.
            if (steps == 1)
                break;
            factor = 1 + (iterations - 1) / (steps - 1);
        }
    }
    return result;
}

// Keep the first optimum of each truth assignment. A satisfiable subset
// of predicates keeps an optimum; an unsatisfiable subset stays empty.
class Certificate {
public:
    Certificate(
        const occupancy::Limits& limits,
        GemmSize max_registers,
        const GemmConstraints& constraints,
        std::array<double, 3> walls
    )
        : shared_(limits.smem_per_cta),
          registers_(std::min(max_registers, limits.max_registers_per_thread)),
          constraints_(constraints),
          walls_(walls) {}

    [[nodiscard]] unsigned
    signature(const Candidate& row) const {
        return (row.latency_us >= walls_[0])
               | ((row.latency_us >= walls_[1]) << 1)
               | ((row.latency_us >= walls_[2]) << 2)
               | ((row.smem_bytes <= shared_) << 3)
               | ((row.registers <= registers_) << 4)
               | ((row.occupancy >= constraints_.minimum_occupancy_pct) << 5)
               | ((!constraints_.target_us || row.latency_us <= *constraints_.target_us) << 6)
               | ((row.latency_us >= constraints_.floor_us) << 7);
    }

    void
    add(const Candidate& row, std::vector<Candidate>& output) {
        std::size_t& slot = slots_[signature(row)];
        if (!slot) {
            output.push_back(row);
            slot = output.size();
        } else if (faster(row, output[slot - 1])) {
            output[slot - 1] = row;
        }
    }

    // At fixed ceil(iterations / factor), the number of waves and every
    // fixup charge are nondecreasing. Latency can cross each tracked wall
    // at most once. Keep the first point on each side of those crossings.
    void
    interval(
        GemmSize iterations,
        GemmSize last,
        const auto& price,
        std::vector<Candidate>& output
    ) {
        for (GemmSize begin = 2; begin <= last;) {
            const GemmSize steps = 1 + (iterations - 1) / begin;
            const GemmSize end = steps == 1 ? last : std::min(last, (iterations - 1) / (steps - 1));
            const Candidate first = price(begin);
            add(first, output);
            if (end > begin) {
                const Candidate final = price(end);
                GemmSize start = begin;
                unsigned active = signature(first);
                while (active != signature(final)) {
                    GemmSize lo = start, hi = end;
                    Candidate crossing = final;
                    while (hi - lo > 1) {
                        const GemmSize mid = lo + (hi - lo) / 2;
                        const Candidate probe = price(mid);
                        if (signature(probe) == active) {
                            lo = mid;
                        } else {
                            hi = mid;
                            crossing = probe;
                        }
                    }
                    add(crossing, output);
                    start = hi;
                    active = signature(crossing);
                }
            }
            if (end == last)
                break;
            begin = end + 1;
        }
    }

private:
    double shared_;
    GemmSize registers_;
    GemmConstraints constraints_;
    std::array<double, 3> walls_;
    // The host's floor is max(walls), hence at most 128 truth patterns.
    // The SDK also accepts an independent floor for a more specific query.
    std::array<std::size_t, 256> slots_{};
};

// Invert SMEM at the current residency to jump directly to its final
// strip. At fixed residency, more panels cover more memory latency and
// require fewer sequential loads. All other ranking metrics are constant.
// Latency therefore decreases monotonically on [first, final], and each
// certificate predicate can change truth at most once in this interval.
inline void
select_strips(
    const occupancy::Limits& limits,
    const ProductWindow& bounds,
    GemmSize last,
    bool latency,
    const Certificate* certificate,
    const auto& price,
    const auto& select
) {
    for (GemmSize begin = 1; begin <= last;) {
        Candidate first = price(begin);
        const auto bytes = occupancy::shared_capacity(limits, first.resident_ctas);
        const auto end = bounds.shared_bytes(last) <= bytes
                             ? last
                             : std::max(begin, static_cast<GemmSize>(bytes / bounds.stage_bytes));
        const Candidate final = !latency || end == begin ? first : price(end);
        if (certificate) {
            while (certificate->signature(first) != certificate->signature(final)) {
                const auto active = certificate->signature(first);
                Candidate left = first, right = final;
                GemmSize lo = first.tile.strategy.stages, hi = end;
                while (hi - lo > 1) {
                    const GemmSize mid = lo + (hi - lo) / 2;
                    const auto probe = price(mid);
                    if (certificate->signature(probe) == active) {
                        left = probe;
                        lo = mid;
                    } else {
                        right = probe;
                        hi = mid;
                    }
                }
                select(first, left);
                first = right;
            }
        }
        select(first, final);
        if (end == last)
            break;
        begin = end + 1;
    }
}

// Keep just the displayed signatures and the best alternative per mode.
// The worst score can only improve, so a displaced signature need not be
// remembered unless a later launch for it actually crosses that threshold.
class Shortlist {
public:
    Shortlist(std::size_t k, const std::vector<schedule::Metric>& ranking)
        : k_(k),
          ranking_(ranking) {}

    void
    add(const Candidate& row, std::size_t ordinal) {
        using schedule::gemm::better;
        auto& best = alternatives_[static_cast<std::size_t>(row.tile.strategy.kind)];
        if (!best || better(row, best->row, ranking_))
            best = Winner{row, ordinal};
        if (top_.size() == k_ && !better(row, top_.back().row, ranking_))
            return;
        const auto match = std::find_if(top_.begin(), top_.end(), [&](const Winner& entry) {
            const auto& a = row.tile;
            const auto& b = entry.row.tile;
            return a.m == b.m
                   && a.n == b.n
                   && a.strategy.kind == b.strategy.kind
                   && a.strategy.split == b.strategy.split;
        });
        if (match != top_.end()) {
            if (!better(row, match->row, ranking_))
                return;
            top_.erase(match);
        }
        const auto pos = std::upper_bound(
            top_.begin(),
            top_.end(),
            row,
            [&](const Candidate& a, const Winner& b) { return better(a, b.row, ranking_); }
        );
        top_.insert(pos, Winner{row, ordinal});
        if (top_.size() > k_)
            top_.pop_back();
    }

    void
    finish(schedule::Search& output) {
        for (const auto& entry : alternatives_)
            if (entry)
                top_.push_back(*entry);
        schedule::gemm::shortlist(output, top_, k_, ranking_);
    }

private:
    std::size_t k_;
    const std::vector<schedule::Metric>& ranking_;
    std::vector<Winner> top_;
    std::array<std::optional<Winner>, 4> alternatives_{};
};
} // namespace proofline::kernels::selection
