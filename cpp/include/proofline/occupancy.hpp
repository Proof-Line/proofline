#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

namespace proofline::occupancy {
using Count = std::int64_t;

// All capacities are physical units (bytes and 32-bit words); the caller
// resolves architecture, carveout and allocation policy before evaluation.
struct Limits {
    Count warp_size;
    Count max_warps;
    Count max_ctas;
    Count max_threads;
    Count max_registers_per_thread;
    Count max_registers_per_cta;
    Count register_words;
    Count partitions;
    Count register_quantum;
    Count smem_quantum;
    Count smem_reservation;
    double smem_per_cta;
    double smem_per_sm;
    bool supported;

    bool operator==(const Limits&) const = default;
};

struct Request {
    Count registers;
    Count threads;
    double smem_bytes;
};

struct Result {
    Count warps_per_cta{};
    Count allocated_smem{};
    Count allocated_registers_per_warp{};
    Count quantized_regs{};
    Count max_by_warps{};
    Count max_by_registers{};
    Count max_by_smem{};
    Count resident_ctas{};
    Count active_warps{};
    Count next_reg_cliff{}; // zero iff reducing register use alone cannot improve residency
    double occupancy_pct{};
    bool threads_exceeded{};
    bool registers_exceeded{};
    bool smem_exceeded{};
    bool infeasible{};
};

[[nodiscard]] Count allocated_registers(Count per_thread, Count warp_size, Count quantum);
[[nodiscard]] Result evaluate(const Limits& limits, const Request& request);

// Inverse of evaluate() for a desired number of resident blocks per SM.
// The two bounds are inclusive and per block. A zero warp bound means no
// whole-warp launch fits; zero shared bytes alone permits a register-only CTA.
// When supported is false, known thread and storage ceilings remain useful
// but residency and register allocation cannot be inferred.
struct Capacity {
    Count warps;
    Count shared_bytes;
    bool supported;
};

inline constexpr Count unbounded_registers = std::numeric_limits<Count>::max();

[[nodiscard]] Capacity capacity(const Limits& limits, Count resident_ctas = 1);

// Largest raw registers/thread for this many full warps per CTA. The optional
// caller budget constrains Result::quantized_regs, not the raw request.
// Returns zero for an empty domain. Without a register model the only cap
// is the caller budget (unbounded_registers when omitted).
[[nodiscard]] Count register_capacity(
    const Limits& limits,
    Count warps,
    Count resident_ctas = 1,
    Count max_quantized_registers = unbounded_registers
);

// For launchers accepting a partially populated final warp, use the actual
// thread count against the CTA limit and whole warps against the allocator.
[[nodiscard]] Count register_capacity_for_threads(
    const Limits& limits,
    Count threads,
    Count resident_ctas = 1,
    Count max_quantized_registers = unbounded_registers
);

// Storage-only ceiling independent of launch geometry. Negative means
// that the reservation alone exceeds available storage at this residency.
[[nodiscard]] Count shared_capacity(const Limits& limits, Count resident_ctas = 1);

using Limiters = std::array<std::string_view, 4>;
[[nodiscard]] Limiters limiters(const Limits& limits, const Result& result) noexcept;

[[nodiscard]] inline std::string_view
primary_limiter(const Limits& limits, const Result& result) noexcept {
    return limiters(limits, result)[0];
}

struct Inflight {
    double rate;
    double required;
    double ratio;
    bool sufficient;
};

[[nodiscard]] Inflight
inflight(double bytes, double bandwidth, double latency_seconds, Count active_sms);
} // namespace proofline::occupancy
