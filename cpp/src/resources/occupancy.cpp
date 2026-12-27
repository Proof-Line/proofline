#include "proofline/occupancy.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::occupancy {
namespace {
constexpr Count maximum = std::numeric_limits<Count>::max();

constexpr Count
ceil_div(Count value, Count divisor) {
    return value / divisor + (value % divisor != 0);
}

Count
allocated(Count count, Count quantum) {
    const Count units = ceil_div(count, quantum);
    if (units > maximum / quantum) {
        throw std::overflow_error("allocation exceeds 64-bit capacity");
    }
    return units * quantum;
}

Count
bytes(double value) {
    if (!(value >= 0.0 && value < static_cast<double>(maximum))) {
        throw std::invalid_argument("byte count must fit in a nonnegative 64-bit integer");
    }
    return static_cast<Count>(value);
}

// Keep validation visible to the forward evaluator: it reuses these limits
// in the allocation arithmetic for every candidate in a search.
inline void
validate(const Limits& l) {
    if (l.warp_size < 1
        || l.max_warps < 1
        || l.max_ctas < 1
        || l.max_threads < 1
        || l.max_registers_per_thread < 1
        || l.max_registers_per_cta < 1
        || l.register_words < 0
        || l.partitions < 1
        || l.register_quantum < 1
        || l.smem_quantum < 1
        || l.smem_reservation < 0
        || !(l.smem_per_cta > 0)
        || !std::isfinite(l.smem_per_cta)) {
        throw std::invalid_argument("invalid occupancy limits or request");
    }
}

Count
shared_ceiling(const Limits& l, Count resident_ctas) {
    if (resident_ctas < 1)
        throw std::invalid_argument("resident_ctas must be positive");
    // Reservation is per CTA, inside the allocation quantum. A negative
    // ceiling means even a launch requesting zero user bytes fails.
    const Count budget = bytes(l.smem_per_sm) / resident_ctas;
    const Count user = budget / l.smem_quantum * l.smem_quantum - l.smem_reservation;
    return l.smem_per_cta < static_cast<double>(user) ? bytes(l.smem_per_cta) : user;
}

// Each partition grants whole warps. Inverting floor(P / allocation) * n
// >= total_warps requires ceil(total_warps / n) slots in *each* partition.
// The caller establishes that total_warps fits in the SM's warp budget.
Count
register_ceiling(
    const Limits& l,
    Count total_warps,
    Count cta_words_per_warp,
    Count words_per_partition,
    Count max_quantized_registers
) {
    const Count partition_budget = words_per_partition / ceil_div(total_warps, l.partitions);
    Count words = std::min(cta_words_per_warp, partition_budget);
    // evaluate() clamps floor(allocated_words / warp_size) at the hardware
    // maximum. A tighter query bounds the *quantized* count before division,
    // including architectures whose register quantum is not a warp multiple.
    if (max_quantized_registers < l.max_registers_per_thread
        && max_quantized_registers < words / l.warp_size) {
        words = (max_quantized_registers + 1) * l.warp_size - 1;
    }
    const Count granted = words / l.register_quantum * l.register_quantum;
    return std::min(l.max_registers_per_thread, granted / l.warp_size);
}

Count
residency_registers(
    const Limits& l,
    Count warps,
    Count resident_ctas,
    Count max_quantized_registers
) {
    if (max_quantized_registers < 0)
        throw std::invalid_argument("max_quantized_registers must be nonnegative");
    if (shared_ceiling(l, resident_ctas) < 0 || !warps)
        return 0;
    if (!l.supported)
        return max_quantized_registers;
    if (resident_ctas > l.max_ctas || warps > l.max_warps / resident_ctas)
        return 0;
    return register_ceiling(
        l,
        warps * resident_ctas,
        l.max_registers_per_cta / warps,
        l.register_words / l.partitions,
        max_quantized_registers
    );
}
} // namespace

Count
allocated_registers(Count per_thread, Count warp_size, Count quantum) {
    if (per_thread < 1 || warp_size < 1 || quantum < 1) {
        throw std::invalid_argument("register allocation requires positive counts");
    }
    if (per_thread > maximum / warp_size) {
        throw std::overflow_error("register count exceeds 64-bit capacity");
    }
    return allocated(per_thread * warp_size, quantum);
}

Capacity
capacity(const Limits& l, Count resident_ctas) {
    validate(l);
    const Count shared = shared_ceiling(l, resident_ctas);
    if (shared < 0 || (l.supported && resident_ctas > l.max_ctas))
        return {0, 0, l.supported};
    Count warps = l.max_threads / l.warp_size;
    if (l.supported) {
        // The smallest positive register request already consumes a whole
        // quantum. A warp with no such slot is outside the physical domain.
        const Count words = allocated_registers(1, l.warp_size, l.register_quantum);
        const Count slots = l.register_words / l.partitions / words * l.partitions;
        warps = std::min(
            {warps,
             l.max_warps / resident_ctas,
             slots / resident_ctas,
             l.max_registers_per_cta / words}
        );
    }
    return {warps, warps ? shared : 0, l.supported};
}

Count
register_capacity(
    const Limits& l,
    Count warps,
    Count resident_ctas,
    Count max_quantized_registers
) {
    validate(l);
    if (warps < 0)
        throw std::invalid_argument("warps must be nonnegative");
    const Count requested = warps > l.max_threads / l.warp_size ? 0 : warps;
    return residency_registers(l, requested, resident_ctas, max_quantized_registers);
}

Count
register_capacity_for_threads(
    const Limits& l,
    Count threads,
    Count resident_ctas,
    Count max_quantized_registers
) {
    validate(l);
    if (threads < 0)
        throw std::invalid_argument("threads must be nonnegative");
    const Count warps = threads > l.max_threads ? 0 : ceil_div(threads, l.warp_size);
    return residency_registers(l, warps, resident_ctas, max_quantized_registers);
}

Count
shared_capacity(const Limits& l, Count resident_ctas) {
    validate(l);
    return std::max<Count>(-1, shared_ceiling(l, resident_ctas));
}

Result
evaluate(const Limits& l, const Request& r) {
    validate(l);
    if (r.threads < 1 || r.registers < 1 || !(r.smem_bytes >= 0))
        throw std::invalid_argument("invalid occupancy limits or request");
    const Count block_bytes = bytes(std::ceil(r.smem_bytes));
    const Count sm_bytes = bytes(l.smem_per_sm);
    if (block_bytes > maximum - l.smem_reservation) {
        throw std::overflow_error("shared allocation exceeds 64-bit capacity");
    }
    Result a;
    a.allocated_smem = allocated(block_bytes + l.smem_reservation, l.smem_quantum);
    a.warps_per_cta = ceil_div(r.threads, l.warp_size);
    a.threads_exceeded = r.threads > l.max_threads;
    a.smem_exceeded = r.smem_bytes > l.smem_per_cta;
    a.quantized_regs = r.registers;
    if (!l.supported) {
        a.smem_exceeded |= a.allocated_smem > sm_bytes;
        a.infeasible = a.smem_exceeded || a.threads_exceeded;
        return a;
    }
    a.registers_exceeded = r.registers > l.max_registers_per_thread;
    a.max_by_warps = a.threads_exceeded ? 0 : l.max_warps / a.warps_per_cta;
    a.max_by_smem = a.smem_exceeded ? 0 : a.allocated_smem ? sm_bytes / a.allocated_smem : maximum;
    const Count words_per_partition = l.register_words / l.partitions;
    const Count warp_budget = l.max_registers_per_cta / a.warps_per_cta;
    if (!a.registers_exceeded) {
        const Count words = allocated_registers(r.registers, l.warp_size, l.register_quantum);
        a.allocated_registers_per_warp = words;
        a.quantized_regs = std::min(l.max_registers_per_thread, words / l.warp_size);
        if (words <= warp_budget) {
            a.max_by_registers = (words_per_partition / words) * l.partitions / a.warps_per_cta;
        }
    }

    const Count other = std::min({a.max_by_warps, a.max_by_smem, l.max_ctas});
    a.resident_ctas = std::min(other, a.max_by_registers);
    a.infeasible = a.resident_ctas == 0;
    a.active_warps = a.resident_ctas * a.warps_per_cta;
    a.occupancy_pct =
        100.0 * static_cast<double>(a.active_warps) / static_cast<double>(l.max_warps);

    // Invert the quantized allocation for the next CTA. The strict comparison
    // also proves that the following product fits in max_warps.
    if (other > a.resident_ctas) {
        const Count warps = (a.resident_ctas + 1) * a.warps_per_cta;
        const Count granted =
            register_ceiling(l, warps, warp_budget, words_per_partition, unbounded_registers);
        a.next_reg_cliff = std::min(r.registers - 1, granted);
    }
    return a;
}

Limiters
limiters(const Limits& l, const Result& r) noexcept {
    if (!l.supported) {
        return {
            r.smem_exceeded      ? "smem_cta_limit"
            : r.threads_exceeded ? "thread_hw_limit"
                                 : "unsupported_backend"
        };
    }
    Limiters names{};
    std::size_t n = 0;
    if (r.threads_exceeded)
        names[n++] = "thread_hw_limit";
    if (r.registers_exceeded)
        names[n++] = "reg_hw_limit";
    if (r.smem_exceeded)
        names[n++] = "smem_cta_limit";
    if (n != 0)
        return names;
    if (r.max_by_warps == r.resident_ctas)
        names[n++] = "warps";
    if (r.max_by_registers == r.resident_ctas)
        names[n++] = "registers";
    if (l.max_ctas == r.resident_ctas)
        names[n++] = "cta_limit";
    if (r.allocated_smem > 0 && r.max_by_smem == r.resident_ctas)
        names[n++] = "smem";
    return names;
}

Inflight
inflight(double bytes, double bandwidth, double latency_seconds, Count active_sms) {
    if (!(bytes >= 0 && bandwidth > 0 && latency_seconds > 0 && active_sms > 0)
        || !std::isfinite(bytes)
        || !std::isfinite(bandwidth)
        || !std::isfinite(latency_seconds)) {
        throw std::invalid_argument("invalid inflight model inputs");
    }
    const double rate = bandwidth / static_cast<double>(active_sms);
    const double required = rate * latency_seconds;
    if (!std::isfinite(required) || required == 0) {
        throw std::overflow_error("inflight byte requirement is outside the representable range");
    }
    return {
        rate,
        required,
        bytes / required,
        bytes >= required || required - bytes <= 1e-12 * required
    };
}
} // namespace proofline::occupancy
