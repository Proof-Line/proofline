#include "vector_domain.hpp"

#include "../kernels/vector_domain.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::transformation {
namespace {
// A launch bucket is keyed by the width only. Use the workload's mean
// row population for wave pressure; a symbolic population stays open.
std::size_t
row_count(std::span<const LaunchSample> workload, std::size_t normalized_width) {
    double rows = 0., weight = 0.;
    for (const auto& sample : workload) {
        if (!(sample.m && sample.k && sample.weight > 0.))
            continue;
        const auto width = normalized_width ? normalized_width : sample.k;
        const double count = double(sample.m) * sample.k / width;
        rows += count * sample.weight;
        weight += sample.weight;
    }
    if (!(weight > 0.) || !std::isfinite(rows))
        return 0;
    return static_cast<std::size_t>(
        std::min<double>(kernels::Guard::max_elements, std::ceil(rows / weight))
    );
}
} // namespace

occupancy::Limits
launch_limits(const machine::Target& target) {
    occupancy::Limits limits = target.limits;
    const double shared = target.shared_bytes;
    if (shared > 0.) {
        if (!(limits.smem_per_cta > 0.) || shared < limits.smem_per_cta)
            limits.smem_per_cta = shared;
        if (!(limits.smem_per_sm > 0.) || shared < limits.smem_per_sm)
            limits.smem_per_sm = shared;
    }
    if (!limits.warp_size && shared > 0.) {
        // CUDA shuffles use 32 lanes and a CTA can use at most 32 warps.
        // A missing register model supplies no register or residency cap.
        limits.warp_size = 32;
        if (!limits.max_threads)
            limits.max_threads = 1024;
        limits.max_warps = 32;
        limits.max_ctas = 1;
        limits.max_registers_per_thread = limits.max_registers_per_cta =
            occupancy::unbounded_registers;
        limits.partitions = limits.register_quantum = 1;
        if (!limits.smem_quantum)
            limits.smem_quantum = 1;
        limits.supported = false;
    }
    return kernels::compiler_limits(limits);
}

std::string
derive_vectors(
    kernels::KernelProgram& program,
    kernels::Backend backend,
    const machine::Target& target,
    std::string_view& adjustment,
    std::size_t& candidates,
    std::span<const LaunchSample> workload,
    std::string_view dtype,
    bool training
) {
    const auto width = program.width().value_or(0);
    const occupancy::Limits limits = launch_limits(target);
    kernels::vector_domain::Domain domain;
    if (program.family == kernels::KernelFamily::Pointwise) {
        domain = kernels::vector_domain::derive(limits, target.sms, program.family, backend, 0);
    } else {
        std::vector<std::size_t> observations;
        if (width)
            observations.push_back(width);
        else
            for (const auto& sample : workload)
                if (sample.k && sample.weight > 0.)
                    observations.push_back(sample.k);
        const std::size_t element = kernels::emitted_element_bytes(dtype);
        const double window = target.sms && element
                                  ? target.bandwidth * target.dram_seconds / target.sms / element
                                  : 0.;
        domain = kernels::vector_domain::derive_rows(
            limits,
            target.sms,
            program,
            backend,
            row_count(workload, width),
            observations,
            window,
            training
        );
    }
    candidates = domain.candidates;
    if (domain.buckets.empty())
        return "Target lacks workgroup capacity for the generated vector launch";
    if (width > std::size_t(std::get<0>(domain.buckets.back())))
        return "Reduction row exceeds the generated index range";
    adjustment = domain.adjustment;
    program.vector_buckets = std::move(domain.buckets);
    return {};
}
} // namespace proofline::transformation
