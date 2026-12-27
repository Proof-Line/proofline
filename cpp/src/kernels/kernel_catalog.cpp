#include "schedule_tags.hpp"
#include <proofline/kernels/codegen.hpp>
#include <proofline/kernels/kernel_catalog.hpp>

#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace proofline::kernels {
namespace {
using namespace schedule_tags;

template <class Tag, std::size_t N>
std::vector<Tag>
decode(
    const std::array<std::string_view, N>& names,
    std::initializer_list<std::string_view> values
) {
    std::vector<Tag> result;
    result.reserve(values.size());
    for (const auto name : values)
        result.push_back(lookup<Tag>(names, name));
    return result;
}

#include "kernel.inc"

std::string
normalize(std::string_view dtype) {
    if (dtype.empty())
        dtype = format_default;
    if (dtype.starts_with("torch."))
        dtype.remove_prefix(6);
    std::string spelling(dtype);
    for (char& c : spelling)
        if ('A' <= c && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return spelling;
}
} // namespace

std::string_view
builtin_kernel_dtype() {
    return format_default;
}

KernelTarget
builtin_kernel_target(const resources::ResourceProfile& profile, std::string_view dtype) {
    const auto spelling = normalize(dtype);
    if (!profile.rates().contains(spelling))
        throw std::invalid_argument("Unknown kernel precision: " + spelling);
    auto arch = resources::builtin_architecture(profile);
    const auto& device = profile.device();
    if (!(device.sms >= 1 && device.sms < 0x1p63 && std::floor(device.sms) == device.sms))
        throw std::invalid_argument("Expected a positive whole number of SMs");
    const auto fp32 = device.channels.find("F_fp32");
    const nongemm::Machine machine{
        profile.peak_flops(spelling),
        fp32 == device.channels.end() ? profile.peak_flops("fp32") : fp32->second,
        profile.sfu_flops(arch.sfu_fp32_ratio),
        profile.bandwidth(),
        profile.graph_seconds(),
        device.sms
    };
    return {machine, arch.limits(profile), profile.storage_bytes(spelling), std::move(arch)};
}

const BankPolicy&
builtin_bank_policy() {
    static const BankPolicy policy = banks();
    return policy;
}

const GemmPolicy&
builtin_gemm_policy() {
    static const GemmPolicy policy = schedule_defaults();
    return policy;
}

GemmTarget
gemm_target(
    const resources::ConstraintIR& constraints,
    std::string_view format,
    double fallback_l2_bw_ratio
) {
    const auto& profile = constraints.profile();
    const auto& arch = constraints.architecture();
    const auto& device = profile.device();
    const auto spelling = normalize(format);
    const auto atom = constraints.instruction(spelling).atom;
    const auto canonical = constraints.canonical_format(spelling);
    const double cache_rate = profile.cache_bandwidth() > 0
                                  ? profile.cache_bandwidth()
                                  : profile.bandwidth() * fallback_l2_bw_ratio;
    return {
        {constraints.limits(),
         static_cast<GemmSize>(device.sms),
         profile.bandwidth(),
         arch.est_dram_latency_ns * 1e-9,
         profile.peak_flops("fp32"),
         profile.graph_seconds()},
        {atom.m, atom.n, atom.k},
        profile.storage_bytes(canonical),
        profile.peak_flops(canonical),
        cache_rate,
        profile.cache_capacity(),
        device.tensor_memory_bytes,
        arch.has_tmem,
        arch.has_cp_async,
        arch.has_tma,
        arch.has_wgmma || arch.has_tcgen05,
        arch.has_setmaxnreg,
        static_cast<layout::Bytes>(arch.smem_banks),
        static_cast<layout::Bytes>(arch.smem_bank_width_bytes)
    };
}

FxGemmPlanner
fx_gemm(
    const resources::ConstraintIR& constraints,
    std::string_view format,
    double fallback_l2_bw_ratio,
    GemmPolicy policy,
    const BankPolicy& layout
) {
    auto target = gemm_target(constraints, format, fallback_l2_bw_ratio);
    const double traffic_bytes = target.element_bytes;
    const auto physical = emitted_element_bytes(constraints.canonical_format(format));
    if (!physical)
        throw std::invalid_argument("No direct GEMM pointer type for " + std::string(format));
    target.element_bytes = static_cast<double>(physical);
    return {GemmPlanner(target, std::move(policy), layout), traffic_bytes};
}

GemmPlanner
builtin_gemm(const resources::ConstraintIR& constraints, std::string_view format) {
    const auto spelling = normalize(format);
    if (!constraints.profile().rates().contains(spelling))
        throw std::invalid_argument("Unknown kernel precision: " + spelling);
    return GemmPlanner(
        gemm_target(constraints, spelling, fallback_l2_ratio),
        builtin_gemm_policy(),
        builtin_bank_policy()
    );
}

GemmPlanner
builtin_gemm(const resources::ResourceProfile& profile, std::string_view format) {
    return builtin_gemm(resources::ConstraintIR(profile), format);
}

LaunchPlan
builtin_launch(const resources::ResourceProfile& profile, const LaunchRequest& request) {
    const auto arch = resources::builtin_architecture(profile);
    const auto& device = profile.device();
    const bool capture =
        std::find(graph_vendors.begin(), graph_vendors.end(), device.vendor) != graph_vendors.end()
        || std::any_of(graph_prefixes.begin(), graph_prefixes.end(), [&](std::string_view prefix) {
               return device.architecture.starts_with(prefix);
           });
    const bool pdl = std::find(pdl_archs.begin(), pdl_archs.end(), arch.arch) != pdl_archs.end();
    return plan_launch(
        {profile.eager_seconds() * 1e6,
         profile.graph_seconds() * 1e6,
         device.grid_sync_seconds * 1e6,
         arch.carveout.smem_per_cta / 1024.,
         static_cast<double>(arch.carveout.max_registers_per_thread),
         capture,
         pdl},
        launch_defaults,
        request
    );
}
} // namespace proofline::kernels
