#include "kernel_catalog_internal.hpp"
#include "schedule_tags.hpp"
#include <proofline/kernels/codegen.hpp>
#include <proofline/kernels/kernel_catalog.hpp>

#include <initializer_list>
#include <limits>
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

std::string_view
precision(std::string_view dtype) {
    return dtype.empty() ? format_default : dtype;
}
} // namespace

std::string_view
builtin_kernel_dtype() {
    return format_default;
}

KernelTarget
builtin_kernel_target(const resources::ResourceProfile& profile, std::string_view dtype) {
    return builtin_kernel_target(resources::ConstraintIR(profile), dtype);
}

KernelTarget
builtin_kernel_target(const resources::ConstraintIR& constraints, std::string_view dtype) {
    const auto& rate = catalog::rate(constraints, dtype);
    const auto& profile = constraints.profile();
    const auto& arch = constraints.architecture();
    const auto& device = profile.device();
    const auto fp32 = device.channels.find("F_fp32");
    const nongemm::Machine machine{
        rate.dense,
        fp32 == device.channels.end() ? profile.peak_flops("fp32") : fp32->second,
        profile.sfu_flops(arch.sfu_fp32_ratio),
        profile.bandwidth(),
        profile.graph_seconds(),
        device.sms
    };
    return {machine, constraints.limits(), rate.storage_bytes, arch};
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

const GemmPolicy&
builtin_gemm_policy(AxisPolicy selection) {
    if (selection == AxisPolicy::Catalog)
        return builtin_gemm_policy();
    static const GemmPolicy replay = schedule_legacy();
    return replay;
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
    const auto spelling = precision(format);
    const auto instruction = constraints.instruction(spelling);
    const auto& atom = instruction.atom;
    const auto canonical = constraints.canonical_format(spelling);
    const auto pointer_bytes = emitted_element_bytes(canonical);
    std::string restriction;
    if (!pointer_bytes)
        restriction = "No direct GEMM pointer type for " + canonical;
    else if (instruction.eligibility == resources::Eligibility::Unsupported)
        restriction = "Target lacks a native dot instruction for " + instruction.dtype;
    else
        restriction =
            fx_target_restriction(constraints, canonical, true, canonical == "tf32", false);
    if (canonical == "fp8"
        && device.channels.contains("supports_fp8")
        && !profile.supports("supports_fp8"))
        restriction = "Target disables FP8 execution";
    std::string cuda_restriction;
    if (arch.vendor != "nvidia" || constraints.limits().warp_size != 32)
        cuda_restriction = "CUDA requires an NVIDIA target with 32-lane warps";
    else if (canonical != "fp32" && canonical != "fp16" && canonical != "bf16")
        cuda_restriction = "No portable CUDA FMA pointer type for " + canonical;
    else if (
        instruction.eligibility == resources::Eligibility::Unsupported
        || (device.channels.contains("supports_" + canonical)
            && !profile.supports("supports_" + canonical))
    )
        cuda_restriction = "unsupported CUDA product instruction for " + canonical;
    else
        cuda_restriction = target_restriction(profile, {.min_sm = 0});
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
        static_cast<layout::Bytes>(arch.smem_bank_width_bytes),
        static_cast<double>(pointer_bytes),
        profile.usable_vram_bytes() > 0. ? profile.usable_vram_bytes()
                                         : std::numeric_limits<double>::infinity(),
        std::move(restriction),
        instruction.eligibility == resources::Eligibility::Native
            || instruction.eligibility == resources::Eligibility::Dequantize,
        std::move(cuda_restriction),
        arch.est_l2_latency_ns * 1e-9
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
    const auto physical = emitted_element_bytes(constraints.canonical_format(precision(format)));
    if (!physical)
        throw std::invalid_argument("No direct GEMM pointer type for " + std::string(format));
    target.element_bytes = static_cast<double>(physical);
    return {GemmPlanner(target, std::move(policy), layout), traffic_bytes};
}

GemmPlanner
builtin_gemm(const resources::ConstraintIR& constraints, std::string_view format) {
    catalog::rate(constraints, format);
    return GemmPlanner(
        gemm_target(constraints, format, fallback_l2_ratio),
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
    return builtin_launch(resources::ConstraintIR(profile), request);
}

LaunchPlan
builtin_launch(const resources::ConstraintIR& constraints, const LaunchRequest& request) {
    const auto& profile = constraints.profile();
    const auto& arch = constraints.architecture();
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
         constraints.limits().smem_per_cta / 1024.,
         static_cast<double>(constraints.limits().max_registers_per_thread),
         capture,
         pdl},
        launch_defaults,
        request
    );
}
} // namespace proofline::kernels
