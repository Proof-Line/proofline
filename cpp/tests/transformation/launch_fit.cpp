#include "proofline/transformation/launch_fit.hpp"

#include <cassert>

namespace {
using namespace proofline;
using kernels::Backend;
using kernels::KernelFamily;
using kernels::KernelProgram;
using transformation::fit_launch;
using transformation::machine::Target;

void
pipeline() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    KernelProgram product{KernelFamily::Gemm, 2, {}};
    product.matrix = kernels::MatrixSchedule::triton(256, 64, "fp32", false, false);
    for (const int stages : {3, 2, 1}) {
        target.limits.smem_per_sm = target.shared_bytes = stages * 8192 + 1024;
        auto fitted = product;
        assert(fit_launch(fitted, Backend::Triton, "fp32", "numerical", target).empty());
        assert(fitted.matrix.stages == stages);
        assert(fitted.matrix.depth == 32 && fitted.matrix.columns == 32);
    }
    // At 64 threads the original four-warp tile cannot execute. Check
    // every output bucket including the open-shape tail.
    target.limits.max_threads = 64;
    auto fitted = product;
    assert(fit_launch(fitted, Backend::Triton, "fp32", "numerical", target).empty());
    for (const auto& [bound, block, warps] : fitted.matrix.buckets) {
        const auto scratch = (block + fitted.matrix.columns)
                             * fitted.matrix.depth
                             * fitted.matrix.stages
                             * sizeof(float);
        assert(scratch + 1024 <= target.shared_bytes);
        assert(32 * warps <= target.limits.max_threads);
    }
    target.limits.max_registers_per_thread = 1;
    auto declined = product;
    assert(!fit_launch(declined, Backend::Triton, "fp32", "numerical", target).empty());
    assert(declined.matrix.buckets == product.matrix.buckets);
}

void
row_storage() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    // The CUDA row is allocated at its true length, including non-power
    // widths. Its two reductions have separate 32-word partial arrays.
    target.limits.smem_per_cta = (37 + 2 * 32) * sizeof(float);
    target.limits.max_threads = 64;
    KernelProgram row{KernelFamily::Softmax, 1, {}};
    assert(fit_launch(row, Backend::Cuda, "fp32", "numerical", target).empty());
    constexpr std::int64_t fits[] = {4, 37}, exceeds[] = {4, 38};
    const auto spec = kernels::kernel_spec(row, Backend::Cuda, "fp32", "numerical");
    const auto open = kernels::plan_kernel(spec, {});
    assert(open.supported && open.max_width == 37 && open.warps == 2);
    assert(kernels::plan_kernel(spec, fits).supported);
    assert(!kernels::plan_kernel(spec, exceeds).supported);
    assert(
        kernels::plan_kernel(row, Backend::Cuda, "fp32", "numerical", {}).buckets == open.buckets
    );
}

void
unquoted_cast() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("v100"), "fp32");
    // A cast can move from a priced input to an unpriced arithmetic region.
    // Its throughput is unknown but SM70 still cannot launch the BF16 kernel.
    target.formats.at("bf16").peak_flops = 0.;
    const transformation::machine::FormatTargets formats(&target, "fp32");
    const Target* bf16 = formats.resolve("bf16");
    assert(bf16 && bf16->peak_flops == 0. && bf16->constraints == target.constraints);
    KernelProgram pointwise{KernelFamily::Pointwise, 1, {{kernels::Op::Relu, {0}}}};
    const auto issue = fit_launch(pointwise, Backend::Triton, "bf16", "numerical", *bf16);
    assert(issue.find("sm80") != std::string::npos);
}
} // namespace

int
main() {
    pipeline();
    row_storage();
    unquoted_cast();
}
