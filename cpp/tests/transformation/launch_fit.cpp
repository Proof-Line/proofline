#include "proofline/transformation/launch_fit.hpp"
#include "../../src/transformation/machine_tiles.hpp"
#include "../../src/transformation/product_inventory.hpp"
#include "vector_domain.hpp"

#include <algorithm>
#include <cassert>
#include <limits>

namespace {
using namespace proofline;
using kernels::Backend;
using kernels::KernelFamily;
using kernels::KernelProgram;
using transformation::fit_launch;
using transformation::LaunchSample;
using transformation::LaunchSpace;
using transformation::machine::emitted_tile;
using transformation::machine::FixedProduct;
using transformation::machine::PanelStorage;
using transformation::machine::Target;

void
pipeline() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    KernelProgram product{KernelFamily::Gemm, 2, {}};
    product.matrix = kernels::MatrixSchedule::triton(256, 64, "fp32", false, false);
    target.limits.smem_per_sm = target.shared_bytes = 3 * 1024;
    target.limits.max_threads = 32;
    auto fitted = product;
    LaunchSpace space;
    constexpr LaunchSample workload[] = {{256, 64, 1024}};
    assert(fit_launch(
               fitted,
               Backend::Triton,
               "fp32",
               "numerical",
               target,
               false,
               nullptr,
               workload,
               &space
    )
               .empty());
    // After the hardware reservation only a 16^3 FP32 dot remains.
    assert(space.max_shared_bytes == 2048 && space.max_warps == 1 && space.candidates == 1);
    assert(space.scope == "shape" && fitted.matrix.stages == 1);
    assert(fitted.matrix.columns == 16 && fitted.matrix.depth == 16);
    assert(fitted.matrix.buckets.size() == 1);
    assert(
        fitted.matrix.buckets.front() == kernels::LaunchBucket(kernels::Guard::max_elements, 16, 1)
    );
    target.limits.max_registers_per_thread = 1;
    auto declined = product;
    assert(!fit_launch(declined, Backend::Triton, "fp32", "numerical", target).empty());
    assert(declined.matrix == product.matrix);
}

void
scalar_tiles() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    target.limits.smem_per_sm = target.shared_bytes = 6 * 1024;
    KernelProgram product{KernelFamily::Gemm, 2, {}};
    constexpr LaunchSample workload[] = {{256, 64, 1024}};
    LaunchSpace space;
    assert(fit_launch(
               product,
               Backend::Cuda,
               "fp32",
               "numerical",
               target,
               false,
               nullptr,
               workload,
               &space
    )
               .empty());
    assert(space.candidates == 3 && space.max_shared_bytes == 5120);
    constexpr std::int64_t shape[] = {256, 1024};
    const auto selected = kernels::plan_kernel(product, Backend::Cuda, "fp32", "numerical", shape);
    assert(selected.warps * 32 == selected.block * 8);
    const FixedProduct price(target, 256, 1024, 64, true);
    const auto cost = [&](int edge) {
        const auto tile =
            emitted_tile(target, edge, edge, edge, 1, edge / 4, PanelStorage::cuda(edge, false));
        assert(tile);
        return price.score(*tile);
    };
    assert(cost(selected.block) == std::min({cost(8), cost(16), cost(24)}));
}

void
dispatch_optimum() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    target.limits.smem_per_sm = target.shared_bytes = 12 * 1024;
    target.limits.max_threads = 128;
    // The first two calls cannot be distinguished by M. Their optimum
    // must share rows and team, and all calls share columns, K and stages.
    constexpr LaunchSample workload[] = {{16, 64, 128}, {16, 32, 113, 3.}, {64, 33, 32, 4.}};
    const auto first = FixedProduct(target, 16, 128, 64, true);
    const auto second = FixedProduct(target, 16, 113, 32, true);
    const auto third = FixedProduct(target, 64, 32, 33, true);
    const auto storage = PanelStorage::triton("fp32", 3);
    KernelProgram product{KernelFamily::Gemm, 2, {}};
    LaunchSpace space;
    assert(fit_launch(
               product,
               Backend::Triton,
               "fp32",
               "numerical",
               target,
               true,
               nullptr,
               workload,
               &space,
               3
    )
               .empty());
    assert(space.scope == "workload");
    constexpr double infinity = std::numeric_limits<double>::infinity();
    double best = infinity;
    std::size_t count = 0;
    for (int n = 16; n <= 64; n *= 2)
        for (int k = 16; k <= 128; k *= 2)
            for (int stages = 1; stages * k <= 128; ++stages) {
                double small = infinity, large = infinity;
                for (int m = 16; m <= 64; m *= 2)
                    for (int warps = 1; warps <= std::min(4, m * n / 128); warps *= 2) {
                        auto tile = emitted_tile(target, m, n, k, stages, warps, storage);
                        if (!tile)
                            continue;
                        ++count;
                        small = std::min(small, first.score(*tile) + 3. * second.score(*tile));
                        large = std::min(large, 4. * third.score(*tile));
                    }
                best = std::min(best, small + large);
            }
    assert(space.candidates == count);
    const auto dispatched = [&](int m) {
        const std::int64_t shape[] = {m, 128};
        const auto guard =
            kernels::plan_kernel(product, Backend::Triton, "fp32", "numerical", shape);
        const auto& matrix = product.matrix;
        const auto tile = emitted_tile(
            target,
            guard.block,
            matrix.columns,
            matrix.depth,
            matrix.stages,
            guard.warps,
            storage
        );
        assert(tile);
        return *tile;
    };
    const auto small = dispatched(16), large = dispatched(64);
    assert(best == first.score(small) + 3. * second.score(small) + 4. * third.score(large));
}

void
linear_inventory() {
    // The quickstart transformer FFN has a contiguous [out, in] weight.
    // Inventory must retain the production choice and each tile's raw
    // cost, including structurally dominated stages when rates are open.
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    target.limits.smem_per_cta = 32 * 1024;
    constexpr LaunchSample workload[] = {{32, 2048, 512}};
    constexpr std::int64_t shape[] = {32, 512};
    for (const bool priced : {true, false}) {
        if (!priced)
            target.bandwidth = 0.;
        KernelProgram linear{KernelFamily::Gemm, 2, {{kernels::Op::Gelu, {0}}}, {}, true};
        const auto inventory =
            transformation::triton_product_candidates(linear, target, "fp32", workload[0]);
        LaunchSpace space;
        assert(fit_launch(
                   linear,
                   Backend::Triton,
                   "fp32",
                   "numerical",
                   target,
                   false,
                   nullptr,
                   workload,
                   &space
        )
                   .empty());
        assert(!inventory.empty() && inventory.size() == space.candidates);
        const auto guard =
            kernels::plan_kernel(linear, Backend::Triton, "fp32", "numerical", shape);
        const auto& winner = inventory.front();
        assert(winner.bm == std::size_t(guard.block) && winner.warps == std::size_t(guard.warps));
        assert(
            winner.bn == linear.matrix.columns
            && winner.bk == linear.matrix.depth
            && winner.stages == linear.matrix.stages
        );
        auto replay = linear;
        const auto trial = winner.trial("fp32", workload[0], 1);
        assert(
            transformation::install_product_trial(
                replay,
                space,
                target,
                "fp32",
                workload[0],
                1,
                trial
            )
        );
        // Decode may call the same definition with only its final row.
        // The entire dispatch table, not just the observed M, must match.
        assert(replay == linear);
        assert(!transformation::install_product_trial(
            replay,
            space,
            target,
            "fp32",
            workload[0],
            2,
            trial
        ));
        assert(!transformation::install_product_trial(
            replay,
            space,
            target,
            "fp32",
            {1, 2048, 512},
            1,
            trial
        ));
        const FixedProduct price(target, 32, 512, 2048, true);
        double previous = 0.;
        for (const auto& candidate : inventory) {
            const auto tile = emitted_tile(
                target,
                candidate.bm,
                candidate.bn,
                candidate.bk,
                candidate.stages,
                candidate.warps,
                PanelStorage::triton("fp32")
            );
            assert(tile && tile->scratch == candidate.scratch_bytes);
            assert(candidate.estimated_us == price.score(*tile));
            assert(previous <= candidate.estimated_us);
            previous = candidate.estimated_us;
        }
    }
}

void
row_storage() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    KernelProgram row{KernelFamily::Softmax, 1, {}};
    constexpr LaunchSample resident[] = {{4, 0, 16384}};
    LaunchSpace space;
    assert(fit_launch(
               row,
               Backend::Cuda,
               "fp32",
               "numerical",
               target,
               false,
               nullptr,
               resident,
               &space
    )
               .empty());
    const auto& wide_row = space.rows.front();
    assert(!wide_row.resources.streaming && wide_row.resources.shared_bytes > 48 * 1024);
    assert(wide_row.resources.shared_bytes == (16384 + wide_row.warps) * sizeof(float));
    assert(wide_row.resources.shared_bytes <= space.max_shared_bytes);
    assert(wide_row.register_grant == occupancy::register_capacity(target.limits, wide_row.warps));
    assert(wide_row.registers_for_residency == wide_row.estimated_registers_per_thread);
    const auto pressure = transformation::row_launch(row, Backend::Triton, target, 4096, 4096, 1);
    assert(pressure.estimated_registers_per_thread > 255);
    assert(pressure.register_grant == 255 && pressure.registers_for_residency == 255);
    const auto open_row = transformation::row_launch(row, Backend::Triton, {}, 4096, 4096, 1);
    assert(!open_row.register_grant && !open_row.registers_for_residency);

    target.limits.smem_per_cta = (37 + 2) * sizeof(float);
    target.limits.max_threads = 64;
    row = KernelProgram{KernelFamily::Softmax, 1, {}};
    constexpr LaunchSample workload[] = {{4, 0, 37}, {4, 0, 38}, {4, 0, 128257}};
    space = {};
    assert(fit_launch(
               row,
               Backend::Cuda,
               "fp32",
               "numerical",
               target,
               false,
               nullptr,
               workload,
               &space
    )
               .empty());
    const auto spec = kernels::kernel_spec(row, Backend::Cuda, "fp32", "numerical");
    const auto open = kernels::plan_kernel(spec, {});
    assert(open.supported && open.max_width == kernels::Guard::max_elements);
    assert(space.rows.size() == std::size(workload));
    for (const auto& launch : space.rows) {
        const std::int64_t shape[] = {4, static_cast<std::int64_t>(launch.width)};
        const auto guard = kernels::plan_kernel(spec, shape);
        assert(guard.supported && guard.block == launch.block && guard.warps == launch.warps);
        assert(launch.resources.shared_bytes <= target.limits.smem_per_cta);
        assert(launch.resources.chunks == (launch.width + launch.block - 1) / launch.block);
        assert(launch.resident_ctas > 0);
        if (launch.width == 128257) {
            assert(launch.resources.streaming && launch.resources.input_passes == 3);
            assert(launch.resources.shared_bytes <= 2 * sizeof(float));
        }
    }

    // One warp can update a long row without an inter-warp exchange:
    // only the machine's fixed CTA reservation remains.
    target.shared_bytes = target.limits.smem_per_sm = target.limits.smem_reservation;
    target.limits.max_threads = 32;
    constexpr std::int64_t wide[] = {4, 3, 4097};
    constexpr std::int64_t mismatch[] = {4, 4097, 3};
    for (auto backend : {Backend::Cuda, Backend::Triton}) {
        KernelProgram norm{KernelFamily::RmsNorm, 2, {}, 1e-5, false, true};
        norm.normalized_shape = {3, 4097};
        assert(!kernels::plan_kernel(norm, backend, "fp32", "numerical", wide).supported);
        assert(fit_launch(norm, backend, "fp32", "numerical", target, false, nullptr, {}, &space)
                   .empty());
        auto guard = kernels::plan_kernel(norm, backend, "fp32", "numerical", wide);
        assert(guard.supported && guard.warps == 1 && guard.block < 3 * 4097);
        assert(!kernels::plan_kernel(norm, backend, "fp32", "numerical", mismatch).supported);
        assert(space.rows.size() == 1 && space.rows.front().width == 3 * 4097);
        assert(space.rows.front().resources.shared_bytes == 0);
        assert(space.rows.front().resources.input_passes == 2);
    }
}

void
register_grants() {
    Target target =
        transformation::machine::from_constraints(resources::builtin_constraints("h100"), "fp32");
    auto& limits = target.limits;
    // On an ordinary machine ptxas already knows its own allocation.
    for (int warps = 1; warps <= 32; ++warps)
        assert(kernels::emitted_register_limit(limits, warps) == 0);
    // A caller cap is measured after quantization. The distinct hardware
    // clamp can admit e.g. 33 registers even though a warp allocates 40.
    assert(kernels::emitted_register_limit(limits, 2, 33) == 32);
    limits.max_registers_per_thread = 33;
    assert(kernels::emitted_register_limit(limits, 2) == 33);
    limits.max_registers_per_thread = 255;
    limits.max_registers_per_cta = 8192;
    assert(kernels::emitted_register_limit(limits, 1) == 0);
    assert(kernels::emitted_register_limit(limits, 2) == 128);
    assert(kernels::emitted_register_limit(limits, 4) == 64);
    assert(kernels::emitted_register_limit(limits, 10) == 24);
    assert(kernels::emitted_register_limit(limits, 11) < 0);

    KernelProgram pointwise{KernelFamily::Pointwise, 1, {{kernels::Op::Relu, {0}}}};
    LaunchSpace space;
    assert(fit_launch(
               pointwise,
               Backend::Cuda,
               "fp32",
               "numerical",
               target,
               false,
               nullptr,
               {},
               &space
    )
               .empty());
    assert(space.max_warps == 10 && space.candidates == 10);
    assert(space.register_limits_by_warps == pointwise.register_limits_by_warps);
    for (const auto& [warps, cap] : pointwise.register_limits_by_warps) {
        assert(!occupancy::evaluate(limits, {cap, warps * 32, 0.}).infeasible);
        assert(occupancy::evaluate(limits, {cap + 1, warps * 32, 0.}).infeasible);
    }

    limits.max_registers_per_cta = 65536;
    limits.register_words = 8192;
    // The four register partitions serve whole warp slots. A fifth warp
    // forces one partition to serve two of them, halving its per-warp cap.
    assert(kernels::emitted_register_limit(limits, 1) == 64);
    assert(kernels::emitted_register_limit(limits, 4) == 64);
    assert(kernels::emitted_register_limit(limits, 5) == 32);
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
    scalar_tiles();
    dispatch_optimum();
    linear_inventory();
    test_vector_domain();
    row_storage();
    register_grants();
    unquoted_cast();
}
