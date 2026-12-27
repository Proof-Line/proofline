#include <cassert>
#include <cmath>
#include <proofline/decimal.hpp>
#include <proofline/kernels/attention_catalog.hpp>
#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/kernels/moe_catalog.hpp>
#include <proofline/kernels/reduction_catalog.hpp>

using namespace proofline;

int
main() {
    const auto& h100 = resources::builtin_target("h100");
    const auto& v100 = resources::builtin_target("v100");
    const kernels::GemmRequest work{192, 2304, 5120, 1, 255, 3};
    // Same physical question and bundled policy as solve_gemm_schedule.
    const auto first = kernels::builtin_gemm(h100).search(work);
    assert(first.ranking.attempted == 1744 && first.ranking.feasible == 1537);
    const auto& winner = first.ranking.candidates.at(0);
    assert(winner.tile.strategy.kind == schedule::Kind::stream);
    assert(decimal::round_scaled(winner.latency_us, 1000.) == 9.270);
    // A supplied physical snapshot carries its own instruction table.
    const auto constraints = resources::builtin_constraints("h100");
    assert(
        kernels::builtin_gemm(constraints).search(work).ranking.feasible == first.ranking.feasible
    );
    auto arch = constraints.architecture();
    arch.isa.atoms["bf16"] = {"wide-k", 64, 64, 256};
    const resources::ConstraintIR wide_k{h100, arch, constraints.aliases()};
    assert(kernels::builtin_gemm(wide_k, "torch.bfloat16").search(work).ranking.attempted == 0);

    // A user-defined spelling can be present only in the environment. The
    // kernel schedule must bind its rate and its own ISA instruction.
    auto aliases = constraints.aliases();
    aliases.emplace("lab", "bf16");
    aliases.emplace("packed", "int4");
    aliases.emplace("wide", "fp32");
    assert(!h100.rates().contains("lab"));
    arch.isa.aliases.emplace("lab", "fp16");
    arch.carveout.max_threads = 128;
    arch.carveout.smem_per_cta = 1024.;
    const resources::ConstraintIR lab{h100, arch, aliases, constraints.layouts()};
    const auto target = kernels::builtin_kernel_target(lab, "torch.LAB");
    assert(target.machine.tensor_rate == h100.peak_flops("bf16"));
    assert(target.limits.max_threads == 128);
    assert(kernels::builtin_gemm(lab, "lab").search(work).ranking.attempted > 0);
    const kernels::LaunchRequest request{1., 5, true, false, false, true, 2.};
    const auto persistent = static_cast<std::size_t>(kernels::Regime::Persistent);
    assert(
        kernels::builtin_launch(lab, request).regimes[persistent].barrier
        == kernels::Barrier::SharedLimit
    );
    assert(
        kernels::builtin_launch(h100, request).regimes[persistent].barrier == kernels::Barrier::None
    );

    auto attention = kernels::builtin_attention_defaults();
    attention.dtype = "lab";
    attention.kv_dtype = "wide";
    assert(kernels::builtin_attention(lab, attention).plan.feasible == 0);
    const auto moe = kernels::builtin_moe(lab, "lab", "packed");
    assert(moe.activation_bytes == 2. && moe.weight_bytes == .5);
    assert(kernels::search_moe(lab, {256, 512, true, {17, 0, 16, 0}}).feasible == 0);
    const auto row = kernels::builtin_reduction(lab, "RMSNorm", "wide");
    assert(row.element_bytes == 4. && row.limits == lab.limits());
    const auto reduced = kernels::schedule_reduction(lab, 4, 16384, "RMSNorm", "wide");
    assert(!reduced.ranked.empty());
    for (const auto& choice : reduced.ranked)
        assert(choice.threads <= 128 && choice.shared_bytes <= 1024.);

    const auto second = kernels::builtin_gemm(v100, "torch.bfloat16").search(work);
    assert(second.ranking.attempted == 752 && second.ranking.feasible == 652);
    assert(second.ranking.candidates.at(0).tile.strategy.kind == schedule::Kind::split);
    assert(kernels::builtin_launch(h100, {1., 5}).recommended().wall_us == 10.2);
    assert(kernels::builtin_launch(v100, {1., 5}).recommended().wall_us == 16.);
}
