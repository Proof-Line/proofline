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
    assert(first.domain.derived.any() && first.domain.panels > 0);
    assert(first.domain.max_split_k > 8 && first.domain.max_stages > 4);
    assert(first.ranking.attempted == first.ranking.feasible);
    // A supplied physical snapshot carries its own instruction table.
    const auto constraints = resources::builtin_constraints("h100");
    assert(
        kernels::builtin_gemm(constraints).search(work).ranking.feasible == first.ranking.feasible
    );
    auto arch = constraints.architecture();
    arch.isa.atoms["bf16"] = {"wide-k", 64, 64, 256};
    const resources::ConstraintIR wide_k{h100, arch, constraints.aliases()};
    const auto deep = kernels::builtin_gemm(wide_k, "torch.bfloat16").search(work);
    assert(deep.domain.grain[2] == 256 && deep.ranking.feasible > 0);
    for (const auto& row : deep.ranking.candidates)
        assert(row.tile.k % 256 == 0);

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
    const auto limited = kernels::builtin_gemm(lab, "lab");
    // The TMA model pays for its barrier in addition to two 512-byte panels.
    assert(limited.search(work).ranking.attempted == 0);
    assert(limited.inspect(work, 16, 16, 16, 1).status == "shared_memory");
    auto emitted = work;
    emitted.backend = kernels::GemmBackend::Cuda;
    const auto strip = limited.inspect(emitted, 16, 16, 16, 3);
    assert(strip.status == "feasible" && strip.stages.size() == 1);
    assert(strip.resources.stage_bytes == 1024. && strip.resources.tmem_bytes == 0.);
    assert(limited.inspect(emitted, 16, 16, 16, 4, schedule::Kind::split, 2).status == "mode");
    emitted.backend = kernels::GemmBackend::Triton;
    assert(limited.inspect(emitted, 16, 16, 16, 3).status == "team");
    assert(limited.search(emitted).ranking.feasible > 0);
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
    // Both names use BF16 storage, but the local instruction mapped
    // through "lab" admits K=16 while the revised BF16 atom mandates 256.
    const kernels::MoeProblem experts{256, 512, true, {17, 0, 16, 0}};
    assert(kernels::search_moe(lab, experts).feasible == 0);
    const auto compact = kernels::search_moe(lab, experts, 1, "lab", "lab");
    assert(compact.feasible > 0 && compact.choices.front().smem_bytes == 1024.);
    const auto row = kernels::builtin_reduction(lab, "RMSNorm", "wide");
    assert(row.element_bytes == 4. && row.limits == lab.limits());
    const auto reduced = kernels::schedule_reduction(lab, 4, 16384, "RMSNorm", "wide");
    assert(!reduced.ranked.empty());
    for (const auto& choice : reduced.ranked)
        assert(choice.threads <= 128 && choice.shared_bytes <= 1024.);

    const auto second = kernels::builtin_gemm(v100, "torch.bfloat16").search(work);
    assert(second.ranking.feasible > 0 && first.ranking.feasible != second.ranking.feasible);
    // The projected cost model can report a fallback rate. Only a
    // direct, supported pointer and instruction can witness codegen.
    const auto volta_bf16 = kernels::builtin_gemm(v100, "bf16");
    assert(!second.domain.unavailable_reason.empty());
    assert(volta_bf16.search(emitted).ranking.feasible == 0);
    assert(volta_bf16.inspect(emitted, 16, 16, 16, 1).status == "instruction");
    assert(kernels::builtin_gemm(v100, "fp16").search(emitted).ranking.feasible > 0);
    const auto replay = [&](const resources::ResourceProfile& profile) {
        return kernels::GemmPlanner(
                   kernels::gemm_target(resources::ConstraintIR(profile), "bf16", 2.5),
                   kernels::builtin_gemm_policy(kernels::AxisPolicy::Legacy),
                   kernels::builtin_bank_policy()
        )
            .search(work)
            .ranking;
    };
    const auto previous = replay(h100);
    assert(previous.attempted == 1744 && previous.feasible == 1537);
    assert(previous.candidates.front().tile.strategy.kind == schedule::Kind::stream);
    assert(decimal::round_scaled(previous.candidates.front().latency_us, 1000.) == 9.270);
    const auto volta = replay(v100);
    assert(volta.attempted == 752 && volta.feasible == 652);
    assert(volta.candidates.front().tile.strategy.kind == schedule::Kind::split);
    assert(kernels::builtin_launch(h100, {1., 5}).recommended().wall_us == 10.2);
    assert(kernels::builtin_launch(v100, {1., 5}).recommended().wall_us == 16.);
}
