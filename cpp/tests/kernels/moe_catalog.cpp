#include <cassert>
#include <proofline/kernels/moe_catalog.hpp>
#include <proofline/resources/catalog.hpp>

int
main() {
    using namespace proofline;
    const kernels::MoeProblem problem{256, 512, true, {17, 0, 16, 0}};
    const auto& h100 = resources::builtin_target("h100");
    const auto grouped = kernels::search_moe(h100, problem);
    const auto& domain = grouped.domain;
    assert(domain.block_m.front() == 16 && domain.block_m.back() == 32);
    assert(domain.block_n.back() == 1024 && domain.block_k.back() == 512);
    assert(domain.max_stages == 32);
    assert(domain.priced_tiles > 0 && domain.priced_tiles < domain.admitted_tiles);
    assert(grouped.feasible == 8436 && grouped.feasible == grouped.attempted());
    auto dense = kernels::builtin_moe(h100);
    dense.triton_bytes = 2;
    const auto emitted = kernels::search_moe(dense, problem, 3);
    assert(emitted.feasible == 7926 && emitted.feasible == emitted.attempted());
    assert(emitted.domain.team_windows <= domain.team_windows);
    assert(emitted.domain.stage_windows < domain.stage_windows);
    // Materializing K restores the independent per-tile forward test.
    dense.block_k = emitted.domain.block_k;
    const auto replay = kernels::search_moe(dense, problem, 3);
    assert(replay.feasible == emitted.feasible && replay.attempted() == 8964);
    assert(replay.register_rejections == 840 && replay.residency_rejections == 198);
    assert(replay.domain.team_windows == emitted.domain.team_windows);
    assert(replay.domain.stage_windows == emitted.domain.stage_windows);
    assert(grouped.choices.size() == 3);
    const auto& best = grouped.choices.front();
    assert(best.block_m == 16 && best.block_n == 16 && best.block_k == 16);
    assert(best.warps == 1 && best.stages == 1 && best.smem_bytes == 1024);
    assert(best.seconds == 2e-6 && best.waste == 31.25);
    const auto mixed = kernels::search_moe(h100, problem, 1, "torch.bfloat16", "INT4");
    assert(mixed.choices.size() == 1 && mixed.choices.front().smem_bytes == 640);
    assert(mixed.weight_bytes * 4 == grouped.weight_bytes);
    const auto sync = kernels::search_moe(resources::builtin_target("v100"), problem);
    assert(sync.domain.max_stages == 1 && sync.choices.front().stages == 1);

    // Every explicit axis is a restriction from a caller, including a
    // complete pre-derivation catalogue retained for reproducible studies.
    const auto fixed = kernels::builtin_moe(
        resources::builtin_constraints("h100"),
        {},
        {},
        nongemm::AxisPolicy::Legacy
    );
    const auto archived = kernels::search_moe(fixed, problem, 3);
    assert(archived.attempted() == 432 && archived.feasible == 414);
    assert(archived.choices.front().smem_bytes == 10240);
    assert(archived.choices.front().seconds == best.seconds);
}
