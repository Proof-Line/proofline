#include <cassert>
#include <proofline/planning/launch_plan.hpp>

int
main() {
    using namespace proofline::planning::deployment;
    const LaunchPolicy policy{64, 16, 1e8, 5e9};
    const LaunchTarget target{8, 80, 1024, 256, false};
    Recommendation study{};
    study.primary.degree = 4;
    study.primary.replicas = 2;
    study.primary.weights_bytes = 8e9;
    study.primary.max_batch = 100;
    const LaunchPlan small = plan_launch(target, policy, launch_sizing(study));
    assert(small.gpu_layers == 50 && small.batch == 64 && small.parallel == 16);
    assert(small.context == 1280 && small.tp == 4 && small.dp == 2);
    study.primary.colocated = Batch{};
    study.primary.colocated->latency.batch = 5;
    study.primary.fits_vram = true;
    const LaunchPlan fit = plan_launch(target, policy, launch_sizing(study));
    assert(fit.gpu_layers == 80 && fit.batch == 5 && fit.parallel == 5);
    proofline::planning::ModelShape shape{};
    shape.n_layers = 10;
    shape.d_model = 512;
    shape.n_q_heads = 8;
    shape.d_ff = 1024;
    shape.mlp_matrices = 3;
    shape.vocab_size = 4096;
    shape.n_routed_experts = 128;
    shape.top_k = 2;
    shape.moe_layer_freq = 1;
    shape.mtp_params = 5;
    const ExpertTiers tiers = expert_tiers(
        shape,
        {2, 2, 2, 2, 0, false},
        {false, 1e9, 1e11, 1e12, 1e11, 2e10},
        {2, 2, 2, 1},
        128,
        0,
        1,
        16
    );
    assert(tiers.model.verify_tokens == 1 && tiers.model.speculative == 0);
    // Both tiered placement and single-device inference must charge the
    // same input/output tables, including an independently widened embedding.
    for (const bool tied : {false, true}) {
        shape.tie_word_embeddings = tied;
        for (const double non_exp_bytes : {0., 2.}) {
            const proofline::inference::Precision precision{.5, 2, 2, 2, non_exp_bytes, false, 4};
            const auto mixed = expert_tiers(shape, precision, tiers.tiers, {2, 2, 2, 1}, 128, 0);
            const proofline::inference::Plan plan{
                shape.architecture(),
                {1e12, 1e11, 1e10, 0},
                precision,
                {1, 1, 1, 1, 1, 2, 1, 1},
                {128, 0, 0, 0, proofline::inference::Routing::Balanced}
            };
            assert(mixed.model.backbone + mixed.model.expert_pool == plan.evaluate(1).weights_bytes);
        }
    }
    // File metadata carries storage, including mixed quantization overheads.
    const ExpertStorage packed{10, 128, 2, 512, 1e7, 2e8, 1024, 512, 2048, 6, 2, 128, 0, 384};
    const ExpertTiers speculative = stored_tiers(packed, tiers.tiers, {2, 3, 4, 1}, 128, 64, 3, 5);
    assert(speculative.model.verify_tokens == 18);
    assert(speculative.model.speculative == 512);
    assert(speculative.model.state == 3 * 2048 * 4);
    assert(speculative.model.link_table_bytes == 3 * 18 * 512 * 2);
    assert(speculative.cache.bytes_per_position == 3 * 384);
    const LaunchTarget moe{1, 10, 128, 0, true};
    const LaunchPlan offload = plan_launch(moe, policy, {1, 1, 0, 0, false, true, 20e9}, tiers);
    assert(offload.offload && offload.pinned && offload.gpu_layers == 10);
    const LaunchPlan replay =
        plan_launch(moe, policy, {1, 1, 0, 0, false, false, 20e9, OffloadAssessment{true, 4}});
    assert(replay.pinned && !replay.offload && replay.gpu_layers == 10);

    // Regression: auto DP must divide by TP * PP, and explicit TP*PP*DP > devices must not fit.
    const LaunchTarget pp1{8, 80, 1024, 256, false, 2, 1, 0, 0};
    const LaunchTarget pp2{8, 80, 1024, 256, false, 2, 2, 0, 0};
    const LaunchTarget oversub{8, 80, 1024, 256, false, 2, 2, 4, 0};
    const LaunchSizing base_sz{2, 4, 32, 8, true, false, 8e9};
    const LaunchPlan p1 = plan_launch(pp1, policy, base_sz);
    assert(p1.tp == 2 && p1.pp == 1 && p1.dp == 4 && p1.fits);
    const LaunchPlan p2 = plan_launch(pp2, policy, base_sz);
    assert(p2.tp == 2 && p2.pp == 2 && p2.dp == 2 && p2.fits);
    const LaunchPlan p3 = plan_launch(oversub, policy, base_sz);
    assert(p3.tp == 2 && p3.pp == 2 && p3.dp == 4 && !p3.fits);
}
