#include "proofline/application/cluster_ir.hpp"

#include <cassert>

int
main() {
    using namespace proofline;
    namespace d = planning::deployment;
    const auto program = planning::decoder_program({d::builtin_model("llama3-8b"), "private"});
    const application::serving::Model model(program);
    const auto target = resources::builtin_constraints("h100");
    const auto q = d::builtin_encoding(target, "w4a16");
    const auto rank = application::cluster::project(model, target, q, 1.5);
    assert(rank.constraint_revision == target.revision());
    assert(rank.device.bytes_per_sec == target.profile().bandwidth());
    assert(rank.device.vram_bytes == target.profile().usable_vram_bytes(1.5));
    assert(rank.model.layers == 32 && rank.model.attention_layers == 32);
    assert(rank.model.width == 4096 && rank.model.kv_heads == 8);
    assert(rank.kv_per_token == 32. * 8 * 2 * 128 * 2);
    assert(rank.backbone_bytes == rank.model.total_params * .5);
    assert(!rank.expert_bytes);
    const application::serving::Model moe(
        planning::decoder_program({d::builtin_model("deepseek-v3"), "routed"})
    );
    const auto shard = application::cluster::project(moe, target, q);
    assert(shard.model.moe_layers == 58 && shard.model.layers == 61);
    assert(shard.expert_bytes == shard.model.expert_unit * shard.model.experts * 58 * .5);
    assert(shard.kv_per_token == 61. * (512 + 64) * 2);
    assert(shard.model.total_params > shard.model.active_params);
    const auto loose =
        application::cluster::project(moe, target, d::builtin_encoding(target, "bf16"));
    assert(loose.model.total_params == shard.model.total_params);
    assert(loose.expert_bytes == 4 * shard.expert_bytes);

    // Regression: resident vision_params must be included in total_params and
    // resident_extra_bytes (VRAM residency), WITHOUT inflating text-decode backbone_bytes.
    auto vlm_shape = d::builtin_model("llama3-8b");
    const auto base_bf16 = application::cluster::project(
        application::serving::Model(planning::decoder_program({vlm_shape, "base"})),
        target,
        d::builtin_encoding(target, "bf16")
    );
    vlm_shape.vision_params = 100'000'000;
    const auto vlm_bf16 = application::cluster::project(
        application::serving::Model(planning::decoder_program({vlm_shape, "vlm"})),
        target,
        d::builtin_encoding(target, "bf16")
    );
    assert(vlm_bf16.model.total_params - base_bf16.model.total_params == 100'000'000.);
    assert(vlm_bf16.resident_extra_bytes - base_bf16.resident_extra_bytes == 200'000'000.);
    assert(vlm_bf16.backbone_bytes == base_bf16.backbone_bytes);
}
