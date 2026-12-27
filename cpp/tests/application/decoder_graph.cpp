#include "proofline/application/decoder_graph.hpp"
#include "proofline/planning/catalog.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline;
using application::serving::decoder_graph;
using planning::DecoderIR;
using namespace performance;

const TensorSite&
find(const TensorInvocation& graph, std::string_view receiver) {
    const auto it = std::ranges::find(graph.sites, receiver, &TensorSite::receiver);
    assert(it != graph.sites.end());
    return *it;
}

void
projection(const std::string_view name) {
    const auto shape = planning::deployment::builtin_model(name);
    const auto arch = shape.architecture();
    const auto graph = decoder_graph({shape}, {{"B", 2}, {"T", 3}, {"S", 7}});
    assert(graph.inputs.front().shape == Extents({2, 3}));
    assert(graph.outputs.front().shape == Extents({2, std::uint64_t(shape.vocab_size)}));
    assert(graph.work.peak_activations > 0 && graph.work.stages == graph.sites.size());
    // Distinct layers store exact counts. Rounding average per-layer state
    // before multiplying by depth would lose 23 elements on DeepSeek-V3.
    const auto stored =
        arch.mixer.layers * arch.mixer_params
        + (arch.mixer.layers - arch.ff.moe_layers) * arch.dense_mlp_params
        + arch.ff.moe_layers * (arch.shared_moe_params + arch.routed_moe_params)
        + (shape.tie_word_embeddings ? 1 : 2) * double(shape.d_model) * shape.vocab_size
        + shape.vision_params;
    assert(graph.work.parameters == stored);
    std::size_t sdpa = 0, moe = 0, ssm = 0, sliding = 0;
    for (const auto& site : graph.sites) {
        assert(site.id == site.output.producer);
        for (const auto parent : site.parents)
            assert(parent < site.id);
        for (const auto& arg : site.inputs)
            if (arg.producer)
                assert(graph.sites[*arg.producer].output.storage == arg.storage);
        if (site.kind == "sdpa") {
            ++sdpa;
            sliding += site.attributes.at("sliding_window") != "0";
            assert(site.inputs[0].shape[2] == 3 && site.inputs[1].shape[2] == 7);
        }
        moe += site.op == "topk";
        ssm += site.op == "state_space_scan";
    }
    assert(sdpa == arch.mixer.global_layers + arch.mixer.sliding_layers);
    assert(sliding == arch.mixer.sliding_layers);
    assert(ssm == arch.mixer.layers - sdpa);
    assert(moe == arch.ff.moe_layers);
}

} // namespace

int
main() {
    for (const auto model : planning::deployment::builtin_models())
        projection(model);
    auto shape = planning::deployment::builtin_model("deepseek-v3");
    shape.n_layers = 4;
    shape.tie_word_embeddings = true;
    const DecoderIR mixed{shape, "private", "", "fp16", true, false};
    const auto graph = decoder_graph(mixed, {{"B", 2}, {"T", 3}, {"S", 7}, {"full_logits", 1}});
    const auto& logits = find(graph, "lm_head");
    assert(logits.output.shape == Extents({2, 3, 129280}));
    assert(logits.inputs[1].storage == find(graph, "embed_tokens").inputs[1].storage);
    assert(logits.inputs[1].role == "unquantized_weight");
    assert(find(graph, "embed_tokens").inputs[1].dtype == "fp16");
    assert(find(graph, "layers.0.attention.kv_a_proj").output.shape == Extents({2, 3, 576}));
    assert(find(graph, "layers.0.attention.sdpa").inputs[1].shape == Extents({2, 128, 7, 192}));
    const auto& bank = find(graph, "layers.3.ffn.experts.up_proj");
    const auto& routes = find(graph, "layers.3.ffn.topk");
    assert(routes.output.dtype == "int64" && !routes.output.trainable);
    assert(find(graph, "layers.3.ffn.combine").inputs.size() == 3);
    assert(bank.inputs[1].shape == Extents({256, 2048, 7168}));
    assert(bank.work.weight_reads == 2. * 3 * 8 * 2048 * 7168);
    assert(bank.work.tensor_flops == 2 * bank.work.weight_reads);
    auto windows = planning::deployment::builtin_model("gemma3-27b");
    windows.n_layers = 7;
    const auto pattern = decoder_graph({windows}, {{"T", 2}, {"S", 1026}});
    const auto& global = find(pattern, "layers.5.attention.sdpa");
    const auto& local = find(pattern, "layers.6.attention.sdpa");
    assert(global.attributes.at("sliding_window") == "0");
    assert(local.attributes.at("sliding_window") == "1024");
    assert(global.work.tensor_flops > local.work.tensor_flops);
    try {
        (void)decoder_graph({shape}, {{"T", 7}, {"S", 3}});
        assert(false);
    } catch (const std::invalid_argument&) {}
}
