#include "proofline/planning/decoder_ir.hpp"
#include "proofline/planning/catalog.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/resources/constraints.hpp"
#include "proofline/semantics/linkage.hpp"

#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::planning;
using proofline::semantics::Program;

void
invalid(const Program& p, std::string_view expected) {
    try {
        (void)read_decoder(p);
        assert(false);
    } catch (const std::invalid_argument& err) {
        assert(std::string_view(err.what()).contains(expected));
    }
}
} // namespace

int
main() {
    namespace d = deployment;
    for (const auto key : d::builtin_models()) {
        const auto shape = d::builtin_model(key);
        const Program program = decoder_program({shape, std::string(key)});
        const auto linked = proofline::semantics::link_program(program, {.entry = "forward"});
        const DecoderIR read = read_decoder(linked.program).value();
        assert(read.name == key);
        const d::Study study{
            read.shape.architecture(),
            d::builtin_costs(read.shape),
            d::builtin_scenario(),
            d::builtin_policy()
        };
        const auto baseline = d::builtin_study(key);
        const double reserve = d::builtin_reserve_gib();
        const auto formats = d::builtin_sweep();
        for (const auto device : proofline::resources::builtin_targets()) {
            const auto target = proofline::resources::builtin_constraints(device);
            for (const auto& format : formats) {
                const auto expected =
                    baseline.assess(format.offer(target.profile(), 2, 1.4, reserve));
                const auto actual =
                    study.assess(d::target_offer(target, format, 2, 1.4, reserve, &read));
                assert(expected.weights_bytes == actual.weights_bytes);
                assert(expected.cache_bytes == actual.cache_bytes);
                assert(expected.degree == actual.degree && expected.replicas == actual.replicas);
                assert(expected.objective.tokens_per_second == actual.objective.tokens_per_second);
                assert(expected.objective.usd_per_million == actual.objective.usd_per_million);
            }
        }
    }

    DecoderIR
        model{d::builtin_model("llama3-8b"), "presentation", "owner/weights", "bf16", true, true};
    model.shape.vision_flops_per_image = 1.234567890123456e14;
    model.shape.vision_tokens_per_image = 1024;
    model.shape.tie_word_embeddings = true;
    model.shape.prefill_full_logits = true;
    model.shape.sliding_window = 512;
    model.shape.num_sliding_layers = 0;
    Program p = decoder_program(model);
    auto& fn = p.functions.front();
    // Renumbering values preserves a program. Editing mixer geometry
    // changes cache demand independently of the model name or reference.
    for (auto& t : fn.terms) {
        t.id += 100;
        for (auto& input : t.inputs)
            input += 100;
        if (t.op == "decoder.mixer")
            t.attributes["n_kv_heads"] = "4";
    }
    fn.outputs.front() += 100;
    const auto copy = read_decoder(p).value();
    assert(
        copy.shape.kv_elements_per_token_per_layer() * 2
        == model.shape.kv_elements_per_token_per_layer()
    );
    assert(copy.reference == model.reference && copy.base_dtype == model.base_dtype);
    assert(copy.unquantized_embeddings && copy.unquantized_lm_head);
    assert(copy.shape.vision_flops_per_image == model.shape.vision_flops_per_image);
    assert(copy.shape.vision_tokens_per_image == 1024);
    assert(copy.shape.tie_word_embeddings && copy.shape.prefill_full_logits);
    assert(copy.shape.num_sliding_layers == 0 && !copy.shape.num_full_layers);

    auto& repeat = fn.terms[5];
    repeat.inputs.front() = fn.terms.front().id;
    invalid(p, "decoder.repeat");
    repeat.inputs.front() = fn.terms[1].id;
    repeat.attributes["n_layers"] = "32x";
    invalid(p, "n_layers");
    repeat.attributes.erase("n_layers");
    invalid(p, "missing n_layers");
    fn.attributes["decoder.dialect"] = "future";
    invalid(p, "unsupported decoder dialect");
    fn.attributes.clear();
    invalid(p, "missing decoder attribute");
    assert(!read_decoder(Program{}));
}
