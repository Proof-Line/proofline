#include "proofline/application/engine.hpp"

#include <array>
#include <cassert>

int
main() {
    using namespace proofline;
    namespace d = planning::deployment;
    namespace s = application::serving;
    const auto shape = d::builtin_model("llama3-8b");
    const auto program = planning::decoder_program({shape, "private", "owner/weights"});
    const auto target = resources::builtin_constraints("h100");
    const Engine engine(target);
    const std::array comparisons{s::Target{target, 1, 0.}, s::Target{target, 1, 1.4}};
    const auto result = engine.fit(program, 1, "w4a16", 2.8, d::builtin_scenario(), comparisons);
    const auto reference = engine.fit(shape, 1, "w4a16", 2.8);
    assert(result.constraint_revision == target.revision());
    assert(result.kind == s::Kind::Decoder);
    assert(result.launch && result.launch->batch == reference.launch.batch);
    assert(
        result.recommendation.primary.objective.tokens_per_second
        == reference.recommendation.primary.objective.tokens_per_second
    );
    assert(result.recommendation.sweep.size() == reference.recommendation.sweep.size());
    assert(result.recommendation.economics.at(0).offer == 1);

    // Shape callers must retain the target's private vocabulary too.
    auto aliases = target.aliases();
    aliases["local4"] = "w4a16";
    const Engine local(
        resources::ConstraintIR(target.profile(), target.architecture(), aliases, target.layouts())
    );
    const auto via_shape = local.fit(
        shape,
        1,
        "local4",
        2.8,
        d::builtin_scenario(),
        std::array{d::builtin_offer("h200", "awq")}
    );
    const auto via_source = local.fit(program, 1, "local4", 2.8);
    assert(
        via_shape.recommendation.primary.weights_bytes
        == reference.recommendation.primary.weights_bytes
    );
    assert(
        via_shape.recommendation.primary.objective.tokens_per_second
        == via_source.recommendation.primary.objective.tokens_per_second
    );
    assert(via_shape.recommendation.economics.size() == 1);

    // Explicit invocation lengths supersede a probabilistic hit-rate cap.
    auto cached = d::builtin_scenario();
    cached.prompt = 4096;
    auto policy = d::builtin_policy();
    policy.prefix_hit_cap = 0.5;
    const auto exact =
        s::Model(program).study_with_tokens(d::builtin_costs(shape), cached, policy, 1);
    assert(std::get<d::Study>(exact).new_tokens() == 1);

    // Reprice a detached definition on another machine after releasing the program.
    const s::Model model{planning::decoder_program({d::builtin_model("deepseek-v3"), "moe"})};
    assert(model.fit({target}, "w4a16").launch->offload);
    assert(model.fit({resources::builtin_constraints("b200"), 8}, "fp8")
               .recommendation.primary.fits_vram);
}
