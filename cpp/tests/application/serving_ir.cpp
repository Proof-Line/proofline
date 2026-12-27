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

    // Reprice a detached definition on another machine after releasing the program.
    const s::Model model{planning::decoder_program({d::builtin_model("deepseek-v3"), "moe"})};
    assert(model.fit({target}, "w4a16").launch->offload);
    assert(model.fit({resources::builtin_constraints("b200"), 8}, "fp8")
               .recommendation.primary.fits_vram);
}
