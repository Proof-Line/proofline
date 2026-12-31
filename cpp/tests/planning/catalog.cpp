#include "proofline/planning/catalog.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/resources/constraints.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    namespace d = proofline::planning::deployment;
    const auto model = d::builtin_model("llama3-8b");
    assert(model.n_layers == 32 && model.head_dim() == 128);
    assert(d::builtin_model(" Llama3_8B ").n_layers == model.n_layers);
    assert(d::builtin_encoding("torch.float16").format == "fp16");
    assert(d::builtin_encoding("FP8").format == "fp8");
    const auto h100 = d::builtin_offer("H100", "w4a16");
    const auto h200 = d::builtin_offer("h200", "awq");
    const auto study = d::builtin_study("llama3-8b");
    const auto analysis = study.assess(h100);
    const auto run =
        d::builtin_fit("llama3-8b", "h100", 1, {}, d::builtin_scenario(), std::array{h100, h200});
    const auto& result = run.recommendation;
    // From the CLI fit example (4096 prompt, 512 generation). Exercise the
    // generated catalogs through real native inference, including KV capacity.
    assert(analysis.meets_slo());
    assert(analysis.max_batch == 111);
    assert(std::abs(analysis.objective.tokens_per_second - 2378.0) <= 0.05);
    assert(std::abs(analysis.objective.usd_per_million - 0.3271) <= 0.00005);
    assert(analysis.objective.tokens_per_second == result.primary.objective.tokens_per_second);
    assert(run.launch.batch == analysis.colocated->latency.batch);
    namespace r = proofline::resources;
    const r::ConstraintIR target = r::builtin_constraints("h100");
    const auto primary = d::target_offer(
        target,
        d::builtin_encoding(target),
        1,
        h100.hourly_usd,
        d::builtin_reserve_gib()
    );
    assert(primary.usable_bytes == h100.usable_bytes);
    assert(primary.precision.weight_bytes == h100.precision.weight_bytes);
    const auto sizing =
        d::builtin_launch(model, target.profile(), d::builtin_scenario(), primary, result);
    assert(sizing.batch == run.launch.batch);
    // An image can give an installed alias a different meaning and carry
    // an entirely new rate/layout pair with the default serving convention.
    auto layouts = target.layouts();
    auto aliases = target.aliases();
    auto rates = target.profile().rates();
    aliases["awq"] = "custom";
    rates["custom"] = {1e12, 1e12, .75};
    layouts["custom"] = {3, "fp16", true, false};
    const r::ConstraintIR alternative(
        r::ResourceProfile::from_rates(target.profile().device(), rates),
        target.architecture(),
        aliases,
        layouts
    );
    const auto custom = d::builtin_encoding(alternative, "AWQ");
    assert(custom.format == "custom" && custom.activation_bytes == 3 && !custom.sparse_capable);
    const auto local = d::target_offer(alternative, custom, 1, 0, 0);
    assert(local.precision.weight_bytes == .75 && local.machine.tensor_rate == 1e12);
    assert(result.sweep.size() == d::builtin_sweep().size());
    assert(result.economics.size() == 2 && result.economics[0].offer == 0);
    const auto& hardware = proofline::resources::builtin_target("h100");
    const auto discount = d::fit(hardware, model, 1, "w4a16", h100.hourly_usd / 2);
    assert(
        discount.recommendation.primary.objective.tokens_per_second
        == analysis.objective.tokens_per_second
    );
    assert(
        discount.recommendation.primary.objective.usd_per_million
        == analysis.objective.usd_per_million / 2
    );
    auto prompt = d::builtin_scenario();
    prompt.generated = 0;
    for (const auto name : d::builtin_models()) {
        const auto fit = d::builtin_fit(name, "h200", 8, "fp8", prompt);
        assert(fit.recommendation.primary.mode != d::Mode::Disaggregated);
        assert(fit.launch.context == prompt.prompt);
    }
    const auto offloaded = d::builtin_fit("deepseek-v3", "h100", 1, "fp8");
    assert(offloaded.launch.offload && offloaded.launch.offload->host_bytes > 0);
    const auto v100 = d::builtin_offer("v100", "fp8");
    assert(v100.precision.unpack_cost > 0 && v100.hourly_usd > 0);
}
