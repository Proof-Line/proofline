#pragma once

#include <proofline/planning/encoding.hpp>
#include <proofline/planning/launch_plan.hpp>

#include <string_view>

namespace proofline::planning::deployment {

// Standalone, immutable installation defaults. A caller can edit a returned
// value for one study without modifying the presets seen by other callers.
[[nodiscard]] std::vector<std::string_view> builtin_models();
[[nodiscard]] ModelShape builtin_model(std::string_view model);
[[nodiscard]] Scenario builtin_scenario();
[[nodiscard]] Policy builtin_policy();
[[nodiscard]] inference::Coefficients builtin_costs(const ModelShape& model);
[[nodiscard]] Encoding builtin_encoding(std::string_view format);
[[nodiscard]] Encoding
builtin_encoding(const resources::ConstraintIR& target, std::string_view format = {});
[[nodiscard]] double builtin_reserve_gib();
[[nodiscard]] LaunchPlan builtin_launch(
    const ModelShape& shape,
    const resources::ResourceProfile& target,
    const Scenario& scenario,
    const Offer& primary,
    const Recommendation& plan
);
[[nodiscard]] Study builtin_study(std::string_view model, Scenario scenario = builtin_scenario());
[[nodiscard]] Offer
builtin_offer(std::string_view device, std::string_view format, Count devices = 1);
[[nodiscard]] std::vector<Encoding> builtin_sweep();

// The primary and its precision alternatives are bound to one machine.
// The decoder can supply table-specific storage hints; a tensor has none.
struct Offers {
    Offer primary;
    std::vector<Offer> sweep;
};

[[nodiscard]] Offers builtin_offers(
    const resources::ConstraintIR& target,
    const DecoderIR* decoder,
    Count devices,
    std::string_view format,
    double hourly_usd
);

struct Fit {
    Recommendation recommendation;
    LaunchPlan launch;
};

// End-to-end fleet sizing, precision sweep, economic comparison and launch
// sizing. Comparison indices refer to the caller's original offer order.
[[nodiscard]] Fit fit_decoder(
    const resources::ConstraintIR& target,
    const DecoderIR& decoder,
    Count devices,
    std::string_view format,
    double hourly_usd,
    Scenario scenario = builtin_scenario(),
    std::span<const Offer> comparisons = {}
);
[[nodiscard]] Fit
fit(const resources::ResourceProfile& target,
    const ModelShape& model,
    Count devices,
    std::string_view format,
    double hourly_usd,
    Scenario scenario = builtin_scenario(),
    std::span<const Offer> comparisons = {});
[[nodiscard]] Fit builtin_fit(
    std::string_view model,
    std::string_view device,
    Count devices = 1,
    std::string_view format = {},
    Scenario scenario = builtin_scenario(),
    std::span<const Offer> comparisons = {}
);
} // namespace proofline::planning::deployment
