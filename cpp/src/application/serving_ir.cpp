#include "proofline/application/serving_ir.hpp"
#include "proofline/application/source_decoder.hpp"

#include <stdexcept>
#include <utility>

namespace proofline::application::serving {
using namespace planning;

Model::Model(const semantics::Program& program, semantics::LinkRequest link) {
    if (auto decoder = compact_decoder(program, link)) {
        name_ = decoder->name;
        kind_ = Kind::Decoder;
        body_ = std::move(*decoder);
        return;
    }
    if (link.entry.empty()) {
        if (program.models.size() == 1)
            link.entry = program.models.front().symbol;
        else if (program.functions.size() == 1)
            link.entry = program.functions.front().symbol;
        else
            throw std::invalid_argument("Select one serving function or model with --entry");
    }
    const semantics::Linkage linked = semantics::link_program(program, link);
    name_ = linked.roots.at(0);
    if (const auto decoder = bind_decoder(program, linked, link)) {
        kind_ = Kind::SourceDecoder;
        body_ = DecoderIR{decoder->shape, name_};
    } else {
        kind_ = Kind::Tensor;
        body_.emplace<performance::TensorProgram>(linked);
    }
}

Study
Model::study(
    inference::Coefficients costs,
    deployment::Scenario scenario,
    deployment::Policy policy
) const {
    return study_with_tokens(costs, scenario, std::move(policy), std::nullopt);
}

Study
Model::study_with_tokens(
    inference::Coefficients costs,
    deployment::Scenario scenario,
    deployment::Policy policy,
    std::optional<deployment::Count> new_tokens
) const {
    if (const auto* d = decoder())
        return deployment::Study{
            d->shape.architecture(),
            costs,
            scenario,
            std::move(policy),
            new_tokens
        };
    return deployment::TensorStudy{
        std::get<performance::TensorProgram>(body_),
        scenario,
        std::move(policy),
        new_tokens
    };
}

deployment::Offer
Model::offer(
    const resources::ConstraintIR& constraints,
    deployment::Encoding encoding,
    deployment::Count devices,
    double hourly_usd,
    double reserve_gib
) const {
    return deployment::target_offer(
        constraints,
        std::move(encoding),
        devices,
        hourly_usd,
        reserve_gib,
        decoder()
    );
}

Result
Model::fit(
    const Target& primary,
    std::string_view format,
    deployment::Scenario scenario,
    std::span<const Target> comparisons
) const {
    using namespace deployment;
    std::vector<Offer> others;
    others.reserve(comparisons.size());
    for (const Target& other : comparisons)
        others.push_back(offer(
            other.constraints,
            builtin_encoding(other.constraints, format),
            other.devices,
            other.hourly_usd,
            builtin_reserve_gib()
        ));
    const auto& machine = primary.constraints;
    if (const DecoderIR* d = decoder()) {
        auto result =
            fit_decoder(machine, *d, primary.devices, format, primary.hourly_usd, scenario, others);
        return {
            std::move(result.recommendation),
            std::move(result.launch),
            machine.revision(),
            kind()
        };
    }
    const auto offers =
        builtin_offers(machine, nullptr, primary.devices, format, primary.hourly_usd);
    const auto query = study({}, scenario, builtin_policy());
    return {
        std::get<TensorStudy>(query).fit(offers.primary, offers.sweep, others),
        std::nullopt,
        machine.revision(),
        kind()
    };
}
} // namespace proofline::application::serving
