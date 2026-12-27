#include "proofline/application/serving_ir.hpp"
#include "proofline/application/source_decoder.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/computation.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::application::serving {
using namespace planning;

Model::Model(const semantics::Program& program, semantics::LinkRequest link) {
    if (auto decoder = read_decoder(program, link.entry)) {
        if (!link.inputs.empty() || !link.members.empty() || !link.bindings.empty())
            throw std::invalid_argument(
                "Decoder dimensions are fixed by the Semantic IR; use prompt_len and gen_len for "
                "the workload"
            );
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
    std::optional<ModelShape> shape = source_decoder(linked);
    // For a Python decoder the source often omits the token signature.
    // Try the serving convention only when no declared shape would change;
    // a general tensor program keeps its original linkage and diagnostics.
    if (!shape
        && link.inputs.empty()
        && std::ranges::any_of(linked.program.functions, [](const semantics::Function& fn) {
               return std::ranges::contains(
                   fn.terms,
                   "scaled_dot_product_attention",
                   &semantics::Term::op
               );
           })) {
        const auto* entry = semantics::Modules(linked.program).function(name_);
        if (entry && !semantics::parameters(*entry).empty()) {
            const auto& tokens = semantics::parameters(*entry).front();
            const auto arg = std::ranges::find_if(entry->terms, [&](const semantics::Term& term) {
                return term.op == "argument" && semantics::option(term, "name") == tokens;
            });
            if (arg != entry->terms.end() && !arg->type.shape) {
                link.inputs[tokens] = {semantics::Shape{"B", "T"}, "int64"};
                shape = source_decoder(semantics::link_program(program, link));
            }
        }
    }
    if (shape) {
        kind_ = Kind::SourceDecoder;
        body_ = DecoderIR{*shape, name_};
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
    if (const auto* d = decoder())
        return deployment::Study{d->shape.architecture(), costs, scenario, std::move(policy)};
    return deployment::TensorStudy{
        std::get<performance::TensorProgram>(body_),
        scenario,
        std::move(policy)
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
    const auto bind = [&](const Target& target, Encoding encoding) {
        return offer(
            target.constraints,
            std::move(encoding),
            target.devices,
            target.hourly_usd,
            builtin_reserve_gib()
        );
    };
    const auto quoted = [&](const Target& target) {
        return bind(target, builtin_encoding(target.constraints, format));
    };
    const Offer selected = quoted(primary);
    std::vector<Offer> formats, others;
    for (const Encoding& encoding : builtin_sweep())
        formats.push_back(bind(primary, encoding));
    for (const Target& other : comparisons)
        others.push_back(quoted(other));
    const DecoderIR* d = decoder();
    const auto costs = d ? builtin_costs(d->shape) : inference::Coefficients{};
    Recommendation plan = std::visit(
        [&](const auto& query) { return query.fit(selected, formats, others); },
        study(costs, scenario, builtin_policy())
    );
    std::optional<LaunchPlan> launch;
    if (d)
        launch = builtin_launch(d->shape, primary.constraints.profile(), scenario, selected, plan);
    return {std::move(plan), std::move(launch), primary.constraints.revision(), kind()};
}
} // namespace proofline::application::serving
