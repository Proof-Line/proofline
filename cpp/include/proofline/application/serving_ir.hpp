#pragma once

#include <proofline/planning/catalog.hpp>
#include <proofline/planning/decoder_ir.hpp>
#include <proofline/planning/tensor_study.hpp>
#include <proofline/resources/constraints.hpp>

#include <variant>

namespace proofline::application::serving {

namespace deployment = planning::deployment;
using Study = std::variant<deployment::Study, deployment::TensorStudy>;

struct Target {
    resources::ConstraintIR constraints;
    deployment::Count devices{1};
    double hourly_usd{};
};

enum class Kind { Decoder, SourceDecoder, Tensor };

struct Result {
    deployment::Recommendation recommendation;
    std::optional<deployment::LaunchPlan> launch;
    std::string constraint_revision;
    Kind kind;
};

// Compile the selected entry once. Only semantic facts survive; neither the
// source image nor a hardware catalog is borrowed by the prepared model.
class Model {
public:
    explicit Model(const semantics::Program& program, semantics::LinkRequest link = {});

    [[nodiscard]] Kind
    kind() const noexcept {
        return kind_;
    }

    [[nodiscard]] const std::string&
    name() const noexcept {
        return name_;
    }

    [[nodiscard]] const planning::DecoderIR*
    decoder() const noexcept {
        return std::get_if<planning::DecoderIR>(&body_);
    }

    [[nodiscard]] Study study(
        inference::Coefficients costs,
        deployment::Scenario scenario,
        deployment::Policy policy
    ) const;
    [[nodiscard]] Study study_with_tokens(
        inference::Coefficients costs,
        deployment::Scenario scenario,
        deployment::Policy policy,
        std::optional<deployment::Count> new_tokens
    ) const;
    [[nodiscard]] deployment::Offer offer(
        const resources::ConstraintIR& constraints,
        deployment::Encoding encoding,
        deployment::Count devices,
        double hourly_usd,
        double reserve_gib
    ) const;

    // Installed policies and precision sweep for standalone C++ clients.
    // Use study() and offer() for custom policy or format catalogs.
    [[nodiscard]] Result
    fit(const Target& primary,
        std::string_view format = {},
        deployment::Scenario scenario = deployment::builtin_scenario(),
        std::span<const Target> comparisons = {}) const;

private:
    Kind kind_;
    std::string name_;
    std::variant<planning::DecoderIR, performance::TensorProgram> body_;
};
} // namespace proofline::application::serving
