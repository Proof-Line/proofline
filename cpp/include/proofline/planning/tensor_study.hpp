#pragma once

#include "proofline/performance/tensor_work.hpp"
#include "proofline/planning/deployment.hpp"

namespace proofline::planning::deployment {

// An invocation consumes B independent sequences of T new tokens at
// context length S. A closed graph executes as one fixed-size request.
// Only decoder semantics supply a partition law and persistent KV cache;
// ordinary graphs replicate and budget their actual live tensor storage.
class TensorStudy {
public:
    TensorStudy(performance::TensorProgram program, Scenario scenario, Policy policy);

    TensorStudy(
        performance::TensorProgram program,
        Scenario scenario,
        Policy policy,
        std::optional<Count> new_tokens
    );

    [[nodiscard]] Count
    new_tokens() const noexcept {
        return tokens_;
    }

    [[nodiscard]] Count
    probe_batch() const noexcept {
        return batches_.empty() ? 1 : batches_.front();
    }

    [[nodiscard]] performance::TensorWork prefill(Count batch) const;

    [[nodiscard]] performance::TensorWork
    prefill() const {
        return prefill(probe_batch());
    }

    [[nodiscard]] performance::TensorWork decode(Count batch, Count step) const;
    [[nodiscard]] double peak_activations(Count batch) const;
    [[nodiscard]] double peak_activation_bytes(Count batch, double activation_bytes) const;
    [[nodiscard]] Outcome assess(const Offer&) const;
    [[nodiscard]] std::vector<Outcome> sweep(std::span<const Offer>) const;
    [[nodiscard]] std::vector<Comparison> compare(std::span<const Offer>) const;
    [[nodiscard]] Recommendation
    fit(const Offer& primary,
        std::span<const Offer> precisions,
        std::span<const Offer> comparisons) const;

private:
    performance::TensorProgram program_;
    Scenario scenario_;
    Policy policy_;
    Count tokens_;
    performance::TensorProgram::Growth context_growth_;
    // Empty means a free batch axis. A broadcast with a fixed non-unit
    // extent admits only 1 and that extent, not the intervening integers.
    std::vector<Count> batches_;
    [[nodiscard]] std::vector<Count> batch_domain() const;
    [[nodiscard]] performance::TensorDemand prompt_demand(Count batch) const;
    [[nodiscard]] performance::TensorDemand decode_demand(Count batch, Count step) const;
    [[nodiscard]] double peak(Count batch, std::optional<double> activation_bytes) const;
    [[nodiscard]] Count capacity(const Offer&, double weights) const;
    [[nodiscard]] std::vector<inference::BatchPoint>
    points(const Offer&, std::span<const Count>) const;
    [[nodiscard]] double decode_ms(const Offer&, Count batch) const;
};
} // namespace proofline::planning::deployment
