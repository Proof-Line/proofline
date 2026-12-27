#pragma once

#include "proofline/precision.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace proofline::transformation {

// Within a single operator, an absent error denotes a rejected measurement
// or an overflow cliff. Indices always refer to the caller's recipe order.
struct RecipeRating {
    std::optional<double> error;
    double latency_us;
};

struct RecipeSelection {
    std::vector<std::size_t> frontier;
    std::vector<std::optional<std::size_t>> recommendations;
};

[[nodiscard]] RecipeSelection
select_recipes(std::span<const RecipeRating> recipes, std::span<const double> budgets);

struct CalibratedRecipe {
    std::size_t recipe;
    double weighted_error;
    double latency_us;
    double activation_bytes;
};

struct PrecisionLayer {
    std::vector<CalibratedRecipe> options;
    double output_elements;
};

struct PrecisionEdge {
    std::size_t producer, consumer;
    double elements;
};

struct PrecisionPolicy {
    std::size_t buckets;
    double bandwidth;
    double cast_traffic_ratio;
    bool verify;
    bool tighten;
};

struct UniformPrecision {
    std::size_t recipe;
    double latency_us;
    double predicted_error;
    double effective_error;
    std::optional<std::size_t> trial;
};

struct BudgetAllocation {
    double budget;
    std::optional<std::size_t> best_uniform;         // Index into the accepted uniform baselines.
    std::optional<precision::Assignment> assignment; // Original option index per layer.
    double latency_us{};
    double cast_us{};
    double predicted_error{};
    std::size_t tighten_steps{};
    bool feasible{};
    std::optional<std::size_t> trial;
};

struct PrecisionTrial {
    std::size_t id;
    precision::Assignment assignment;
};

// A single-owner application session. Only an end-to-end execution leaves
// the planner. Its host retains tensors and detailed evidence by trial ID.
class PrecisionSession {
public:
    PrecisionSession(
        std::vector<PrecisionLayer> layers,
        std::size_t recipe_count,
        std::span<const double> budgets,
        PrecisionPolicy policy
    );

    // A linked graph supplies actual tensor boundaries, including fan-out
    // and shared layers. Borrowed edges require synchronous evaluation.
    // Use LinkedPrecisionSession to keep them across verification callbacks.
    using Edges = std::optional<std::span<const PrecisionEdge>>;
    PrecisionSession(
        std::vector<PrecisionLayer> layers,
        std::size_t recipe_count,
        std::span<const double> budgets,
        PrecisionPolicy policy,
        Edges edges
    );

    [[nodiscard]] std::optional<PrecisionTrial> pending() const;
    // Missing RMS denotes an overflowed or unusable execution.
    void observe(std::size_t trial, std::optional<double> rms);
    [[nodiscard]] const std::vector<UniformPrecision>& uniforms() const;
    [[nodiscard]] const std::vector<BudgetAllocation>& allocations() const;

private:
    friend class LinkedPrecisionSession;
    enum class EdgeLifetime { Borrowed, Retained };
    PrecisionSession(
        std::vector<PrecisionLayer> layers,
        std::size_t recipe_count,
        std::span<const double> budgets,
        PrecisionPolicy policy,
        Edges edges,
        EdgeLifetime lifetime
    );
    void record_trial(std::size_t trial, std::optional<double> rms, Edges edges);
    enum class Phase { Uniform, Mixed, ReplayUniform, Done };
    void advance(Edges edges = {});
    void accept_uniform(std::optional<double> rms);
    void assess_mixed(bool passed, Edges edges = {});
    [[nodiscard]] bool upgrade(BudgetAllocation& plan) const;
    [[nodiscard]] double cast_cost(const precision::Assignment& assignment, Edges edges) const;

    std::vector<PrecisionLayer> layers_;
    PrecisionPolicy policy_;
    std::vector<precision::Assignment> by_recipe_;
    std::vector<precision::Assignment> error_order_;
    std::vector<UniformPrecision> uniforms_;
    std::vector<BudgetAllocation> allocations_;
    Phase phase_{Phase::Uniform};
    std::size_t cursor_{};
    std::size_t trial_{};
};

// Own the graph separately: installed clients allocate PrecisionSession by
// value. No span into a temporary graph survives construction or a move.
class LinkedPrecisionSession {
public:
    LinkedPrecisionSession(
        std::vector<PrecisionLayer> layers,
        std::size_t recipe_count,
        std::span<const double> budgets,
        PrecisionPolicy policy,
        std::optional<std::vector<PrecisionEdge>> edges
    );

    [[nodiscard]] std::optional<PrecisionTrial>
    pending() const {
        return session_.pending();
    }

    void
    observe(std::size_t trial, std::optional<double> rms) {
        session_.record_trial(trial, rms, edges_);
    }

    [[nodiscard]] const std::vector<UniformPrecision>&
    uniforms() const {
        return session_.uniforms();
    }

    [[nodiscard]] const std::vector<BudgetAllocation>&
    allocations() const {
        return session_.allocations();
    }

private:
    PrecisionSession session_;
    std::optional<std::vector<PrecisionEdge>> edges_;
};

} // namespace proofline::transformation
