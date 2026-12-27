#pragma once

#include "proofline/semantics/semantic_program.hpp"
#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::machine {

// Only materialized parameters use packed storage. A view keeps its
// backing role while a product of two learned matrices is a new value.
[[nodiscard]] bool stored_parameter(const semantics::Definitions&, semantics::Id);

// Each leading index selects a row of the same right-hand projection.
struct ProjectionMatrix {
    std::size_t rows, cols;
};

[[nodiscard]] std::optional<ProjectionMatrix> projection_matrix(const semantics::ValueType&);

// A batched product, unlike a projection, may select a different RHS on
// each leading index. Keep the final two axes distinct from that batch.
struct BatchedMatrix {
    std::size_t batch, rows, cols;
};

[[nodiscard]] std::optional<BatchedMatrix> contraction_matrix(const semantics::ValueType&);

// Record one resident buffer and one read/write preparation, separately
// from steady-state program demand and launch counts.
void price_snapshot(Cost&, const Target&, double elements, std::string_view dtype = {});

// Activation storage is an output at a standalone pack boundary and an
// intermediate at a composed one. Keep it separate from model retention.
struct ProjectionCost {
    Cost baseline, packed;
    double activation_bytes;
};

[[nodiscard]] std::optional<ProjectionCost> price_projections(
    const Target&,
    std::size_t rows,
    std::size_t inner,
    std::span<const std::size_t> widths,
    bool bias,
    std::span<const std::size_t> copies = {},
    bool concatenated = false,
    std::string_view dtype = {},
    std::span<const unsigned char> biased = {}
);

} // namespace proofline::transformation::machine
