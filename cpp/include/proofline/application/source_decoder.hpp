#pragma once

#include <proofline/planning/model_shape.hpp>
#include <proofline/semantics/linkage.hpp>

namespace proofline::application::serving {

// Recover a homogeneous causal decoder from the selected forward closure.
// Other programs retain their original tensor work in the general engine.
[[nodiscard]] std::optional<planning::ModelShape> source_decoder(const semantics::Linkage& linked);

} // namespace proofline::application::serving
