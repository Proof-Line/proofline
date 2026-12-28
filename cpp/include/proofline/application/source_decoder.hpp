#pragma once

#include <proofline/planning/decoder_ir.hpp>
#include <proofline/semantics/linkage.hpp>

namespace proofline::application::serving {

// The compact dialect has a fixed signature. B, T and S are query axes;
// arbitrary tensor bindings would give the same graph a misleading identity.
[[nodiscard]] std::optional<planning::DecoderIR>
compact_decoder(const semantics::Program& program, const semantics::LinkRequest& link);

// Recover a homogeneous causal decoder from the selected forward closure.
// Other programs retain their original tensor work in the general engine.
[[nodiscard]] std::optional<planning::ModelShape> source_decoder(const semantics::Linkage& linked);

// A source decoder may omit its input signature. Keep the recovered
// linkage with the shape so cost, graph and evidence agree on the call.
struct DecoderBinding {
    planning::ModelShape shape;
    semantics::InputTypes inferred_inputs;
};

[[nodiscard]] std::optional<DecoderBinding> bind_decoder(
    const semantics::Program& program,
    const semantics::Linkage& linked,
    const semantics::LinkRequest& link
);

} // namespace proofline::application::serving
