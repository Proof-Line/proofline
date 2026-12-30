#pragma once

#include "proofline/planning/model_shape.hpp"
#include "proofline/semantics/semantic_program.hpp"

namespace proofline::planning {

// A projection of the compact decoder dialect in a semantic Program.
// The reference identifies the weights for launch, never a shape lookup.
struct DecoderIR {
    ModelShape shape;
    std::string name, reference, base_dtype;
    bool unquantized_lm_head{}, unquantized_embeddings{};
    std::string non_expert_dtype{};
};

[[nodiscard]] semantics::Program decoder_program(const DecoderIR&);

// Ordinary source/spec/trace entries return nullopt. A broken or newer
// decoder graph is diagnosed rather than reinterpreted as tensor work.
[[nodiscard]] std::optional<DecoderIR>
read_decoder(const semantics::Program&, std::string_view entry = {});

} // namespace proofline::planning
