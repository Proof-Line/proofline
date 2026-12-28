#pragma once

#include <proofline/performance/tensor_work.hpp>
#include <proofline/planning/decoder_ir.hpp>

namespace proofline::application::serving {

// One logical forward. B and T are the new token grid; S includes any
// retained prefix. A training query may select all logits with full_logits=1.
[[nodiscard]] performance::TensorInvocation
decoder_graph(const planning::DecoderIR& decoder, const performance::Dimensions& dimensions = {});
} // namespace proofline::application::serving
