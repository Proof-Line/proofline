#pragma once

#include "proofline/performance/semantic_analysis.hpp"

#include <memory>
#include <string_view>

namespace proofline::performance {

// Logical element counts for one execution. State (parameters and buffers)
// is resident once per owner, whereas traffic counts each operand occurrence.
// Peak activation storage includes inputs and live results, excluding state.
// Registered buffers use activation precision. Buffers depending on a request
// axis (B,T,S) are invocation inputs, not fixed state or inferred KV caches.
struct TensorWork {
    double tensor_flops{}, scalar_flops{}, parameters{}, weight_reads{}, activation_traffic{},
        peak_activations{}, stages{}, buffers{}, buffer_reads{};
};

// Compile a single linked entry into an owned, hardware-independent schedule.
// Dimension rebinding never traverses definitions or parses expressions again.
class TensorProgram {
public:
    explicit TensorProgram(const semantics::Linkage& linked);
    [[nodiscard]] bool depends_on(std::string_view dimension) const;
    [[nodiscard]] bool state_depends_on(std::string_view dimension) const;
    [[nodiscard]] std::vector<std::string> predicates(std::string_view dimension) const;
    // Largest polynomial degree of an individual measure. A constraint
    // or a non-polynomial measure requires ordinary pointwise evaluation.
    enum class Growth { Constant, Affine, Quadratic, General };
    [[nodiscard]] Growth growth(std::string_view dimension) const;

    [[nodiscard]] bool
    affine_in(std::string_view dimension) const {
        return growth(dimension) <= Growth::Affine;
    }

    [[nodiscard]] TensorWork evaluate(const Dimensions& dimensions = {}) const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

} // namespace proofline::performance
