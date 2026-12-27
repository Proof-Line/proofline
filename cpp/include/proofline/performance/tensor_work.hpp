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

// A request chooses the floating layout, while index and mask types are
// part of the program. Keep the original TensorWork ABI and element totals.
// The peak can move to a different stage as activation width changes.
struct TensorDemand : TensorWork {
    double fixed_traffic_elements{}, fixed_traffic_bytes{};
    double fixed_buffer_elements{}, fixed_buffer_bytes{};
    std::vector<std::pair<double, double>> live_sets; // floating elements, fixed bytes

    template <class Width>
    [[nodiscard]] Width
    activation_traffic_bytes(const Width& width) const {
        return (activation_traffic + buffer_reads - fixed_traffic_elements) * width
               + fixed_traffic_bytes;
    }

    template <class Width>
    [[nodiscard]] Width
    traffic_bytes(const Width& weights, const Width& activations) const {
        return weight_reads * weights + activation_traffic_bytes(activations);
    }

    template <class Width>
    [[nodiscard]] Width
    buffer_bytes(const Width& width) const {
        return (buffers - fixed_buffer_elements) * width + fixed_buffer_bytes;
    }

    [[nodiscard]] double peak_bytes(double activation_bytes) const;
};

[[nodiscard]] double fixed_width(std::string_view dtype) noexcept;

using Extents = std::vector<std::uint64_t>;

struct TensorView {
    std::string op;
    semantics::Attributes attributes;
    Extents shape;
};

struct TensorValue {
    Extents shape;
    std::string dtype, kind, name;
    std::optional<std::size_t> producer;
    std::size_t storage{};
    double elements{};
    std::string role;
    std::vector<TensorView> views;
    bool trainable{true};
};

struct TensorSite {
    std::size_t id{};
    std::string function;
    semantics::Id term{};
    std::string receiver, op, kind;
    semantics::Attributes attributes;
    std::vector<std::size_t> parents;
    std::vector<TensorValue> inputs;
    TensorValue output;
    TensorDemand work;
    double visits{1};

    [[nodiscard]] std::string
    name() const {
        return function + "%" + std::to_string(term) + "@" + std::to_string(id);
    }
};

struct TensorInvocation {
    TensorDemand work;
    std::vector<TensorValue> inputs, state, outputs;
    std::vector<TensorSite> sites;
};

// Compile a single linked entry into an owned, hardware-independent schedule.
// Dimension rebinding never traverses definitions or parses expressions again.
class TensorProgram {
public:
    explicit TensorProgram(const semantics::Linkage& linked);
    TensorProgram(const semantics::Linkage& linked, bool retain_sites);
    [[nodiscard]] bool depends_on(std::string_view dimension) const;
    [[nodiscard]] bool state_depends_on(std::string_view dimension) const;
    [[nodiscard]] std::vector<std::string> predicates(std::string_view dimension) const;
    // Largest polynomial degree of an individual measure. A constraint
    // or a non-polynomial measure requires ordinary pointwise evaluation.
    enum class Growth { Constant, Affine, Quadratic, General };
    [[nodiscard]] Growth growth(std::string_view dimension) const;
    // Context growth on the actual decode trajectory (T=1, S>=1).
    [[nodiscard]] Growth decode_growth() const;

    [[nodiscard]] bool
    affine_in(std::string_view dimension) const {
        return growth(dimension) <= Growth::Affine;
    }

    [[nodiscard]] TensorInvocation invocation(const Dimensions& dimensions = {}) const;
    [[nodiscard]] TensorDemand demand(const Dimensions& dimensions = {}) const;
    [[nodiscard]] TensorWork evaluate(const Dimensions& dimensions = {}) const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

} // namespace proofline::performance
