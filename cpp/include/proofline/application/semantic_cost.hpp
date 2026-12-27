#pragma once

#include <proofline/application/semantic_graph.hpp>
#include <proofline/application/serving_ir.hpp>
#include <proofline/performance/resource_study.hpp>

#include <map>

namespace proofline::application::semantic_cost {
using Fields = std::map<std::string, double>;
using Origins = std::map<std::string, std::string>;
using inference::Count;

struct Workload {
    Count batch{1}, prompt{1}, generated{};
    // Full prompt length including a cached prefix. T is the new portion.
    std::optional<Count> context;
};

[[nodiscard]] Fields machine_fields(const serving::Target&, std::string_view format);

// The generated fragment is an ordinary ResourceProgram. A client can append
// transfer stages after ir_done, combine resource uses, add cases and goals,
// then link once for repeated solves over independent input axes.
class Projection {
public:
    explicit Projection(const semantic_graph::Program&, Workload = {});
    explicit Projection(const serving::Model&, Workload = {});

    [[nodiscard]] const performance::ResourceProgram&
    fragment() const noexcept {
        return fragment_;
    }

    [[nodiscard]] const Origins&
    origins() const noexcept {
        return origins_;
    }

    [[nodiscard]] Fields fields(
        const serving::Target&,
        planning::deployment::Encoding,
        inference::Coefficients,
        inference::Routing
    ) const;
    [[nodiscard]] performance::ResourceProgram
    program(const serving::Target&, std::string_view format = {}) const;

private:
    Workload workload_;
    std::optional<planning::DecoderIR> decoder_;
    performance::ResourceProgram fragment_;
    Origins origins_;
    void finish();
};
} // namespace proofline::application::semantic_cost
