#pragma once

#include <proofline/graph.hpp>
#include <proofline/performance/tensor_work.hpp>
#include <proofline/resources/constraints.hpp>

#include <span>

namespace proofline::application::semantic_graph {

// Source scalars such as token IDs keep their concrete widths even when
// the query changes the floating-point activation or weight layout.
[[nodiscard]] double
element_bytes(const performance::TensorValue&, double weight_bytes, double activation_bytes);

// A shared RHS admits a single GEMM only if the leading LHS axes can
// address consecutive rows. Materializing operations begin a new view chain.
[[nodiscard]] bool flatten_rows(const performance::TensorValue&);

// Named and positional operands must agree between cost queries, schedule
// solvers and kernel ABIs. The shape describes one invocation before visits.
struct ProductPorts {
    std::size_t left, right;
};

struct ProductShape {
    std::uint64_t m, n, k, batch;
};

[[nodiscard]] std::optional<ProductPorts> product_ports(const performance::TensorSite&);
[[nodiscard]] std::optional<ProductShape> product_shape(
    std::string_view op,
    std::span<const std::uint64_t> left,
    std::span<const std::uint64_t> right,
    std::span<const std::uint64_t> output,
    bool flatten_left
);

struct Graph {
    performance::TensorInvocation invocation;
    std::vector<graph::Node> nodes;
    graph::Boundary boundary;
    std::vector<bool> gradients;
    std::vector<bool> input_gradients;
};

class Program {
public:
    explicit Program(const semantics::Program&, semantics::LinkRequest link = {});
    [[nodiscard]] performance::TensorInvocation
    evaluate(const performance::Dimensions& dimensions = {}) const;
    [[nodiscard]] Graph project(
        double weight_bytes,
        double activation_bytes,
        const performance::Dimensions& dimensions = {},
        const std::vector<bool>& input_gradients = {}
    ) const;
    [[nodiscard]] graph::Plan plan(
        const resources::ConstraintIR&,
        std::string_view format,
        const performance::Dimensions& dimensions = {}
    ) const;
    [[nodiscard]] bool is_decoder() const;
    [[nodiscard]] bool dynamic_batch() const;
    [[nodiscard]] bool dynamic_prompt() const;
    [[nodiscard]] const semantics::Attributes& trace() const;
    [[nodiscard]] const semantics::InputTypes& inferred_inputs() const;
    [[nodiscard]] const std::string& name() const;
    [[nodiscard]] const std::string& error() const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};
} // namespace proofline::application::semantic_graph
