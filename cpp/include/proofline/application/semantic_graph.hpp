#pragma once

#include <proofline/graph.hpp>
#include <proofline/performance/tensor_work.hpp>
#include <proofline/resources/constraints.hpp>

namespace proofline::application::semantic_graph {

struct Graph {
    performance::TensorInvocation invocation;
    std::vector<graph::Node> nodes;
    graph::Boundary boundary;
    std::vector<bool> gradients;
};

class Program {
public:
    explicit Program(const semantics::Program&, semantics::LinkRequest link = {});
    [[nodiscard]] performance::TensorInvocation evaluate(const performance::Dimensions& dimensions = {}) const;
    [[nodiscard]] Graph project(double weight_bytes, double activation_bytes, const performance::Dimensions& dimensions = {},
                                const std::vector<bool>& input_gradients = {}) const;
    [[nodiscard]] graph::Plan plan(const resources::ConstraintIR&, std::string_view format,
        const performance::Dimensions& dimensions = {}) const;
    [[nodiscard]] bool dynamic_batch() const;
    [[nodiscard]] bool dynamic_prompt() const;
    [[nodiscard]] const std::string& name() const;
    [[nodiscard]] const std::string& error() const;
private:
    struct Data;
    std::shared_ptr<const Data> data_;
};
} // namespace proofline::application::semantic_graph
