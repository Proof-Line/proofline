#pragma once

#include <proofline/performance/tensor_work.hpp>
#include <proofline/transformation/equality.hpp>

namespace proofline::transformation::semantic_search {

// An expression is a region of an invocation, not the entire program. Unsupported
// operations and views become explicit inputs, retaining their producer IDs.
struct Projection {
    equality::TensorExpression expression;
    std::map<std::string, std::string> labels;
    std::vector<std::size_t> sites;
    std::set<std::size_t> boundaries;
};

struct Contraction {
    std::string equation;
    std::map<std::string, std::uint64_t> dimensions;
    std::vector<equality::Id> operands;
    bool bias_epilogue{};
};

// A product forest is cut at shared subexpressions: expanding them into a
// contraction tree would duplicate work and invalidate its traffic model.
[[nodiscard]] Contraction contract(const Projection& region);

class Space {
public:
    explicit Space(performance::TensorInvocation graph);
    [[nodiscard]] std::vector<std::size_t> candidates(bool products, bool maximal) const;
    [[nodiscard]] Projection project(std::size_t root) const;

private:
    performance::TensorInvocation graph_;
};
} // namespace proofline::transformation::semantic_search
