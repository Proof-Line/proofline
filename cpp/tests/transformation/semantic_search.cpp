#include <proofline/transformation/semantic_search.hpp>

#include <cassert>

namespace search = proofline::transformation::semantic_search;
using namespace proofline::performance;

int
main() {
    TensorInvocation graph;
    TensorValue x{{5, 6, 8}, "bf16", "argument", "x", {}, 0};
    TensorValue w{{16, 8}, "bf16", "parameter", "up.weight", {}, 1};
    TensorValue p{{16, 4}, "bf16", "parameter", "down", {}, 2};
    TensorValue y{{5, 6, 16}, "bf16", "activation", "", 0, 3};
    TensorValue z{{5, 6, 4}, "bf16", "activation", "", 1, 4};
    graph.sites = {
        {0, "net", 3, "", "linear", "gemm", {}, {}, {x, w}, y},
        {1, "net", 4, "", "matmul", "gemm", {}, {0}, {y, p}, z},
        {2, "net", 5, "", "add", "pointwise", {}, {1}, {z, z}, z}
    };
    const search::Space space(graph);
    assert(space.candidates(false, true) == std::vector<std::size_t>{2});
    assert(space.candidates(true, true) == std::vector<std::size_t>{1});
    const auto projection = space.project(2);
    const auto& dag = projection.expression;
    const auto& args = dag.values.at(dag.root).term.inputs;
    assert(args.size() == 2 && args[0] == args[1]);
    assert(dag.values.at(2).term.op == "transpose" && dag.values.at(2).constant);
    const auto contraction = search::contract(space.project(1));
    assert(contraction.equation == "bmk,kl,ln->bmn");
    assert(contraction.dimensions.at("b") == 5 && contraction.dimensions.at("l") == 16);
    graph.sites[1].inputs[0].views.push_back({"flip", {}, y.shape});
    const auto cut = search::Space(graph).project(1);
    assert(cut.boundaries.contains(0));
    assert(search::contract(cut).equation == "bmk,kn->bmn");
}
