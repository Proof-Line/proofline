#include "proofline/application/engine.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    using namespace proofline::semantics;
    namespace d = planning::deployment;
    namespace s = application::serving;
    Function fn{.symbol = "projection", .parameters = {"x"}, .blocks = {{0, 0, "entry"}}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "T", "16"}}, .attributes = {{"name", "x"}}},
        {.id = 1, .op = "parameter", .type = {Shape{"16", "64"}}, .attributes = {{"name", "w"}}},
        {.id = 2, .op = "matmul", .inputs = {0, 1}}
    };
    fn.outputs = {2};
    const Program program{.functions = {fn}};
    const s::Model model(program);
    const d::Scenario scenario{16, 0, 0.5, 1000, 50, inference::Routing::Independent};
    auto policy = d::builtin_policy();
    policy.kv_pool_util = 1;
    const auto query = std::get<d::TensorStudy>(model.study({}, scenario, policy));
    const auto work = query.prefill();
    assert(work.parameters == 1024 && work.tensor_flops == 16384);
    assert(work.peak_activations == 640);
    auto offer = d::builtin_offer("h100", "bf16", 2);
    offer.usable_bytes = 2048 + 1280 * 7;
    const auto plan = query.assess(offer);
    assert(plan.max_batch == 7 && plan.replicas == 2 && plan.degree == 1);
    assert(plan.mode == d::Mode::Prefill);
    offer.usable_bytes -= 1;
    assert(query.assess(offer).max_batch == 6);
    offer.usable_bytes = 2048;
    assert(!query.assess(offer).fits_vram);
    const auto answer = Engine("h100").fit(program);
    assert(!answer.launch && answer.kind == s::Kind::Tensor);
    assert(answer.recommendation.primary.meets_slo());

    // Integer inputs use fixed storage. The peak moves from the embedding
    // lookup to the ReLU as activation precision increases.
    Function lookup{.symbol = "lookup", .parameters = {"ids"}, .blocks = {{0, 0, "entry"}}};
    lookup.terms = {
        {.id = 0,
         .op = "argument",
         .type = {Shape{"B", "T"}, "int64"},
         .attributes = {{"name", "ids"}}},
        {.id = 1,
         .op = "parameter",
         .type = {Shape{"256", "3"}, "fp32"},
         .attributes = {{"name", "table"}}},
        {.id = 2, .op = "embedding", .inputs = {0, 1}},
        {.id = 3, .op = "relu", .inputs = {2}}
    };
    lookup.outputs = {3};
    const performance::TensorProgram table(link_program(Program{.functions = {lookup}}));
    const auto reads = table.demand({{"B", 2}, {"T", 16}});
    assert(reads.weight_reads == 32 * 3 && reads.parameters == 256 * 3);
    assert(reads.traffic_bytes(.75, 2.) == 32 * (8. + 3 * .75 + 9 * 2));
    assert(reads.peak_bytes(2.) == 32 * (8 + 3 * 2));
    assert(reads.peak_bytes(4.) == 32 * 6 * 4);
    const d::Scenario uncached{16, 0, 0., 1000, 50, inference::Routing::Independent};
    const d::TensorStudy indexed(table, uncached, policy);
    auto packed = d::builtin_offer("h100", "w4a16", 1);
    packed.usable_bytes = 256 * 3 * packed.precision.weight_bytes + 32 * (8 + 3 * 2);
    assert(indexed.assess(packed).max_batch == 2);
    packed.usable_bytes -= 1;
    assert(indexed.assess(packed).max_batch == 1);

    // Recomputing a full attention context crosses dispatch, memory, then
    // compute limits. Check the optimized interval sum against actual steps
    // on either side of the boundaries for both even and odd lengths.
    Function attention{
        .symbol = "sdpa",
        .parameters = {"q", "k", "v"},
        .blocks = {{0, 0, "entry"}}
    };
    const Shape full{"B", "4", "S", "8"};
    attention.terms = {
        {.id = 0, .op = "argument", .type = {full}, .attributes = {{"name", "q"}}},
        {.id = 1, .op = "argument", .type = {full}, .attributes = {{"name", "k"}}},
        {.id = 2, .op = "argument", .type = {full}, .attributes = {{"name", "v"}}},
        {.id = 3, .op = "scaled_dot_product_attention", .inputs = {0, 1, 2}}
    };
    attention.outputs = {3};
    const performance::TensorProgram graph(link_program(Program{.functions = {attention}}));
    assert(graph.growth("S") == performance::TensorProgram::Growth::Quadratic);
    offer.devices = 1;
    offer.machine = {128.e6, 500.e6, 25.6e6, 60.e-6};
    for (const d::Count tokens : {1, 2, 3, 7, 9, 10, 14, 33, 64, 129, 8192}) {
        const d::Scenario request{1, tokens, 0, 1000, 1.e9, inference::Routing::Independent};
        const d::TensorStudy trajectory(graph, request, policy);
        offer.usable_bytes = 256. * (tokens + 1);
        const auto result = trajectory.assess(offer);
        assert(result.max_batch == 1 && result.colocated);
        double total_us = 0.;
        for (double context = 2.; context <= tokens + 1; ++context)
            total_us += std::max({60., context * 10., context * context});
        const double expected = total_us / tokens / 1000.;
        assert(std::abs(result.colocated->latency.pure_tpot_ms / expected - 1.) < 1e-12);
        const double rate = result.colocated->output.tokens_per_second;
        assert(std::abs(rate * (total_us + 60.) / (tokens * 1e6) - 1.) < 1e-12);
    }
}
