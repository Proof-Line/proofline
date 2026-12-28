#include <proofline/application/semantic_cost.hpp>
#include <proofline/formula.hpp>

#include <array>
#include <cassert>
#include <cmath>

using namespace proofline;

namespace {
namespace c = application::semantic_cost;
namespace d = planning::deployment;

double
metric(const performance::StudyResult& result, std::string_view name, std::size_t row = 0) {
    return result.points().rows.at(row).frame.at(result.layout().slot(name).value());
}

void
decoder(const application::serving::Target& target) {
    const auto shape = d::builtin_model("llama3-8b");
    const auto ir = planning::decoder_program({shape, "portable"});
    const application::serving::Model model(ir);
    const c::Projection projection(model, {2, 256, 512, 1024});
    const auto result = performance::ResourceStudy(projection.program(target, "w4a16")).solve();
    const auto offer = model.offer(target.constraints, d::builtin_encoding("w4a16"), 1, 2.4, 0.);
    const inference::Plan plan{
        shape.architecture(),
        offer.machine,
        offer.precision,
        d::builtin_costs(shape),
        {1024, 512, 768, 0, d::builtin_scenario().routing}
    };
    const auto estimate = plan.evaluate(2);
    assert(
        std::abs(metric(result, "latency_s") / (estimate.prefill_time + estimate.decode_time) - 1.)
        < 1e-12
    );
    assert(
        metric(result, "ir_peak_bytes")
        == estimate.weights_bytes + estimate.kv_retained + estimate.state_bytes
    );
    assert(metric(result, "ir_traffic_bytes") == estimate.prefill_bytes + estimate.decode_bytes);
}

void
transfer(const application::serving::Target& target) {
    using namespace semantics;
    Function fn{.symbol = "linear", .parameters = {"x"}, .blocks = {{0, 0, "entry"}}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "T", "32"}}, .attributes = {{"name", "x"}}},
        {.id = 1, .op = "parameter", .type = {Shape{"32", "16"}}, .attributes = {{"name", "w"}}},
        {.id = 2, .op = "matmul", .inputs = {0, 1}},
        {.id = 3, .op = "relu", .inputs = {2}}
    };
    fn.outputs = {3};
    const application::semantic_graph::Program graph(Program{.functions = {fn}});
    const c::Projection projection(graph, {2, 8});
    performance::ResourceProgram program;
    const std::array offers{c::Offer{target, "first", "bf16"}, c::Offer{target, "second", "w4a16"}};
    program.objectives = {{"latency_s", performance::Goal::Minimize}};
    program.inputs.emplace_back("size", program::Axis{0., 1024.});
    program.resources.push_back({"out", expression::Formula(1024.).compile()});
    program.stages.push_back({"send", {}, {{"out", expression::input("size").compile()}}});
    const auto transfer = performance::ResourceStudy(c::bind(program, offers)).solve();
    assert(metric(transfer, "latency_s", 1) == 1.);
    assert(transfer.scenario(2).device == "second");
    // Bind exactly the same user program and machine grid, now after a
    // semantic invocation. Physical rates are independent of the prefix.
    program.stages.front().after.push_back("ir_done");
    const auto result =
        performance::ResourceStudy(c::bind(std::move(program), offers, &projection)).solve();
    for (std::size_t row = 0; row < 4; ++row) {
        assert(metric(result, "duration_send", row) == metric(transfer, "duration_send", row));
        assert(metric(result, "element_bytes", row) == metric(transfer, "element_bytes", row));
    }
    assert(result.points().feasible == 4);
    assert(metric(result, "ir_flops") == 2 * 8 * 16 * (2 * 32 + 1));
    assert(metric(result, "ir_resident_bytes") == 32 * 16 * 2);
    assert(metric(result, "ir_traffic_bytes") == 2 * (2 * 8 * 32 + 32 * 16 + 3 * 2 * 8 * 16));
    assert(metric(result, "latency_s", 1) == 1. + metric(result, "latency_s"));
    const auto physical = graph.project(.5, 2., {{"B", 2}, {"T", 8}});
    const double traffic = physical.nodes[0].costs.traffic + physical.nodes[1].costs.traffic;
    assert(metric(result, "ir_traffic_bytes", 2) == traffic);
    assert(metric(result, "demand_memory", 2) == traffic);
    assert(metric(result, "ir_resident_bytes", 2) == physical.boundary.parameters);
    assert(metric(result, "latency_s", 3) == 1. + metric(result, "latency_s", 2));
}

void
join_order() {
    using namespace semantics;
    Function fn{.symbol = "fanout", .parameters = {"x"}, .blocks = {{0, 0, "entry"}}};
    fn.terms = {{.id = 0, .op = "argument", .type = {Shape{"16"}}, .attributes = {{"name", "x"}}}};
    for (Id id = 1; id <= 12; ++id) {
        fn.terms.push_back({.id = id, .op = "relu", .inputs = {0}});
        fn.outputs.push_back(id);
    }
    const application::semantic_graph::Program graph(Program{.functions = {fn}});
    const c::Projection projection(graph);
    const auto& stages = projection.fragment().stages;
    const auto& join = stages.back();
    assert(join.after.size() == 12);
    for (std::size_t i = 0; i < join.after.size(); ++i)
        assert(join.after[i] == stages[i].name);
}
} // namespace

int
main() {
    const application::serving::Target target{resources::builtin_constraints("h100"), 1, 2.4};
    decoder(target);
    transfer(target);
    join_order();
}
