#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::semantics;

Term
arg(Id id, std::string name) {
    return {.id = id, .op = "argument", .attributes = {{"name", name}}};
}

Term
child(Id id, Id input, const std::string& field) {
    return {
        .id = id,
        .op = "call_module",
        .inputs = {input},
        .effect = Effect::Opaque,
        .location = {1, 100, 150},
        .attributes = {{"member", field}},
        .target = "layers.Chain.forward",
        .receiver = "self." + field
    };
}

Program
project() {
    Model base{.symbol = "layers.Chain"};
    base.members.push_back(
        {.name = "u",
         .kind = "parameter",
         .type = {Shape{"k", "n"}},
         .attributes = {{"default.k", "1"}, {"default.n", "2"}}}
    );
    Model model{.symbol = "app.Model"};
    model.members.push_back(
        {.name = "chain",
         .kind = "module",
         .target = base.symbol,
         .attributes = {{"arg.0", "16"}, {"kw.n", "4 * 64"}}}
    );
    const Model subclass{
        .symbol = "app.Derived",
        .bases = {model.symbol},
        .mro = {"app.Derived", model.symbol}
    };
    const Function init{
        .symbol = "layers.Chain.__init__",
        .owner = base.symbol,
        .parameters = {"self", "k", "n"}
    };
    const Function compute{
        .symbol = "layers.Chain.forward",
        .owner = base.symbol,
        .location = {0, 180, 215},
        .parameters = {"self", "x"},
        .terms =
            {arg(0, "self"),
             arg(1, "x"),
             {.id = 2, .op = "parameter", .inputs = {0}, .attributes = {{"name", "u"}}},
             {.id = 3, .op = "matmul", .inputs = {1, 2}}},
        .outputs = {3}
    };
    const Function run{
        .symbol = "app.Model.forward",
        .owner = model.symbol,
        .parameters = {"self", "small", "large"},
        .terms =
            {arg(0, "self"),
             arg(1, "small"),
             arg(2, "large"),
             child(3, 1, "chain"),
             child(4, 2, "chain"),
             child(5, 1, "chain")},
        .outputs = {4}
    };
    return {{base, model, subclass}, {init, compute, run}, {{"revision", "test"}}};
}

void
check_calls(const Program& program) {
    const LinkRequest request{
        "Derived",
        {{"0", {Shape{"8", "16"}}}, {"large", {Shape{"256", "16"}}}}
    };
    const Linkage graph = link_program(program, request);
    assert(graph.program.attributes == program.attributes);
    assert(graph.functions.size() == 2 && graph.calls.size() == 3 && graph.roots.size() == 1);
    const auto& root = graph.functions.back();
    assert(root.symbol == "app.Model.forward");
    assert(graph.functions.front().inputs.at("x").shape == Shape({"x_axis0", "16"}));
    assert(root.facts.at(3).type.shape == Shape({"8", "256"}));
    assert(root.facts.at(4).type.shape == Shape({"256", "256"}));
    assert(root.facts.at(5).type.shape == root.facts.at(3).type.shape);
    const auto site = [&](Id id) -> const CallEdge& {
        return *std::ranges::find(graph.calls, id, &CallEdge::site);
    };
    assert(site(3).target == site(4).target && site(3).target == site(5).target);
    assert(site(3).inputs.at("x").shape == Shape({"8", "16"}));
    assert(site(4).inputs.at("x").shape == Shape({"256", "16"}));
    assert(site(4).location == SourceSpan({1, 100, 150}));
    assert(site(4).original_target == "layers.Chain.forward" && site(4).receiver == "self.chain");
    assert(graph.program.functions.front().location == SourceSpan({0, 180, 215}));
    assert(!program.functions.back().terms.back().type.shape);
}

void
check_composition() {
    const Function map{.symbol = "a", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function next{.symbol = "b", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function root{
        .symbol = "main",
        .parameters = {"value"},
        .terms =
            {arg(0, "value"),
             {.id = 1, .op = "call", .inputs = {0}, .target = "a"},
             {.id = 2,
              .op = "call",
              .inputs = {1},
              .attributes = {{"keywords", "x"}},
              .target = "b"}},
        .outputs = {2}
    };
    const auto linked =
        link_program({{}, {map, next, root}}, {"main", {{"value", {Shape{"B", "16"}}}}});
    assert(linked.functions.back().facts.at(2).type.shape == Shape({"B", "16"}));
    assert(linked.calls.back().inputs.at("x").shape == Shape({"B", "16"}));
}

void
check_indirect_selection() {
    // Both results arrive after the initial descending walk. Their list
    // remains untyped, but cat reads through it to both changed shapes.
    const Function doubled{
        .symbol = "twice",
        .parameters = {"x"},
        .terms = {arg(4, "x"), {.id = 7, .op = "add", .inputs = {4, 4}}},
        .outputs = {7}
    };
    const Function
        finish{.symbol = "finish", .parameters = {"x"}, .terms = {arg(3, "x")}, .outputs = {3}};
    const Function root{
        .symbol = "main",
        .parameters = {"small", "large"},
        .terms =
            {arg(12, "small"),
             arg(19, "large"),
             {.id = 24, .op = "call", .inputs = {12}, .target = "twice"},
             {.id = 28, .op = "call", .inputs = {19}, .target = "twice"},
             {.id = 31, .op = "list", .inputs = {24, 28}},
             {.id = 40, .op = "cat", .inputs = {31}},
             {.id = 56, .op = "call", .inputs = {40}, .target = "finish"}},
        .outputs = {56}
    };
    const auto linked = link_program(
        {{}, {doubled, finish, root}},
        {"main", {{"small", {Shape{"3", "16"}}}, {"large", {Shape{"5", "16"}}}}}
    );
    assert(linked.functions.size() == 3);
    assert(linked.functions.front().inputs.at("x").shape == Shape({"x_axis0", "16"}));
    assert(linked.calls.back().inputs.at("x").shape == Shape({"8", "16"}));
    assert(linked.functions.back().facts.at(56).type.shape == Shape({"8", "16"}));
}

void
check_inherited_entry() {
    Program program;
    program.models = {
        {.symbol = "a.Base"},
        {.symbol = "derived.Child",
         .members =
             {{.name = "projection",
               .kind = "module",
               .target = "torch.nn.Linear",
               .attributes = {{"in_features", "16"}, {"out_features", "512"}}}},
         .mro = {"derived.Child", "a.Base"}}
    };
    program.functions = {
        {.symbol = "a.Base.forward",
         .owner = "a.Base",
         .parameters = {"self", "x"},
         .terms =
             {arg(0, "self"),
              arg(1, "x"),
              {.id = 2,
               .op = "call_method",
               .inputs = {1},
               .attributes = {{"member", "projection"}},
               .receiver = "self"}},
         .outputs = {2}}
    };
    const auto linked = link_program(program, {"Child.forward", {{"x", {Shape{"B", "16"}}}}});
    assert(linked.roots.front() == "a.Base.forward");
    assert(linked.functions.front().facts.at(2).type.shape == Shape({"B", "512"}));
}

void
check_cycles() {
    const Function a{
        .symbol = "a",
        .terms = {{.id = 0, .op = "call", .target = "b"}},
        .outputs = {0}
    };
    const Function b{
        .symbol = "b",
        .terms = {{.id = 0, .op = "call", .target = "a"}},
        .outputs = {0}
    };
    const Linkage graph = link_program({{}, {a, b}});
    assert(graph.functions.size() == 2 && graph.calls.size() == 2);
    assert(graph.calls.back().recursive && graph.calls.back().target == "a");
    assert(!graph.functions.front().facts.at(0).type.shape);
}

void
check_workload() {
    Program program = project();
    auto& caller = program.functions.back();
    caller.terms = {arg(0, "self"), arg(1, "x"), child(2, 1, "first"), child(3, 2, "second")};
    caller.parameters = {"self", "x"};
    caller.outputs = {3};
    program.models[1].members = {
        {.name = "first",
         .kind = "module",
         .target = "layers.Chain",
         .attributes = {{"arg.0", "in_features"}, {"arg.1", "hidden"}}},
        {.name = "second",
         .kind = "module",
         .target = "layers.Chain",
         .attributes = {{"arg.0", "hidden"}, {"arg.1", "out_features"}}}
    };
    const LinkRequest request{
        .entry = "Model",
        .inputs = {{"x", {Shape{"B", "in_features"}, "torch.float32"}}},
        .bindings = {{"B", "16"}, {"in_features", "12"}, {"hidden", "4"}, {"out_features", "2"}}
    };
    const auto linked = link_program(program, request);
    assert(linked.functions.size() == 2 && linked.calls.size() == 2);
    // Both calls share a body. The second site's shape depends on
    // evaluating the first site with its own constructor arguments.
    assert(linked.calls[0].members.at("u").shape == Shape({"12", "4"}));
    assert(linked.calls[1].members.at("u").shape == Shape({"4", "2"}));
    assert(linked.calls[1].inputs.at("x").shape == Shape({"16", "4"}));
    assert(linked.functions.front().inputs.at("x").shape == Shape({"16", "x_axis1"}));
    assert(
        linked.functions.front().members.at("u").shape == Shape({"state.u_axis0", "state.u_axis1"})
    );
    assert(linked.functions.back().facts.at(3).type.shape == Shape({"16", "2"}));
    assert(linked.functions.back().facts.at(3).type.dtype == "fp32");
    const CallEdge& edge = linked.calls.back();
    const auto standalone =
        link_program(program, {edge.target, edge.inputs, edge.members, edge.bindings});
    assert(standalone.functions.front().facts.at(3).type.shape == Shape({"16", "2"}));
    const auto local = edge_types(linked.functions.front(), edge);
    for (const auto& [id, row] : standalone.functions.front().facts)
        assert(local.at(id) == row.type);
    auto updated = request;
    updated.members = {{"second.u", {Shape{"hidden", "3"}}}};
    const auto alternate = link_program(program, updated);
    assert(alternate.calls[0].members.at("u").shape == Shape({"12", "4"}));
    assert(alternate.functions.back().facts.at(3).type.shape == Shape({"16", "3"}));
    assert(program.models.front().members.front().type.shape == Shape({"k", "n"}));
    assert(!program.functions.back().terms.back().type.shape);
}

void
check_sequential_slots() {
    Program program = project();
    auto& caller = program.functions.back();
    caller.parameters = {"self", "x"};
    caller.terms = {arg(0, "self"), arg(1, "x"), child(2, 1, "block")};
    caller.terms.back().target = "torch.nn.Sequential.forward";
    caller.outputs = {2};
    program.models[1].members = {
        {.name = "block",
         .kind = "module",
         .target = "torch.nn.Sequential",
         .attributes = {{"length", "2"}}},
        {.name = "block[0]",
         .kind = "module",
         .target = "torch.nn.Linear",
         .attributes = {{"in_features", "32"}, {"out_features", "16"}}},
        {.name = "block[1]",
         .kind = "module",
         .target = "torch.nn.Linear",
         .attributes = {{"in_features", "16"}, {"out_features", "8"}}}
    };
    const auto linked = link_program(program, {"Model", {{"x", {Shape{"B", "32"}}}}});
    const auto& summary = linked.functions.back();
    const auto& steps = summary.slots.at(2);
    assert(steps.size() == 2);
    assert(steps[0].type.shape == Shape({"B", "16"}));
    assert(steps[1].type.shape == Shape({"B", "8"}));
    assert(summary.facts.at(2).type == steps.back().type);

    const ValueType partial{std::nullopt, "fp16", "cuda:2"};
    const auto unranked = link_program(program, {"Model", {{"x", partial}}});
    const auto& body = unranked.program.functions.back();
    assert(body.sequence_types.at(2) == std::vector<ValueType>({partial, partial}));
    assert(unranked.functions.back().slots.at(2).empty());
    assert(unranked.functions.back().facts.at(2).type == partial);
}

void
check_container_axes() {
    const std::string path = R"(blocks[*].heads["a]\"b"][2].weight)";
    const std::string axis = "state." + path + "_axis0";
    const FunctionFacts shared{
        .facts = {{1, {.type = {Shape{axis, "2*" + axis, "broadcast(1, " + axis + ")"}}}}},
        .members = {{path, {Shape{axis, "4"}}}}
    };
    const CallEdge first{.members = {{path, {Shape{"7", "4"}}}}};
    const CallEdge second{.members = {{path, {Shape{"12", "4"}}}}};
    assert(edge_types(shared, first).at(1).shape == Shape({"7", "14", "7"}));
    assert(edge_types(shared, second).at(1).shape == Shape({"12", "24", "12"}));
    const Attributes hints{{"state.ffn", "prefix"}, {"width", "4"}, {"state.ffn[2].width", "7"}};
    assert(workload::substitute("width*state.ffn[2].width", hints) == "28");
    assert(workload::substitute("state.ffn[3].width", hints) == "state.ffn[3].width");
    assert(workload::substitute("'width'", hints) == "'width'");
}

void
check_state_names() {
    const auto program = project();
    for (const std::string key : {"u", "self.u", "Chain.u", "layers.Chain.u"}) {
        const auto linked = link_program(
            program,
            {"Chain", {{"x", {Shape{"2", "8"}}}}, {{key, {Shape{"8", "width"}}}}, {{"width", "16"}}}
        );
        assert(linked.functions.front().facts.at(3).type.shape == Shape({"2", "16"}));
        assert(linked.program.models.front().members.front().type.shape == Shape({"8", "16"}));
    }
}

void
check_host_demand() {
    Program program;
    program.functions.push_back(
        {.symbol = "math.rounded",
         .parameters = {"x", "block"},
         .terms =
             {arg(0, "x"),
              arg(1, "block"),
              {.id = 2, .op = "div", .inputs = {0, 1}},
              {.id = 3, .op = "call", .inputs = {2}, .target = "numpy.ceil"},
              {.id = 4, .op = "mul", .inputs = {3, 1}},
              {.id = 5, .op = "call", .inputs = {4}, .target = "builtins.int"}},
         .outputs = {5}}
    );
    const Linkage host = link_program(program);
    const auto& arithmetic = host.program.functions.front().terms;
    assert(host_only(arithmetic.at(2)) && host_only(arithmetic.at(4)));
    assert(is_tensor_operand(arithmetic.at(2)));
    assert(value_kind(arithmetic.at(5)) == ValueKind::Scalar);

    // A scalar tensor or an independent tensor return still needs the
    // ordinary computation. Demand does not alter the original image.
    const Linkage ranked = link_program(program, {"math.rounded", {{"x", {Shape{}}}}});
    assert(!host_only(ranked.program.functions.front().terms.at(2)));
    program.functions.front().outputs.push_back(2);
    const Linkage shared = link_program(program);
    assert(!host_only(shared.program.functions.front().terms.at(2)));
    assert(!host_only(program.functions.front().terms.at(2)));
}

void
check_shapeless_propagation() {
    // Wall 3 Regression 5: shape-less dtype/device/layout must propagate through
    // multi-hop helper chains c(b(a(x))) without stopping early.
    const Function a{.symbol = "a", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function b{.symbol = "b", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function c{.symbol = "c", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function root{
        .symbol = "main",
        .parameters = {"x"},
        .terms =
            {arg(0, "x"),
             {.id = 1, .op = "call", .inputs = {0}, .target = "a"},
             {.id = 2, .op = "call", .inputs = {1}, .target = "b"},
             {.id = 3, .op = "call", .inputs = {2}, .target = "c"}},
        .outputs = {3}
    };
    const ValueType input{std::nullopt, "fp16", "cuda:2", "contiguous"};
    const auto linked = link_program({{}, {a, b, c, root}}, {"main", {{"x", input}}});
    const auto& out_type = linked.functions.back().facts.at(3).type;
    assert(!out_type.shape);
    assert(out_type.dtype == "fp16");
    assert(out_type.device == "cuda:2");
    assert(out_type.layout == "contiguous");
}

void
check_no_conflict_resurrection() {
    // Wall 3 Regression 6: conflicting callers (fp16@cuda:2, bf16@cuda:0, fp32@cpu)
    // and delayed helper return (wrap(x) vs y) MUST NEVER resurrect fp32@cpu.
    const Function wrap{
        .symbol = "wrap", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}
    };
    const Function helper{
        .symbol = "helper", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}
    };
    // Case A: 3 direct callers with shape=nullopt (previously resurrected fp32@cpu!).
    {
        const Function root{
            .symbol = "main",
            .parameters = {"a", "b", "c"},
            .terms =
                {arg(0, "a"),
                 arg(1, "b"),
                 arg(2, "c"),
                 {.id = 3, .op = "call", .inputs = {0}, .target = "helper"},
                 {.id = 4, .op = "call", .inputs = {1}, .target = "helper"},
                 {.id = 5, .op = "call", .inputs = {2}, .target = "helper"}},
            .outputs = {5}
        };
        const auto linked = link_program(
            {{}, {helper, root}},
            {"main",
             {{"a", {std::nullopt, "fp16", "cuda:2"}},
              {"b", {std::nullopt, "bf16", "cuda:0"}},
              {"c", {std::nullopt, "fp32", "cpu"}}}}
        );
        const auto& formal = linked.functions.front().inputs.at("x");
        assert(formal.dtype.empty() && formal.device.empty());
    }
    // Case B: delayed wrap(fp16@cuda:2) + direct fp32@cpu.
    {
        const Function root{
            .symbol = "main",
            .parameters = {"a", "b"},
            .terms =
                {arg(0, "a"),
                 arg(1, "b"),
                 {.id = 2, .op = "call", .inputs = {0}, .target = "wrap"},
                 {.id = 3, .op = "call", .inputs = {2}, .target = "helper"},
                 {.id = 4, .op = "call", .inputs = {1}, .target = "helper"}},
            .outputs = {3}
        };
        const auto linked = link_program(
            {{}, {wrap, helper, root}},
            {"main",
             {{"a", {std::nullopt, "fp16", "cuda:2"}}, {"b", {std::nullopt, "fp32", "cpu"}}}}
        );
        const auto it = std::ranges::find(linked.functions, "helper", &FunctionFacts::symbol);
        assert(it != linked.functions.end());
        assert(it->inputs.at("x").dtype.empty());
        assert(it->inputs.at("x").device.empty());
    }
    // Case C: same backend different ordinals cuda:2 + cuda:0 -> "cuda".
    {
        const Function root{
            .symbol = "main",
            .parameters = {"a", "b"},
            .terms =
                {arg(0, "a"),
                 arg(1, "b"),
                 {.id = 2, .op = "call", .inputs = {0}, .target = "helper"},
                 {.id = 3, .op = "call", .inputs = {1}, .target = "helper"}},
            .outputs = {2}
        };
        const auto linked = link_program(
            {{}, {helper, root}},
            {"main",
             {{"a", {std::nullopt, "fp16", "cuda:2"}}, {"b", {std::nullopt, "fp16", "cuda:0"}}}}
        );
        const auto& formal = linked.functions.front().inputs.at("x");
        assert(formal.dtype == "fp16" && formal.device == "cuda");
    }
}

void
check_permutation_invariance() {
    // Wall 3 Regression 7: Exhaustive 4! = 24 call-order permutations must produce
    // bitwise identical joined formal types across shape, dtype, device, and layout.
    const Function helper{
        .symbol = "helper", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}
    };
    const std::array<std::pair<std::string, ValueType>, 4> args{{
        {"p0", {Shape{"4", "8"}, "fp16", "cuda:2", "contiguous"}},
        {"p1", {Shape{"16", "8"}, "fp16", "cuda:0", "strided"}},
        {"p2", {Shape{"4", "8"}, "bf16", "cpu", "channels_last"}},
        {"p3", {std::nullopt, "fp32", "cuda:2", ""}},
    }};
    std::array<std::size_t, 4> perm{0, 1, 2, 3};
    std::optional<ValueType> baseline;
    do {
        Function root{.symbol = "main", .parameters = {"p0", "p1", "p2", "p3"}};
        for (std::size_t k = 0; k < 4; ++k)
            root.terms.push_back(arg(static_cast<Id>(k), args[k].first));
        for (std::size_t k = 0; k < 4; ++k)
            root.terms.push_back(
                {.id = static_cast<Id>(4 + k),
                 .op = "call",
                 .inputs = {static_cast<Id>(perm[k])},
                 .target = "helper"}
            );
        root.outputs = {7};
        InputTypes bindings;
        for (const auto& [name, vt] : args)
            bindings.emplace(name, vt);
        const auto linked = link_program({{}, {helper, root}}, {"main", bindings});
        const auto& joined = linked.functions.front().inputs.at("x");
        if (!baseline)
            baseline = joined;
        else
            assert(joined == *baseline);
        assert(!joined.shape && joined.dtype.empty() && joined.device.empty()
               && joined.layout == "strided");
    } while (std::next_permutation(perm.begin(), perm.end()));

    // Also verify 3! = 6 permutations for same-rank mixed-axis + same-backend + view layout.
    const std::array<std::pair<std::string, ValueType>, 3> ranked{{
        {"q0", {Shape{"4", "16"}, "fp16", "cuda:0", "contiguous"}},
        {"q1", {Shape{"12", "16"}, "fp16", "cuda:2", "channels_last"}},
        {"q2", {Shape{"4", "16"}, "fp16", "cuda:0", ""}},
    }};
    std::array<std::size_t, 3> p3{0, 1, 2};
    std::optional<ValueType> base3;
    do {
        Function root{.symbol = "main", .parameters = {"q0", "q1", "q2"}};
        for (std::size_t k = 0; k < 3; ++k)
            root.terms.push_back(arg(static_cast<Id>(k), ranked[k].first));
        for (std::size_t k = 0; k < 3; ++k)
            root.terms.push_back(
                {.id = static_cast<Id>(3 + k),
                 .op = "call",
                 .inputs = {static_cast<Id>(p3[k])},
                 .target = "helper"}
            );
        root.outputs = {5};
        InputTypes bindings;
        for (const auto& [name, vt] : ranked)
            bindings.emplace(name, vt);
        const auto linked = link_program({{}, {helper, root}}, {"main", bindings});
        const auto& joined = linked.functions.front().inputs.at("x");
        if (!base3)
            base3 = joined;
        else
            assert(joined == *base3);
        assert(joined.shape == Shape({"x_axis0", "16"}));
        assert(joined.dtype == "fp16" && joined.device == "cuda" && joined.layout == "strided");
    } while (std::next_permutation(p3.begin(), p3.end()));
}

void
check_astra_linker_soundness_regressions() {
    // L1: Recursive call with transposed shape MUST widen shared summary.inputs.
    {
        const Function f{
            .symbol = "f",
            .parameters = {"x"},
            .terms =
                {arg(0, "x"),
                 {.id = 1, .op = "transpose", .inputs = {0}, .attributes = {{"dim0", "0"}, {"dim1", "1"}}},
                 {.id = 2, .op = "call", .inputs = {1}, .target = "f"}},
            .outputs = {0}
        };
        const auto linked = link_program({{}, {f}}, {"f", {{"x", {Shape{"2", "3"}, "fp32", "cpu"}}}});
        const auto& formal = linked.functions.front().inputs.at("x");
        assert(formal.shape && formal.shape->size() == 2);
        assert((*formal.shape)[0] != "2" && (*formal.shape)[1] != "3");
    }

    // L2: Joining sparse_coo with strided or channels_last MUST widen to "unknown" (Top),
    // NEVER asserting "strided", while preserving "" join "strided" == "strided".
    {
        const Function helper{
            .symbol = "helper", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}
        };
        for (const std::string dense_layout : {"strided", "channels_last", "contiguous"}) {
            for (const bool flip : {false, true}) {
                const Function root{
                    .symbol = "main",
                    .parameters = {"a", "b"},
                    .terms =
                        {arg(0, "a"),
                         arg(1, "b"),
                         {.id = 2, .op = "call", .inputs = {flip ? 1 : 0}, .target = "helper"},
                         {.id = 3, .op = "call", .inputs = {flip ? 0 : 1}, .target = "helper"}},
                    .outputs = {2}
                };
                const auto linked = link_program(
                    {{}, {helper, root}},
                    {"main",
                     {{"a", {std::nullopt, "fp32", "cpu", "sparse_coo"}},
                      {"b", {std::nullopt, "fp32", "cpu", dense_layout}}}}
                );
                const auto& formal = linked.functions.front().inputs.at("x");
                assert(formal.layout == "unknown");
            }
        }
    }

    // L3: Generated formal axis name for x MUST NOT capture caller's user symbol `x_axis0` on y.
    {
        const Function helper{
            .symbol = "helper",
            .parameters = {"x", "y"},
            .terms = {arg(0, "x"), arg(1, "y")},
            .outputs = {1}
        };
        const Function root{
            .symbol = "main",
            .parameters = {"x1", "x2", "y"},
            .terms =
                {arg(0, "x1"),
                 arg(1, "x2"),
                 arg(2, "y"),
                 {.id = 3, .op = "call", .inputs = {0, 2}, .target = "helper"},
                 {.id = 4, .op = "call", .inputs = {1, 2}, .target = "helper"}},
            .outputs = {3}
        };
        const auto linked = link_program(
            {{}, {helper, root}},
            {"main",
             {{"x1", {Shape{"2"}}}, {"x2", {Shape{"3"}}}, {"y", {Shape{"x_axis0"}}}}}
        );
        const auto& h_summary = linked.functions.front();
        assert(h_summary.inputs.at("x").shape && (*h_summary.inputs.at("x").shape)[0] != "x_axis0");
        assert(h_summary.inputs.at("y").shape == Shape({"x_axis0"}));
        const auto& first_edge = linked.calls.front();
        const auto localized = edge_types(h_summary, first_edge);
        assert(localized.at(0).shape == Shape({"2"}));
        assert(localized.at(1).shape == Shape({"x_axis0"}));
    }
}

} // namespace

int
main() {
    Program program = project();
    check_calls(program);
    check_composition();
    check_indirect_selection();
    check_inherited_entry();
    check_workload();
    check_state_names();
    check_host_demand();
    check_sequential_slots();
    check_container_axes();
    check_shapeless_propagation();
    check_no_conflict_resurrection();
    check_permutation_invariance();
    check_astra_linker_soundness_regressions();
    auto& calls = program.functions.back().terms;
    std::swap(calls[3], calls[4]);
    check_calls(program);
    check_cycles();
    program.models.push_back({.symbol = "other.Model"});
    for (const LinkRequest& request :
         std::vector<LinkRequest>{{"Model"}, {"Missing"}, {"Derived", {{"bad", {}}}}}) {
        try {
            (void)link_program(program, request);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}
