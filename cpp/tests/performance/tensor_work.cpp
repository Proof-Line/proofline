#include "proofline/performance/tensor_work.hpp"
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::semantics;
using proofline::performance::TensorProgram;
using proofline::performance::TensorWork;

TensorProgram
projection() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "model.projection";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "T", "K"}}},
        {.id = 1, .op = "parameter", .type = {Shape{"8", "8"}}, .attributes = {{"name", "w"}}},
        {.id = 2, .op = "matmul", .inputs = {0, 1}},
        {.id = 3, .op = "relu", .inputs = {2}},
        {.id = 4, .op = "matmul", .inputs = {3, 1}},
        {.id = 5, .op = "add", .inputs = {4, 4}}
    };
    fn.outputs = {5};
    return TensorProgram(link_program(program));
}

void
complete_projection() {
    const auto schedule = projection();
    assert(schedule.depends_on("B") && !schedule.depends_on("S"));
    assert(schedule.affine_in("T") && !schedule.affine_in("K"));
    for (const double batch : {1., 7., 13.}) {
        const TensorWork point = schedule.evaluate({{"B", batch}, {"T", 3}, {"K", 8}});
        const double n = batch * 3 * 8;
        assert(point.tensor_flops == 4 * n * 8 && point.scalar_flops == 2 * n);
        assert(point.stages == 4 && point.parameters == 64 && point.weight_reads == 128);
        assert(point.activation_traffic == 9 * n && point.peak_activations == 2 * n);
    }
    try {
        (void)schedule.evaluate({{"B", 1}, {"T", 3}, {"K", 7}});
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("model.projection %2"));
    }
}

void
attention() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "attention";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "4", "T", "8"}}},
        {.id = 1, .op = "argument", .type = {Shape{"B", "4", "S", "8"}}},
        {.id = 2, .op = "argument", .type = {Shape{"B", "4", "S", "8"}}},
        {.id = 3, .op = "scaled_dot_product_attention", .inputs = {0, 1, 2}}
    };
    fn.outputs = {3};
    const TensorProgram schedule(link_program(program));
    assert(schedule.depends_on("S") && schedule.affine_in("S"));
    const auto point = schedule.evaluate({{"B", 2}, {"T", 3}, {"S", 7}});
    assert(point.tensor_flops == 5376 && point.scalar_flops == 840);
    assert(point.peak_activations == 1280 && point.activation_traffic == 1280);
    fn.terms[3].attributes["is_causal"] = "True";
    const TensorProgram causal(link_program(program));
    assert(causal.decode_growth() == TensorProgram::Growth::Affine);
    assert(causal.evaluate({{"B", 2}, {"T", 3}, {"S", 7}}).tensor_flops == 1536);
    fn.terms[3].attributes["bottom_right"] = "True";
    const TensorProgram cached(link_program(program));
    assert(cached.decode_growth() == TensorProgram::Growth::Affine);
    assert(cached.evaluate({{"B", 2}, {"T", 3}, {"S", 7}}).tensor_flops == 4608);
    fn.terms[0].type.shape->at(2) = "S";
    assert(TensorProgram(link_program(program)).decode_growth() == TensorProgram::Growth::Quadratic);
    assert(!TensorProgram(link_program(program)).affine_in("S"));
}

void
shared_receiver() {
    Program program;
    program.models = {
        {.symbol = "Model",
         .members = {
             {.name = "proj",
              .kind = "module",
              .target = "torch.nn.Linear",
              .attributes = {{"in_features", "8"}, {"out_features", "8"}, {"bias", "True"}}}
         }}
    };
    auto& fn = program.functions.emplace_back();
    fn.symbol = "Model.forward";
    fn.owner = "Model";
    fn.parameters = {"self", "x"};
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .attributes = {{"name", "self"}}},
        {.id = 1, .op = "argument", .attributes = {{"name", "x"}}},
        {.id = 2,
         .op = "call_module",
         .inputs = {1},
         .attributes = {{"member", "proj"}},
         .target = "torch.nn.Linear.forward",
         .receiver = "self.proj"},
        {.id = 3,
         .op = "call_module",
         .inputs = {2},
         .attributes = {{"member", "proj"}},
         .target = "torch.nn.Linear.forward",
         .receiver = "self.proj"}
    };
    fn.outputs = {3};
    const auto check = [&](double resident) {
        const TensorProgram schedule(link_program(program, {"Model", {{"x", {Shape{"3", "8"}}}}}));
        const auto point = schedule.evaluate();
        assert(point.tensor_flops == 768 && point.scalar_flops == 48);
        assert(point.parameters == resident && point.weight_reads == 144);
        assert(point.activation_traffic == 96 && point.peak_activations == 48);
    };
    check(72);
    auto& members = program.models.front().members;
    members.push_back(members.front());
    members.back().name = "other";
    fn.terms.back().attributes["member"] = "other";
    fn.terms.back().receiver = "self.other";
    check(144);
    members.back().attributes["alias"] = "proj";
    check(72);
    members.back().attributes.erase("alias");
    members.push_back(
        {.name = "other.weight", .kind = "parameter", .attributes = {{"alias", "proj.weight"}}}
    );
    check(80);
}

void
state_roles() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "state";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0,
         .op = "buffer",
         .type = {Shape{"B", "S", "8"}},
         .attributes = {{"name", "history"}}},
        {.id = 1, .op = "buffer", .type = {Shape{"8"}}, .attributes = {{"name", "offset"}}},
        {.id = 2, .op = "add", .inputs = {0, 1}},
        {.id = 3,
         .op = "parameter",
         .type = {Shape{"8", "width"}},
         .attributes = {{"name", "weight"}}},
        {.id = 4, .op = "matmul", .inputs = {2, 3}}
    };
    fn.outputs = {4};
    const TensorProgram schedule(link_program(program));
    assert(!schedule.state_depends_on("B") && !schedule.state_depends_on("S"));
    assert(schedule.state_depends_on("width"));
    const auto point = schedule.evaluate({{"B", 2}, {"S", 3}, {"width", 4}});
    assert(point.buffers == 8 && point.buffer_reads == 8);
    assert(point.parameters == 32 && point.weight_reads == 32);
    assert(point.peak_activations == 96 && point.activation_traffic == 168);
}

void
workload_constraints() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "broadcast";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "T"}}},
        {.id = 1, .op = "argument", .type = {Shape{"4", "T"}}},
        {.id = 2, .op = "add", .inputs = {0, 1}}
    };
    fn.outputs = {2};
    const TensorProgram query(link_program(program));
    assert(query.predicates("B") == std::vector<std::string>{"broadcastable(B, 4)"});
    assert(query.predicates("T").empty());
    assert(query.evaluate({{"B", 1}, {"T", 3}}).scalar_flops == 12);
    assert(query.evaluate({{"B", 4}, {"T", 3}}).scalar_flops == 12);
    try {
        (void)query.evaluate({{"B", 2}, {"T", 3}});
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("broadcastable(B, 4)"));
    }
    fn.terms[0].type.shape = Shape{"T**-1", "T"};
    fn.outputs = {0};
    fn.terms.resize(1);
    try {
        (void)TensorProgram(link_program(program)).evaluate({{"T", 2}});
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("T**-1"));
    }
}

void
indexed_projection() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "last_row";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "T", "8"}}},
        {.id = 1, .op = "slice"},
        {.id = 2, .op = "constant", .attributes = {{"value", "1"}, {"kind", "int"}}},
        {.id = 3, .op = "neg", .inputs = {2}},
        {.id = 4, .op = "tuple", .inputs = {1, 3, 1}},
        {.id = 5, .op = "getitem", .inputs = {0, 4}, .alias = 0, .type = {Shape{"B", "8"}}},
        {.id = 6, .op = "list", .inputs = {5, 5}},
        {.id = 7, .op = "cat", .inputs = {6}, .type = {Shape{"2*B", "8"}}}
    };
    fn.outputs = {7};
    const auto point = TensorProgram(link_program(program)).evaluate({{"B", 2}, {"T", 10}});
    assert(point.stages == 1 && point.activation_traffic == 64);
    assert(point.peak_activations == 192);
}

void
views() {
    Program program;
    auto& fn = program.functions.emplace_back();
    fn.symbol = "views";
    fn.blocks = {{0, 0, "entry"}};
    fn.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"4", "8"}}},
        {.id = 1, .op = "trace_view", .inputs = {0}, .alias = 0, .type = {Shape{"2", "8"}}},
        {.id = 2, .op = "relu", .inputs = {1}},
        {.id = 3, .op = "add", .inputs = {1, 2}}
    };
    fn.outputs = {3};
    const auto point = TensorProgram(link_program(program)).evaluate();
    assert(point.stages == 2 && point.peak_activations == 64 && point.activation_traffic == 80);
    fn.terms[2].op = "unsupported";
    fn.terms[2].type = fn.terms[1].type;
    try {
        (void)TensorProgram(link_program(program));
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("views %2 (unsupported)"));
    }
}
} // namespace

int
main() {
    complete_projection();
    attention();
    shared_receiver();
    state_roles();
    workload_constraints();
    indexed_projection();
    views();
}
