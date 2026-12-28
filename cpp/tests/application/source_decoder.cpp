#include "proofline/application/source_decoder.hpp"

#include <cassert>

namespace {
using namespace proofline::semantics;

Term
parameter(Id id, std::string name, Shape shape) {
    return {.id = id, .op = "parameter", .type = {shape}, .attributes = {{"name", name}}};
}

Term
value(Id id, std::string op, std::vector<Id> inputs, Shape shape) {
    return {.id = id, .op = op, .inputs = inputs, .type = {shape}};
}

Linkage
decoder() {
    const Shape hidden{"B", "T", "32"};
    const Shape heads{"B", "4", "T", "8"};
    const Shape grouped{"B", "2", "T", "8"};
    Function fn{.symbol = "decode", .parameters = {"tokens"}, .blocks = {{0, 0, "entry"}}};
    fn.terms = {
        {.id = 0,
         .op = "argument",
         .type = {Shape{"B", "T"}, "int64"},
         .attributes = {{"name", "tokens"}}},
        parameter(1, "table", {"101", "32"}),
        value(2, "embedding", {0, 1}, hidden),
        parameter(3, "a", {"32", "32"}),
        parameter(4, "b", {"16", "32"}),
        parameter(5, "c", {"16", "32"}),
        value(6, "linear", {2, 3}, hidden),
        value(7, "linear", {2, 4}, {"B", "T", "16"}),
        value(8, "linear", {2, 5}, {"B", "T", "16"}),
        value(9, "reshape", {6}, heads),
        value(10, "reshape", {7}, grouped),
        value(11, "reshape", {8}, grouped),
        {.id = 12,
         .op = "scaled_dot_product_attention",
         .inputs = {9, 10, 11},
         .type = {heads},
         .attributes = {{"is_causal", "True"}, {"enable_gqa", "True"}}},
        value(13, "reshape", {12}, hidden),
        parameter(14, "d", {"32", "32"}),
        value(15, "linear", {13, 14}, hidden),
        parameter(16, "e", {"64", "32"}),
        value(17, "linear", {15, 16}, {"B", "T", "64"}),
        value(18, "gelu", {17}, {"B", "T", "64"}),
        parameter(19, "f", {"32", "64"}),
        value(20, "linear", {18, 19}, hidden),
        value(21, "linear", {20, 1}, {"B", "T", "101"}),
    };
    fn.outputs = {21};
    return {.program = {.functions = {fn}}, .roots = {"decode"}};
}
} // namespace

int
main() {
    using proofline::application::serving::source_decoder;
    auto program = decoder();
    const auto model = source_decoder(program);
    assert(model);
    assert(model->d_model == 32 && model->vocab_size == 101 && model->tie_word_embeddings);
    assert(
        model->n_layers == 1
        && model->n_q_heads == 4
        && model->n_kv_heads == 2
        && model->d_head == 8
    );
    assert(model->d_ff == 64 && model->mlp_matrices == 2 && model->prefill_full_logits);
    auto& terms = program.program.functions.front().terms;
    terms[12].attributes.erase("enable_gqa");
    assert(!source_decoder(program));
    terms[12].attributes["enable_gqa"] = "True";
    terms[12].attributes["is_causal"] = "False";
    assert(!source_decoder(program));
    terms[12].attributes["is_causal"] = "True";
    // Identical shapes alone do not establish an attention output projection.
    terms[15].inputs.front() = 2;
    assert(!source_decoder(program));
}
