#include "proofline/planning/decoder_ir.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/semantics/linkage.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace proofline::planning {
namespace {
using semantics::Attributes;
using semantics::Effect;
using semantics::Function;
using semantics::Id;
using semantics::Program;
using semantics::Term;
using Size = ModelShape::Size;
using Optional = std::optional<Size>;
constexpr std::string_view dialect = "proofline.decoder.v1";

struct Field {
    const char* name;
    std::variant<
        Size ModelShape::*,
        Optional ModelShape::*,
        double ModelShape::*,
        bool ModelShape::*,
        bool DecoderIR::*
    >
        member;
};

struct Operation {
    const char* op;
    Effect effect;
    std::span<const std::size_t> operands;
    std::span<const Field> fields;
};

// One definition of both the producer and consumer. Operand numbers are
// positions, not SSA identities. repeat(seed, body) denotes the fold over
// layers: substitute the previous hidden state for seed in the body and
// select distinct layer parameters/state on each iteration. A dense layer
// uses the identity route. Only the mixer carries sequence state.
using S = ModelShape;
constexpr std::array<std::size_t, 1> ops_embed{0};
constexpr std::array<std::size_t, 1> ops_mixer{1};
constexpr std::array<std::size_t, 1> ops_router{2};
constexpr std::array<std::size_t, 2> ops_ffn{2, 3};
constexpr std::array<std::size_t, 2> ops_repeat{1, 4};
constexpr std::array<std::size_t, 1> ops_logits{5};

constexpr std::array<Field, 8> fields_embed{{
    {"d_model", &S::d_model},
    {"vocab_size", &S::vocab_size},
    {"vision_tokens_per_image", &S::vision_tokens_per_image},
    {"vision_params", &S::vision_params},
    {"vision_flops_per_image", &S::vision_flops_per_image},
    {"ngram_params", &S::ngram_params},
    {"ngram_lookup_rows_per_tok", &S::ngram_lookup_rows_per_tok},
    {"unquantized_embeddings", &DecoderIR::unquantized_embeddings},
}};
constexpr std::array<Field, 18> fields_mixer{{
    {"n_q_heads", &S::n_q_heads},
    {"n_kv_heads", &S::n_kv_heads},
    {"d_head", &S::d_head},
    {"d_head_v", &S::d_head_v},
    {"kv_lora_rank", &S::kv_lora_rank},
    {"q_lora_rank", &S::q_lora_rank},
    {"qk_nope_head_dim", &S::qk_nope_head_dim},
    {"qk_rope_head_dim", &S::qk_rope_head_dim},
    {"mla_rope_default", &S::mla_rope_default},
    {"sliding_window", &S::sliding_window},
    {"sliding_window_pattern", &S::sliding_window_pattern},
    {"num_sliding_layers", &S::num_sliding_layers},
    {"num_full_layers", &S::num_full_layers},
    {"full_attention_interval", &S::full_attention_interval},
    {"ssm_state_size", &S::ssm_state_size},
    {"ssm_heads", &S::ssm_heads},
    {"ssm_inner_size", &S::ssm_inner_size},
    {"sparse_attn_kv_budget", &S::sparse_attn_kv_budget},
}};
constexpr std::array<Field, 5> fields_router{{
    {"n_routed_experts", &S::n_routed_experts},
    {"top_k", &S::top_k},
    {"n_shared_experts", &S::n_shared_experts},
    {"first_k_dense_replace", &S::first_k_dense_replace},
    {"moe_layer_freq", &S::moe_layer_freq},
}};
constexpr std::array<Field, 3> fields_ffn{{
    {"d_ff", &S::d_ff},
    {"mlp_matrices", &S::mlp_matrices},
    {"d_expert", &S::d_expert},
}};
constexpr std::array<Field, 1> fields_repeat{{
    {"n_layers", &S::n_layers},
}};
constexpr std::array<Field, 4> fields_logits{{
    {"tie_word_embeddings", &S::tie_word_embeddings},
    {"prefill_full_logits", &S::prefill_full_logits},
    {"mtp_params", &S::mtp_params},
    {"unquantized_lm_head", &DecoderIR::unquantized_lm_head},
}};

constexpr Operation graph[] = {
    {"argument", Effect::Pure, {}, {}},
    {"decoder.embedding", Effect::Pure, ops_embed, fields_embed},
    {"decoder.mixer", Effect::State, ops_mixer, fields_mixer},
    {"decoder.router", Effect::Pure, ops_router, fields_router},
    {"decoder.ffn", Effect::Pure, ops_ffn, fields_ffn},
    {"decoder.repeat", Effect::Pure, ops_repeat, fields_repeat},
    {"decoder.logits", Effect::Pure, ops_logits, fields_logits},
};

template <typename Model, typename Member>
auto&
slot(Model& model, Member member) {
    if constexpr (std::is_same_v<Member, bool DecoderIR::*>)
        return model.*member;
    else
        return model.shape.*member;
}

template <typename T>
void
put(Attributes& attributes, const char* key, T value) {
    if constexpr (std::is_same_v<T, Optional>) {
        if (value)
            put(attributes, key, *value);
    } else if constexpr (std::is_same_v<T, bool>) {
        attributes.emplace(key, value ? "true" : "false");
    } else {
        char buffer[64];
        const auto [end, error] = std::to_chars(std::begin(buffer), std::end(buffer), value);
        if (error != std::errc{})
            throw std::invalid_argument(std::string("Cannot encode decoder field ") + key);
        attributes.emplace(key, std::string(buffer, end));
    }
}

template <typename T>
void
get(const Term& term, const char* key, T& out) {
    const auto it = term.attributes.find(key);
    if (it == term.attributes.end()) {
        if constexpr (std::is_same_v<T, Optional>)
            return;
        throw std::invalid_argument(term.op + ": missing " + key);
    }
    const std::string& text = it->second;
    if constexpr (std::is_same_v<T, bool>) {
        if (text == "true" || text == "false" || text == "1" || text == "0") {
            out = text == "true" || text == "1";
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (const auto value = decimal::parse(text);
            value && std::isfinite(*value) && *value >= 0) {
            out = *value;
            return;
        }
    } else {
        Size value{};
        const char* end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        if (result.ec == std::errc{} && result.ptr == end && value >= 0) {
            out = value;
            return;
        }
    }
    throw std::invalid_argument(term.op + ": invalid " + key + " = " + text);
}

bool
candidate(const Function& fn) {
    return fn.attributes.contains("decoder.dialect")
           || std::ranges::any_of(fn.terms, [](const Term& t) {
                  return t.op.starts_with("decoder.");
              });
}

DecoderIR
decode(const Function& fn) {
    const auto metadata = [&](const char* key) -> const std::string& {
        const auto it = fn.attributes.find(key);
        if (it == fn.attributes.end())
            throw std::invalid_argument(fn.symbol + ": missing decoder attribute " + key);
        return it->second;
    };
    if (metadata("decoder.dialect") != dialect)
        throw std::invalid_argument(
            fn.symbol + ": unsupported decoder dialect " + metadata("decoder.dialect")
        );
    if (fn.terms.size() != std::size(graph)
        || fn.parameters.size() != 1
        || fn.blocks.size() != 1
        || fn.outputs.size() != 1
        || fn.outputs.front() != fn.terms.back().id)
        throw std::invalid_argument(fn.symbol + ": expected one decoder body returning logits");
    DecoderIR result{{}, metadata("name"), metadata("reference"), metadata("base_dtype")};
    if (const auto it = fn.attributes.find("non_expert_dtype"); it != fn.attributes.end())
        result.non_expert_dtype = it->second;
    for (std::size_t i = 0; i < std::size(graph); ++i) {
        const auto& [op, effect, operands, fields] = graph[i];
        const Term& t = fn.terms[i];
        if (t.op != op
            || t.effect != effect
            || t.block != 0
            || t.alias
            || !t.writes.empty()
            || !t.dependencies.empty()
            || !std::ranges::equal(t.inputs, operands, {}, {}, [&](std::size_t j) {
                   return fn.terms[j].id;
               }))
            throw std::invalid_argument(
                fn.symbol + ": expected decoder operation and operands for " + op
            );
        if (i == 0
            && (!t.attributes.contains("name") || t.attributes.at("name") != fn.parameters.front()))
            throw std::invalid_argument(fn.symbol + ": unbound decoder input");
        for (std::size_t j = 0; j < i; ++j)
            if (t.id == fn.terms[j].id)
                throw std::invalid_argument(fn.symbol + ": duplicate decoder value");
        for (const Field& field : fields)
            std::visit(
                [&](auto member) { get(t, field.name, slot(result, member)); },
                field.member
            );
        if (i == 1 && t.attributes.contains("resident_aux_params"))
            get(t, "resident_aux_params", result.shape.resident_aux_params);
    }
    const ModelShape& s = result.shape;
    if (s.top_k > s.n_routed_experts)
        throw std::invalid_argument("decoder.router: top_k exceeds n_routed_experts");
    if (!s.n_layers
        || !s.d_model
        || !s.n_q_heads
        || !s.vocab_size
        || !s.mlp_matrices
        || !s.kv_heads()
        || !s.head_dim()
        || !s.value_head_dim()
        || !s.full_attention_interval
        || !s.moe_layer_freq)
        throw std::invalid_argument(
            fn.symbol + ": expected positive decoder dimensions and layer periods"
        );
    return result;
}
} // namespace

semantics::Program
decoder_program(const DecoderIR& decoder) {
    Program program;
    program.attributes["frontend"] = "decoder";
    Function& fn = program.functions.emplace_back();
    fn.symbol = "forward";
    fn.attributes = {
        {"decoder.dialect", std::string(dialect)},
        {"name", decoder.name},
        {"reference", decoder.reference},
        {"base_dtype", decoder.base_dtype}
    };
    if (!decoder.non_expert_dtype.empty())
        fn.attributes["non_expert_dtype"] = decoder.non_expert_dtype;
    fn.blocks.push_back({0, 0, "entry"});
    fn.parameters.push_back("tokens");
    fn.terms.reserve(std::size(graph));
    for (const auto& [op, effect, operands, fields] : graph) {
        Term& t = fn.terms.emplace_back();
        t.id = static_cast<Id>(fn.terms.size() - 1);
        t.op = op;
        t.effect = effect;
        for (const std::size_t j : operands)
            t.inputs.push_back(fn.terms[j].id);
        for (const Field& field : fields)
            std::visit(
                [&](auto member) { put(t.attributes, field.name, slot(decoder, member)); },
                field.member
            );
        if (t.op == "decoder.embedding" && decoder.shape.resident_aux_params > 0)
            put(t.attributes, "resident_aux_params", decoder.shape.resident_aux_params);
    }
    fn.terms.front().attributes["name"] = fn.parameters.front();
    fn.terms.front().type = {semantics::Shape{"B", "T"}, "int64"};
    fn.outputs.push_back(fn.terms.back().id);
    return program;
}

std::optional<DecoderIR>
read_decoder(const Program& program, std::string_view entry) {
    if (std::ranges::none_of(program.functions, candidate)) {
        const auto marker = program.attributes.find("frontend");
        if (marker != program.attributes.end() && marker->second == "decoder")
            throw std::invalid_argument("Missing decoder definition");
        return std::nullopt;
    }
    if (program.functions.size() == 1
        && (entry.empty() || entry == program.functions.front().symbol))
        return decode(program.functions.front());
    if (entry.empty())
        throw std::invalid_argument("Select a decoder entry from the combined program");
    const auto linked = semantics::link_program(program, {.entry = std::string(entry)});
    for (const Function& fn : program.functions)
        if (fn.symbol == linked.roots.front() && candidate(fn))
            return decode(fn);
    return std::nullopt;
}
} // namespace proofline::planning
