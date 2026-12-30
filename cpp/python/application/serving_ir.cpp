#include "proofline/application/serving_ir.hpp"
#include "application/source_exchange.hpp"
#include "application/source_options.hpp"

#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace pybind11::literals;
using application::serving::Kind;
using application::serving::Model;
using planning::DecoderIR;
using planning::ModelShape;

const char*
spelling(Kind kind) {
    switch (kind) {
    case Kind::Decoder:
        return "decoder";
    case Kind::SourceDecoder:
        return "source_decoder";
    case Kind::Tensor:
        return "tensor";
    }
    throw std::invalid_argument("Unknown serving projection");
}

py::dict
geometry(const Model& model) {
    const DecoderIR* decoder = model.decoder();
    if (!decoder)
        return {};
    const ModelShape& shape = decoder->shape;
    return py::dict(
        "n_layers"_a = shape.n_layers,
        "d_model"_a = shape.d_model,
        "n_q_heads"_a = shape.n_q_heads,
        "n_kv_heads"_a = shape.kv_heads(),
        "d_head"_a = shape.head_dim(),
        "d_head_v"_a = shape.value_head_dim(),
        "d_ff"_a = shape.d_ff,
        "mlp_matrices"_a = shape.mlp_matrices,
        "vocab_size"_a = shape.vocab_size,
        "tie_word_embeddings"_a = shape.tie_word_embeddings,
        "prefill_full_logits"_a = shape.prefill_full_logits,
        "n_routed_experts"_a = shape.n_routed_experts,
        "top_k"_a = shape.top_k,
        "moe_layers"_a = shape.effective_moe_layers(),
        "kv_elements_per_token_per_layer"_a = shape.kv_elements_per_token_per_layer()
    );
}

py::dict
decoder_fields(const Model& model) {
    const DecoderIR* decoder = model.decoder();
    if (!decoder)
        throw std::invalid_argument(model.name() + ": expected a decoder, got a tensor program");
    const ModelShape& shape = decoder->shape;
    // Unlike the diagnostic geometry, the portable record distinguishes
    // inherited widths from explicit values and preserves table exceptions.
    return py::dict(
        "name"_a = decoder->name,
        "base_dtype"_a = decoder->base_dtype,
        "non_expert_dtype"_a = decoder->non_expert_dtype,
        "unquantized_lm_head"_a = decoder->unquantized_lm_head,
        "unquantized_embeddings"_a = decoder->unquantized_embeddings,
        "n_layers"_a = shape.n_layers,
        "d_model"_a = shape.d_model,
        "n_q_heads"_a = shape.n_q_heads,
        "n_kv_heads"_a = shape.n_kv_heads,
        "d_head"_a = shape.d_head,
        "d_ff"_a = shape.d_ff,
        "mlp_matrices"_a = shape.mlp_matrices,
        "vocab_size"_a = shape.vocab_size,
        "tie_word_embeddings"_a = shape.tie_word_embeddings,
        "prefill_full_logits"_a = shape.prefill_full_logits,
        "n_routed_experts"_a = shape.n_routed_experts,
        "top_k"_a = shape.top_k,
        "n_shared_experts"_a = shape.n_shared_experts,
        "d_expert"_a = shape.d_expert,
        "first_k_dense_replace"_a = shape.first_k_dense_replace,
        "moe_layer_freq"_a = shape.moe_layer_freq,
        "kv_lora_rank"_a = shape.kv_lora_rank,
        "q_lora_rank"_a = shape.q_lora_rank,
        "qk_nope_head_dim"_a = shape.qk_nope_head_dim,
        "qk_rope_head_dim"_a = shape.qk_rope_head_dim,
        "sliding_window"_a = shape.sliding_window,
        "sliding_window_pattern"_a = shape.sliding_window_pattern,
        "vision_tokens_per_image"_a = shape.vision_tokens_per_image,
        "vision_params"_a = shape.vision_params,
        "vision_flops_per_image"_a = shape.vision_flops_per_image,
        "d_head_v"_a = shape.d_head_v,
        "full_attention_interval"_a = shape.full_attention_interval,
        "ssm_state_size"_a = shape.ssm_state_size,
        "ssm_heads"_a = shape.ssm_heads,
        "ssm_inner_size"_a = shape.ssm_inner_size,
        "sparse_attn_kv_budget"_a = shape.sparse_attn_kv_budget,
        "ngram_params"_a = shape.ngram_params,
        "ngram_lookup_rows_per_tok"_a = shape.ngram_lookup_rows_per_tok,
        "mtp_params"_a = shape.mtp_params,
        "num_sliding_layers"_a = shape.num_sliding_layers,
        "num_full_layers"_a = shape.num_full_layers,
        "mla_rope_default"_a = shape.mla_rope_default,
        "resident_aux_params"_a = shape.resident_aux_params
    );
}

Model
prepare(const py::dict& document, const py::dict& options) {
    namespace app = application::source;
    app::Image image;
    if (document.contains("schema"))
        image = source::read_image(document);
    else if (document.contains("functions") && document.contains("models"))
        image.program = source::read_program(document);
    else
        throw std::invalid_argument("Expected proofline.source.v1 or a semantic Program");
    const source::Options args(options, &image);
    py::gil_scoped_release release;
    return Model(*image.program, args.request.link);
}
} // namespace

void
bind_serving_ir(py::module_& module) {
    py::class_<Model>(module, "Model")
        .def(py::init(&prepare))
        .def_property_readonly("kind", [](const Model& model) { return spelling(model.kind()); })
        .def_property_readonly("name", &Model::name)
        .def_property_readonly("geometry", &geometry)
        .def_property_readonly("decoder_fields", &decoder_fields)
        .def_property_readonly(
            "reference",
            [](const Model& model) {
                return model.decoder() ? model.decoder()->reference : std::string{};
            }
        )
        .def_property_readonly(
            "shape",
            [](const Model& model) -> const ModelShape* {
                return model.decoder() ? &model.decoder()->shape : nullptr;
            },
            py::return_value_policy::reference_internal
        )
        .def_property_readonly(
            "n_layers",
            [](const Model& model) { return model.decoder() ? model.decoder()->shape.n_layers : 0; }
        )
        .def_property_readonly(
            "is_moe",
            [](const Model& model) { return model.decoder() && model.decoder()->shape.is_moe(); }
        )
        .def_property_readonly(
            "gated",
            [](const Model& model) {
                return model.decoder() && model.decoder()->shape.mlp_matrices == 3;
            }
        )
        .def(
            "study",
            &Model::study_with_tokens,
            py::arg("costs"),
            py::arg("scenario"),
            py::arg("policy"),
            py::arg("new_tokens") = py::none(),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "encoding",
            [](const Model& model,
               const resources::ConstraintIR& target,
               const planning::deployment::Encoding& spec) {
                return planning::deployment::resolve_encoding(target, spec, model.decoder());
            }
        )
        .def("offer", &Model::offer);

    module.def(
        "decoder",
        [](const ModelShape& shape,
           const std::string& name,
           const std::string& reference,
           const std::string& base_dtype,
           bool head,
           bool embeddings,
           const std::string& non_expert_dtype) {
            application::source::Study study;
            study.image.program = planning::decoder_program(
                {shape, name, reference, base_dtype, head, embeddings, non_expert_dtype}
            );
            return source::report(study, source::Options(py::dict("stage"_a = "compile")));
        },
        py::arg("shape"),
        py::arg("name"),
        py::arg("reference"),
        py::arg("base_dtype"),
        py::arg("head"),
        py::arg("embeddings"),
        py::arg("non_expert_dtype") = std::string{}
    );
}
} // namespace proofline::bindings
