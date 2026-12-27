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
        .def("study", &Model::study, py::call_guard<py::gil_scoped_release>())
        .def("offer", &Model::offer);

    module.def(
        "decoder",
        [](const ModelShape& shape,
           const std::string& name,
           const std::string& reference,
           const std::string& base_dtype,
           bool head,
           bool embeddings) {
            application::source::Study study;
            study.image.program =
                planning::decoder_program({shape, name, reference, base_dtype, head, embeddings});
            return source::report(study, source::Options(py::dict("stage"_a = "compile")));
        }
    );
}
} // namespace proofline::bindings
