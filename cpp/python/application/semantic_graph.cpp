#include "proofline/application/semantic_graph.hpp"
#include "application/source_exchange.hpp"
#include "application/source_options.hpp"
#include "performance/contraction.hpp"

#include <array>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace pybind11::literals;
using namespace performance;
using namespace application::semantic_graph;

// Editable site dictionaries also occur in archived analyses. Resolve
// against their current port order rather than caching indices in the wire.
py::object
project_product(const std::string& op, const std::vector<py::dict>& inputs, const Extents& output) {
    TensorSite site;
    site.op = op;
    site.inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        auto& port = site.inputs.emplace_back();
        if (input.contains("role"))
            port.role = input["role"].cast<std::string>();
    }
    const auto ports = product_ports(site);
    if (!ports)
        return py::none();
    const auto& left = inputs[ports->left];
    const auto& right = inputs[ports->right];
    const auto shape = product_shape(
        op,
        left["shape"].cast<Extents>(),
        right["shape"].cast<Extents>(),
        output,
        !left.contains("flatten_rows") || left["flatten_rows"].cast<bool>()
    );
    if (!shape)
        return py::none();
    return py::make_tuple(
        ports->left,
        ports->right,
        py::dict("m"_a = shape->m, "n"_a = shape->n, "k"_a = shape->k, "batch"_a = shape->batch)
    );
}

py::dict
work(const TensorWork& w) {
    return py::dict(
        "tensor_flops"_a = w.tensor_flops,
        "scalar_flops"_a = w.scalar_flops,
        "weight_reads"_a = w.weight_reads,
        "parameters"_a = w.parameters,
        "buffer_reads"_a = w.buffer_reads,
        "buffers"_a = w.buffers,
        "activation_traffic"_a = w.activation_traffic,
        "peak_activations"_a = w.peak_activations,
        "stages"_a = w.stages
    );
}

struct Layout {
    double weights{}, activations{};
};

py::dict
port(const TensorValue& v, Layout layout) {
    py::list views;
    for (const auto& view : v.views)
        views.append(
            py::dict("op"_a = view.op, "shape"_a = view.shape, "attributes"_a = view.attributes)
        );
    py::dict record(
        "shape"_a = v.shape,
        "dtype"_a = v.dtype,
        "kind"_a = v.kind,
        "name"_a = v.name,
        "producer"_a = v.producer,
        "storage"_a = v.storage,
        "elements"_a = v.elements,
        "role"_a = v.role,
        "views"_a = views,
        "flatten_rows"_a = flatten_rows(v),
        "trainable"_a = v.trainable
    );
    if (layout.activations) {
        record["bytes"] = v.elements * element_bytes(v, layout.weights, layout.activations);
        record["differentiable"] = !fixed_width(v.dtype);
    }
    return record;
}

py::list
ports(const std::vector<TensorValue>& values, Layout layout = {}) {
    py::list rows;
    for (const auto& v : values)
        rows.append(port(v, layout));
    return rows;
}

std::string
preferred_dtype(const TensorSite& site) {
    // Index and mask ports describe fixed-width storage, not arithmetic
    // precision. Use the first floating input for an integer-valued result.
    if (!site.output.dtype.empty() && !fixed_width(site.output.dtype))
        return site.output.dtype;
    for (const auto& port : site.inputs)
        if (!port.dtype.empty() && !fixed_width(port.dtype))
            return port.dtype;
    return {};
}

py::dict
site(const TensorSite& s, Layout layout) {
    py::list inputs, shapes, parameters;
    for (const auto& v : s.inputs) {
        const auto row = port(v, layout);
        inputs.append(row);
        shapes.append(row["shape"]);
        if (v.kind == "parameter")
            parameters.append(v.name);
    }
    py::dict record(
        "id"_a = s.id,
        "name"_a = s.name(),
        "function"_a = s.function,
        "term"_a = s.term,
        "receiver"_a = s.receiver,
        "op"_a = s.op,
        "kind"_a = s.kind,
        "attributes"_a = s.attributes,
        "input_shapes"_a = shapes,
        "output_shape"_a = s.output.shape,
        "dtype"_a = s.output.dtype,
        "preferred_dtype"_a = preferred_dtype(s),
        "parents"_a = s.parents,
        "inputs"_a = inputs,
        "output"_a = port(s.output, layout),
        "parameters"_a = parameters,
        "tensor_flops"_a = s.work.tensor_flops,
        "scalar_flops"_a = s.work.scalar_flops,
        "weight_reads"_a = s.work.weight_reads,
        "buffer_reads"_a = s.work.buffer_reads,
        "activation_traffic"_a = s.work.activation_traffic,
        "visits"_a = s.visits
    );
    return record;
}

py::dict
report(const TensorInvocation& data, Layout layout = {}) {
    py::list sites;
    for (const auto& s : data.sites)
        sites.append(site(s, layout));
    return py::dict(
        "sites"_a = sites,
        "inputs"_a = ports(data.inputs, layout),
        "state"_a = ports(data.state, layout),
        "outputs"_a = ports(data.outputs, layout),
        "work"_a = work(data.work)
    );
}

py::dict
project(
    const Program& model,
    const Dimensions& dimensions,
    double width,
    const std::vector<bool>& gradients,
    std::optional<double> weight_width
) {
    const Layout layout{weight_width.value_or(width), width};
    Graph graph;
    {
        py::gil_scoped_release release;
        graph = model.project(layout.weights, layout.activations, dimensions, gradients);
    }
    py::dict result = report(graph.invocation, layout);
    // Cost summaries and activation sizes belong to the new projection.
    // Carry only the provenance of the sampled path from the observation.
    py::dict trace;
    for (const auto* key :
         {"trace_assumptions",
          "warnings",
          "host_sync_ops",
          "custom_ops_used",
          "auto_inferred_ops",
          "dynamic_ops_used",
          "mutated_external_node_ids",
          "eval_mode",
          "enable_grad",
          "input_grad_policy",
          "input_count",
          "input_gradient_flags",
          "state_manifest",
          "batch_size",
          "n_view_ops",
          "model_outputs",
          "semantic_interface"}) {
        const auto it = model.trace().find(std::string("trace.") + key);
        if (it != model.trace().end())
            trace[key] = it->second;
    }
    result["trace"] = trace;
    // Keep an observed stage partition distinct from the numerical DAG.
    // Avoid re-reading the whole source image when replaying a large trace.
    const auto& attrs = model.trace();
    if (attrs.contains("trace.observed_stages"))
        result["observed_stages"] = attrs.at("trace.observed_stages");
    else if (
        !attrs.contains("trace.physical_storage")
        && attrs.contains("trace.stage_summary")
        && attrs.contains("trace.trace_width")
    ) {
        result["stage_summary"] = attrs.at("trace.stage_summary");
        result["stage_width"] = attrs.at("trace.trace_width");
    }
    const auto& b = graph.boundary;
    result["boundary"] = py::dict(
        "input_bytes"_a = b.inputs,
        "param_bytes"_a = b.parameters,
        "output_bytes"_a = b.outputs,
        "diff_input_bytes"_a = b.diff_inputs,
        "trainable_param_bytes"_a = b.trainable_parameters,
        "diff_output_bytes"_a = b.diff_outputs
    );
    py::list nodes;
    py::list sites = result["sites"];
    for (const auto& node : graph.nodes) {
        const auto& c = node.costs;
        sites[node.id]["traffic_bytes"] = c.traffic;
        nodes.append(
            py::dict(
                "id"_a = node.id,
                "parents"_a = py::tuple(py::cast(node.parents)),
                "W_fwd"_a = c.work,
                "W_bwd_dx"_a = c.dx,
                "W_bwd_dw"_a = c.dw,
                "Q_fwd"_a = c.traffic,
                "Q_bwd_store"_a = c.store_traffic,
                "Q_bwd_remat"_a = c.remat_traffic,
                "Q_hk_fwd"_a = c.tiled_traffic,
                "Q_hk_bwd"_a = c.tiled_backward,
                "act_save_bytes"_a = c.saved_bytes,
                "remat_flops"_a = c.recompute_work,
                "tau_fwd"_a = c.steps,
                "tau_bwd"_a = c.gradient_steps,
                "requires_grad_in"_a = c.gradient_input,
                "requires_grad_param"_a = c.gradient_parameter,
                "attrs"_a = contraction_attributes(c.contraction)
            )
        );
    }
    result["nodes"] = nodes;
    result["gradients"] = graph.gradients;
    result["input_gradients"] = graph.input_gradients;
    return result;
}

TensorInvocation
evaluate(const Program& model, const Dimensions& dimensions) {
    if (!model.error().empty())
        throw std::invalid_argument("Incomplete semantic graph: " + model.error());
    py::gil_scoped_release release;
    return model.evaluate(dimensions);
}
} // namespace

void
bind_semantic_graph(py::module_& module) {
    module.def("project_product", &project_product);
    module.def(
        "element_bytes",
        [](const std::string& kind,
           const std::string& role,
           const std::string& dtype,
           double weight,
           double activation) {
            TensorValue value{};
            value.kind = kind;
            value.role = role;
            value.dtype = dtype;
            return element_bytes(value, weight, activation);
        }
    );
    py::class_<Program>(module, "Program")
        .def(py::init([](const py::dict& document, const py::dict& options) {
            auto program = document.contains("schema")
                               ? std::move(source::read_image(document).program.value())
                               : source::read_program(document);
            py::dict query = options.attr("copy")();
            query["stage"] = "link";
            const source::Options args(query);
            py::gil_scoped_release release;
            return Program(program, args.request.link);
        }))
        .def_static(
            "from_trace",
            [](py::object trace) {
                // Enter the same source dialect as a saved observation, without
                // allocating Python document rows or a serialized image first.
                auto program = source::read_trace(std::move(trace));
                py::gil_scoped_release release;
                return Program(program);
            }
        )
        .def_property_readonly("name", &Program::name)
        .def_property_readonly(
            "inferred_inputs",
            [](const Program& model) {
                py::dict result;
                for (const auto& [key, type] : model.inferred_inputs())
                    result[py::str(key)] = source::value_type(type);
                return result;
            }
        )
        .def_property_readonly("error", &Program::error)
        .def_property_readonly("dynamic_prompt", &Program::dynamic_prompt)
        .def_property_readonly("is_decoder", &Program::is_decoder)
        .def_property_readonly("dynamic_batch", &Program::dynamic_batch)
        .def(
            "evaluate",
            [](const Program& m, const Dimensions& d) { return report(evaluate(m, d)); }
        )
        .def(
            "work",
            [](const Program& m, const Dimensions& d) { return work(evaluate(m, d).work); }
        )
        .def(
            "arguments",
            [](const Program& m, const Dimensions& d) { return ports(evaluate(m, d).inputs); }
        )
        .def(
            "state",
            [](const Program& m, const Dimensions& d) { return ports(evaluate(m, d).state); }
        )
        .def(
            "outputs",
            [](const Program& m, const Dimensions& d) { return ports(evaluate(m, d).outputs); }
        )
        .def(
            "site_formats",
            [](const Program& m, const Dimensions& d) {
                if (!m.error().empty())
                    throw std::invalid_argument("Incomplete semantic graph: " + m.error());
                const auto invocation = m.evaluate(d);
                std::vector<std::string> formats;
                formats.reserve(invocation.sites.size());
                for (const auto& site : invocation.sites)
                    formats.push_back(preferred_dtype(site));
                return formats;
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "demand",
            [](const Program& m, const Dimensions& d, double activation, double weight) {
                // Transport only the visited demands. Rich node, value and
                // provenance records are reserved for detailed graph queries.
                const Graph graph = m.project(weight, activation, d, {});
                std::vector<std::array<double, 4>> result;
                result.reserve(graph.nodes.size());
                for (const auto& node : graph.nodes) {
                    const auto& site = graph.invocation.sites.at(node.id);
                    result.push_back(
                        {site.work.tensor_flops,
                         site.work.scalar_flops,
                         node.costs.traffic,
                         site.visits}
                    );
                }
                return result;
            },
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "project",
            &project,
            py::arg("dimensions"),
            py::arg("width"),
            py::arg("gradients"),
            py::arg("weight_width") = py::none()
        );
}
} // namespace proofline::bindings
