#include "proofline/application/semantic_graph.hpp"
#include "proofline/application/decoder_graph.hpp"
#include "proofline/application/source_decoder.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/storage.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace proofline::application::semantic_graph {
namespace {
using namespace performance;
using namespace semantics;
using planning::DecoderIR;

bool
flag(const Attributes& attrs, std::string_view key, bool fallback = false) {
    auto raw = option(attrs, key);
    return raw.empty() ? fallback : raw == "True" || raw == "true" || raw == "1";
}

double
observed(const Attributes& attrs, std::string_view key, double fallback = 0.) {
    const auto it = attrs.find(key);
    if (it == attrs.end())
        return fallback;
    const auto value = decimal::parse(it->second);
    if (!value || !std::isfinite(*value) || *value < 0.)
        throw std::invalid_argument("invalid trace measurement: " + std::string(key));
    return *value;
}

bool
differentiable(const TensorValue& value) {
    return !fixed_width(value.dtype);
}

} // namespace

double
element_bytes(const TensorValue& value, double weights, double activations) {
    const auto& d = value.dtype;
    if (value.kind == "parameter") {
        if (value.role == "unquantized_weight" && weights < 2.) {
            if (d == "fp32" || d == "float32")
                return 4.;
            if (d == "fp64" || d == "float64")
                return 8.;
            return 2.;
        }
        return weights;
    }
    if (const double fixed = fixed_width(d))
        return fixed;
    return activations;
}

bool
flatten_rows(const TensorValue& value) {
    if (value.shape.size() <= 2)
        return true;
    bool contiguous = true;
    for (const auto& view : value.views) {
        const auto& op = view.op;
        if (view.attributes.contains("contiguous"))
            contiguous = flag(view.attributes, "contiguous");
        else if (
            op == "transpose"
            || op == "permute"
            || op == "movedim"
            || op == "expand"
            || op == "expand_as"
            || op == "unfold"
            || op == "as_strided"
            || op == "_reshape_alias"
            || op == "trace_view"
            || op == "slice"
            || op == "getitem"
            || op == "narrow"
            || op == "select"
        )
            contiguous = false;
    }
    return contiguous;
}

namespace {
std::size_t
position(const TensorSite& site, std::string_view role, std::size_t fallback) {
    for (std::size_t i = 0; i < site.inputs.size(); ++i)
        if (matches_parameter(role, site.inputs[i].role))
            return i;
    return fallback;
}

std::uint64_t
volume(std::span<const std::uint64_t> axes) {
    std::uint64_t count = 1;
    for (const auto size : axes) {
        if (size && count > std::numeric_limits<std::uint64_t>::max() / size)
            throw std::overflow_error("product geometry exceeds uint64");
        count *= size;
    }
    return count;
}
} // namespace

std::optional<ProductPorts>
product_ports(const TensorSite& site) {
    const auto& op = site.op;
    // The final two required slots are the matrix operands. Optional
    // epilogues and an initial additive operand do not change their roles.
    static constexpr std::string_view dot[]{"input", "tensor"};
    if (op != "dot" && classify_operator(op) != OperatorClass::Product)
        return std::nullopt;
    const auto count = op == "dot" ? 2 : input_prefix(op);
    const auto roles = op == "dot" ? ParameterNames(dot) : parameter_names(op);
    if (count < 2 || site.inputs.size() < count || roles.size() < count)
        return std::nullopt;
    const auto left = position(site, roles[count - 2], count - 2);
    const auto right = position(site, roles[count - 1], count - 1);
    if (left == right)
        return std::nullopt;
    return ProductPorts{left, right};
}

std::optional<ProductShape>
product_shape(
    std::string_view op,
    std::span<const std::uint64_t> left,
    std::span<const std::uint64_t> right,
    std::span<const std::uint64_t> output,
    bool flatten_left
) {
    if (left.empty() || right.empty())
        return std::nullopt;
    const auto k = left.back();
    const bool linear = op == "linear";
    std::uint64_t n = 1;
    if (right.size() > 1)
        n = right[right.size() - (linear ? 2 : 1)];
    if (right.size() <= 2 && flatten_left)
        return ProductShape{volume(left.first(left.size() - 1)), n, k, 1};

    // A vector is promoted to a matrix and its synthetic axis then removed.
    const std::size_t axes = (left.size() > 1) + (right.size() > 1);
    if (output.size() < axes)
        return std::nullopt;
    const auto m = left.size() > 1 ? left[left.size() - 2] : 1;
    return ProductShape{m, n, k, volume(output.first(output.size() - axes))};
}

namespace {
graph::Contraction
contraction(
    const TensorSite& site,
    const std::vector<bool>& gradients,
    double weights,
    double activations
) {
    const auto& operands = site.inputs;
    auto bytes = [&](const auto& value) { return element_bytes(value, weights, activations); };
    if (site.kind == "gemm") {
        auto ports = product_ports(site);
        if (!ports)
            return {};
        const auto [i, j] = *ports;
        const auto& a = operands[i];
        const auto& b = operands[j];
        const auto shape =
            product_shape(site.op, a.shape, b.shape, site.output.shape, flatten_rows(a));
        // Vector products have geometry but no tiled matrix cost descriptor.
        if (!shape || !shape->m || !shape->n || !shape->k || b.shape.size() < 2)
            return {};
        return graph::GemmDesc{
            double(shape->m),
            double(shape->n),
            double(shape->k),
            double(shape->batch),
            bytes(a),
            bytes(b),
            bytes(site.output),
            a.storage == b.storage,
            true,
            gradients[i],
            gradients[j],
            double(a.kind == "parameter"),
            double(b.kind == "parameter")
        };
    }
    if (site.kind == "sdpa" && operands.size() >= 3) {
        const auto i = position(site, "query", 0), j = position(site, "key", 1),
                   l = position(site, "value", 2);
        const auto& q = operands[i];
        const auto& k = operands[j];
        const auto& v = operands[l];
        if (std::min({q.shape.size(), k.shape.size(), v.shape.size()}) < 2)
            return {};
        const auto extent = [](const auto& value, std::size_t dim) -> double {
            return dim > value.shape.size() ? 1. : value.shape[value.shape.size() - dim];
        };
        const double heads = extent(q, 3), nq = extent(q, 2), d = extent(q, 1);
        if (!heads || !nq || !d)
            return {};
        for (auto key : {"sliding_window", "sparse_attn_kv_budget"}) {
            const double cap = observed(site.attributes, key);
            if (cap > 0. && cap < extent(k, 2))
                return {};
        }
        return graph::SdpaDesc{
            q.elements / (heads * nq * d),
            heads,
            extent(k, 3),
            nq,
            extent(k, 2),
            d,
            extent(v, 1),
            bytes(q),
            bytes(k),
            bytes(v),
            bytes(site.output),
            flag(site.attributes, "is_causal"),
            flag(site.attributes, "bottom_right"),
            gradients[i],
            gradients[j],
            gradients[l]
        };
    }
    return {};
}

void
restore_trace(
    graph::Costs& costs,
    const Attributes& attrs,
    double scale,
    double weight_scale,
    double parameter_reads,
    bool specialize_gradients
) {
    if (!attrs.contains("trace.W_fwd"))
        return;
    costs.work = observed(attrs, "trace.W_fwd");
    costs.steps = observed(attrs, "trace.tau_fwd", costs.steps);
    // A trace records traffic at its original arithmetic width. The
    // resident parameter count is not the number of reads at this site.
    const StorageScale storage{weight_scale, scale};
    // Older arithmetic traces collapse repeated inputs (e.g. w @ w)
    // into one read at a stage boundary. For typed contractions use the
    // ordered ports; an opaque trace still needs its recorded traffic.
    const bool ordered = !std::holds_alternative<std::monostate>(costs.contraction);
    if (option(attrs, "operand_scope") == "dependencies" && attrs.contains("trace.Q_fwd"))
        costs.traffic = storage.bytes(observed(attrs, "trace.Q_fwd"), parameter_reads);
    if (!ordered)
        costs.tiled_traffic = storage.bytes(observed(attrs, "trace.Q_hk_fwd"), parameter_reads);
    // Adjoint traffic and arithmetic bind together to one gradient mask.
    // A changed input signature must use the freshly projected adjoints.
    if (specialize_gradients)
        return;
    costs.dx = observed(attrs, "trace.W_bwd_dx", costs.dx);
    costs.dw = observed(attrs, "trace.W_bwd_dw", costs.dw);
    costs.gradient_steps = observed(attrs, "trace.tau_bwd", costs.gradient_steps);
    costs.gradient_input = flag(attrs, "trace.requires_grad_in", costs.gradient_input);
    costs.gradient_parameter = flag(attrs, "trace.requires_grad_param", costs.gradient_parameter);
    const double gradients = costs.gradient_parameter ? parameter_reads : 0.;
    if (attrs.contains("trace.Q_bwd_store"))
        costs.store_traffic = storage.bytes(observed(attrs, "trace.Q_bwd_store"), gradients);
    if (attrs.contains("trace.Q_bwd_remat"))
        costs.remat_traffic =
            storage.bytes(observed(attrs, "trace.Q_bwd_remat"), gradients + parameter_reads);
    if (!ordered)
        costs.tiled_backward = storage.bytes(observed(attrs, "trace.Q_hk_bwd"), gradients);
    costs.saved_bytes = observed(attrs, "trace.act_save_bytes", costs.saved_bytes / scale) * scale;
    costs.recompute_work = observed(attrs, "trace.remat_flops", costs.recompute_work);
}
} // namespace

struct Program::Data {
    std::string name, error;
    std::optional<DecoderIR> decoder;
    std::vector<Id> origins;
    std::optional<TensorProgram> tensor;
    Attributes trace;
    InputTypes inferred_inputs;
    std::map<std::string, bool, std::less<>> traced_inputs;
    std::map<std::string, std::size_t, std::less<>> input_indices;
};

Program::Program(const semantics::Program& program, LinkRequest link) {
    auto data = std::make_shared<Data>();
    data->decoder = serving::compact_decoder(program, link);
    if (data->decoder) {
        data->name = data->decoder->name;
        const auto& fn = program.functions.size() == 1
                             ? program.functions.front()
                             : *std::ranges::find(
                                   program.functions,
                                   link_program(program, link).roots.at(0),
                                   &Function::symbol
                               );
        for (const auto& t : fn.terms)
            data->origins.push_back(t.id);
    } else {
        if (link.entry.empty()) {
            if (program.models.size() == 1)
                link.entry = program.models.front().symbol;
            else if (program.functions.size() == 1)
                link.entry = program.functions.front().symbol;
            else
                throw std::invalid_argument("Select one semantic graph root with --entry");
        }
        auto linked = link_program(program, link);
        data->name = linked.roots.at(0);
        for (auto& fn : linked.program.functions) {
            auto scope = option(fn.attributes, "trace.scope");
            if (!scope.empty()) {
                data->trace = program.attributes;
                for (const auto& term : fn.terms)
                    if (term.op == "argument" && term.attributes.contains("requires_grad")) {
                        data->traced_inputs.emplace(
                            option(term, "name"),
                            flag(term.attributes, "requires_grad")
                        );
                        if (term.attributes.contains("input_index"))
                            data->input_indices.emplace(
                                option(term, "name"),
                                std::stoull(term.attributes.at("input_index"))
                            );
                    }
            }
            if (scope == "prefix") {
                data->error = option(fn.attributes, "trace.error");
                if (data->error.empty())
                    data->error = "incomplete trace";
                fn.attributes["trace.scope"] = "sample";
            }
        }
        if (auto decoder = serving::bind_decoder(program, linked, link)) {
            data->decoder = DecoderIR{decoder->shape, data->name};
            data->inferred_inputs = std::move(decoder->inferred_inputs);
        } else if (data->error.empty() || !linked.program.functions.back().terms.empty())
            data->tensor.emplace(linked, true);
    }
    data_ = std::move(data);
}

TensorInvocation
Program::evaluate(const Dimensions& dimensions) const {
    if (!data_->decoder)
        return data_->tensor ? data_->tensor->invocation(dimensions) : TensorInvocation{};
    auto graph = serving::decoder_graph(*data_->decoder, dimensions);
    for (auto& site : graph.sites) {
        if (site.term < data_->origins.size())
            site.term = data_->origins[site.term];
    }
    return graph;
}

const semantics::InputTypes&
Program::inferred_inputs() const {
    return data_->inferred_inputs;
}

const semantics::Attributes&
Program::trace() const {
    return data_->trace;
}

const std::string&
Program::name() const {
    return data_->name;
}

const std::string&
Program::error() const {
    return data_->error;
}

bool
Program::is_decoder() const {
    return data_->decoder.has_value();
}

bool
Program::dynamic_prompt() const {
    return data_->decoder.has_value() || (data_->tensor && data_->tensor->depends_on("T"));
}

bool
Program::dynamic_batch() const {
    return data_->decoder.has_value() || (data_->tensor && data_->tensor->depends_on("B"));
}

Graph
Program::project(
    double weights,
    double activations,
    const Dimensions& dimensions,
    const std::vector<bool>& input_gradients
) const {
    if (!(weights > 0. && activations > 0. && std::isfinite(weights) && std::isfinite(activations)))
        throw std::invalid_argument("graph storage requires positive finite element widths");
    Graph result;
    result.invocation = evaluate(dimensions);
    const auto& invocation = result.invocation;
    const bool indexed = data_->trace.contains("trace.input_count");
    const double arity = observed(data_->trace, "trace.input_count", invocation.inputs.size());
    if (input_gradients.size() > 1 && input_gradients.size() != arity)
        throw std::invalid_argument("input_requires_grad must cover every semantic tensor input");
    const auto bytes = [&](const TensorValue& item) {
        return item.elements * element_bytes(item, weights, activations);
    };
    std::set<std::size_t> active;
    auto& boundary = result.boundary;
    boundary.has_grad_boundary = true;
    for (const auto& state : invocation.state) {
        const double n = bytes(state);
        if (state.kind == "parameter") {
            boundary.parameters += n;
            if (state.trainable && differentiable(state)) {
                active.insert(state.storage);
                boundary.trainable_parameters += n;
            }
        } else
            boundary.inputs += n;
    }
    for (std::size_t i = 0; i < invocation.inputs.size(); ++i) {
        const auto& input = invocation.inputs[i];
        boundary.inputs += bytes(input);
        const auto observed_grad = data_->traced_inputs.find(input.name);
        bool grad = observed_grad != data_->traced_inputs.end() ? observed_grad->second
                                                                : !boundary.trainable_parameters;
        if (!input_gradients.empty()) {
            // Trace arguments appear in first-use order and can include
            // constants not present at the original call boundary.
            const auto arg = data_->input_indices.find(input.name);
            if (indexed && arg == data_->input_indices.end())
                grad = false;
            else if (input_gradients.size() == 1)
                grad = input_gradients.front();
            else if (indexed) {
                if (arg->second >= arity)
                    throw std::invalid_argument("invalid trace input index");
                grad = input_gradients.at(arg->second);
            } else
                grad = input_gradients[i];
        }
        result.input_gradients.push_back(grad && differentiable(input));
        if (result.input_gradients.back()) {
            active.insert(input.storage);
            boundary.diff_inputs += bytes(input);
        }
    }
    const double trace_width = observed(data_->trace, "trace.trace_width", activations);
    const double observed_weight = observed(data_->trace, "trace.weight_width", trace_width);
    const double observed_activation =
        observed(data_->trace, "trace.activation_width", trace_width);
    if (!observed_weight || !observed_activation)
        throw std::invalid_argument("trace storage requires positive element widths");
    const double scale = activations / observed_activation;
    for (const auto& site : invocation.sites) {
        graph::Costs costs{};
        costs.steps = site.visits;
        costs.gradient_steps = site.visits;
        costs.work = site.work.tensor_flops + site.work.scalar_flops;
        costs.traffic = site.work.weight_reads * weights;
        std::vector<bool> gradients;
        double input_bytes = 0., gradient_bytes = 0.;
        costs.gradient_input = costs.gradient_parameter = false;
        const auto detached = option(site.attributes, "trace.detached_ports");
        const bool enabled = flag(site.attributes, "trace.grad_enabled", true);
        for (const auto& input : site.inputs) {
            const double n = bytes(input);
            if (input.kind != "parameter") {
                costs.traffic += n * site.visits;
                input_bytes += n;
            } else if (input.role == "unquantized_weight")
                costs.traffic +=
                    site.work.weight_reads * (element_bytes(input, weights, activations) - weights);
            const bool blocked =
                gradients.size() < detached.size() && detached[gradients.size()] == 'd';
            const bool grad =
                enabled && !blocked && active.contains(input.storage) && differentiable(input);
            gradients.push_back(grad);
            if (!grad)
                continue;
            const bool state = input.kind == "parameter";
            costs.gradient_parameter |= state;
            costs.gradient_input |= !state;
            gradient_bytes += n;
            // Each differentiated contraction operand contributes a product.
            const double derivative = input.role == "bias"  ? site.output.elements
                                      : site.kind == "sdpa" ? 5. * costs.work / 6.
                                      : site.kind == "gemm" || site.kind == "conv"
                                          ? site.work.tensor_flops
                                          : site.output.elements;
            (state ? costs.dw : costs.dx) += derivative;
        }
        costs.traffic += bytes(site.output) * site.visits;
        if (data_->tensor)
            costs.traffic = site.work.traffic_bytes(weights, activations);
        costs.contraction = contraction(site, gradients, weights, activations);
        const bool grad = costs.gradient_input || costs.gradient_parameter;
        if (grad) {
            costs.saved_bytes = costs.gradient_parameter ? input_bytes : bytes(site.output);
            costs.store_traffic = gradient_bytes + bytes(site.output) + costs.saved_bytes;
            costs.remat_traffic = costs.traffic + costs.store_traffic;
            costs.recompute_work = costs.work;
        }
        restore_trace(
            costs,
            site.attributes,
            scale,
            weights / observed_weight,
            site.work.weight_reads * observed_weight,
            !input_gradients.empty()
        );
        const bool carries =
            (costs.gradient_input || costs.gradient_parameter) && differentiable(site.output);
        if (carries)
            active.insert(site.output.storage);
        result.gradients.push_back(carries);
        result.nodes.push_back(
            {static_cast<graph::Id>(site.id),
             costs,
             std::vector<graph::Id>(site.parents.begin(), site.parents.end())}
        );
    }
    for (const auto& out : invocation.outputs) {
        boundary.outputs += bytes(out);
        if (active.contains(out.storage))
            boundary.diff_outputs += bytes(out);
    }
    if (!data_->trace.empty()) {
        auto restore = [&](const char* key, double& n, const auto& values) {
            if (!data_->trace.contains(key))
                return;
            double fixed = 0.;
            for (const auto& value : values)
                fixed += value.elements * fixed_width(value.dtype);
            const double total = observed(data_->trace, key);
            n = fixed + scale * std::max(0., total - fixed);
        };
        restore("trace.input_bytes", boundary.inputs, invocation.inputs);
        if (data_->trace.contains("trace.param_bytes"))
            boundary.parameters =
                weights / observed_weight * observed(data_->trace, "trace.param_bytes");
        restore("trace.output_bytes", boundary.outputs, invocation.outputs);
        if (data_->trace.contains("trace.trainable_param_bytes"))
            boundary.trainable_parameters =
                weights / observed_weight * observed(data_->trace, "trace.trainable_param_bytes");
        if (input_gradients.empty()) {
            if (data_->trace.contains("trace.diff_input_bytes"))
                boundary.diff_inputs = scale * observed(data_->trace, "trace.diff_input_bytes");
            if (data_->trace.contains("trace.diff_output_bytes"))
                boundary.diff_outputs = scale * observed(data_->trace, "trace.diff_output_bytes");
        }
    }
    // A view-only entry exposes existing storage rather than reading or
    // writing it. Keep its ports for callers but charge zero boundary I/O.
    if (invocation.sites.empty())
        result.boundary = {.has_grad_boundary = true};
    return result;
}

graph::Plan
Program::plan(
    const resources::ConstraintIR& target,
    std::string_view format,
    const Dimensions& dimensions
) const {
    if (!error().empty())
        throw std::invalid_argument("Incomplete semantic graph: " + error());
    const auto key = target.canonical_format(format);
    const auto item = target.layouts().find(key);
    if (item == target.layouts().end())
        throw std::invalid_argument("Unknown target layout: " + key);
    const auto graph =
        project(target.profile().storage_bytes(key), item->second.activation_bytes, dimensions);
    return {graph.nodes, graph.boundary};
}
} // namespace proofline::application::semantic_graph
