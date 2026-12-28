#include "proofline/application/decoder_graph.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace proofline::application::serving {
namespace {
using namespace performance;
using semantics::Attributes;
using Count = inference::Count;
using Value = TensorValue;
using Shape = Extents;

Count
dimension(const Dimensions& dims, const char* name, Count fallback) {
    const auto it = dims.find(name);
    if (it == dims.end())
        return fallback;
    const double n = it->second;
    if (!(n >= 1 && n < double(std::numeric_limits<Count>::max()) && std::trunc(n) == n))
        throw std::invalid_argument(std::string("Expected a positive decoder dimension: ") + name);
    return static_cast<Count>(n);
}

double
elements(const Shape& shape) {
    double n = 1.;
    for (const Count extent : shape)
        n *= extent;
    return n;
}

// A lightweight logical view of the same allocation. Retain the origin
// until its final reader even when only a slice reaches the operation.
Value
view(Value source, Shape shape, std::string op, Attributes attributes = {}) {
    source.views.push_back({std::move(op), std::move(attributes), shape});
    source.elements = elements(shape);
    source.shape = std::move(shape);
    return source;
}

struct Experts {
    Count total, selected, width;
    bool gated;

    Attributes
    attributes() const {
        return {
            {"n_routed_experts", std::to_string(total)},
            {"top_k", std::to_string(selected)},
            {"d_expert", std::to_string(width)},
            {"gated_mlp", gated ? "True" : "False"}
        };
    }
};

// The compact dialect specifies a decoder family, not a particular vendor's
// fused implementation. Expand one causal forward pass, preserving grouped
// experts and head views rather than cloning an expert for every token.
class Forward {
    const planning::DecoderIR& decoder;
    const planning::ModelShape& shape;
    const inference::Architecture arch;
    const Count b, t, s, d, h, v;
    const bool full_logits;
    TensorInvocation graph;
    std::size_t next_storage = 0;
    semantics::Id term = 1;

    Value
    allocate(Shape dims, std::string kind, std::string name) {
        const double n = elements(dims);
        return {std::move(dims), "", std::move(kind), std::move(name), {}, next_storage++, n};
    }

    Value
    input(std::string name, Shape dims, std::string dtype = {}) {
        Value arg = allocate(std::move(dims), "argument", std::move(name));
        arg.dtype = std::move(dtype);
        arg.trainable = false;
        graph.inputs.push_back(arg);
        return arg;
    }

    Value
    weight(std::string name, Shape dims, bool trainable = true) {
        Value w = allocate(std::move(dims), "parameter", std::move(name));
        w.role = "weight";
        // Table exceptions apply to the allocation, not just one reader.
        // Tied input/output projections must agree even if only one of
        // their original module paths was excluded from quantization.
        const bool shared_head = shape.tie_word_embeddings && decoder.unquantized_lm_head;
        if ((w.name == "embed_tokens.weight" && (decoder.unquantized_embeddings || shared_head))
            || (w.name == "lm_head.weight" && decoder.unquantized_lm_head)) {
            w.role = "unquantized_weight";
            w.dtype = decoder.base_dtype.empty() ? "bf16" : decoder.base_dtype;
        }
        w.trainable = trainable;
        graph.work.parameters += w.elements;
        graph.state.push_back(w);
        return w;
    }

    Value
    emit(
        std::string path,
        std::string op,
        std::string kind,
        std::vector<Value> operands,
        Shape output,
        double tensor,
        double scalar,
        Attributes attrs = {},
        std::optional<double> reads = {}
    ) {
        TensorSite& site = graph.sites.emplace_back();
        site.id = graph.sites.size() - 1;
        site.function = "forward";
        site.term = term;
        site.receiver = std::move(path);
        site.op = std::move(op);
        site.kind = std::move(kind);
        site.attributes = std::move(attrs);
        site.inputs = std::move(operands);
        site.output = allocate(std::move(output), "activation", "");
        site.output.producer = site.id;
        if (site.op == "topk") {
            site.output.dtype = "int64";
            site.output.trainable = false;
        }
        TensorWork& work = site.work;
        work.tensor_flops = tensor;
        work.scalar_flops = scalar;
        work.activation_traffic = site.output.elements;
        work.stages = 1;
        for (const auto& operand : site.inputs) {
            if (operand.kind == "parameter")
                work.weight_reads += operand.elements;
            else
                work.activation_traffic += operand.elements;
            if (operand.producer && !std::ranges::contains(site.parents, *operand.producer))
                site.parents.push_back(*operand.producer);
        }
        if (reads)
            work.weight_reads = *reads;
        graph.work.weight_reads += work.weight_reads;
        graph.work.activation_traffic += work.activation_traffic;
        graph.work.tensor_flops += tensor;
        graph.work.scalar_flops += scalar;
        graph.work.stages += 1;
        return site.output;
    }

    Value
    norm(const std::string& path, const Value& x) {
        return emit(
            path,
            "rms_norm",
            "norm",
            {x},
            x.shape,
            0,
            6 * x.elements,
            {{"normalized_shape", std::to_string(x.shape.back())}}
        );
    }

    Value
    linear(
        const std::string& path,
        const Value& x,
        Count width,
        Attributes attrs = {},
        std::optional<Value> tied = {}
    ) {
        const Value w = tied ? *tied : weight(path + ".weight", {width, x.shape.back()});
        Shape out = x.shape;
        out.back() = width;
        return emit(
            path,
            "linear",
            "gemm",
            {x, w},
            std::move(out),
            2 * x.elements * width,
            0,
            std::move(attrs)
        );
    }

    Value
    append(const std::string& path, const Value& current, std::size_t axis) {
        if (s == t)
            return current;
        Shape full = current.shape;
        full[axis] = s - t;
        Value past = input(path + ".past", full);
        full[axis] = s;
        return emit(
            path,
            "cat",
            "copy",
            {past, current},
            full,
            0,
            0,
            {{"dim", std::to_string(axis)}}
        );
    }

    Value
    heads(const Value& x, Count groups, Count width) const {
        const Count length = x.shape.at(1);
        return view(
            view(x, {b, length, groups, width}, "reshape"),
            {b, groups, length, width},
            "transpose",
            {{"dim0", "1"}, {"dim1", "2"}}
        );
    }

    Value
    rotary(const std::string& path, const Value& x, Count width) {
        return emit(
            path,
            "rotary",
            "pointwise",
            {x},
            x.shape,
            0,
            6 * x.elements * width / x.shape.back(),
            {{"rotary_dim", std::to_string(width)}}
        );
    }

    Value
    attention(const std::string& path, const Value& x, Count window) {
        Value q, k, value;
        const Count kv = shape.kv_heads();
        Count key = shape.head_dim();
        Attributes options{
            {"is_causal", "True"},
            {"bottom_right", s > t ? "True" : "False"},
            {"sliding_window", std::to_string(window)},
            {"sparse_attn_kv_budget", std::to_string(shape.sparse_attn_kv_budget)},
            {"past_tokens", std::to_string(s - t)}
        };
        if (shape.is_mla()) {
            const Count rank = shape.kv_lora_rank;
            const Count rope = shape.rope_width();
            const Count plain = shape.qk_nope_head_dim > 0 ? shape.qk_nope_head_dim : key;
            key = plain + rope;
            options["kv_lora_rank"] = std::to_string(rank);
            options["qk_rope_head_dim"] = std::to_string(rope);
            Value queries = shape.q_lora_rank > 0
                                ? linear(
                                      path + ".q_b_proj",
                                      linear(path + ".q_a_proj", x, shape.q_lora_rank),
                                      h * key
                                  )
                                : linear(path + ".q_proj", x, h * key);
            q = rotary(path + ".q_rope", heads(queries, h, key), rope);
            // The retained prefix has one compressed latent and a shared
            // positional key per token. Expand after joining the prefix.
            const Value compact =
                append(path + ".latent", linear(path + ".kv_a_proj", x, rank + rope), 1);
            const Value latent =
                view(compact, {b, s, rank}, "slice", {{"dim", "2"}, {"end", std::to_string(rank)}});
            const Value position = view(
                compact,
                {b, 1, s, rope},
                "slice",
                {{"dim", "2"}, {"start", std::to_string(rank)}}
            );
            const Value projected =
                heads(linear(path + ".kv_b_proj", latent, h * (plain + v)), h, plain + v);
            const Value core = view(
                projected,
                {b, h, s, plain},
                "slice",
                {{"dim", "3"}, {"end", std::to_string(plain)}}
            );
            k = core;
            if (rope) {
                const Value rotated = rotary(path + ".k_rope", position, rope);
                k = emit(
                    path + ".key",
                    "cat",
                    "copy",
                    {core, view(rotated, {b, h, s, rope}, "expand")},
                    {b, h, s, key},
                    0,
                    0,
                    {{"dim", "3"}}
                );
            }
            value = view(
                projected,
                {b, h, s, v},
                "slice",
                {{"dim", "3"}, {"start", std::to_string(plain)}}
            );
        } else {
            q = rotary(path + ".q_rope", heads(linear(path + ".q_proj", x, h * key), h, key), key);
            k = rotary(
                path + ".k_rope",
                heads(linear(path + ".k_proj", x, kv * key), kv, key),
                key
            );
            k = append(path + ".key", k, 2);
            value = append(path + ".value", heads(linear(path + ".v_proj", x, kv * v), kv, v), 2);
            options["enable_gqa"] = h == kv ? "False" : "True";
        }
        // Query i sees min(past+i, window, sparse budget) positions.
        Count cap = s;
        if (window)
            cap = std::min(cap, window);
        if (shape.sparse_attn_kv_budget)
            cap = std::min(cap, Count(shape.sparse_attn_kv_budget));
        const double rising = cap > s - t ? double(cap - (s - t)) : 0.;
        const double pairs =
            double(b)
            * h
            * (rising * (double(s - t) + (rising + 1.) / 2.) + (double(t) - rising) * cap);
        const Value y = emit(
            path + ".sdpa",
            "scaled_dot_product_attention",
            "sdpa",
            {q, k, value},
            {b, h, t, v},
            2 * pairs * (key + v),
            6 * pairs,
            std::move(options)
        );
        const Value flat = view(
            view(y, {b, t, h, v}, "transpose", {{"dim0", "1"}, {"dim1", "2"}}),
            {b, t, h * v},
            "reshape"
        );
        return linear(path + ".o_proj", flat, d);
    }

    Value
    recurrent(const std::string& path, const Value& x) {
        const Count width = shape.ssm_inner_size;
        const Count state = Count(arch.mixer.state_elements);
        std::vector<Value> operands{x, weight(path + ".projections", {4, width, d})};
        if (state)
            operands.push_back(input(path + ".state", {b, state}, "fp32"));
        // ModelShape supplies total projection and persistent-state extents;
        // it does not prescribe a particular fused gated scan kernel.
        return emit(
            path,
            "state_space_scan",
            "scan",
            std::move(operands),
            x.shape,
            8 * x.elements * width,
            6. * b * t * state,
            {{"state_elements", std::to_string(state)},
             {"state_heads", std::to_string(shape.ssm_heads)}}
        );
    }

    Value
    mlp(const std::string& path,
        const Value& x,
        Count width,
        const Experts* experts = nullptr,
        const Value* routes = nullptr) {
        const Count matrices = shape.mlp_matrices;
        const Count total = experts ? experts->total : 1;
        const Count selected = experts ? experts->selected : 1;
        const double rows = double(b) * t * selected;
        const double touched = std::min(double(total), rows);
        const auto project = [&](const std::string& label, const Value& arg, Count n) {
            if (!experts)
                return linear(path + label, arg, n);
            const Value bank = weight(path + label + ".weight", {total, n, arg.shape.back()});
            return emit(
                path + label,
                "grouped_linear",
                "gemm",
                {arg, bank, *routes},
                {b, t, selected, n},
                2 * rows * n * arg.shape.back(),
                0,
                experts->attributes(),
                touched * n * arg.shape.back()
            );
        };
        Value y;
        const Shape out = experts ? Shape{b, t, selected, d} : x.shape;
        if (matrices == 2 || matrices == 3) {
            y = project(".up_proj", x, width);
            if (matrices == 3) {
                const Value gate = project(".gate_proj", x, width);
                y = emit(
                    path + ".activation",
                    "gated_activation",
                    "pointwise",
                    {gate, y},
                    y.shape,
                    0,
                    5 * y.elements
                );
            } else {
                y = emit(
                    path + ".activation",
                    "activation",
                    "pointwise",
                    {y},
                    y.shape,
                    0,
                    4 * y.elements
                );
            }
            y = project(".down_proj", y, d);
        } else {
            // A custom count does not identify a hidden wiring diagram.
            // Retain the total bank and work as one semantic operation.
            std::vector<Value> args{x, weight(path + ".weight", {total, matrices, width, d})};
            if (routes)
                args.push_back(*routes);
            y = emit(
                path,
                "feed_forward",
                "gemm",
                std::move(args),
                out,
                2. * rows * matrices * width * d,
                4. * rows * width,
                {{"mlp_matrices", std::to_string(matrices)}},
                touched * matrices * width * d
            );
        }
        return y;
    }

    Value
    feed_forward(const std::string& path, const Value& x, Count index) {
        const Count first = shape.first_k_dense_replace;
        if (!shape.is_moe() || index < first || (index - first) % shape.moe_layer_freq)
            return mlp(path, x, shape.d_ff);
        const Experts experts{
            arch.ff.experts,
            arch.ff.selected,
            Count(arch.ff.expert_width),
            shape.mlp_matrices == 3
        };
        term = 3;
        const Value scores = linear(path + ".router", x, experts.total, experts.attributes());
        const Value routes = emit(
            path + ".topk",
            "topk",
            "reduction",
            {scores},
            {b, t, experts.selected},
            0,
            scores.elements,
            experts.attributes()
        );
        term = 4;
        const Value active = mlp(path + ".experts", x, experts.width, &experts, &routes);
        Value y = emit(
            path + ".combine",
            "expert_reduce",
            "reduction",
            {active, routes, scores},
            x.shape,
            0,
            2 * active.elements,
            experts.attributes()
        );
        if (arch.ff.shared) {
            const auto shared =
                mlp(path + ".shared", x, arch.ff.shared * Count(arch.ff.shared_width));
            y = emit(path + ".merge", "add", "pointwise", {y, shared}, x.shape, 0, x.elements);
        }
        return y;
    }

    void
    storage_peak() {
        // A view keeps its original producer live. Inputs enter together;
        // releases follow the last consumer after that site's allocation.
        std::vector<std::size_t> last(next_storage);
        for (const auto& site : graph.sites) {
            last[site.output.storage] = site.id;
            for (const auto& arg : site.inputs)
                last[arg.storage] = site.id;
        }
        std::vector<double> release(graph.sites.size());
        double live = 0.;
        for (const auto& input : graph.inputs) {
            live += input.elements;
            release[last[input.storage]] += input.elements;
        }
        for (const auto& site : graph.sites)
            release[last[site.output.storage]] += site.output.elements;
        for (const auto& site : graph.sites) {
            live += site.output.elements;
            graph.work.peak_activations = std::max(graph.work.peak_activations, live);
            live -= release[site.id];
        }
    }

public:
    Forward(const planning::DecoderIR& model, const Dimensions& dims)
        : decoder(model),
          shape(model.shape),
          arch(shape.architecture()),
          b(dimension(dims, "B", 1)),
          t(dimension(dims, "T", 1)),
          s(dimension(dims, "S", t)),
          d(shape.d_model),
          h(shape.n_q_heads),
          v(shape.value_head_dim()),
          full_logits(
              shape.prefill_full_logits
              || (dims.contains("full_logits") && dims.at("full_logits") != 0.)
          ) {
        if (shape.full_attention_interval <= 0 || shape.moe_layer_freq <= 0)
            throw std::invalid_argument("Decoder layer periods must be positive");
        if (s < t)
            throw std::invalid_argument("Decoder context S must include T new tokens");
    }

    TensorInvocation
    build() {
        const Count vocabulary = shape.vocab_size;
        const Value table = weight("embed_tokens.weight", {vocabulary, d});
        if (shape.vision_params)
            weight("vision.weight", {Count(shape.vision_params)}, false);
        const Value tokens = input("tokens", {b, t}, "int64");
        Value x = emit(
            "embed_tokens",
            "embedding",
            "copy",
            {tokens, table},
            {b, t, d},
            0,
            0,
            {},
            double(b) * t * d
        );
        if (shape.ngram_params && shape.ngram_lookup_rows_per_tok) {
            const Value rows =
                input("ngram.rows", {b, t, Count(shape.ngram_lookup_rows_per_tok), d});
            x = emit(
                "ngram",
                "lookup_merge",
                "reduction",
                {x, rows},
                x.shape,
                0,
                rows.elements,
                {{"host_table_elements", std::to_string(shape.ngram_params)}}
            );
        }
        const Count depth = arch.mixer.global_layers + arch.mixer.sliding_layers;
        Count attn = 0;
        for (Count i = 0; i < arch.mixer.layers; ++i) {
            term = 2;
            const std::string layer = "layers." + std::to_string(i);
            const Value z = norm(layer + ".attn_norm", x);
            Value y;
            if ((i + 1) % shape.full_attention_interval == 0) {
                ++attn;
                // An explicit count overrides the periodic schedule. Space
                // those global layers uniformly; otherwise preserve the
                // model's one-based period including an incomplete tail.
                const bool periodic = arch.mixer.window
                                      && !shape.num_full_layers
                                      && !shape.num_sliding_layers
                                      && shape.sliding_window_pattern >= 2;
                const bool global =
                    periodic ? attn % std::min(depth, Count(shape.sliding_window_pattern)) == 0
                             : (attn * arch.mixer.global_layers / depth)
                                   != ((attn - 1) * arch.mixer.global_layers / depth);
                y = attention(layer + ".attention", z, global ? 0 : arch.mixer.window);
            } else {
                y = recurrent(layer + ".mixer", z);
            }
            x = emit(
                layer + ".attention_residual",
                "add",
                "pointwise",
                {x, y},
                x.shape,
                0,
                x.elements
            );
            term = 4;
            if (shape.d_ff || shape.is_moe()) {
                const Value f = feed_forward(layer + ".ffn", norm(layer + ".ffn_norm", x), i);
                x = emit(
                    layer + ".ffn_residual",
                    "add",
                    "pointwise",
                    {x, f},
                    x.shape,
                    0,
                    x.elements
                );
            }
        }
        term = 6;
        x = norm("norm", x);
        if (!full_logits)
            x = view(x, {b, d}, "select", {{"dim", "1"}, {"index", "-1"}});
        graph.outputs.push_back(linear(
            "lm_head",
            x,
            vocabulary,
            {},
            shape.tie_word_embeddings ? std::optional{table} : std::nullopt
        ));
        storage_peak();
        return std::move(graph);
    }
};
} // namespace

performance::TensorInvocation
decoder_graph(const planning::DecoderIR& decoder, const performance::Dimensions& dimensions) {
    return Forward(decoder, dimensions).build();
}
} // namespace proofline::application::serving
