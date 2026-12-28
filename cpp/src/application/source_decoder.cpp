#include "proofline/application/source_decoder.hpp"

#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/transformation/deployment_analysis.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>
#include <utility>

namespace proofline::application::serving {
namespace {
using namespace semantics;
using planning::ModelShape;
using Size = ModelShape::Size;
using transformation::deploy::Analysis;

Size
extent(const ValueType& type, std::size_t rank, std::size_t axis) {
    if (!type.shape || type.shape->size() != rank)
        return 0;
    return std::max<Size>(0, integer((*type.shape)[axis]).value_or(0));
}

// Each declaration has a single linked body even when called by many layers.
// Reject recurrent weight sharing: ModelShape represents distinct layer state.
Size
instances(const Analysis& analysis, const Function& fn) {
    if (fn.symbol == analysis.linked.roots.front())
        return 1;
    Size total = 0;
    for (const Invocation& site : analysis.invocations(fn.symbol)) {
        if (!site.exact
            || site.count != site.owners
            || site.count > static_cast<std::size_t>(std::numeric_limits<Size>::max() - total))
            return 0;
        total += static_cast<Size>(site.count);
    }
    return total;
}

struct Matrix {
    Size input, output;
    std::string state;
    bool last;
};

struct Body {
    std::map<Id, Matrix> linear;
    std::map<std::string, std::pair<Size, Size>> tables;
};

// A symbolic token dimension leaves x[:, -1:, :] typed as min(T,1).
// The serving request always has a positive prompt.
bool
last_row(const Function& fn, Id projection) {
    const Term* op = selection::find(fn, projection);
    if (!op || op->inputs.empty())
        return false;
    const auto* input = selection::find(fn, op->inputs.front());
    if (!input)
        return false;
    const auto axes = selection::indices(fn, *input);
    if (axes.size() < 2)
        return false;
    const Term& slice = selection::definition(fn, axes[1]);
    return slice.op == "slice"
           && slice.inputs.size() == 1
           && selection::integer(fn, selection::bound(fn, slice, "lower")) == -1;
}

// Use the state addresses of the computational projection. A Sequential can
// contribute several matrices at one lexical call. Parameter aliases remain
// observable for the tied token table and language head.
Body
matrices(const Analysis& analysis, const Function& fn) {
    const auto& math = analysis.computation(fn);
    const auto& members = analysis.facts_for(fn).members;
    Body body;
    const auto collect = [&](Id id,
                             const ValueType& output,
                             const StateRead& weight,
                             bool embedding,
                             bool transposed) {
        const auto bound = members.find(weight.member);
        const auto& type = bound == members.end() ? weight.type : bound->second;
        const Size rows = extent(type, 2, transposed ? 1 : 0);
        const Size cols = extent(type, 2, transposed ? 0 : 1);
        if (embedding) {
            if (output.shape && output.shape->size() == 3)
                body.tables.emplace(weight.member, std::pair{rows, cols});
            return;
        }
        const bool last =
            output.shape
            && (output.shape->size() == 2 || extent(output, 3, 1) == 1 || last_row(fn, id));
        body.linear.emplace(id, Matrix{cols, rows, weight.member, last});
    };
    for (const auto& [id, step] : math.steps) {
        if ((step.op != "linear" && step.op != "embedding") || !step.wrappers.empty())
            continue;
        for (const auto input : step.inputs)
            if (const auto* weight = math.state(input); weight && weight->role == "weight")
                collect(id, step.type, *weight, step.op == "embedding", false);
    }
    for (const auto& term : fn.terms) {
        if (term.op == "embedding") {
            const auto slot = option_slot(term, "weight");
            if (slot && *slot < term.inputs.size())
                if (const auto* weight = math.state(term.inputs[*slot]))
                    collect(term.id, term.type, *weight, true, false);
        } else if (is_projection(term)) {
            if (const auto map = state_projection(term, math, analysis.definitions(fn)))
                collect(term.id, term.type, *math.state(map->weight), false, map->transpose);
        }
    }
    return body;
}

// The first projections reached from a result define its matrix inputs.
// Keep the intervening shape views to resolve symbolic rotary widths.
std::set<Id>
producers(const Definitions& defs, const Body& body, std::span<const Id> results) {
    std::set<Id> visited;
    std::vector<Id> pending(results.begin(), results.end());
    while (!pending.empty()) {
        const Id id = pending.back();
        pending.pop_back();
        if (!visited.insert(id).second || body.linear.contains(id))
            continue;
        if (const auto it = defs.find(id); it != defs.end()) {
            const auto& node = *it->second;
            if (node.op != "shape" && node.op != "size" && node.op != "attribute")
                pending.insert(pending.end(), node.inputs.begin(), node.inputs.end());
        }
    }
    return visited;
}

// Specialize only the evaluation contract: module.training is false, an
// omitted optional forward argument keeps its None default, and the linked
// SDPA capability selects the fused implementation over its manual fallback.
std::optional<bool>
inference_guard(const Analysis& analysis, const Function& fn, const Term& test) {
    if (selection::owner_member(fn, test, "training"))
        return false;
    const auto name = option(test, "name");
    if (selection::owner_member(fn, test, name)) {
        const auto* field = analysis.modules().field(receiver_type(fn), name);
        if (field
            && option(field->attributes, "capability")
                   == "torch.nn.functional.scaled_dot_product_attention")
            return true;
    }
    if (fn.symbol == analysis.linked.roots.front()
        && (test.op == "is" || test.op == "is_not")
        && test.inputs.size() == 2) {
        const auto& argument = selection::definition(fn, test.inputs[0]);
        const auto parameter = std::string(option(argument, "name"));
        const auto& facts = analysis.facts_for(fn);
        const auto supplied = facts.inputs.find(parameter);
        if (argument.op == "argument"
            && option(argument, "default") == "None"
            && (supplied == facts.inputs.end() || !supplied->second.shape)
            && !facts.bindings.contains(parameter)
            && none(selection::definition(fn, test.inputs[1])))
            return test.op == "is";
    }
    return {};
}

// A matrix census is meaningful only when the projected operations execute
// on every serving request and contribute to the returned values. The linked
// ModuleList trip count is accounted for separately by instances().
bool
complete(const Analysis& analysis, const Function& fn, Body& body) {
    const auto& defs = analysis.definitions(fn);
    const auto& math = analysis.computation(fn);
    const auto live = producers(defs, {}, fn.outputs);
    std::set<Id> inactive;
    std::set<Id> conditional;
    for (const auto& block : fn.blocks) {
        if (!block.id)
            continue;
        if (inactive.contains(block.parent)) {
            inactive.insert(block.id);
            continue;
        }
        if (conditional.contains(block.parent)
            || !block.condition
            || (block.kind != "then" && block.kind != "else")) {
            conditional.insert(block.id);
            continue;
        }
        const auto guard =
            inference_guard(analysis, fn, selection::definition(fn, *block.condition));
        if (!guard)
            conditional.insert(block.id);
        else if (*guard != (block.kind == "then"))
            inactive.insert(block.id);
    }
    std::erase_if(body.linear, [&](const auto& item) {
        const auto* origin = selection::find(fn, math.origin(item.first));
        return origin && inactive.contains(origin->block);
    });
    for (const auto& term : fn.terms) {
        if (inactive.contains(term.block)) {
            if (term.op == "scaled_dot_product_attention")
                return false;
            continue;
        }
        const bool call = term.op == "call_module" || term.op == "call" || term.op == "call_method";
        const bool sdpa = term.op == "scaled_dot_product_attention";
        if (is_projection(term) && !body.linear.contains(term.id))
            return false;
        if (call && !analysis.linked_function(term.target)) {
            const auto* invocation = math.call(term.id);
            if (!invocation || invocation->steps.empty())
                return false;
            for (const Id step : invocation->steps) {
                const auto* op = math.step(step);
                if (!op || (op->op.empty() && !analysis.linked_function(op->target + ".forward")))
                    return false;
            }
        }
        // Rotary and head expansion helpers can take alternative paths
        // without changing the enclosing projection count.
        if (term.op == "return"
            && fn.owner.empty()
            && body.linear.empty()
            && fn.symbol != analysis.linked.roots.front())
            continue;
        if (!call
            && !sdpa
            && !body.linear.contains(term.id)
            && term.op != "embedding"
            && term.op != "return")
            continue;
        if (term.op != "return" && !live.contains(term.id))
            return false;
        if (!conditional.contains(term.block))
            continue;
        const auto block = std::ranges::find(fn.blocks, term.block, &Block::id);
        if (block != fn.blocks.end()
            && block->kind == "for"
            && !block->parent
            && term.op == "call_module"
            && term.receiver.contains("[*]")
            && analysis.linked_function(term.target))
            continue;
        return false;
    }
    return true;
}

bool
embedding(const Analysis& analysis, const Function& fn, Body& body, ModelShape& shape) {
    const auto visible = producers(analysis.definitions(fn), body, fn.outputs);
    std::string head, table;
    for (auto it = body.linear.begin(); it != body.linear.end();) {
        const Matrix& map = it->second;
        const auto found = std::ranges::find_if(body.tables, [&](const auto& item) {
            return item.second == std::pair{map.output, map.input};
        });
        if (found == body.tables.end() || !visible.contains(it->first)) {
            ++it;
            continue;
        }
        if (!head.empty() && head != map.state)
            return false;
        if (head.empty())
            shape.prefill_full_logits = true;
        head = map.state;
        table = found->first;
        shape.prefill_full_logits &= !map.last;
        shape.vocab_size = map.output;
        shape.d_model = map.input;
        it = body.linear.erase(it);
    }
    if (!shape.vocab_size || !shape.d_model)
        return false;
    const auto alias = [&](const std::string& slot) {
        const auto* field = analysis.modules().field(receiver_type(fn), slot);
        return field ? option(field->attributes, "alias") : std::string_view{};
    };
    shape.tie_word_embeddings = head == table || alias(head) == table || alias(table) == head;
    return true;
}

// A same-width projection in a residual branch is not an output projection.
// Stop the forward walk at the first state projection on each data path.
std::optional<Id>
attention_output(const transformation::deploy::DefUse& uses, const Body& body, Id attention) {
    std::set<Id> reached;
    std::optional<Id> output;
    std::vector<Id> pending{attention};
    while (!pending.empty()) {
        const Id id = pending.back();
        pending.pop_back();
        if (!reached.insert(id).second)
            continue;
        for (const auto* use : uses.users(id)) {
            if (body.linear.contains(use->id)) {
                if (output && *output != use->id)
                    return {};
                output = use->id;
            } else if (use->op != "size" && use->op != "shape" && use->op != "attribute") {
                pending.push_back(use->id);
            }
        }
    }
    return output;
}

// Walk backwards through reshape, rotary helpers, tuples and GQA expansion.
// Count each input projection once, whether Q/K/V are packed or separate.
// Keys have already been repeated at the SDPA site in some implementations;
// reconstruct their stored head count from the original projection widths.
bool
attention(
    const Analysis& analysis,
    const Function& fn,
    const Term& term,
    Body& body,
    ModelShape& shape,
    Size count
) {
    const auto& defs = analysis.definitions(fn);
    std::array<Id, 8> args;
    if (!bind_operands(term, args)
        || operand(defs, term, args[5], "is_causal") != "True"
        || !none(defs, args[3])
        || !defs.contains(args[0])
        || !defs.contains(args[1])
        || !defs.contains(args[2]))
        return false;
    const auto& query = defs.at(args[0])->type;
    const Size heads = extent(query, 4, 1);
    Size key = extent(query, 4, 3);
    const Size value = extent(defs.at(args[2])->type, 4, 3);
    constexpr Size limit = std::numeric_limits<Size>::max();
    if (!heads || !value || value > limit / heads)
        return false;

    const auto visited = producers(defs, body, std::span(args).first<3>());
    std::vector<Size> projected;
    Size total = 0;
    for (const Id id : visited) {
        const auto item = body.linear.find(id);
        if (item == body.linear.end())
            continue;
        const auto& matrix = item->second;
        if (matrix.input != shape.d_model || !matrix.output || matrix.output > limit - total)
            return false;
        projected.push_back(matrix.output);
        total += matrix.output;
        body.linear.erase(item);
    }
    // A rotary helper can leave a symbolic flatten after a concrete
    // [B,T,H,D] view (e.g. 2*((64*B*T)//(16*B*T))). Recover D only when
    // the query-head views agree. Neither B nor T is a static model fact.
    if (!key) {
        for (const Id id : visited) {
            const auto found = defs.find(id);
            if (found == defs.end())
                continue;
            const auto& node = *found->second;
            if ((node.op == "view" || node.op == "reshape") && extent(node.type, 4, 2) == heads) {
                const Size width = extent(node.type, 4, 3);
                if (width && key && key != width)
                    return false;
                if (width)
                    key = width;
            }
        }
    }
    if (!key || key > limit / heads || key > limit - value)
        return false;
    const Size kv = total - heads * key;
    if (kv <= 0 || kv % (key + value))
        return false;
    const Size groups = kv / (key + value);
    if (heads % groups)
        return false;
    // SDPA receives either raw grouped lanes or an expanded view.
    const auto& keys = defs.at(args[1])->type;
    const auto& values = defs.at(args[2])->type;
    const Size physical = extent(keys, 4, 1);
    if ((physical != heads && physical > 1 && operand(defs, term, args[7], "enable_gqa") != "True")
        || (physical != groups && physical != heads)
        || extent(values, 4, 1) != physical
        || (extent(keys, 4, 3) && extent(keys, 4, 3) != key))
        return false;
    std::vector<Size> expected{heads * key, groups * key, groups * value};
    std::ranges::sort(projected);
    std::ranges::sort(expected);
    if (projected.size() != 1
        && projected != expected
        && !(projected.size() == 2 && std::ranges::find(projected, heads * key) != projected.end()))
        return false;
    const auto out = attention_output(analysis.def_use(fn), body, term.id);
    if (!out || count > limit - shape.n_layers)
        return false;
    const auto& projection = body.linear.at(*out);
    if (projection.input != heads * value || projection.output != shape.d_model)
        return false;
    body.linear.erase(*out);
    if (shape.n_layers
        && (shape.n_q_heads != heads
            || shape.n_kv_heads != groups
            || shape.d_head != key
            || shape.d_head_v != value))
        return false;
    shape.n_layers += count;
    shape.n_q_heads = heads;
    shape.n_kv_heads = groups;
    shape.d_head = key;
    shape.d_head_v = value;
    return true;
}

} // namespace

std::optional<ModelShape>
source_decoder(const Linkage& linked) {
    if (linked.roots.size() != 1
        || !std::ranges::any_of(linked.program.functions, [](const Function& fn) {
               return std::ranges::contains(fn.terms, "scaled_dot_product_attention", &Term::op);
           }))
        return {};
    // Borrow the shared call multiplicity and semantic state analyses without
    // requesting tensor rewrites, kernel candidates, or a hardware target.
    const transformation::tensor_ir::Module module;
    const transformation::rewrites::RewritePolicy policy;
    const transformation::deploy::Settings settings{.inference = true};
    const Analysis analysis(linked.program, linked, module, policy, settings);
    ModelShape shape{};
    std::map<std::pair<Size, Size>, Size> residual;
    for (const auto& fn : linked.program.functions | std::views::reverse) {
        if (option(fn.attributes, "trace.scope") == "prefix")
            throw std::invalid_argument(
                fn.symbol + ": partial trace; capture the complete execution"
            );
        Body body = matrices(analysis, fn);
        if (!complete(analysis, fn, body))
            return {};
        if (fn.symbol == linked.roots.front() && !embedding(analysis, fn, body, shape))
            return {};
        const Size count = instances(analysis, fn);
        for (const auto& term : fn.terms)
            if (term.op == "scaled_dot_product_attention"
                && (!count || !attention(analysis, fn, term, body, shape, count)))
                return {};
        for (const auto& [id, matrix] : body.linear) {
            Size& n = residual[{matrix.input, matrix.output}];
            if (!count || count > std::numeric_limits<Size>::max() - n)
                return {};
            n += count;
        }
    }
    if (!shape.n_layers || !shape.d_model)
        return {};
    // An attention-only decoder has no FFN weights or activation work.
    if (residual.empty()) {
        shape.mlp_matrices = 2;
        return shape;
    }
    // A dense MLP has one expansion (two for gated activations) and one
    // contraction per layer. Reject unmatched projections or mixed widths.
    for (const auto& [dims, n] : residual)
        if (dims.first == shape.d_model)
            shape.d_ff = dims.second;
    if (!shape.d_ff)
        return {};
    const auto up = residual.find({shape.d_model, shape.d_ff});
    const auto down = residual.find({shape.d_ff, shape.d_model});
    if (down == residual.end()
        || up->second % shape.n_layers
        || (up == down ? residual.size() != 1
                       : (residual.size() != 2 || down->second != shape.n_layers)))
        return {};
    shape.mlp_matrices = up->second / shape.n_layers + (up != down);
    if (shape.mlp_matrices != 2 && shape.mlp_matrices != 3)
        return {};
    return shape;
}

std::optional<planning::DecoderIR>
compact_decoder(const semantics::Program& program, const semantics::LinkRequest& link) {
    auto decoder = planning::read_decoder(program, link.entry);
    if (decoder && (!link.inputs.empty() || !link.members.empty() || !link.bindings.empty()))
        throw std::invalid_argument(
            "Decoder dimensions are fixed by the Semantic IR; use batch_size, prompt_len, "
            "context_len and gen_len for the workload"
        );
    return decoder;
}

std::optional<DecoderBinding>
bind_decoder(
    const semantics::Program& program,
    const semantics::Linkage& linked,
    const semantics::LinkRequest& link
) {
    if (const auto shape = source_decoder(linked))
        return DecoderBinding{*shape, {}};
    // Try the token convention only when no declared shape would change.
    // The inferred fact becomes visible only after matching the full decoder.
    if (!link.inputs.empty() || linked.roots.size() != 1
        || !std::ranges::any_of(linked.program.functions, [](const Function& fn) {
               return std::ranges::contains(fn.terms, "scaled_dot_product_attention", &Term::op);
           }))
        return {};
    const auto* entry = Modules(linked.program).function(linked.roots.front());
    if (!entry || parameters(*entry).empty())
        return {};
    const std::string tokens = parameters(*entry).front();
    const auto arg = std::ranges::find_if(entry->terms, [&](const Term& term) {
        return term.op == "argument" && option(term, "name") == tokens;
    });
    if (arg == entry->terms.end() || arg->type.shape)
        return {};
    LinkRequest inferred = link;
    inferred.inputs[tokens] = {Shape{"B", "T"}, "int64"};
    if (const auto shape = source_decoder(link_program(program, inferred)))
        return DecoderBinding{*shape, std::move(inferred.inputs)};
    return {};
}

} // namespace proofline::application::serving
