#include "proofline/performance/tensor_work.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace proofline::performance {
double
fixed_width(std::string_view dtype) noexcept {
    dtype = semantics::element_name(dtype);
    if (dtype == "bool" || dtype == "int8" || dtype == "uint8")
        return 1.;
    if (dtype == "int16" || dtype == "uint16")
        return 2.;
    if (dtype == "int32" || dtype == "uint32")
        return 4.;
    if (dtype == "int64" || dtype == "uint64")
        return 8.;
    return 0.;
}

double
TensorDemand::peak_bytes(double activation_bytes) const {
    if (live_sets.empty())
        return peak_activations * activation_bytes;
    double peak = 0.;
    for (const auto& [elements, bytes] : live_sets)
        peak = std::max(peak, elements * activation_bytes + bytes);
    return peak;
}

namespace {
using namespace semantics;
using Slot = std::size_t;
using Text = std::string_view;

struct Measure {
    expression::Expression formula;
    std::string site;
    bool predicate{};
    TensorDemand coefficient;
    std::optional<std::size_t> decode_degree;
};

// A view changes the element count of an operand, but its last reader
// extends the lifetime of the underlying storage, not a new allocation.
struct Value {
    Slot elements{};
    std::optional<Slot> activation;
    bool buffer{};
    Slot port{};
    double fixed{};

    [[nodiscard]] Value
    view(Slot size) const {
        return {size, activation, buffer, port, fixed};
    }
};

struct Lifetime {
    Slot elements, first, last;
    double fixed;
};

struct Event {
    Slot elements;
    bool allocate;
    double fixed;
};

struct Charge {
    Slot measure;
    double TensorDemand::*quantity;
    double factor;
};

// Shapes in this private projection contain tape slots until evaluation.
// Serving sweeps retain just aggregate expressions; per-invocation queries
// additionally retain ports and the sparse costs at each execution site.
struct Projection {
    TensorInvocation graph;
    std::vector<std::vector<Charge>> costs;
    std::vector<TensorValue> ports;
    std::map<Slot, Slot> storage_sizes;
    Slot storage{};
};

struct Schedule {
    std::optional<Projection> projection;
    std::vector<std::string> columns, column_sites;
    std::set<std::string, std::less<>> state_dimensions;
    std::map<std::string, TensorProgram::Growth, std::less<>> growth;
    std::map<std::string, std::vector<std::string>, std::less<>> predicates;
    std::vector<Measure> measures;
    std::vector<Event> events;
    bool mixed{};
    TensorProgram::Growth decode_growth{};
    std::size_t stages{};
    double invocations{};
    std::optional<double> captured_parameters;
};

bool
one_of(Text op, std::initializer_list<Text> values) {
    return std::ranges::contains(values, op);
}

std::string
product(const Shape& shape) {
    if (shape.empty())
        return "1";
    std::string text;
    for (const auto& dim : shape) {
        if (!text.empty())
            text += '*';
        text += "(" + dim + ")";
    }
    return text;
}

class Lowering {
public:
    explicit Lowering(const Linkage& linkage, bool details)
        : modules_(linkage.program) {
        if (details) schedule_.projection.emplace();
        for (const auto& item : linkage.functions)
            summaries_.emplace(item.symbol, &item);
        for (const auto& edge : linkage.calls)
            if (!edge.target.empty())
                calls_.emplace(std::pair{Text(edge.caller), edge.site}, &edge);
    }

    Schedule
    lower(const Linkage& linked) {
        if (linked.roots.size() != 1)
            throw std::invalid_argument("tensor work: select one --entry to serve");
        if (const auto* root = modules_.function(linked.roots.front()))
            owner_ = receiver_type(*root);
        const auto& attrs = linked.program.attributes;
        if (option(attrs, "frontend") == "trace") {
            // Legacy traces may record only sliced operands. The captured
            // model boundary still describes the complete resident state.
            const auto bytes = number(option(attrs, "trace.param_bytes"));
            auto width = number(option(attrs, "trace.weight_width"));
            if (!width)
                width = number(option(attrs, "trace.trace_width"));
            if (bytes && width && *width > 0. && *bytes >= 0.)
                schedule_.captured_parameters = *bytes / *width;
        }
        const auto outputs = invoke(linked.roots.front(), {}, {}, {});
        // Prefix diagnostics, side-effect-only modules and identity paths
        // can all carry an observation without a produced tensor.
        const auto* entry = modules_.function(linked.roots.front());
        if (outputs.empty() && (!entry || option(entry->attributes, "trace.scope") != "sample"))
            fail("expected a tensor output");
        for (const auto& output : outputs) {
            consume(output);
            if (auto& detail = schedule_.projection)
                detail->graph.outputs.push_back(detail->ports.at(output.port));
        }
        // Allocate before releasing final operands. The order is fixed by
        // the program; only the sizes change with the workload.
        std::vector<std::vector<Event>> events(2 * (schedule_.stages + 1));
        for (const auto& life : lives_) {
            events[2 * life.first].push_back({life.elements, true, life.fixed});
            events[2 * life.last + 1].push_back({life.elements, false, life.fixed});
        }
        for (const auto& group : events)
            schedule_.events.insert(schedule_.events.end(), group.begin(), group.end());
        for (auto& m : schedule_.measures) {
            using Growth = TensorProgram::Growth;
            for (const auto& name : m.formula.names()) {
                if (m.predicate)
                    schedule_.predicates[name].push_back(m.formula.source());
                if (m.coefficient.parameters || m.coefficient.buffers)
                    schedule_.state_dimensions.emplace(name);
                const std::size_t degree =
                    m.predicate ? 3 : m.formula.nonnegative_degree(name).value_or(3);
                const auto growth = [](std::size_t n) {
                    return n <= 1 ? Growth::Affine : n == 2 ? Growth::Quadratic : Growth::General;
                };
                auto& general = schedule_.growth[name];
                general = std::max(general, growth(degree));
                if (name == "S")
                    schedule_.decode_growth = std::max(
                        schedule_.decode_growth,
                        growth(m.predicate ? degree : m.decode_degree.value_or(degree))
                    );
            }
            m.formula = m.formula.bind(schedule_.columns);
        }
        return std::move(schedule_);
    }

private:
    using Ports = std::map<Text, Value>;
    using Values = std::unordered_map<Id, Value>;
    Modules modules_;
    Text owner_;
    std::map<Text, const FunctionFacts*> summaries_;
    std::map<std::pair<Text, Id>, const CallEdge*> calls_;
    std::map<Text, Computation> computations_;
    std::set<Text> active_;
    std::map<std::string, Value> state_;
    std::map<std::string, Slot> slots_;
    std::vector<Lifetime> lives_;
    // Principal allocation -> aggregate side allocation. Individual tuple
    // projections share that lifetime but retain distinct storage identities.
    std::map<Slot, Value> secondary_;
    std::map<std::pair<Slot, std::string>, Slot> result_storage_;
    std::string site_;
    Schedule schedule_;

    [[noreturn]] void
    fail(const std::string& message) const {
        throw std::invalid_argument("tensor work at " + site_ + ": " + message);
    }

    Slot
    measure(const std::string& text, bool predicate = false) {
        const auto [it, fresh] = slots_.try_emplace(text, schedule_.measures.size());
        if (fresh) {
            auto expr = dimension_expression(text);
            if (!expr)
                fail(
                    "cannot price '" + text + "'; supply concrete --input, --member or --bind facts"
                );
            for (const auto& name : expr->names())
                if (!std::ranges::contains(schedule_.columns, name)) {
                    schedule_.columns.push_back(name);
                    schedule_.column_sites.push_back(site_);
                }
            schedule_.measures.push_back({std::move(*expr), site_});
        }
        schedule_.measures[it->second].predicate |= predicate;
        return it->second;
    }

    void charge(Slot slot, double TensorDemand::*quantity, double factor) {
        schedule_.measures[slot].coefficient.*quantity += factor;
        if (auto& detail = schedule_.projection; detail && quantity != &TensorWork::parameters
            && quantity != &TensorWork::buffers && quantity != &TensorDemand::fixed_buffer_elements
            && quantity != &TensorDemand::fixed_buffer_bytes)
            detail->costs.back().push_back({slot,quantity,factor});
    }

    void fixed_traffic(const Value& value, double visits) {
        if (value.fixed) {
            charge(value.elements, &TensorDemand::fixed_traffic_elements, visits);
            charge(value.elements, &TensorDemand::fixed_traffic_bytes, visits * value.fixed);
        }
    }

    Extents dimensions(const ValueType& type) {
        Extents indices;
        for (const auto& dim : *type.shape)
            indices.push_back(measure(dim));
        return indices;
    }

    static Attributes options(const Function& fn, const Term& term, const std::unordered_map<Id, TensorFacts>& facts) {
        Attributes result = term.attributes;
        for (const auto key : parameter_names(term)) {
            const auto index = option_slot(term, key);
            if (!index || *index >= term.inputs.size())
                continue;
            const auto id = term.inputs[*index];
            if (key == "normalized_shape") {
                // A functional normalization may carry a tuple or a symbolic
                // suffix such as x.shape[-2:], rather than a scalar option.
                const auto shape = facts.find(id);
                if (shape != facts.end() && shape->second.dimensions) {
                    const auto& dims = *shape->second.dimensions;
                    result["normalized_rank"] = std::to_string(dims.size());
                    if (std::ranges::all_of(dims, [](const auto& d) {
                            return semantics::integer(d).has_value();
                        })) {
                        std::string text = "[";
                        for (const auto& d : dims) {
                            if (text.size() > 1)
                                text += ',';
                            text += d;
                        }
                        result["normalized_shape"] = text + ']';
                    }
                    continue;
                }
            }
            if (const auto* operand = selection::find(fn,id)) {
                if (auto value = literal(*operand)) {
                    result[std::string(key)] = *value;
                    continue;
                }
            }
            if (auto it = facts.find(id); it != facts.end() && it->second.scalar)
                result[std::string(key)] = *it->second.scalar;
        }
        for (auto key : {"is_causal","enable_gqa","dropout_p","scale","dim","eps","epsilon","alpha","beta","keepdim","approximate"})
            if (auto value = find_option(term,key))
                result.try_emplace(key,*value);
        // A variadic permute has more arguments than named slots. Retain
        // the complete normalized order, including axes of equal extent.
        if (term.op == "permute" || term.op == "movedim") {
            const auto output = facts.find(term.id);
            if (output != facts.end() && output->second.type.shape) {
                const auto rank = output->second.type.shape->size();
                if (const auto order = refinement::permutation(fn, term, rank)) {
                    std::string dims = "[";
                    for (auto axis : *order) {
                        if (dims.size() > 1)
                            dims += ',';
                        dims += std::to_string(axis);
                    }
                    result["dims"] = dims + ']';
                }
            }
        }
        return result;
    }

    void port(Value& value, const ValueType& type, std::string kind, std::string name,
              const Term& term, bool output = false, std::optional<Slot> alias = {}) {
        auto& detail = *schedule_.projection;
        TensorValue item{dimensions(type),type.dtype,kind,std::move(name),{},
            alias ? detail.ports.at(*alias).storage : detail.storage++};
        if (output) {
            auto& site = detail.graph.sites.back();
            item.producer = site.id;
            site.output = item;
        } else {
            const auto grad = option(term,"requires_grad");
            item.trainable = kind == "parameter" && grad != "False" && grad != "false";
            (kind == "argument" ? detail.graph.inputs : detail.graph.state).push_back(item);
        }
        value.port = detail.ports.size();
        detail.ports.push_back(std::move(item));
    }

    void view(Value& value, const ValueType& type, const Term& term, const Function& fn,
              const std::unordered_map<Id, TensorFacts>& facts) {
        if (auto& detail = schedule_.projection) {
            TensorValue item = detail->ports.at(value.port);
            item.shape = dimensions(type);
            if (!type.dtype.empty()) item.dtype = type.dtype;
            item.views.push_back({term.op,options(fn,term,facts),item.shape});
            value.port = detail->ports.size();
            detail->ports.push_back(std::move(item));
        }
    }

    void site(const Function& fn,const std::string& receiver,const Term& term, const Values& values,
              const std::unordered_map<Id, TensorFacts>& facts, double visits, bool copy) {
        auto& detail = *schedule_.projection;
        auto& sites = detail.graph.sites;
        TensorSite& item = sites.emplace_back();
        item.id = sites.size()-1;
        item.term = term.id;
        item.function = fn.symbol;
        item.receiver = receiver.empty() ? "" : receiver.substr(0,receiver.size()-1);
        if (!option(term, "trace.receiver").empty())
            item.receiver = option(term, "trace.receiver");
        item.op = term.op;
        const auto cls = classify_operator(term.op);
        item.kind = cls == OperatorClass::Product ? "gemm" : cls == OperatorClass::Attention ? "sdpa" :
              convolution_kind(term.op) || term.op=="convolution" ? "conv" :
              term.op.ends_with("_norm") ? "norm" :
              cls == OperatorClass::Reduction || pooling_kind(term.op) || term.op.ends_with("softmax") ? "reduction" :
              copy ? "copy" : "pointwise";
        if (!option(term,"trace.kind").empty()) item.kind = option(term,"trace.kind");
        item.attributes = options(fn,term,facts);
        item.visits = visits;
        item.work.stages = visits;
        auto dependency = [&](const TensorValue& port) {
            if (port.producer && !std::ranges::contains(item.parents,*port.producer))
                item.parents.push_back(*port.producer);
        };
        for (Slot i=0; i<term.inputs.size(); ++i) {
            const auto it = values.find(term.inputs[i]);
            if (it == values.end()) continue;
            auto& input = item.inputs.emplace_back(detail.ports.at(it->second.port));
            for (auto role : parameter_names(term)) {
                if (option_slot(term,role)==i) {
                    input.role=role;
                    break;
                }
            }
            dependency(input);
        }
        for (const Id id : term.dependencies)
            if (auto it = values.find(id); it != values.end())
                dependency(detail.ports.at(it->second.port));
        detail.costs.emplace_back();
    }

    Value
    allocate(Slot size, double fixed, bool input = false) {
        const Slot time = input ? 0 : schedule_.stages;
        lives_.push_back({size, time, time, fixed});
        schedule_.mixed |= fixed != 0.;
        return {size, lives_.size() - 1, false, 0, fixed};
    }

    void
    consume(const Value& value) {
        if (value.activation)
            lives_[*value.activation].last = schedule_.stages;
    }

    // State belongs to an instance path, not its lexical spelling. An alias
    // can name one exact slot (head.weight = table.weight) or redirect an
    // entire receiver, including all of its descendants (other = head).
    std::string
    storage(std::string path) const {
        Text owner = owner_;
        std::set<const Member*> aliases;
        Slot offset = 0;
        while (offset < path.size()) {
            Text rest = Text(path).substr(offset);
            const Member* member = modules_.prefix(owner, rest);
            if (!member)
                break;
            const Slot end = rest.empty() ? path.size() : path.size() - rest.size() - 1;
            const auto alias = option(member->attributes, "alias");
            if (!alias.empty()) {
                if (!aliases.insert(member).second)
                    fail("cyclic state alias at " + path);
                path.replace(offset, end - offset, alias);
            } else {
                if (rest.empty() || member->kind != "module")
                    break;
                owner = member->target;
                offset = end + 1;
            }
        }
        return path;
    }

    // Work on original tensor terms comes from the same semantic equations
    // as source analyze. Composite modules expand into ordinary operations.
    void
    price(
        const Function& fn,
        const Term& term,
        const TensorFacts& result,
        const Attributes& bindings,
        const std::string& receiver,
        Values& values,
        double visits,
        const std::unordered_map<Id, TensorFacts>& facts
    ) {
        const auto& op = term.op;
        const Text name = option(term, "name");
        // Retaining ports is a presentation choice. A sampled execution
        // provides the same work to compact serving sweeps and site queries.
        const bool observed = term.attributes.contains("trace.W_fwd");
        // Checked execution establishes concrete broadcasting and GQA facts.
        // Re-inferring from the canonical positional schema can disagree with
        // a custom dispatch overload or omit its grouped axes.
        if (!observed)
            for (const auto& constraint : result.constraints)
                measure(workload::substitute(constraint, bindings), true);
        if (!result.type.shape && !observed) {
            // Python indexing passes slice descriptors built from scalar
            // bounds. The getitem, not its index tuple, owns the view.
            if (op == "slice"
                && std::ranges::none_of(term.inputs, [&](Id id) { return values.contains(id); }))
                return;
            if (result.scalar
                || result.dimensions
                || one_of(
                    op,
                    {"return",
                     "constant",
                     "member",
                     "attribute",
                     "tuple",
                     "list",
                     "size",
                     "dim",
                     "numel",
                     "stride"}
                ))
                return;
            if (op == "argument")
                fail("missing tensor shape; supply --input " + std::string(name) + "=B,T,width");
            fail("unknown output shape; bind inputs and state, or provide a complete trace");
        }
        auto type = workload::specialize(result.type, bindings);
        if (!type.shape) type.shape = Shape{"0"};
        // A product can hide two negative extents or a bad axis behind
        // a zero-sized axis. Arithmetic dimensions are checked separately.
        for (const auto& dim : *type.shape)
            if (dim.find_first_of("+-*/%(") != dim.npos)
                measure(dim);
        const Slot size = measure(product(*type.shape));
        const double fixed = fixed_width(type.dtype);
        if (op == "trace_result" && !term.inputs.empty()) {
            const Value& primary = values.at(term.inputs.front());
            if (!primary.activation || !secondary_.contains(*primary.activation))
                fail("trace result lacks a recorded auxiliary allocation");
            Value result = secondary_.at(*primary.activation).view(size);
            if (fixed)
                result.fixed = fixed;
            if (auto& detail = schedule_.projection) {
                const auto index = std::string(option(term, "index"));
                const auto [it, fresh] = result_storage_.try_emplace(
                    std::pair{*primary.activation, index}, detail->storage
                );
                if (fresh)
                    ++detail->storage;
                TensorValue item{dimensions(type), type.dtype, "activation", "",
                    detail->ports.at(primary.port).producer, it->second};
                item.role = "result_" + index;
                result.port = detail->ports.size();
                detail->ports.push_back(std::move(item));
            }
            values.emplace(term.id, result);
            return;
        }
        if (op == "argument" || op == "parameter" || op == "buffer") {
            if (term.alias && values.contains(*term.alias)) {
                values[term.id] = values.at(*term.alias).view(size);
                // Repeated reads of a member are identities, not transforms.
                // Keep distinct traced slices even when their extents match.
                const Term* base = selection::find(fn, *term.alias);
                if (!base || facts.at(*term.alias).type.shape != result.type.shape
                    || option(*base, "strides") != option(term, "strides")
                    || option(*base, "storage_offset") != option(term, "storage_offset"))
                    view(values.at(term.id), type, term, fn, facts);
            } else if (op == "argument") {
                values[term.id] = allocate(size, fixed, true);
                if (schedule_.projection) port(values.at(term.id),type,"argument",std::string(name),term);
            } else {
                const auto key = name.empty() ? "%" + std::to_string(term.id) : std::string(name);
                const auto [it, fresh] =
                    state_.try_emplace(storage(receiver + key), Value{size, {}, op == "buffer"});
                if (fresh) {
                    const auto axes = schedule_.measures[size].formula.names();
                    if (op == "parameter") {
                        const auto extent = option(term, "storage_elements");
                        const Slot storage_size = extent.empty() ? size : measure(std::string(extent));
                        charge(storage_size, &TensorWork::parameters, visits);
                    }
                    else if (std::ranges::any_of(axes, [](Text n) {
                                 return one_of(n, {"B", "T", "S"});
                             }))
                        it->second = allocate(size, fixed, true);
                    else {
                        charge(size,&TensorWork::buffers,visits);
                        if (fixed) {
                            it->second.fixed = fixed;
                            charge(size, &TensorDemand::fixed_buffer_elements, visits);
                            charge(size, &TensorDemand::fixed_buffer_bytes, visits * fixed);
                        }
                    }
                    if (schedule_.projection) {
                        port(it->second,type,op,it->first,term);
                        const auto extent = option(term, "storage_elements");
                        if (!extent.empty()) {
                            const Slot key = schedule_.projection->graph.state.back().storage;
                            schedule_.projection->storage_sizes.emplace(key, measure(std::string(extent)));
                        }
                    }
                }
                values[term.id] = it->second;
            }
            return;
        }

        const auto info = resolve_operator(op);
        const bool factory = one_of(op, {"zeros", "ones", "full", "empty",
            "zeros_like", "ones_like", "full_like", "empty_like",
            "new_zeros", "new_ones", "new_full", "new_empty"});
        const bool copy = factory || one_of(
            op,
            {"contiguous",
             "clone",
             "to",
             "_to_copy",
             "type_as",
             "float",
             "double",
             "half",
             "bfloat16",
             "long",
             "int",
             "bool",
             "repeat",
             "repeat_interleave",
             "embedding",
             "index_select",
             "gather",
             "cat",
             "stack"}
        );
        if (term.effect == Effect::Pure
            && !copy
            && ((info && info->view)
                || op == "identity"
                || (term.alias && (eval_identity(op) || op == "trace_view" || op == "getitem")))) {
            if (term.inputs.empty() && !term.alias)
                fail("view requires tensor storage");
            const Id base = term.alias ? *term.alias : term.inputs.front();
            if (!values.contains(base))
                fail("unresolved storage of view");
            values[term.id] = values.at(base).view(size);
            view(values.at(term.id),type,term,fn,facts);
            return;
        }
        if (!observed && option(term, "operand_scope") == "dependencies")
            fail("trace needs ordered tensor operands, not only dependencies");
        if (schedule_.projection) site(fn,receiver,term,values,facts,visits,copy);
        const auto kind = classify_operator(op);
        const bool tensor = kind == OperatorClass::Product
                            || kind == OperatorClass::Attention
                            || op == "convolution"
                            || convolution_kind(op)
                            || one_of(option(term, "trace.kind"), {"gemm", "conv", "sdpa"});
        if (observed) {
            const auto trace = number(option(term, "trace.W_fwd"));
            if (!trace || *trace < 0) fail("invalid observed work");
            charge(measure("1"), tensor ? &TensorWork::tensor_flops : &TensorWork::scalar_flops,*trace);
        } else if (kind == OperatorClass::Attention) {
            // The semantic shape pass gives the dense product. The execution
            // model counts only unmasked QK, PV and softmax positions.
            const auto key = option_slot(term, "key");
            if (!key || *key >= term.inputs.size())
                fail("missing key for attention");
            const auto& shape = facts.at(term.inputs[*key]).type.shape;
            if (!shape || shape->size() < 2 || type.shape->size() < 2)
                fail("expected attention key shape [...,S,D]");
            const Attributes attrs = options(fn, term, facts);
            const auto enabled = [&](Text key) {
                return one_of(option(attrs, key), {"True", "true", "1"});
            };
            const std::string q = "(" + (*type.shape)[type.shape->size()-2] + ")";
            const std::string k = "(" + workload::substitute((*shape)[shape->size()-2], bindings) + ")";
            std::string pairs = q + "*" + k;
            if (enabled("is_causal")) {
                // For r=min(Q,K): upper-left is r*(Q-(r-1)/2).
                // Bottom-right transposes the visible region, exchanging Q,K.
                const auto& side = enabled("bottom_right") ? k : q;
                const std::string r = q == k ? q : "min(" + q + "," + k + ")";
                pairs = "(" + r + "*(2*" + side + "+1-" + r + ")//2)";
            }
            Shape scores = *type.shape;
            scores.resize(scores.size()-2);
            const auto charge_pairs = [&](double TensorDemand::*quantity, double factor) {
                const Slot slot = measure(product(scores) + "*(" + pairs + ")");
                charge(slot, quantity, factor * visits);
                // The general min(Q,K) has a kink. On a decode trajectory,
                // T=1 and S>=1: the mask covers one pair (upper-left), S
                // pairs (bottom-right), or S*(S+1)/2 for a full recompute.
                // Keep the other axes in the degree so unusual layouts with
                // e.g. S heads still select the correct integration method.
                if (enabled("is_causal") && k == "(S)" && (q == "(T)" || q == k)) {
                    const auto outer = dimension_expression(product(scores));
                    if (outer) {
                        if (const auto degree = outer->nonnegative_degree("S"))
                            schedule_.measures[slot].decode_degree =
                                *degree + (q == k ? 2 : enabled("bottom_right") ? 1 : 0);
                    }
                }
            };
            charge_pairs(&TensorWork::scalar_flops, 5);
            scores.push_back(workload::substitute(shape->back(), bindings) + "+" + type.shape->back());
            charge_pairs(&TensorWork::tensor_flops, 2);
        } else if (!result.flops.empty()) {
            const Slot work = measure(workload::substitute(result.flops, bindings));
            if (tensor)
                charge(work,&TensorWork::tensor_flops,visits);
            else
                charge(work,&TensorWork::scalar_flops,visits);
            // The product equation counts multiply-accumulates only.
            const auto bias = option_slot(term, "bias");
            if (op == "addmm"
                || op == "baddbmm"
                || (bias && *bias < term.inputs.size() && values.contains(term.inputs[*bias])))
                charge(size,&TensorWork::scalar_flops,visits);
        } else if (kind == OperatorClass::Pointwise) {
            charge(size,&TensorWork::scalar_flops,visits);
        } else if (
            one_of(
                op,
                {"layer_norm", "group_norm", "batch_norm", "rms_norm", "softmax", "log_softmax"}
            )
        ) {
            charge(size,&TensorWork::scalar_flops,visits * (op == "rms_norm" ? 4 : 5));
        } else if (kind == OperatorClass::Reduction || pooling_kind(op)) {
            if (term.inputs.empty() || !values.contains(term.inputs.front()))
                fail("missing reduction operand");
            charge(values.at(term.inputs.front()).elements,&TensorWork::scalar_flops,visits);
        } else if (!copy) {
            const auto trace = number(option(term, "trace.W_fwd"));
            if (!trace || *trace <= 0)
                fail("unknown operator work; supply a complete tensor trace with forward work");
            const Slot unit = measure("1");
            if (tensor)
                charge(unit,&TensorWork::tensor_flops,visits * *trace);
            else
                charge(unit,&TensorWork::scalar_flops,visits * *trace);
        }

        ++schedule_.stages;
        schedule_.invocations += visits;
        // A custom callback can specify an opaque transfer (compressed
        // buffers, side outputs, workspace) independent of tensor extents.
        const bool custom = observed && one_of(option(term, "trace.is_custom_op"), {"1", "True", "true"});
        const auto fixed_read = custom ? number(option(term, "trace.declared_read_bytes")) : std::nullopt;
        const auto fixed_write = custom ? number(option(term, "trace.declared_write_bytes")) : std::nullopt;
        const bool opaque = observed && (option(term, "operand_scope") == "dependencies"
            || (custom && !term.attributes.contains("trace.declared_read_bytes")
                && !term.attributes.contains("trace.declared_write_bytes")));
        const auto fixed_total = opaque ? number(option(term, "trace.Q_fwd")) : std::nullopt;
        if (fixed_total || fixed_read || fixed_write)
            charge(measure("1"), &TensorDemand::fixed_traffic_bytes,
                visits * fixed_total.value_or(fixed_read.value_or(0.) + fixed_write.value_or(0.)));
        for (const Id id : term.inputs) {
            const auto input = values.find(id);
            if (input == values.end())
                continue; // Scalar and shape arguments do not cross a tensor port.
            const Value& value = input->second;
            consume(value);
            if (fixed_total || fixed_read || (factory && !observed))
                continue;
            fixed_traffic(value, visits);
            if (value.activation)
                charge(value.elements,&TensorWork::activation_traffic,visits);
            else if (value.buffer)
                charge(value.elements,&TensorWork::buffer_reads,visits);
            else
                charge(op == "embedding" ? size : value.elements,&TensorWork::weight_reads,visits);
        }
        if (!fixed_total && !fixed_write)
            charge(size,&TensorWork::activation_traffic,visits);
        const bool alias = term.alias && term.effect == Effect::Write && values.contains(*term.alias);
        values[term.id] = alias ? values.at(*term.alias).view(size) : allocate(size, fixed);
        if (!fixed_total && !fixed_write)
            fixed_traffic(values.at(term.id), visits);
        if (observed && !fixed_total && !fixed_write) {
            // A trace can project only the primary output into downstream
            // math while the original kernel still writes side results.
            // These allocations die after the kernel unless explicitly used.
            const auto total = number(option(term, "trace.out_bytes"));
            const auto primary = number(option(term, "trace.primary_out_bytes"));
            if (total && primary && *total > *primary) {
                const double bytes = *total - *primary;
                const auto count = number(option(term, "trace.auxiliary_elements"));
                const double legacy_width = op.ends_with("_with_indices") ? 8. : 4.;
                const double elements = count.value_or(bytes / legacy_width);
                if (elements > 0. && elements < double(std::numeric_limits<std::uint64_t>::max())
                    && std::trunc(elements) == elements) {
                    const Slot aux = measure(std::to_string(static_cast<std::uint64_t>(elements)));
                    const Value scratch = allocate(aux, bytes / elements);
                    if (const auto principal = values.at(term.id).activation)
                        secondary_.emplace(*principal, scratch);
                    charge(aux, &TensorWork::activation_traffic, visits);
                    fixed_traffic(scratch, visits);
                }
            }
        }
        if (schedule_.projection) {
            Value& output = values.at(term.id);
            port(output,type,"activation","",term,true,alias ? std::optional{output.port} : std::nullopt);
        }
    }

    std::vector<Value>
    invoke(
        const std::string& symbol,
        const std::string& receiver,
        const Attributes& bindings,
        const Ports& args,
        double visits = 1
    ) {
        const Function* fn = modules_.function(symbol);
        if (!fn || !summaries_.contains(symbol) || !active_.insert(symbol).second)
            fail("expected a resolved, non-recursive invocation of " + symbol);
        const auto& summary = *summaries_.at(symbol);
        if (option(fn->attributes, "trace.scope") == "prefix")
            throw std::invalid_argument(symbol + ": partial trace; capture the complete execution");
        if (!computations_.contains(symbol))
            computations_.emplace(symbol, compute(modules_, *fn));
        const auto& computation = computations_.at(symbol);
        Values values;
        std::unordered_map<Id, TensorFacts> facts;
        for (const Term& term : fn->terms) {
            if (summary.refinements.unreachable_blocks.contains(term.block))
                continue;
            site_ = symbol + " %" + std::to_string(term.id) + " (" + term.op + ")";
            const auto& result = summary.facts.at(term.id);
            facts.emplace(term.id, result);
            // A homogeneous ModuleList chain applies one linked definition to
            // the previous result. Storage for its state scales with the
            // number of instances; activation lifetimes repeat sequentially.
            if (term.op == "loop" || term.op == "iterate" || term.op == "unbound")
                continue;
            if (term.op == "loop_arg" || term.op == "loop_result") {
                if (!term.inputs.empty() && values.contains(term.inputs.back()))
                    values.emplace(term.id, values.at(term.inputs.back()));
                continue;
            }
            if (term.block && !calls_.contains({symbol, term.id}))
                fail("conditional work or loop count; select one execution with a trace");

            if (term.op == "argument") {
                const auto name = option(term, "name");
                if (args.contains(name)) {
                    values.emplace(term.id, args.at(name));
                    continue;
                }
                if (!fn->owner.empty()
                    && !fn->parameters.empty()
                    && name == fn->parameters.front()
                    && !term.attributes.contains("static"))
                    continue;
            }
            if (term.op == "return")
                continue;
            if (const auto it = calls_.find({symbol, term.id}); it != calls_.end()) {
                const CallEdge& edge = *it->second;
                const auto* callee = modules_.function(edge.target);
                if (!callee || edge.possible || edge.recursive)
                    fail("ambiguous or recursive call; capture a complete trace");
                double count = 1;
                if (term.block) {
                    const auto n = workload::multiplicity(modules_, *fn, summary, edge);
                    const auto block = std::ranges::find(fn->blocks, term.block, &Block::id);
                    if (!edge.receiver.contains("[*]")
                        || term.inputs.size() != 1
                        || !n
                        || !*n
                        || block == fn->blocks.end()
                        || block->kind != "for"
                        || block->parent
                        || selection::definition(*fn, term.inputs[0]).op != "loop_arg"
                        || summary.facts.at(term.inputs[0]).type.shape != result.type.shape)
                        fail("expected a homogeneous module sequence; capture a complete trace");
                    count = static_cast<double>(*n);
                }
                const auto names = parameters(*callee);
                Ports actuals;
                for (Slot i = 0; i < names.size(); ++i) {
                    const auto slot = argument_slot(term, i, names[i]);
                    if (slot && *slot < term.inputs.size() && values.contains(term.inputs[*slot]))
                        actuals.emplace(names[i], values.at(term.inputs[*slot]));
                }
                std::string path = receiver;
                if (!edge.receiver.empty() && edge.receiver != "self") {
                    Text child = edge.receiver;
                    if (child.starts_with("self."))
                        child.remove_prefix(5);
                    path += std::string(child) + ".";
                }
                const auto& target = *summaries_.at(edge.target);
                const auto bound = edge_bindings(target,edge,bindings);
                const Slot repeats = schedule_.projection ? static_cast<Slot>(count) : 1;
                Value output{};
                for (Slot i=0; i<repeats; ++i) {
                    std::string child = path;
                    if (const auto pos = child.rfind("[*]"); pos != child.npos && schedule_.projection)
                        child.replace(pos,3,"["+std::to_string(i)+"]");
                    if (i) actuals[names.front()] = output;
                    auto outputs = invoke(edge.target,child,bound,actuals,visits*count/repeats);
                    if (outputs.size() != 1)
                        fail("expected one tensor result from " + edge.target);
                    output = outputs.front();
                }
                values.emplace(term.id, output);
                continue;
            }
            // The Python call has one aggregate operand; the mathematical
            // operation reads every tensor occurrence in that aggregate.
            if (one_of(term.op, {"cat", "stack"}) && !term.inputs.empty()) {
                const auto& group = selection::definition(*fn, term.inputs.front());
                if (one_of(group.op, {"list", "tuple"})) {
                    Term concat = term;
                    // Bind the axis before expanding the aggregate. Afterwards
                    // the second input denotes a tensor, not the dim argument.
                    concat.attributes = options(*fn, term, facts);
                    concat.inputs = group.inputs;
                    price(*fn,concat, result, bindings, receiver, values, visits, facts);
                    continue;
                }
            }
            const auto expanded = computation.expand(term);
            if (expanded.empty()) {
                price(*fn,term, result, bindings, receiver, values, visits, facts);
                continue;
            }
            for (const auto& step : expanded) {
                std::vector<TensorFacts> operands;
                for (Id id : step.inputs)
                    operands.push_back(facts.at(id));
                auto inferred = infer_tensor(step, operands);
                facts[step.id] = inferred;
                price(*fn,step, inferred, bindings, receiver, values, visits, facts);
            }
        }
        active_.erase(symbol);
        std::vector<Value> outputs;
        for (Id output : fn->outputs) {
            const auto& item = selection::definition(*fn, output);
            if (one_of(item.op, {"list", "tuple"})) {
                for (Id value : item.inputs)
                    if (values.contains(value))
                        outputs.push_back(values.at(value));
            } else if (values.contains(output))
                outputs.push_back(values.at(output));
        }
        return outputs;
    }
};
} // namespace

struct TensorProgram::Data : Schedule {};

TensorProgram::TensorProgram(const semantics::Linkage& linked) : TensorProgram(linked,false) {}
TensorProgram::TensorProgram(const semantics::Linkage& linked,bool retain_sites)
    : data_(std::make_shared<Data>(Data{Lowering(linked,retain_sites).lower(linked)})) {}

bool
TensorProgram::depends_on(std::string_view dimension) const {
    return std::ranges::contains(data_->columns, dimension);
}

bool
TensorProgram::state_depends_on(std::string_view dimension) const {
    return data_->state_dimensions.contains(dimension);
}

std::vector<std::string>
TensorProgram::predicates(std::string_view dimension) const {
    const auto it = data_->predicates.find(dimension);
    if (it == data_->predicates.end())
        return {};
    return it->second;
}

TensorProgram::Growth
TensorProgram::decode_growth() const {
    return data_->decode_growth;
}

TensorProgram::Growth
TensorProgram::growth(std::string_view dimension) const {
    const auto it = data_->growth.find(dimension);
    return it == data_->growth.end() ? Growth::Constant : it->second;
}

namespace {
TensorDemand evaluate_schedule(const Schedule& data,const Dimensions& dimensions, std::vector<double>& sizes) {
    std::vector<double> inputs;
    inputs.reserve(data.columns.size());
    for (Slot i = 0; i < data.columns.size(); ++i) {
        const auto& name = data.columns[i];
        const auto it = dimensions.find(name);
        if (it == dimensions.end())
            throw std::invalid_argument(
                "tensor work at "
                + data.column_sites[i]
                + ": missing dimension; supply --bind "
                + name
                + "=<integer>"
            );
        const double n = it->second;
        if (!std::isfinite(n) || n < 0 || std::trunc(n) != n)
            throw std::invalid_argument(
                "tensor work at "
                + data.column_sites[i]
                + ": expected nonnegative integral dimension for "
                + name
            );
        inputs.push_back(n);
    }
    TensorDemand result{};
    result.stages = data.invocations;

    sizes.reserve(data.measures.size());
    for (const auto& m : data.measures) {
        double n;
        try {
            n = m.formula.evaluate(inputs);
        } catch (const std::domain_error& e) {
            throw std::invalid_argument(m.site + ": " + m.formula.source() + ": " + e.what());
        }
        if (!std::isfinite(n) || n < 0 || std::trunc(n) != n || (m.predicate && n == 0))
            throw std::invalid_argument(
                m.site + ": failed shape constraint or quantity: " + m.formula.source()
            );
        sizes.push_back(n);
        result.tensor_flops += m.coefficient.tensor_flops * n;
        result.scalar_flops += m.coefficient.scalar_flops * n;
        result.parameters += m.coefficient.parameters * n;
        result.weight_reads += m.coefficient.weight_reads * n;
        result.buffers += m.coefficient.buffers * n;
        result.buffer_reads += m.coefficient.buffer_reads * n;
        result.activation_traffic += m.coefficient.activation_traffic * n;
        result.fixed_traffic_elements += m.coefficient.fixed_traffic_elements * n;
        result.fixed_traffic_bytes += m.coefficient.fixed_traffic_bytes * n;
        result.fixed_buffer_elements += m.coefficient.fixed_buffer_elements * n;
        result.fixed_buffer_bytes += m.coefficient.fixed_buffer_bytes * n;
    }
    if (data.captured_parameters)
        result.parameters = *data.captured_parameters;
    double live = 0., floating = 0., fixed = 0.;
    for (const auto& event : data.events) {
        const double amount = event.allocate ? sizes[event.elements] : -sizes[event.elements];
        live += amount;
        result.peak_activations = std::max(live, result.peak_activations);
        if (!data.mixed)
            continue;
        if (event.fixed)
            fixed += amount * event.fixed;
        else
            floating += amount;
        // Only allocations can raise the peak. Consecutive nested live
        // sets are dominated for every positive activation width.
        if (event.allocate) {
            auto& sets = result.live_sets;
            if (!sets.empty()) {
                auto& [last_floating, last_fixed] = sets.back();
                if (floating <= last_floating && fixed <= last_fixed)
                    continue;
                if (floating >= last_floating && fixed >= last_fixed) {
                    sets.back() = {floating, fixed};
                    continue;
                }
            }
            sets.emplace_back(floating, fixed);
        }
    }
    return result;
}
} // namespace

TensorWork TensorProgram::evaluate(const Dimensions& dimensions) const {
    return demand(dimensions);
}

TensorDemand TensorProgram::demand(const Dimensions& dimensions) const {
    std::vector<double> sizes;
    return evaluate_schedule(*data_,dimensions,sizes);
}

TensorInvocation TensorProgram::invocation(const Dimensions& dimensions) const {
    if (!data_->projection)
        throw std::logic_error("construct TensorProgram with retain_sites for site projection");
    const auto& detail = *data_->projection;
    TensorInvocation result = detail.graph;
    std::vector<double> sizes;
    result.work = evaluate_schedule(*data_, dimensions, sizes);
    const auto resolve = [&](Extents& shape) {
        for (auto& dim: shape) {
            const double n = sizes.at(dim);
            if (n >= double(std::numeric_limits<std::uint64_t>::max()))
                throw std::overflow_error("tensor extent exceeds the supported range");
            dim = static_cast<std::uint64_t>(n);
        }
    };
    const auto concrete = [&](TensorValue& item) {
        resolve(item.shape);
        item.elements = 1.;
        for (auto dim:item.shape) item.elements *= dim;
        for (auto& view : item.views) resolve(view.shape);
    };
    for (auto* values : {&result.inputs,&result.state,&result.outputs})
        for (auto& value : *values) concrete(value);
    // A trace can observe only a view of a parameter. Its storage is flat
    // when the original owner shape is absent; the ports retain their views.
    for (auto& state : result.state) {
        const auto size = detail.storage_sizes.find(state.storage);
        if (size != detail.storage_sizes.end() && state.elements != sizes.at(size->second)) {
            state.shape = {size->second};
            concrete(state);
        }
    }
    for (auto& site : result.sites) {
        for (auto& value:site.inputs) concrete(value);
        concrete(site.output);
        if (!site.attributes.contains("normalized_shape")) {
            const auto rank = site.attributes.find("normalized_rank");
            if (rank != site.attributes.end()) {
                const auto count = semantics::integer(rank->second);
                const auto& shape = site.output.shape;
                if (count && *count > 0 && static_cast<std::size_t>(*count) <= shape.size()) {
                    std::string text = "[";
                    for (auto i = shape.size() - *count; i < shape.size(); ++i) {
                        if (text.size() > 1)
                            text += ',';
                        text += std::to_string(shape[i]);
                    }
                    site.attributes["normalized_shape"] = text + ']';
                }
            }
        }
        for (const auto& charge:detail.costs.at(site.id))
            site.work.*charge.quantity += sizes.at(charge.measure) * charge.factor;
    }
    return result;
}
} // namespace proofline::performance
