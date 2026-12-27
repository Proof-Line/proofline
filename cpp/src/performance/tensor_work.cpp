#include "proofline/performance/tensor_work.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/dimension.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace proofline::performance {
namespace {
using namespace semantics;
using Slot = std::size_t;
using Text = std::string_view;

struct Measure {
    expression::Expression formula;
    std::string site;
    bool predicate{};
    TensorWork coefficient;
};

// A view changes the element count of an operand, but its last reader
// extends the lifetime of the underlying storage, not a new allocation.
struct Value {
    Slot elements{};
    std::optional<Slot> activation;
    bool buffer{};
    Slot port{};

    [[nodiscard]] Value
    view(Slot size) const {
        return {size, activation, buffer, port};
    }
};

struct Lifetime {
    Slot elements, first, last;
};

struct Event {
    Slot elements;
    bool allocate;
};

struct Charge {
    Slot measure;
    double TensorWork::*quantity;
    double factor;
};

// Shapes in this private projection contain tape slots until evaluation.
// Serving sweeps retain just aggregate expressions; per-invocation queries
// additionally retain ports and the sparse costs at each execution site.
struct Projection {
    TensorInvocation graph;
    std::vector<std::vector<Charge>> costs;
    std::vector<TensorValue> ports;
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
    std::size_t stages{};
    double invocations{};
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
        const auto outputs = invoke(linked.roots.front(), {}, {}, {});
        if (outputs.empty())
            fail("expected a tensor output");
        for (const auto& output : outputs) {
            consume(output);
            if (auto& detail = schedule_.projection)
                detail->graph.outputs.push_back(detail->ports.at(output.port));
        }
        // Allocate before releasing final operands. The order is fixed by
        // the program; only the sizes change with the workload.
        std::vector<std::vector<Slot>> events(2 * (schedule_.stages + 1));
        for (const auto& life : lives_) {
            events[2 * life.first].push_back(life.elements);
            events[2 * life.last + 1].push_back(life.elements);
        }
        for (Slot i = 0; i < events.size(); ++i)
            for (Slot slot : events[i])
                schedule_.events.push_back({slot, i % 2 == 0});
        for (auto& m : schedule_.measures) {
            using Growth = TensorProgram::Growth;
            for (const auto& name : m.formula.names()) {
                if (m.predicate)
                    schedule_.predicates[name].push_back(m.formula.source());
                if (m.coefficient.parameters || m.coefficient.buffers)
                    schedule_.state_dimensions.emplace(name);
                const std::size_t degree =
                    m.predicate ? 3 : m.formula.nonnegative_degree(name).value_or(3);
                Growth& growth = schedule_.growth[name];
                growth = std::max(
                    growth,
                    degree <= 1   ? Growth::Affine
                    : degree == 2 ? Growth::Quadratic
                                  : Growth::General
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

    void charge(Slot slot, double TensorWork::*quantity, double factor) {
        schedule_.measures[slot].coefficient.*quantity += factor;
        if (auto& detail = schedule_.projection; detail && quantity != &TensorWork::parameters && quantity != &TensorWork::buffers)
            detail->costs.back().push_back({slot,quantity,factor});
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
    allocate(Slot size, bool input = false) {
        const Slot time = input ? 0 : schedule_.stages;
        lives_.push_back({size, time, time});
        return {size, lives_.size() - 1};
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
        for (const auto& constraint : result.constraints)
            measure(workload::substitute(constraint, bindings), true);
        const bool observed = schedule_.projection && term.attributes.contains("trace.W_fwd");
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
        if (op == "argument" || op == "parameter" || op == "buffer") {
            if (term.alias && values.contains(*term.alias)) {
                values[term.id] = values.at(*term.alias).view(size);
                view(values.at(term.id), type, term,fn,facts);
            } else if (op == "argument") {
                values[term.id] = allocate(size, true);
                if (schedule_.projection) port(values.at(term.id),type,"argument",std::string(name),term);
            } else {
                const auto key = name.empty() ? "%" + std::to_string(term.id) : std::string(name);
                const auto [it, fresh] =
                    state_.try_emplace(storage(receiver + key), Value{size, {}, op == "buffer"});
                if (fresh) {
                    const auto axes = schedule_.measures[size].formula.names();
                    if (op == "parameter")
                        charge(size,&TensorWork::parameters,visits);
                    else if (std::ranges::any_of(axes, [](Text n) {
                                 return one_of(n, {"B", "T", "S"});
                             }))
                        it->second = allocate(size, true);
                    else
                        charge(size,&TensorWork::buffers,visits);
                    if (schedule_.projection) port(it->second,type,op,it->first,term);
                }
                values[term.id] = it->second;
            }
            return;
        }

        const auto info = resolve_operator(op);
        const bool copy = one_of(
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

        if (!observed && kind == OperatorClass::Attention) {
            // The semantic FLOPs cover QK and PV. Softmax also processes
            // the score matrix, even if a fused kernel never stores it.
            const auto key = option_slot(term, "key");
            if (!key || *key >= term.inputs.size())
                fail("missing key for attention");
            const auto& shape = facts.at(term.inputs[*key]).type.shape;
            if (!shape || shape->size() < 2 || result.type.shape->empty())
                fail("expected attention key shape [...,S,D]");
            Shape scores = *result.type.shape;
            scores.back() = (*shape)[shape->size() - 2];
            charge(measure(workload::substitute(product(scores), bindings)),&TensorWork::scalar_flops,visits * 5);
        }
        ++schedule_.stages;
        schedule_.invocations += visits;
        for (const Id id : term.inputs) {
            const auto input = values.find(id);
            if (input == values.end())
                continue; // Scalar and shape arguments do not cross a tensor port.
            const Value& value = input->second;
            consume(value);
            if (value.activation)
                charge(value.elements,&TensorWork::activation_traffic,visits);
            else if (value.buffer)
                charge(value.elements,&TensorWork::buffer_reads,visits);
            else
                charge(op == "embedding" ? size : value.elements,&TensorWork::weight_reads,visits);
        }
        charge(size,&TensorWork::activation_traffic,visits);
        const bool alias = term.alias && term.effect == Effect::Write && values.contains(*term.alias);
        values[term.id] = alias ? values.at(*term.alias).view(size) : allocate(size);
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
TensorProgram::growth(std::string_view dimension) const {
    const auto it = data_->growth.find(dimension);
    return it == data_->growth.end() ? Growth::Constant : it->second;
}

namespace {
TensorWork evaluate_schedule(const Schedule& data,const Dimensions& dimensions, std::vector<double>& sizes) {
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
    TensorWork result{};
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
    }
    double live = 0;
    for (const auto& event : data.events) {
        live += event.allocate ? sizes[event.elements] : -sizes[event.elements];
        result.peak_activations = std::max(live, result.peak_activations);
    }
    return result;
}
} // namespace

TensorWork TensorProgram::evaluate(const Dimensions& dimensions) const {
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
    for (auto& site : result.sites) {
        for (auto& value:site.inputs) concrete(value);
        concrete(site.output);
        for (const auto& charge:detail.costs.at(site.id))
            site.work.*charge.quantity += sizes.at(charge.measure) * charge.factor;
    }
    return result;
}
} // namespace proofline::performance
