#include "proofline/application/semantic_graph.hpp"
#include "proofline/application/decoder_graph.hpp"
#include "proofline/application/source_decoder.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/semantics/operators.hpp"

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

bool flag(const Attributes& attrs, std::string_view key, bool fallback=false) {
    auto raw = option(attrs,key);
    return raw.empty() ? fallback : raw=="True" || raw=="true" || raw=="1";
}

double observed(const Attributes& attrs, std::string_view key, double fallback=0.) {
    const auto it=attrs.find(key);
    if (it==attrs.end()) return fallback;
    const auto value=decimal::parse(it->second);
    if (!value || !std::isfinite(*value) || *value<0.)
        throw std::invalid_argument("invalid trace measurement: "+std::string(key));
    return *value;
}

bool differentiable(const TensorValue& value) {
    const auto& d=value.dtype;
    return !d.starts_with("int") && !d.starts_with("uint") && d!="bool" && d!="long";
}

double width(const TensorValue& value, double weights, double activations) {
    if (value.kind=="parameter") return weights;
    const auto& d=value.dtype;
    if (d=="bool" || d=="int8" || d=="uint8") return 1.;
    if (d=="int16" || d=="uint16") return 2.;
    if (d=="int32" || d=="uint32") return 4.;
    if (d=="int64" || d=="uint64" || d=="long") return 8.;
    return activations;
}

std::size_t position(const TensorSite& site, std::string_view role, std::size_t fallback) {
    for (std::size_t i=0; i<site.inputs.size(); ++i)
        if (site.inputs[i].role==role) return i;
    return fallback;
}

graph::Contraction contraction(const TensorSite& site, const std::vector<bool>& gradients,
                               double weights, double activations) {
    const auto& operands=site.inputs;
    auto bytes=[&](const auto& value){return width(value,weights,activations);};
    if (site.kind=="gemm" && operands.size()>=2 && site.op!="grouped_linear" && site.op!="feed_forward") {
        const bool bias=site.op=="addmm" || site.op=="baddbmm";
        const bool linear=site.op=="linear";
        const auto i=position(site,bias?"mat1":"input",bias?1:0);
        const auto j=position(site,linear?"weight":bias?"mat2":"other",bias?2:1);
        if (i>=operands.size() || j>=operands.size()) return {};
        const auto& a=operands[i];
        const auto& b=operands[j];
        if (a.shape.empty() || b.shape.size()<2) return {};
        const double k=a.shape.back();
        const double n=linear?b.shape[b.shape.size()-2]:b.shape.back();
        if (!k || !n) return {};
        const double m=linear || b.shape.size()==2 ? a.elements/k :
                       a.shape.size()>1 ? a.shape[a.shape.size()-2] : 1.;
        if (!m) return {};
        return graph::GemmDesc{m,n,k,site.output.elements/(m*n),bytes(a),bytes(b),bytes(site.output),
            a.storage==b.storage,true,gradients[i],gradients[j],double(a.kind=="parameter"),double(b.kind=="parameter")};
    }
    if (site.kind=="sdpa" && operands.size()>=3) {
        const auto i=position(site,"query",0), j=position(site,"key",1), l=position(site,"value",2);
        const auto& q=operands[i];
        const auto& k=operands[j];
        const auto& v=operands[l];
        if (std::min({q.shape.size(),k.shape.size(),v.shape.size()})<2) return {};
        const auto extent=[](const auto& value, std::size_t dim) ->double {
            return dim>value.shape.size()?1.:value.shape[value.shape.size()-dim]; };
        const double heads=extent(q,3), nq=extent(q,2), d=extent(q,1);
        if (!heads || !nq || !d) return {};
        for (auto key : {"sliding_window","sparse_attn_kv_budget"}) {
            const double cap=observed(site.attributes,key);
            if (cap>0. && cap<extent(k,2)) return {};
        }
        return graph::SdpaDesc{q.elements/(heads*nq*d),heads,extent(k,3),nq,extent(k,2),d,extent(v,1),
            bytes(q),bytes(k),bytes(v),bytes(site.output),flag(site.attributes,"is_causal"),
            flag(site.attributes,"bottom_right"),gradients[i],gradients[j],gradients[l]};
    }
    return {};
}

void restore_trace(graph::Costs& costs, const Attributes& attrs, double scale) {
    if (!attrs.contains("trace.W_fwd")) return;
    costs.work=observed(attrs,"trace.W_fwd");
    costs.dx=observed(attrs,"trace.W_bwd_dx",costs.dx);
    costs.dw=observed(attrs,"trace.W_bwd_dw",costs.dw);
    costs.steps=observed(attrs,"trace.tau_fwd",costs.steps);
    costs.gradient_steps=observed(attrs,"trace.tau_bwd",costs.gradient_steps);
    costs.gradient_input=flag(attrs,"trace.requires_grad_in",costs.gradient_input);
    costs.gradient_parameter=flag(attrs,"trace.requires_grad_param",costs.gradient_parameter);
    if (attrs.contains("trace.Q_fwd")) costs.traffic=observed(attrs,"trace.Q_fwd")*scale;
    costs.store_traffic=observed(attrs,"trace.Q_bwd_store",costs.store_traffic/scale)*scale;
    costs.remat_traffic=observed(attrs,"trace.Q_bwd_remat",costs.remat_traffic/scale)*scale;
    costs.tiled_traffic=observed(attrs,"trace.Q_hk_fwd")*scale;
    costs.tiled_backward=observed(attrs,"trace.Q_hk_bwd")*scale;
    costs.saved_bytes=observed(attrs,"trace.act_save_bytes",costs.saved_bytes/scale)*scale;
    costs.recompute_work=observed(attrs,"trace.remat_flops",costs.recompute_work);
}
} // namespace

struct Program::Data {
    std::string name,error;
    std::optional<DecoderIR> decoder;
    std::vector<Id> origins;
    std::optional<TensorProgram> tensor;
    Attributes trace;
};

Program::Program(const semantics::Program& program,LinkRequest link) {
    auto data=std::make_shared<Data>();
    data->decoder=planning::read_decoder(program,link.entry);
    if (data->decoder) {
        data->name=data->decoder->name;
        const auto& fn=program.functions.size()==1 ? program.functions.front() :
            *std::ranges::find(program.functions,link_program(program,link).roots.at(0),&Function::symbol);
        for (const auto& t:fn.terms) data->origins.push_back(t.id);
    } else {
        if (link.entry.empty()) {
            if (program.models.size()==1) link.entry=program.models.front().symbol;
            else if (program.functions.size()==1) link.entry=program.functions.front().symbol;
            else throw std::invalid_argument("Select one semantic graph root with --entry");
        }
        auto linked=link_program(program,link);
        data->name=linked.roots.at(0);
        for (auto& fn:linked.program.functions) {
            auto scope=option(fn.attributes,"trace.scope");
            if (!scope.empty()) data->trace=program.attributes;
            if (scope=="prefix") {
                data->error=option(fn.attributes,"trace.error");
                if (data->error.empty()) data->error="incomplete trace";
                fn.attributes["trace.scope"]="sample";
            }
        }
        if (auto decoder=serving::source_decoder(linked))
            data->decoder=DecoderIR{*decoder,data->name};
        else if (data->error.empty() || !linked.program.functions.back().terms.empty())
            data->tensor.emplace(linked,true);
    }
    data_=std::move(data);
}

TensorInvocation Program::evaluate(const Dimensions& dimensions) const {
    if (!data_->decoder) return data_->tensor ? data_->tensor->invocation(dimensions) : TensorInvocation{};
    auto graph=serving::decoder_graph(*data_->decoder,dimensions);
    for (auto& site: graph.sites) {
        if (site.term<data_->origins.size()) site.term=data_->origins[site.term];
    }
    return graph;
}

const std::string& Program::name() const { return data_->name; }
const std::string& Program::error() const { return data_->error; }
bool Program::dynamic_prompt() const {
    return data_->decoder.has_value() || (data_->tensor && data_->tensor->depends_on("T"));
}
bool Program::dynamic_batch() const {
    return data_->decoder.has_value() || (data_->tensor && data_->tensor->depends_on("B"));
}

Graph Program::project(double weights, double activations,const Dimensions& dimensions,
                       const std::vector<bool>& input_gradients) const {
    if (!(weights>0. && activations>0. && std::isfinite(weights) && std::isfinite(activations)))
        throw std::invalid_argument("graph storage requires positive finite element widths");
    Graph result;
    result.invocation=evaluate(dimensions);
    const auto& invocation=result.invocation;
    if (input_gradients.size()>1 && input_gradients.size()!=invocation.inputs.size())
        throw std::invalid_argument("input_requires_grad must cover every semantic tensor input");
    const auto bytes=[&](const TensorValue& item){return item.elements*width(item,weights,activations);};
    std::set<std::size_t> active;
    auto& boundary=result.boundary;
    boundary.has_grad_boundary=true;
    for (const auto& state:invocation.state) {
        const double n=bytes(state);
        if (state.kind=="parameter") {
            boundary.parameters+=n;
            if (state.trainable && differentiable(state)) {
                active.insert(state.storage);
                boundary.trainable_parameters+=n;
            }
        } else boundary.inputs+=n;
    }
    for (std::size_t i=0;i<invocation.inputs.size();++i) {
        const auto& input=invocation.inputs[i];
        boundary.inputs+=bytes(input);
        const bool grad=input_gradients.empty() ? !boundary.trainable_parameters :
            input_gradients[input_gradients.size()==1 ? 0 : i];
        if (grad && differentiable(input)) {
            active.insert(input.storage);
            boundary.diff_inputs+=bytes(input);
        }
    }
    const double scale=activations/observed(data_->trace,"trace.trace_width",activations);
    for (const auto& site:invocation.sites) {
        graph::Costs costs{};
        costs.steps=site.visits;
        costs.gradient_steps=site.visits;
        costs.work=site.work.tensor_flops+site.work.scalar_flops;
        costs.traffic=site.work.weight_reads*weights;
        std::vector<bool> gradients;
        double input_bytes=0., gradient_bytes=0.;
        costs.gradient_input=costs.gradient_parameter=false;
        for (const auto& input:site.inputs) {
            const double n=bytes(input);
            if (input.kind!="parameter") costs.traffic+=n*site.visits;
            const bool grad=active.contains(input.storage) && differentiable(input);
            gradients.push_back(grad);
            if (!grad) continue;
            const bool state=input.kind=="parameter";
            costs.gradient_parameter|=state;
            costs.gradient_input|=!state;
            if (!state) input_bytes+=n;
            gradient_bytes+=n;
            // Each differentiated contraction operand contributes a product.
            const double derivative = input.role=="bias" ? site.output.elements :
                    site.kind=="sdpa" ? 5.*costs.work/6. :
                    site.kind=="gemm" || site.kind=="conv" ? site.work.tensor_flops :
                    site.output.elements;
            (state ? costs.dw : costs.dx)+=derivative;
        }
        costs.traffic+=bytes(site.output)*site.visits;
        costs.contraction=contraction(site,gradients,weights,activations);
        const bool grad=costs.gradient_input||costs.gradient_parameter;
        if (grad) {
            costs.saved_bytes=costs.gradient_parameter?std::max(input_bytes,site.work.activation_traffic*activations-bytes(site.output)) : bytes(site.output);
            costs.store_traffic=gradient_bytes+bytes(site.output)+costs.saved_bytes;
            costs.remat_traffic=costs.traffic+costs.store_traffic;
            costs.recompute_work=costs.work;
        }
        restore_trace(costs,site.attributes,scale);
        const bool carries=(costs.gradient_input || costs.gradient_parameter) && differentiable(site.output);
        if (carries) active.insert(site.output.storage);
        result.gradients.push_back(carries);
        result.nodes.push_back({static_cast<graph::Id>(site.id),costs,
            std::vector<graph::Id>(site.parents.begin(),site.parents.end())});
    }
    for (const auto& out:invocation.outputs) {
        boundary.outputs+=bytes(out);
        if (active.contains(out.storage)) boundary.diff_outputs+=bytes(out);
    }
    if (!data_->trace.empty()) {
        auto restore=[&](const char* key,double& n){ if (data_->trace.contains(key)) n=scale*observed(data_->trace,key); };
        restore("trace.input_bytes",boundary.inputs);
        restore("trace.param_bytes",boundary.parameters);
        restore("trace.output_bytes",boundary.outputs);
    }
    return result;
}

graph::Plan Program::plan(const resources::ConstraintIR& target,std::string_view format,const Dimensions& dimensions) const {
    if (!error().empty()) throw std::invalid_argument("Incomplete semantic graph: "+error());
    const auto key=target.canonical_format(format);
    const auto item=target.layouts().find(key);
    if (item==target.layouts().end()) throw std::invalid_argument("Unknown target layout: "+key);
    const auto graph=project(target.profile().storage_bytes(key),item->second.activation_bytes,dimensions);
    return {graph.nodes,graph.boundary};
}
} // namespace proofline::application::semantic_graph
