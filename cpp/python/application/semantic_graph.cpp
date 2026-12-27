#include "proofline/application/semantic_graph.hpp"
#include "application/source_exchange.hpp"
#include "application/source_options.hpp"

#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;
namespace {
using namespace pybind11::literals;
using namespace performance;
using namespace application::semantic_graph;

py::dict work(const TensorWork& w) {
    return py::dict("tensor_flops"_a=w.tensor_flops,"scalar_flops"_a=w.scalar_flops,
        "weight_reads"_a=w.weight_reads,"parameters"_a=w.parameters,
        "buffer_reads"_a=w.buffer_reads,"buffers"_a=w.buffers,
        "activation_traffic"_a=w.activation_traffic,"peak_activations"_a=w.peak_activations,"stages"_a=w.stages);
}
py::dict port(const TensorValue& v) {
    py::list views;
    for (const auto& view:v.views)
        views.append(py::dict("op"_a=view.op,"shape"_a=view.shape,"attributes"_a=view.attributes));
    return py::dict("shape"_a=v.shape,"dtype"_a=v.dtype,"kind"_a=v.kind,"name"_a=v.name,
        "producer"_a=v.producer,"storage"_a=v.storage,"elements"_a=v.elements,
        "role"_a=v.role,"views"_a=views,"trainable"_a=v.trainable);
}
py::list ports(const std::vector<TensorValue>& values) {
    py::list rows;
    for (const auto& v:values) rows.append(port(v));
    return rows;
}
py::dict site(const TensorSite& s) {
    const std::string name=s.function+"%"+std::to_string(s.term)+"@"+std::to_string(s.id);
    py::list inputs,shapes,parameters;
    for (const auto& v:s.inputs) {
        const auto row=port(v);
        inputs.append(row);
        shapes.append(row["shape"]);
        if (v.kind=="parameter") parameters.append(v.name);
    }
    return py::dict("id"_a=s.id,"name"_a=name,"function"_a=s.function,"term"_a=s.term,
        "receiver"_a=s.receiver,"op"_a=s.op,"kind"_a=s.kind,"attributes"_a=s.attributes,
        "input_shapes"_a=shapes,"output_shape"_a=s.output.shape,"dtype"_a=s.output.dtype,
        "parents"_a=s.parents,"inputs"_a=inputs,"output"_a=port(s.output),"parameters"_a=parameters,
        "tensor_flops"_a=s.work.tensor_flops,"scalar_flops"_a=s.work.scalar_flops,
        "weight_reads"_a=s.work.weight_reads,"buffer_reads"_a=s.work.buffer_reads,
        "activation_traffic"_a=s.work.activation_traffic,"visits"_a=s.visits);
}
py::dict report(const TensorInvocation& data) {
    py::list sites;
    for (const auto& s:data.sites) sites.append(site(s));
    return py::dict("sites"_a=sites,"inputs"_a=ports(data.inputs),"state"_a=ports(data.state),
        "outputs"_a=ports(data.outputs),"work"_a=work(data.work));
}
py::dict attributes(const graph::Contraction& contraction) {
    if (const auto* g=std::get_if<graph::GemmDesc>(&contraction))
        return py::dict("m"_a=g->m,"n"_a=g->n,"k"_a=g->k,"batch"_a=g->batch,
            "b_a"_a=g->b_a,"b_b"_a=g->b_b,"b_c"_a=g->b_c,"g_a"_a=g->g_a,"g_b"_a=g->g_b,
            "aliased_ab"_a=g->aliased_ab,"a_param_fraction"_a=g->a_param_fraction,"b_param_fraction"_a=g->b_param_fraction);
    if (const auto* a=std::get_if<graph::SdpaDesc>(&contraction))
        return py::dict("batch"_a=a->batch,"h_q"_a=a->h_q,"h_kv"_a=a->h_kv,
            "b_heads"_a=a->batch*a->h_q,"n_q"_a=a->n_q,"n_kv"_a=a->n_k,"d_qk"_a=a->d_q,
            "d_head"_a=a->d_q,"d_v"_a=a->d_v,"b_q"_a=a->b_q,"b_k"_a=a->b_k,
            "b_v"_a=a->b_v,"b_o"_a=a->b_o,"is_causal"_a=a->causal,"bottom_right"_a=a->bottom_right,
            "q_carries_grad"_a=a->g_q,"k_carries_grad"_a=a->g_k,"v_carries_grad"_a=a->g_v);
    return {};
}
py::dict project(const Program& model,const Dimensions& dimensions,double width,const std::vector<bool>& gradients) {
    Graph graph;
    {
        py::gil_scoped_release release;
        graph=model.project(width,width,dimensions,gradients);
    }
    py::dict result=report(graph.invocation);
    const auto& b=graph.boundary;
    result["boundary"]=py::dict("input_bytes"_a=b.inputs,"param_bytes"_a=b.parameters,"output_bytes"_a=b.outputs,
        "diff_input_bytes"_a=b.diff_inputs,"trainable_param_bytes"_a=b.trainable_parameters,"diff_output_bytes"_a=b.diff_outputs);
    py::list nodes;
    for (const auto& node:graph.nodes) {
        const auto& c=node.costs;
        nodes.append(py::dict("id"_a=node.id, "parents"_a=py::tuple(py::cast(node.parents)),
            "W_fwd"_a=c.work,"W_bwd_dx"_a=c.dx,"W_bwd_dw"_a=c.dw,"Q_fwd"_a=c.traffic,
            "Q_bwd_store"_a=c.store_traffic,"Q_bwd_remat"_a=c.remat_traffic,
            "Q_hk_fwd"_a=c.tiled_traffic,"Q_hk_bwd"_a=c.tiled_backward,
            "act_save_bytes"_a=c.saved_bytes,"remat_flops"_a=c.recompute_work,
            "tau_fwd"_a=c.steps,"tau_bwd"_a=c.gradient_steps,"requires_grad_in"_a=c.gradient_input,
            "requires_grad_param"_a=c.gradient_parameter,"attrs"_a=attributes(c.contraction)));
    }
    result["nodes"]=nodes;
    result["gradients"]=graph.gradients;
    return result;
}
TensorInvocation evaluate(const Program& model,const Dimensions& dimensions) {
    if (!model.error().empty()) throw std::invalid_argument("Incomplete semantic graph: "+model.error());
    py::gil_scoped_release release;
    return model.evaluate(dimensions);
}
} // namespace

void bind_semantic_graph(py::module_& module) {
    py::class_<Program>(module,"Program")
        .def(py::init([](const py::dict& document,const py::dict& options){
            auto program=document.contains("schema") ? std::move(source::read_image(document).program.value()) : source::read_program(document);
            py::dict query=options.attr("copy")();
            query["stage"]="link";
            const source::Options args(query);
            py::gil_scoped_release release;
            return Program(program,args.request.link);
        }))
        .def_property_readonly("name",&Program::name)
        .def_property_readonly("error",&Program::error)
        .def_property_readonly("dynamic_prompt",&Program::dynamic_prompt)
        .def_property_readonly("dynamic_batch",&Program::dynamic_batch)
        .def("evaluate",[](const Program& m,const Dimensions& d){return report(evaluate(m,d));})
        .def("work",[](const Program& m,const Dimensions& d){return work(evaluate(m,d).work);})
        .def("arguments",[](const Program& m,const Dimensions& d){return ports(evaluate(m,d).inputs);})
        .def("state",[](const Program& m,const Dimensions& d){return ports(evaluate(m,d).state);})
        .def("outputs",[](const Program& m,const Dimensions& d){return ports(evaluate(m,d).outputs);})
        .def("project",&project);
}
} // namespace proofline::bindings
