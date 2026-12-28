#include "proofline/application/semantic_graph.hpp"
#include <cassert>
#include <proofline/resources/catalog.hpp>
int main() {
    using namespace proofline;
    using namespace semantics;
    Function fn{.symbol="graph",.parameters={"x"},.blocks={{0,0,"entry"}}};
    fn.terms={
        {.id=1,.op="argument",.type={Shape{"B","T","8"}},.attributes={{"name","x"}}},
        {.id=2,.op="parameter",.type={Shape{"8","8"}},.attributes={{"name","w"}}},
        {.id=3,.op="matmul",.inputs={1,2}},
        {.id=4,.op="add",.inputs={3,3}},
        {.id=5,.op="matmul",.inputs={4,2}}
    };
    fn.outputs={5};
    const application::semantic_graph::Program graph(Program{.functions={fn}});
    const performance::Dimensions dims{{"B",2},{"T",3}};
    const auto point=graph.project(.5,2,dims);
    assert(point.nodes.size()==3 && point.invocation.state.size()==1);
    assert(point.invocation.sites[1].inputs.size()==2 && point.nodes[1].parents.size()==1);
    assert(point.invocation.sites[0].inputs[1].storage==point.invocation.sites[2].inputs[1].storage);
    assert(point.nodes[0].costs.work==768 && point.nodes[0].costs.traffic==224);
    assert(point.boundary.inputs==96 && point.boundary.outputs==96 && point.boundary.parameters==32);
    assert(point.nodes[0].costs.dx==0 && point.nodes[0].costs.dw==768);
    assert(graph.project(2,2,dims,{true}).nodes[0].costs.dx==768);
    const auto target=resources::builtin_constraints("h100");
    (void)graph.plan(target,"w4a16",dims);
}
