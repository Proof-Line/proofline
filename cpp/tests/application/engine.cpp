#include <proofline/proofline.hpp>

#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    const Engine engine("h100");
    const graph::Plan graph(
        std::vector<graph::Node>{{7, {.work = 2000000000., .traffic = 400.}, {}}},
        {200., 0., 200.}
    );
    const performance::Analysis result = engine.analyze(graph, "fp32");
    assert(result.binding == "compute");
    assert(result.estimate.floor == 2000000000. / engine.target().peak_flops("fp32"));
    assert(engine.target().revision() == resources::builtin_target("H100").revision());
    assert(!resources::builtin_targets().empty());

    // The vocabulary belongs to the machine, not just its measured profile.
    auto aliases = engine.constraints().aliases();
    aliases["lab32"] = "fp32";
    const Engine local(
        resources::ConstraintIR(engine.target(), engine.constraints().architecture(), aliases)
    );
    const stages::Trace trace{.costs = {{2000000000., 400.}}, .kernels = 1};
    for (const auto spelling : {"lab32", "torch.LAB32", "torch.float32"}) {
        assert(local.analyze(graph, spelling).estimate.floor == result.estimate.floor);
        assert(
            local.check(trace, spelling).estimate.forward
            == engine.check(trace, "fp32").estimate.forward
        );
    }

    semantics::Function projection{.symbol="linear",.parameters={"x"},.blocks={{0,0,"entry"}}};
    projection.terms = {
        {.id=0,.op="argument",.type={semantics::Shape{"B","16"}},.attributes={{"name","x"}}},
        {.id=1,.op="parameter",.type={semantics::Shape{"16","8"}},.attributes={{"name","w"}}},
        {.id=2,.op="matmul",.inputs={0,1}}
    };
    projection.outputs = {2};
    const semantics::Program semantic{.functions={projection}};
    const application::semantic_graph::Program linked(semantic);
    const auto one = engine.analyze(semantic, "bf16", {{"B",1}});
    const auto two = engine.analyze(linked, "bfloat16", {{"B",2}});
    assert(one.estimate.work == 256 && two.estimate.work == 512);
    assert(engine.analyze(linked,"bf16",{{"B",2}}).estimate.floor == two.estimate.floor);

    const kernels::KernelProgram program{
        kernels::KernelFamily::Pointwise,
        1,
        {{kernels::Op::Constant, {}, 1.0},
         {kernels::Op::Add, {0, 1}},
         {kernels::Op::Relu, {2}},
         {kernels::Op::Mul, {0, 3}}}
    };
    const CompilationRequest request{
        {{"first", program, 1}, {"second", program, 0}, {"third", program, 1}},
        {{{{{128}, 1., 1., 3.}}}, {{{{256}, 1., 10., 1.}}}}
    };
    std::vector<std::size_t> progress;
    const Compilation compiled =
        engine.compile(request, [&](std::size_t completed, std::size_t total) {
            assert(total == 3);
            progress.push_back(completed);
            return true;
        });
    assert((progress == std::vector<std::size_t>{0, 1, 3}));
    assert(compiled.target_revision == engine.target().revision());
    assert(compiled.constraint_revision == engine.constraints().revision());
    assert(compiled.decisions.size() == 3);
    assert(compiled.decisions[0].variants.front().shape.front() == 256);
    assert(compiled.decisions[1].variants.empty());
    assert(compiled.decisions[0].expected_us == compiled.decisions[2].expected_us);
    assert(compiled.source.find("dispatch_first") != std::string::npos);
    assert(compiled.source.find("dispatch_second") == std::string::npos);
    assert(compiled.source.find("dispatch_third") != std::string::npos);
    assert(Engine("mi300x").compile(program).source.empty());
    assert(!Engine("v100").compile(program, {.dtype = "bf16"}).guard.supported);
    bool interrupted = false;
    try {
        (void)engine.compile(request, [](std::size_t completed, std::size_t) {
            return completed == 0;
        });
    } catch (const Cancelled&) {
        interrupted = true;
    }
    assert(interrupted);
    assert(engine.compile(request).decisions[0].expected_us == 1.);

    // Keep the rate profile fixed and vary the maximum CTA allocation.
    // An attractive GEMM measurement cannot bypass the target; a neighbor
    // sharing its workload still gets its own dispatch entry.
    const kernels::KernelProgram product{
        kernels::KernelFamily::Gemm,
        2,
        {{kernels::Op::Relu, {0}}}
    };
    const CompilationRequest mixed{
        {{"product", product}, {"activation", program}},
        {{{{{128, 128}, 1., 10., 1.}}}},
        kernels::Backend::Triton,
        "torch.float32",
        "numerical"
    };
    const Compilation normal = engine.compile(mixed);
    assert(normal.decisions.front().variants.size() == 2);
    // A matched observation admits only its own shape. The same workload
    // can still open generic buckets for unrelated pointwise fusion.
    const auto automatic = transformation::LiveProvider::LibraryFirst;
    const auto observed = engine.compile_with_policy(mixed, automatic);
    assert(observed.decisions.front().variants.size() == 1);
    assert(!observed.decisions.front().variants.front().shape.empty());
    assert(observed.decisions.back().variants.size() == 2);
    auto inferred = mixed;
    inferred.workloads.front().scenarios = {{{16, 64}, 1., {}, {}, 32}};
    const auto retained = engine.compile_with_policy(inferred, automatic);
    assert(retained.decisions.front().variants.empty());
    assert(retained.decisions.front().reason.contains("framework"));
    assert(retained.source.find("dispatch_product") == std::string::npos);
    assert(!retained.decisions.back().variants.empty());
    assert(!engine.compile(inferred).decisions.front().variants.empty());

    resources::BuiltinArchitecture arch = engine.constraints().architecture();
    arch.carveout.smem_per_cta = 512;
    const Engine tight(
        resources::ConstraintIR(engine.target(), std::move(arch), engine.constraints().aliases())
    );
    const Compilation reduced = tight.compile(mixed);
    assert(reduced.target_revision == normal.target_revision);
    assert(reduced.constraint_revision != normal.constraint_revision);
    assert(!reduced.decisions.front().reason.empty());
    assert(reduced.decisions.front().variants.empty());
    assert(reduced.decisions.back().variants.size() == 2);
    assert(reduced.source.find("dispatch_product") == std::string::npos);
    assert(reduced.source.find("dispatch_activation") != std::string::npos);
    assert(engine.compile(mixed).source == normal.source);

    // Sharing a launcher across repeated expressions must preserve signed
    // literals. Their comparison affects the source being rendered.
    kernels::KernelProgram zero = program;
    zero.program.front().literal = 0.;
    kernels::KernelProgram negative = zero;
    negative.program.front().literal = -0.;
    const Compilation signs = engine.compile(
        CompilationRequest{{{"zero", zero}, {"same", zero}, {"negative", negative}}}
    );
    assert(signs.source.find("def _launch_zero(") != std::string::npos);
    assert(signs.source.find("def _launch_same(") == std::string::npos);
    assert(signs.source.find("def _launch_negative(") != std::string::npos);

    for (const kernels::Backend backend : {kernels::Backend::Triton, kernels::Backend::Cuda}) {
        const kernels::KernelArtifact code = engine.compile(program, {.backend = backend});
        assert(code.guard.supported && code.source.find("run = ") != std::string::npos);
    }
    const planning::deployment::Fit fit =
        engine.fit(planning::deployment::builtin_model("llama3-8b"), 1, "w4a16", 2.80);
    assert(fit.recommendation.primary.meets_slo());
}
