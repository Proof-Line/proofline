#include <proofline/kernels/workspace.hpp>
#include <proofline/proofline.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int
main(int argc, char** argv) {
    using namespace proofline;
    const resources::ConstraintIR environment = resources::builtin_constraints("h100");
    const Engine engine(environment);
    if (engine.constraints() != environment
        || environment.evaluate_launch({32, 128, 16 * 1024}).infeasible)
        return 6;
    const std::vector<graph::Node> nodes{
        {42, {.work = 4096, .traffic = 32768}, {}},
        {88, {.work = 4096, .traffic = 32768}, {42}},
        {99, {.work = 4096, .traffic = 49152}, {88}}
    };
    const graph::Plan plan(nodes, {16384., 0., 16384.});
    const performance::Analysis row = engine.analyze(plan, "fp32");
    if (row.estimate.work != 12288. || row.estimate.floor <= 0.)
        return 1;

    const kernels::GemmPlan gemm = engine.gemm("bf16").search({4096, 11008, 4096, 1, 128, 4});
    if (gemm.ranking.candidates.empty()
        || !gemm.domain.derived.any()
        || !gemm.domain.panels
        || !gemm.domain.priced
        || gemm.domain.priced >= gemm.ranking.feasible)
        return 2;
    const kernels::GemmRequest work{256, 64, 1024, 1, 255, 1};
    const auto slice = engine.gemm("fp32").inspect(work, 32, 32, 32, 4);
    if (slice.resources.stage_bytes != 8256
        || slice.stages.size() != 28
        || environment.limits().warp_size * occupancy::capacity(environment.limits()).warps != 1024)
        return 8;

    kernels::GemmRequest capped = work;
    capped.max_workspace_bytes = 3 * work.m * work.n * sizeof(float) - 1;
    const kernels::GemmSlice split =
        engine.gemm("fp32").inspect(capped, 32, 32, 32, 4, schedule::Kind::split, 3);
    if (split.status != "workspace"
        || split.max_split_k != 2
        || kernels::workspace_limit(gemm.domain.workspace_bytes, capped.max_workspace_bytes)
               != split.workspace_bytes - 1)
        return 9;

    const kernels::LaunchPlan launch = kernels::builtin_launch(environment, {1., 5});
    const kernels::ReductionPlan rows = kernels::schedule_reduction(environment, 4, 16384);
    if (launch.recommended().wall_us <= 0. || rows.ranked.empty())
        return 7;

    const planning::deployment::Fit serving =
        engine.fit(planning::deployment::builtin_model("llama3-8b"), 1, "w4a16", 2.8);
    if (!serving.recommendation.primary.meets_slo())
        return 3;
    const auto semantic =
        planning::decoder_program({planning::deployment::builtin_model("llama3-8b"), "private"});
    const auto paired = engine.fit(semantic, 1, "w4a16", 2.8);
    if (!paired.launch
        || paired.launch->batch != serving.launch.batch
        || paired.constraint_revision != engine.constraints().revision())
        return 10;

    // The installed umbrella header and library must expose the same cost
    // projection as the Python solver, including cached prefill and decode.
    const application::serving::Model model(semantic);
    const application::semantic_cost::Projection projection(model, {1, 128, 16, 512});
    const application::serving::Target offer{engine.constraints(), 1, 2.8};
    const performance::ResourceStudy cost(projection.program(offer, "w4a16"));
    const performance::StudyResult result = cost.solve();
    if (result.points().feasible != 1
        || result.points().rows.front().frame.at(result.layout().slot("latency_s").value()) <= 0.
        || !projection.origins().contains("ir_decode"))
        return 11;

    // A second offer reuses the linked workload and the resolved ISA.
    // Only the available memory bandwidth changes.
    const resources::ConstraintIR contended = resources::residual(
        environment, {1., 1., 1., .5, 1., 1., 0., 0., 0., false}
    );
    if (contended.profile().bandwidth() != environment.profile().bandwidth() / 2.
        || contended.canonical_format("awq") != "w4a16")
        return 12;
    const std::vector<application::semantic_cost::Offer> offers{
        {offer, "dedicated", std::string("w4a16")},
        {{contended, 1, 2.8}, "shared", std::string("w4a16")}
    };
    const performance::ResourceStudy comparison(
        application::semantic_cost::bind({}, offers, &projection)
    );
    const performance::StudyResult sweep = comparison.solve();
    const auto slot = sweep.layout().slot("latency_s").value();
    if (sweep.points().feasible != 2
        || sweep.points().rows[0].frame.at(slot) >= sweep.points().rows[1].frame.at(slot))
        return 13;

    // Slots: x, one, x+1, relu(x+1), relu(x+1)*x.
    using kernels::Op;
    const kernels::KernelProgram region{
        kernels::KernelFamily::Pointwise,
        1,
        {{Op::Constant, {}, 1.}, {Op::Add, {0, 1}}, {Op::Relu, {2}}, {Op::Mul, {0, 3}}}
    };
    KernelOptions options;
    options.workload.scenarios = {{{32, 128}, 0.7}, {{64, 128}, 0.3}};
    const kernels::KernelArtifact generated = engine.compile(region, options);
    if (!generated.guard.supported || generated.source.empty())
        return 4;
    if (argc > 1) {
        std::ofstream out(argv[1]);
        out << generated.source;
        out.close();
        if (!out)
            return 5;
    }
    std::cout
        << engine.target().device().name
        << ": "
        << gemm.ranking.feasible
        << " GEMM schedules, "
        << serving.recommendation.primary.objective.tokens_per_second
        << " tokens/s (modeled)\n";
}
