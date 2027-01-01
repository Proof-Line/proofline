#include "proofline/transformation/equality.hpp"
#include "joint_cases.hpp"

#include <cassert>
#include <stdexcept>

namespace eq = proofline::transformation::equality;
using proofline::expression::Instruction;

int
main() {
    const eq::Formula one("one", {}, std::vector<Instruction>{{"literal", 1}});
    const eq::Formula ten("ten", {}, std::vector<Instruction>{{"literal", 10}});
    const eq::Formula volume(
        "m*k*n",
        {"m", "k", "n"},
        std::vector<Instruction>{{"load", 0}, {"load", 1}, {"*", 0}, {"load", 2}, {"*", 0}}
    );
    const eq::Amplification stable{one, one, {}, false};
    eq::SearchPolicy policy{
        {{"matmul_reassociate"}, 8, 512, 5, 256, 1e-4, 1.01},
        {{"matmul", {"direct", {"m", "k", "n"}, {}, volume, one, one}}},
        {{"direct", stable}, {"generic", stable}}
    };
    const eq::Target target{
        1e9,
        1e10,
        2,
        {3., 1., 0.3, 96, 255, true, false},
        {4., 1., 0.5, 0.5, 0.1, 0.5, 0.1, 1., 20., 10., 1.}
    };
    const eq::ErrorBudget budget{1e-2, 1e-7, 65504, 0.05, 16, 1, 1, "fp16"};
    const eq::TensorExpression chain{
        {{{"var", {}, "X"}, {256, 16}, false},
         {{"param", {}, "A"}, {16, 256}, true},
         {{"param", {}, "B"}, {256, 16}, true},
         {{"matmul", {0, 1}}, {256, 256}, false},
         {{"matmul", {3, 2}}, {256, 16}, false}},
        4
    };

    const eq::Discovery result = eq::discover(chain, policy, target, budget, true, 200);
    assert(result.baseline.work == 2 * 256 * 256 * 16);
    assert(result.candidate.work == 256 * 16 * 16);
    assert(result.candidate.kernels == 1);
    assert(result.selected.values[3].constant);
    assert(result.selected.values[result.selected.root].term.algorithm == "mla_weight_absorption");
    eq::SearchPolicy packed = policy;
    auto& cost = packed.costs.at("matmul");
    cost.inputs.emplace_back("rhs_item");
    cost.traffic = eq::Formula("rhs_item", cost.inputs, std::vector<Instruction>{{"load", 3}});
    const eq::Discovery mixed = eq::discover(chain, packed, target, budget, true, 200, 0.75);
    assert(mixed.baseline.traffic == 1.5);
    assert(mixed.candidate.traffic == 0.75);

    // Transposing a runtime product cannot repack its activation. Nor
    // can adding a T(T(.)) alternative change the chosen producer's width.
    packed.rewrites.rules = {"transpose_matmul"};
    const eq::TensorExpression views{
        {{{"var", {}, "X"}, {8, 8}, false},
         {{"param", {}, "A"}, {8, 8}, true},
         {{"param", {}, "B"}, {8, 8}, true},
         {{"transpose", {2}}, {8, 8}, true},
         {{"matmul", {1, 3}}, {8, 8}, true},
         {{"transpose", {4}}, {8, 8}, true},
         {{"transpose", {5}}, {8, 8}, true},
         {{"matmul", {0, 6}}, {8, 8}, false}},
        7
    };
    const auto run = eq::discover(views, packed, target, budget, false, 200, 0.75);
    assert(run.baseline.traffic == 0.75 + target.element_bytes);
    assert(run.candidate.traffic == run.baseline.traffic);
    assert(run.joint.cycles > 0);
    const auto folded = eq::discover(views, packed, target, budget, true, 200, 0.75);
    assert(folded.baseline.traffic == 0.75 && folded.candidate.traffic == 0.75);

    const eq::Discovery training = eq::discover(chain, policy, target, budget, false, 200);
    assert(training.candidate.work == 2 * 256 * 16 * 16);
    assert(training.candidate.kernels == 2);

    // The smaller intermediate costs 0.0000000005 us less despite doing
    // three more scalar multiplies. A rounded tie would choose the slower DAG.
    eq::SearchPolicy precise = policy;
    precise.rewrites.min_launch_us = 1e-12;
    auto& product = precise.costs.at("matmul");
    product.inputs.emplace_back("out");
    product.traffic = eq::Formula("out", product.inputs, std::vector<Instruction>{{"load", 3}});
    eq::Target fast = target;
    fast.throughput = 1e18;
    fast.bandwidth = 2e15;
    const eq::TensorExpression small{
        {{{"var", {}, "X"}, {3, 2}, false},
         {{"var", {}, "A"}, {2, 3}, false},
         {{"var", {}, "B"}, {3, 5}, false},
         {{"matmul", {1, 2}}, {2, 5}, false},
         {{"matmul", {0, 3}}, {3, 5}, false}},
        4
    };
    const auto distinct = eq::discover(small, precise, fast, budget, false, 100);
    assert(distinct.candidate.wall_us < distinct.baseline.wall_us);
    assert(distinct.candidate.work == 63 && distinct.baseline.work == 60);
    assert(distinct.candidate.traffic == 24 && distinct.baseline.traffic == 25);

    // A strict storage-sensitive budget rejects the cheaper parameter fold.
    policy.amplification.emplace("mla_weight_absorption", eq::Amplification{ten, one, {}, true});
    const eq::Discovery restricted = eq::discover(chain, policy, target, budget, true, 200);
    assert(restricted.candidate.work == restricted.baseline.work);
    assert(!restricted.rejected.empty());
    assert(restricted.rejected.front().reason == eq::Rejection::Unstable);

    // Stability of a zero-cost view includes the worst reachable operation,
    // not just the direct verdict of its root.
    eq::TensorExpression viewed = chain;
    viewed.values.push_back({{"transpose", {4}}, {16, 256}, false});
    viewed.root = 5;
    auto relaxed = budget;
    relaxed.tolerance = .2;
    const auto absorbed = eq::discover(viewed, policy, target, relaxed, true, 200);
    assert(absorbed.candidate.stability.algorithm == "mla_weight_absorption");
    assert(absorbed.candidate.stability.amplification == 10);
    assert(absorbed.candidate.stability.stable);

    // Individually both branches prefer A@(B@C); together the original DAG
    // sharing A@B is cheaper. Local extraction must never regress a stable input.
    policy.costs.emplace("add", eq::OperatorCost{"direct", {}, {}, one, one, one});
    const eq::TensorExpression shared{
        {{{"var", {}, "A"}, {384, 256}, false},
         {{"var", {}, "B"}, {256, 256}, false},
         {{"var", {}, "C"}, {256, 256}, false},
         {{"var", {}, "D"}, {256, 256}, false},
         {{"matmul", {0, 1}}, {384, 256}, false},
         {{"matmul", {4, 2}}, {384, 256}, false},
         {{"matmul", {4, 3}}, {384, 256}, false},
         {{"add", {5, 6}}, {384, 256}, false}},
        7
    };
    const auto guarded = eq::discover(shared, policy, target, budget, false, 200);
    assert(guarded.candidate.wall_us <= guarded.baseline.wall_us);
    assert(guarded.candidate.kernels == 4);
    joint_cases::check(policy, target, budget, eq::Amplification{ten, one, {}, true});

    // The same bias term can have a single-use product locally and a shared
    // one in the full assignment. Rebind the formula, including its cache key.
    eq::SearchPolicy epilogue = policy;
    const eq::Formula split(
        "1 - fused",
        {"fused"},
        std::vector<Instruction>{{"literal", 1}, {"load", 0}, {"-", 0}}
    );
    epilogue.costs.emplace(
        "bias_add",
        eq::OperatorCost{"direct", {"fused"}, {}, one, split, split}
    );
    eq::TensorExpression biased{
        {{{"var", {}, "X"}, {4, 4}, false},
         {{"param", {}, "W"}, {4, 4}, true},
         {{"matmul", {0, 1}}, {4, 4}, false},
         {{"param", {}, "b"}, {4}, true},
         {{"bias_add", {2, 3}}, {4, 4}, false},
         {{"add", {2, 4}}, {4, 4}, false}},
        4
    };
    const auto single = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(single.baseline.kernels == 1 && single.candidate.kernels == 1);
    biased.root = 5;
    const auto both = eq::discover(biased, epilogue, target, budget, true, 200);
    assert(both.baseline.kernels == 3 && both.candidate.kernels == 3);

    const eq::Discovery capped = eq::discover(chain, policy, target, budget, true, 5);
    assert(capped.applications == 0 && capped.nodes == 5 && capped.classes == 5);
    assert(capped.joint.stop == eq::JointStop::Unique && !capped.joint.trials);
    assert(capped.node_limit_hit && !capped.fixed_point && capped.rounds == 1);
    assert(result.fixed_point && !result.node_limit_hit && result.rounds > 1);

    // Transpose exchanges the final axes of a batched value. The involution
    // needs just a union even when input construction used the full budget.
    const eq::TensorExpression twice{
        {{{"var", {}, "tokens"}, {4, 3, 32, 7}, false},
         {{"transpose", {0}}, {4, 3, 7, 32}, false},
         {{"transpose", {1}}, {4, 3, 32, 7}, false}},
        2
    };
    const eq::Discovery unchanged = eq::discover(twice, policy, target, budget, false, 3);
    assert(unchanged.selected.values.size() == 3);
    policy.rewrites.rules.insert("transpose_matmul");
    const eq::Discovery cancelled = eq::discover(twice, policy, target, budget, false, 3);
    assert(cancelled.selected.values.size() == 1);
    assert(cancelled.selected.values.front().term.symbol == "tokens");
    assert(cancelled.selected.values.front().shape == twice.values.front().shape);
    assert(cancelled.classes == 2 && cancelled.applications == 1);
    assert(cancelled.joint.cycles == 1 && cancelled.joint.scored == 1);

    eq::TensorExpression invalid = chain;
    invalid.values.front().term.inputs = {0};
    try {
        (void)eq::discover(invalid, policy, target, budget, true, 20);
        assert(false);
    } catch (const std::invalid_argument&) {}

    // Regression: batched LayerNorm(X, gamma, beta) @ W affine absorption must preserve
    // W's batch prefix and insert a singleton row dim (e.g. {2, 1, 1}, never {1, 1}).
    eq::SearchPolicy ln_policy = policy;
    ln_policy.rewrites.rules = {"absorb_affine"};
    const eq::Formula zero("zero", {}, std::vector<Instruction>{{"literal", 0}});
    const eq::Formula ln_work(
        "affine",
        {"affine"},
        std::vector<Instruction>{{"load", 0}, {"literal", 9}, {"*", 0}, {"literal", 1}, {"+", 0}}
    );
    ln_policy.costs.emplace("layernorm", eq::OperatorCost{"direct", {"affine"}, {}, ln_work, one, one});
    ln_policy.costs.emplace("scale_rows", eq::OperatorCost{"direct", {}, {}, one, one, one});
    ln_policy.costs.emplace("bias_add", eq::OperatorCost{"direct", {}, {}, zero, zero, zero});
    ln_policy.amplification.emplace("layernorm_affine_absorb", stable);
    const eq::TensorExpression batched_ln{
        {{{"var", {}, "X"}, {2, 2, 2}, false},
         {{"param", {}, "g"}, {2}, true},
         {{"param", {}, "b"}, {2}, true},
         {{"param", {}, "W"}, {2, 2, 1}, true},
         {{"layernorm", {0, 1, 2}}, {2, 2, 2}, false},
         {{"matmul", {4, 3}}, {2, 2, 1}, false}},
        5
    };
    const eq::Discovery ln_res = eq::discover(batched_ln, ln_policy, target, budget, true, 200);
    bool saw_bias = false;
    for (const auto& v : ln_res.selected.values) {
        if (v.term.op == "bias_add") {
            const auto& bias_val = ln_res.selected.values.at(v.term.inputs.at(1));
            assert((bias_val.shape == eq::Shape{2, 1, 1}));
            saw_bias = true;
        }
    }
    assert(saw_bias);
}
