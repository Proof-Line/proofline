#include "proofline/transformation/rewrites.hpp"

#include <algorithm>
#include <cassert>

int
main() {
    using namespace proofline::transformation::rewrites;
    using proofline::expression::Expression;
    using proofline::expression::Instruction;
    using proofline::semantics::Effect;
    using proofline::semantics::Region;
    const std::vector<Instruction> work{{"literal", 2}, {"load", 0}, {"*", 0}};
    RewritePolicy policy{Expression("2 * macs", {"macs"}, work)};
    const std::vector<Traits>
        traits{{}, {OperationKind::Other, 1}, {}, {OperationKind::Other, 1}, {}};
    const Region pure(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan result = plan_rewrites(pure, traits, policy);
    assert(result.edits.size() == 1 && result.edits[0].action == Action::Reuse);
    assert(result.edits[0].members.at(0) == 6 && result.edits[0].operands.at(0) == 4);
    const Region mutation(
        {{3, "x", {}},
         {4, "sin", {3}},
         {5, "add_", {3}, Effect::Write, 3},
         {6, "sin", {3}},
         {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan kept = plan_rewrites(mutation, traits, policy);
    assert(kept.edits.empty() && kept.effects.size() == 1 && kept.effects.front() == 5);
    const Region observable(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {6, 7}
    );
    assert(plan_rewrites(observable, traits, policy).edits.empty());

    const std::vector<proofline::semantics::Instruction> input{
        {10, "x", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {20, "b", {}, Effect::Pure, {}, {}, "", {{16, 256}}, "float32"},
        {30, "xb", {10, 20}, Effect::Pure, {}, {}, "", {{256, 256}}, "float32"},
        {40, "c", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {50, "result", {30, 40}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
    };
    const std::vector<Traits>
        products{{}, {}, {OperationKind::Product}, {}, {OperationKind::Product}};
    const Region chain(input, {50});
    assert(plan_rewrites(chain, products, policy).edits.empty());
    policy.numerics = Numerics::Algebraic;
    const RewritePlan optimized = plan_rewrites(chain, products, policy);
    assert(optimized.edits.size() == 1 && optimized.edits[0].action == Action::Reassociate);
    assert(optimized.edits[0].replacement_work == 262144);
    assert(optimized.edits[0].operands == std::vector<proofline::semantics::Id>({10, 20, 40}));
    assert(plan_rewrites(Region(input, {30, 50}), products, policy).edits.empty());

    // Distinct input IDs do not prove disjointness at the call site. Even
    // a write-only destination reached through a view can change another
    // input before its saved value is used.
    {
        const Region save(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {2, "y", {}},
             {3, "add0", {1}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {4, "view", {2}, Effect::Pure, 2},
             {5, "update", {}, Effect::State, {}, {}, "", {}, "", {4}},
             {6, "consume", {3}}},
            {6}
        );
        const std::vector<Traits>
            save_traits{{}, {}, {.kind = OperationKind::Add, .scalar = 0.0}, {}, {}, {}};
        RewritePlan saved = plan_rewrites(save, save_traits, policy);
        assert(saved.edits.empty());
        saved.edits.push_back({Action::Substitute, {3}, {1}});
        assert(!verify_rewrite_plan(save, save_traits, policy, saved).valid);
    }

    // Wall 1 Regression 1: Host/identity-observing ops (data_ptr, numpy, is) block CSE
    // even in Numerics::Exact.
    {
        RewritePolicy exact_policy{Expression("2 * macs", {"macs"}, work)};
        exact_policy.numerics = Numerics::Exact;
        const Region host_id(
            {{1, "x", {}},
             {2, "relu", {1}},
             {3, "relu", {1}},
             {4, "data_ptr", {2}, Effect::Host},
             {5, "data_ptr", {3}, Effect::Host},
             {6, "eq", {4, 5}}},
            {6}
        );
        const std::vector<Traits> host_traits{
            {},
            {OperationKind::Other, 1},
            {OperationKind::Other, 1},
            {.kind = OperationKind::Other, .observes_identity = true},
            {.kind = OperationKind::Other, .observes_identity = true},
            {}
        };
        const RewritePlan host_plan = plan_rewrites(host_id, host_traits, exact_policy);
        assert(host_plan.edits.empty());
        assert(verify_rewrite_plan(host_id, host_traits, exact_policy, host_plan).valid);

        // Adversarial corrupted plan forcing CSE on identity-observed values MUST be rejected.
        RewritePlan bad_cse = host_plan;
        bad_cse.edits.push_back({Action::Reuse, {3}, {2}});
        const VerificationReport bad_rep =
            verify_rewrite_plan(host_id, host_traits, exact_policy, bad_cse);
        assert(!bad_rep.valid && bad_rep.issues.front().invariant == "identity_preservation");
    }

    // Wall 1 Regression 2: Non-contiguous slice + 0.0 followed by view MUST NOT substitute,
    // while same slice + 0.0 without layout observers MAY substitute.
    {
        const Region slice_view(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{5, 10}}, "float32"},
             {2, "slice", {1}, Effect::Pure, 1, {}, "", {{5, 6}}, "float32"},
             {3, "add0", {2}, Effect::Pure, {}, {}, "", {{5, 6}}, "float32"},
             {4, "view", {3}, Effect::Pure, 3, {}, "", std::vector<proofline::semantics::Id>{30}, "float32"},
             {5, "sum", {4}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "float32"}},
            {5}
        );
        const std::vector<Traits> sv_traits{
            {},
            {.kind = OperationKind::Other, .contiguous_output = false},
            {.kind = OperationKind::Add, .scalar = 0.0},
            {.kind = OperationKind::ObserveLayout, .observes_layout = true},
            {}
        };
        const RewritePlan sv_plan = plan_rewrites(slice_view, sv_traits, policy);
        assert(sv_plan.edits.empty());
        assert(verify_rewrite_plan(slice_view, sv_traits, policy, sv_plan).valid);

        // Adversarial corrupted plan forcing Substitute(3 -> 2) MUST be rejected.
        RewritePlan bad_subst;
        bad_subst.edits.push_back({Action::Substitute, {3}, {2}});
        const VerificationReport bad_rep =
            verify_rewrite_plan(slice_view, sv_traits, policy, bad_subst);
        assert(!bad_rep.valid
               && bad_rep.issues.front().invariant == "layout_contiguity_preservation");
    }

    // Wall 1 Regression 4: Packed Linear whose post-substitution consumer observes stride/view
    // MUST add that branch to materialized_outputs.
    {
        const Region pack_subst(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4, 8}}, "float32"},
             {2, "l1", {1}, Effect::Pure, {}, {}, "", {{4, 3}}, "float32"},
             {3, "l2", {1}, Effect::Pure, {}, {}, "", {{4, 5}}, "float32"},
             {4, "z", {2}, Effect::Pure, {}, {}, "", {{4, 3}}, "float32"},
             {5, "stride", {4}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "int64"},
             {6, "sum2", {3}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "float32"}},
            {5, 6}
        );
        const std::vector<Traits> ps_traits{
            {},
            {.kind = OperationKind::Linear,
             .signature = 1,
             .placement = 1,
             .in_features = 8,
             .out_features = 3,
             .contiguous_output = true},
            {.kind = OperationKind::Linear,
             .signature = 2,
             .placement = 1,
             .in_features = 8,
             .out_features = 5,
             .contiguous_output = true},
            {.kind = OperationKind::Add, .scalar = 0.0},
            {.kind = OperationKind::ObserveLayout, .observes_layout = true},
            {}
        };
        const RewritePlan ps_plan = plan_rewrites(pack_subst, ps_traits, policy);
        assert(verify_rewrite_plan(pack_subst, ps_traits, policy, ps_plan).valid);
        bool found_pack = false;
        for (const Edit& edit : ps_plan.edits) {
            if (edit.action == Action::Pack) {
                found_pack = true;
                assert(std::ranges::contains(
                    edit.materialized_outputs, proofline::semantics::Id{2}
                ));
            }
        }
        assert(found_pack);

        // Adversarial corrupted plan dropping 2 from materialized_outputs MUST be rejected.
        RewritePlan bad_pack = ps_plan;
        for (Edit& edit : bad_pack.edits) {
            if (edit.action == Action::Pack)
                edit.materialized_outputs.clear();
        }
        const VerificationReport bad_rep =
            verify_rewrite_plan(pack_subst, ps_traits, policy, bad_pack);
        assert(!bad_rep.valid);
    }

    // R4 Regression: `return x, (x + 0).sum()` — observable read-only source `x` MUST plan
    // and verify cleanly without Planner/Verifier mismatch.
    {
        const Region obs_src(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4, 6}}, "float32"},
             {2, "add0", {1}, Effect::Pure, {}, {}, "", {{4, 6}}, "float32"},
             {3, "sum", {2}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "float32"}},
            {1, 3}
        );
        const std::vector<Traits> os_traits{
            {},
            {.kind = OperationKind::Add, .scalar = 0.0},
            {}
        };
        const RewritePlan os_plan = plan_rewrites(obs_src, os_traits, policy);
        assert(verify_rewrite_plan(obs_src, os_traits, policy, os_plan).valid);
        assert(os_plan.edits.size() == 1 && os_plan.edits[0].action == Action::Substitute);
    }

    // R2 Regression: Unbatched 2D Conv1d(spatial_dims=1) + BatchNorm1d(spatial_dims=1)
    // MUST NOT fold; batched 3D Conv1d + BatchNorm1d MAY fold.
    {
        const Region unbatched(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{1, 2}}, "float32"},
             {2, "conv1d", {1}, Effect::Pure, {}, {}, "", {{2, 2}}, "float32"},
             {3, "bn1d", {2}, Effect::Pure, {}, {}, "", {{2, 2}}, "float32"}},
            {3}
        );
        const std::vector<Traits> ub_traits{
            {},
            {.kind = OperationKind::Convolution, .out_features = 2, .spatial_dims = 1},
            {.kind = OperationKind::BatchNorm, .in_features = 2, .spatial_dims = 1}
        };
        assert(plan_rewrites(unbatched, ub_traits, policy).edits.empty());
        // Adversarial Fold on unbatched 2D Conv1d MUST be rejected by verifier.
        RewritePlan bad_fold;
        bad_fold.edits.push_back({Action::Fold, {3, 2}, {1}});
        assert(!verify_rewrite_plan(unbatched, ub_traits, policy, bad_fold).valid);

        const Region batched(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4, 1, 2}}, "float32"},
             {2, "conv1d", {1}, Effect::Pure, {}, {}, "", {{4, 2, 2}}, "float32"},
             {3, "bn1d", {2}, Effect::Pure, {}, {}, "", {{4, 2, 2}}, "float32"}},
            {3}
        );
        const RewritePlan b_plan = plan_rewrites(batched, ub_traits, policy);
        assert(b_plan.edits.size() == 1 && b_plan.edits[0].action == Action::Fold);
    }

    // Closed-world Opaque guard: Effect::Opaque consumer blocks non-contiguous Substitute
    // even when traits.observes_layout == false.
    {
        const Region opq_reg(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{5, 10}}, "float32"},
             {2, "slice", {1}, Effect::Pure, 1, {}, "", {{5, 6}}, "float32"},
             {3, "add0", {2}, Effect::Pure, {}, {}, "", {{5, 6}}, "float32"},
             {4, "unknown_op", {3}, Effect::Opaque, {}, {}, "", {{5, 6}}, "float32"}},
            {4}
        );
        const std::vector<Traits> opq_traits{
            {},
            {.kind = OperationKind::Other, .contiguous_output = false},
            {.kind = OperationKind::Add, .scalar = 0.0},
            {.kind = OperationKind::Other, .observes_layout = false}
        };
        const RewritePlan opq_plan = plan_rewrites(opq_reg, opq_traits, policy);
        assert(opq_plan.edits.empty());
    }

    // R7 Regression: Translation validator MUST reject value-changing edits, policy violations,
    // malformed empty operands (without UB), and missing-leaf Reassociate plans.
    {
        const Region val_reg(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {2, "add1", {1}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {3, "add2", {1}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {4, "sum", {2, 3}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "float32"}},
            {4}
        );
        const std::vector<Traits> val_traits{
            {},
            {.kind = OperationKind::Add, .signature = 10, .scalar = 1.0},
            {.kind = OperationKind::Add, .signature = 20, .scalar = 2.0},
            {}
        };
        // 1) Reuse(x+2 -> x+1) rejected (mismatched signature)
        RewritePlan bad_reuse;
        bad_reuse.edits.push_back({Action::Reuse, {3}, {2}});
        assert(!verify_rewrite_plan(val_reg, val_traits, policy, bad_reuse).valid);

        // 2) Zero(x+2, source=x) rejected (not a zero identity)
        RewritePlan bad_zero;
        bad_zero.edits.push_back({Action::Zero, {3}, {1}});
        assert(!verify_rewrite_plan(val_reg, val_traits, policy, bad_zero).valid);

        // 3) Zero with empty operands rejected cleanly without UB
        RewritePlan empty_zero;
        empty_zero.edits.push_back({Action::Zero, {3}, {}});
        assert(!verify_rewrite_plan(val_reg, val_traits, policy, empty_zero).valid);

        // 4) Valid Zero under Exact policy rejected (policy_admission)
        const Region z_reg(
            {{1, "x", {}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {2, "mul0", {1}, Effect::Pure, {}, {}, "", {{4}}, "float32"},
             {3, "sum", {2}, Effect::Pure, {}, {}, "", std::vector<proofline::semantics::Id>{}, "float32"}},
            {3}
        );
        const std::vector<Traits> z_traits{{}, {.kind = OperationKind::Multiply, .scalar = 0.0}, {}};
        RewritePolicy exact_pol{Expression("2 * macs", {"macs"}, work)};
        exact_pol.numerics = Numerics::Exact;
        RewritePlan exact_zero;
        exact_zero.edits.push_back({Action::Zero, {2}, {1}});
        assert(!verify_rewrite_plan(z_reg, z_traits, exact_pol, exact_zero).valid);
        assert(verify_rewrite_plan(z_reg, z_traits, policy, exact_zero).valid);

        // 5) Reassociate missing leaf C on (A@B)@C rejected
        RewritePlan bad_reassoc;
        Edit e{Action::Reassociate, {50, 30}, {10, 20, 40}};
        e.steps = {{0, 1}};
        bad_reassoc.edits.push_back(std::move(e));
        assert(!verify_rewrite_plan(chain, products, policy, bad_reassoc).valid);

        // 6) Reassociate duplicating leaf (0, 1) then (3, 1) rejected
        RewritePlan bad_reassoc2;
        Edit e2{Action::Reassociate, {50, 30}, {10, 20, 40}};
        e2.steps = {{0, 1}, {3, 1}};
        bad_reassoc2.edits.push_back(std::move(e2));
        assert(!verify_rewrite_plan(chain, products, policy, bad_reassoc2).valid);
    }
}
