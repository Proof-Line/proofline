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
}
