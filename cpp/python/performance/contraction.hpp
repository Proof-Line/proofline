#pragma once

#include "proofline/graph.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings {

// Both semantic graphs and analytical recipes cross the editable DAG boundary.
// Keep the dtype widths, gradient flags and sharing facts needed by graph::Plan.
inline pybind11::dict
contraction_attributes(const graph::Contraction& contraction) {
    using namespace pybind11::literals;
    if (const auto* g = std::get_if<graph::GemmDesc>(&contraction))
        return pybind11::dict(
            "m"_a = g->m,
            "n"_a = g->n,
            "k"_a = g->k,
            "batch"_a = g->batch,
            "b_a"_a = g->b_a,
            "b_b"_a = g->b_b,
            "b_c"_a = g->b_c,
            "g_a"_a = g->g_a,
            "g_b"_a = g->g_b,
            "aliased_ab"_a = g->aliased_ab,
            "output_materialized"_a = g->output_materialized,
            "a_param_fraction"_a = g->a_param_fraction,
            "b_param_fraction"_a = g->b_param_fraction
        );
    if (const auto* a = std::get_if<graph::SdpaDesc>(&contraction))
        return pybind11::dict(
            "batch"_a = a->batch,
            "h_q"_a = a->h_q,
            "h_kv"_a = a->h_kv,
            "b_heads"_a = a->batch * a->h_q,
            "n_q"_a = a->n_q,
            "n_kv"_a = a->n_k,
            "d_qk"_a = a->d_q,
            "d_head"_a = a->d_q,
            "d_v"_a = a->d_v,
            "b_q"_a = a->b_q,
            "b_k"_a = a->b_k,
            "b_v"_a = a->b_v,
            "b_o"_a = a->b_o,
            "is_causal"_a = a->causal,
            "bottom_right"_a = a->bottom_right,
            "q_carries_grad"_a = a->g_q,
            "k_carries_grad"_a = a->g_k,
            "v_carries_grad"_a = a->g_v,
            "allow_saved_p"_a = a->allow_saved_p,
            "mla_shared_kv"_a = a->mla_shared_kv,
            "allow_p_mat"_a = a->allow_p_mat
        );
    return {};
}
} // namespace proofline::bindings
