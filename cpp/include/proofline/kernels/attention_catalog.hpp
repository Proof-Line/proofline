#pragma once
#include <proofline/kernels/attention_search.hpp>
#include <proofline/resources/constraints.hpp>
#include <string>

namespace proofline::kernels {

// Obtain the packaged defaults, then change only the facts of the study.
// MLA uses one latent KV head and absorbs the projection into the query width.
struct AttentionProblem {
    AttentionCount batch, num_q_heads, q_len, kv_len, head_dim;
    std::string dtype;
    bool causal;
    AttentionCount mla_rope_dim, max_regs_per_thread;
    std::size_t top_k;
    std::optional<AttentionCount> num_kv_heads, v_head_dim, mla_kv_lora_rank, paged_kv_block_size;
    std::optional<std::string> kv_dtype;
    std::optional<double> max_workspace_bytes{};
};

[[nodiscard]] AttentionProblem builtin_attention_defaults();

[[nodiscard]] AttentionSchedule
builtin_attention(const resources::ConstraintIR& constraints, const AttentionProblem& problem);
[[nodiscard]] AttentionSchedule
builtin_attention(const resources::ResourceProfile& profile, const AttentionProblem& problem);
[[nodiscard]] AttentionSchedule builtin_attention(
    const resources::ConstraintIR& constraints,
    const AttentionProblem& problem,
    nongemm::AxisPolicy policy
);
[[nodiscard]] AttentionSchedule builtin_attention(
    const resources::ResourceProfile& profile,
    const AttentionProblem& problem,
    nongemm::AxisPolicy policy
);
} // namespace proofline::kernels
