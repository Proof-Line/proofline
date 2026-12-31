#pragma once

#include "proofline/resources/memory_tier.hpp"
#include "proofline/storage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace proofline::graph {

struct GemmDesc {
    double m{};
    double n{};
    double k{};
    double batch{1.};
    double b_a{2.};
    double b_b{2.};
    double b_c{2.};
    bool aliased_ab{false};
    bool output_materialized{true};
    bool g_a{false};
    bool g_b{false};
    double a_param_fraction{0.};
    double b_param_fraction{0.};
    bool a_shared_batch{false};
    bool b_shared_batch{false};
};

struct SdpaDesc {
    double batch{1.};
    double h_q{1.};
    double h_kv{1.};
    double n_q{};
    double n_k{};
    double d_q{};
    double d_v{};
    double b_q{2.};
    double b_k{2.};
    double b_v{2.};
    double b_o{2.};
    bool causal{false};
    bool bottom_right{false};
    bool g_q{true};
    bool g_k{true};
    bool g_v{true};
    bool allow_saved_p{false};
    // Wave-2 exact MLA shared-latent, unified allow_p_mat & mixed-precision backward widths:
    bool mla_shared_kv{false};
    bool allow_p_mat{true};
    double b_p{0.};
    double b_do{0.};
    double b_lse{0.};
    double b_dq{0.};
    double b_dk{0.};
    double b_dv{0.};
    double d_latent{0.};
    double d_rope{0.};
};

// Unified Hölder-Brascamp-Lieb (HBL) / Shearer tensor contraction descriptor.
// Covers arbitrary higher-order einsum, Conv1d/2d/3d (standard, strided, dilated,
// grouped, 1x1 pointwise, transposed), and multi-tensor contractions.
// For a segment with accessible budget L = M + S bytes, work is bounded by:
//   f_seg(L) = c_cover * (L ^ alpha) / b_eff
// where alpha = sum_j s_j > 1 is the fractional edge-cover exponent,
// c_cover = prod_j (s_j / alpha)^{s_j} * overlap_factor (for GEMM: alpha=1.5,
// c_cover = 3^{-3/2}; for ConvNd with kernel volume K_vol: overlap_factor = sqrt(K_vol)),
// and b_eff = prod_j b_j^{s_j}.
struct HblContractionDesc {
    double work{};
    double alpha{1.5};
    double c_cover{0.19245008972987526}; // 3^{-3/2} (exact GEMM constant)
    double b_eff{2.8284271247461903};    // sqrt(2^3) for BF16/FP16
    double compulsory_reads{};
    double compulsory_writes{};
    double backward_work{};
    double backward_reads{};
    double backward_writes{};
    bool output_materialized{true};
    bool g_input{false};
    bool g_weight{false};
};

// FFT butterfly DAG descriptor (Hong-Kung 1981 / Aggarwal-Vitter 1988).
// Covers 1D/ND complex/real FFTs, spectral convolutions (FNO), and audio pipelines.
// For real/Hermitian transforms (`is_real_fft = true`, e.g. rfft/irfft), supply
// distinct `in_elems`, `out_elems`, `in_elem_bytes`, and `out_elem_bytes` so
// compulsory I/O and the N/2-complex-equivalent butterfly floor stay sound.
struct FftDesc {
    double n{};
    double batch{1.};
    double elem_bytes{8.}; // complex64 default
    bool has_backward{false};
    double in_elems{0.};       // 0 => defaults to n
    double out_elems{0.};      // 0 => defaults to n
    double in_elem_bytes{0.};  // 0 => defaults to elem_bytes
    double out_elem_bytes{0.}; // 0 => defaults to elem_bytes
    bool is_real_fft{false};
};

// Linear recurrence / State-Space Model (SSM) scan descriptor.
// Covers Mamba/Mamba-2, RWKV, GLA, DeltaNet (outer-product state) and
// LSTM/GRU (dense recurrent transition matrix W_hh).
struct SsmScanDesc {
    double batch{1.};
    double seq_len{};
    double n_heads{1.};
    double d_model{};
    double d_state{};
    double b_act{2.};
    double b_state{4.};
    bool dense_transition{false}; // true for LSTM/GRU dense W_hh[d_state, d_state]
    double chunk_size{0.};        // 0 = unconstrained/optimal; >0 = ALG_FAMILY fixed chunk
    bool has_backward{false};
};

// External comparison sort / TopK descriptor (Aggarwal-Vitter 1988).
struct SortTopkDesc {
    double n{};
    double batch{1.};
    double k{0.}; // 0 or >= n means full sort; 1 <= k < n means TopK
    double elem_bytes{4.};
    double line_bytes{0.}; // 0 defaults to elem_bytes
};

// Sparse Matrix-Matrix Multiplication (SpMM / SDDMM) descriptor (`ALG_FAMILY` tier).
// Unconditionally charges 1 active dense row when column deduplication evidence is absent;
// pass certified `distinct_b_rows` / `distinct_b_lines` (and `distinct_a_*` for SDDMM)
// from CSR/CSC index inspection to tighten with cache-line/sector amplification.
struct SpmmDesc {
    double nnz{};
    double m{};
    double n{};
    double k{};
    double elem_bytes{4.};
    double idx_bytes{4.};
    double line_bytes{64.};
    bool is_sddmm{false};
    double distinct_b_rows{0.};
    double distinct_b_lines{0.};
    double distinct_a_rows{0.};
    double distinct_a_lines{0.};
};

using Contraction = std::variant<
    std::monostate,
    GemmDesc,
    SdpaDesc,
    HblContractionDesc,
    FftDesc,
    SsmScanDesc,
    SortTopkDesc,
    SpmmDesc
>;

struct SdpaActiveCounts {
    double pairs_per_head{};
    double n_q_eff{};
    double n_k_eff{};
};

// Costs count FLOPs, bytes and dependent steps. Rates use seconds throughout.
struct Costs {
    double work{};
    double dx{};
    double dw{};
    double traffic{};
    double store_traffic{};
    double remat_traffic{};
    double tiled_traffic{};
    double tiled_backward{};
    double saved_bytes{};
    double recompute_work{};
    double steps{1};
    double gradient_steps{1};
    bool gradient_input{true};
    bool gradient_parameter{true};
    Contraction contraction{};
    // 0 = conservative shared-data group (never summed across persistent tiers);
    // distinct positive IDs certify strictly disjoint input/weight/output storage.
    std::uint32_t disjoint_group_id{0};
};

using Id = std::int64_t;

struct Node {
    Id id;
    Costs costs;
    std::vector<Id> parents;
};

struct Boundary {
    double inputs{};
    double parameters{};
    double outputs{};
    double diff_inputs{};
    double trainable_parameters{};
    double diff_outputs{};
    bool has_grad_boundary{false};
};

// Shared by floating-point graph plans and the exact boundary ledger.
// Excess traffic above each stage's minimum cannot cover compulsory I/O.
template <class Quantity>
struct ForwardTraffic {
    Quantity compulsory, minimum;
};

template <class Q>
[[nodiscard]] ForwardTraffic<Q>
forward_traffic(
    const Q& input_output,
    const Q& parameters,
    const Q& stage_traffic,
    const Q& tiled_excess,
    const Q& largest_spill
) {
    const Q compulsory = input_output + std::min(parameters, stage_traffic);
    return {compulsory, std::max(compulsory + tiled_excess, largest_spill)};
}

struct Machine {
    double throughput{};
    double bandwidth{};
    double step_seconds{};
    double dispatch_seconds{};
    resources::MemoryHierarchy hierarchy{};
    resources::CacheRegime cache_regime{resources::CacheRegime::Cold};
    bool allow_peer_bypass{true};
};

enum class Phase {
    Forward,
    TrainStore,
    TrainRemat,
    PersistentForward,
    PersistentTrain,
    TrainOptimal
};

struct TierEstimate {
    std::string level_name;
    double compulsory_bytes{};
    double hk_bytes{};
    double traffic_bytes{};
    double bandwidth_bps{};
    double seconds{};
};

struct Estimate {
    double forward_work{};
    double backward_work{};
    double forward_steps{};
    double backward_steps{};
    double forward_floor{};
    double forward_stages{};
    double forward_eager{};
    double work{};
    double steps{};
    double compulsory{};
    double minimum_io{};
    double stage_traffic{};
    double floor{};
    double stages{};
    double compute_seconds{};
    double memory_seconds{};
    double tiled_seconds{};
    double serial_seconds{};
    std::size_t preferred_recomputations{};
    std::vector<TierEstimate> tiers{};
    std::string binding_tier{};
};

// Exact L1 contraction I/O kernels (Theorems 2.1-2.4, 3.2, 4.1-4.2).
[[nodiscard]] SdpaActiveCounts
sdpa_active_counts(double n_q, double n_k, bool causal, bool bottom_right = false) noexcept;

// Materialized product with distinct inputs, for L bytes of accessible data.
[[nodiscard]] double gemm_f_seg_exact(double L, double b_a, double b_b, double b_c) noexcept;
[[nodiscard]] double sdpa_f_seg_exact(double L, double d_out, double d_eff_sq) noexcept;

[[nodiscard]] double gemm_compulsory_fwd(const GemmDesc& desc) noexcept;
[[nodiscard]] double gemm_compulsory_bwd(const GemmDesc& desc) noexcept;

[[nodiscard]] double gemm_hk_exact(
    const GemmDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;

[[nodiscard]] double gemm_io_exact(
    const GemmDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;

// Wave-2 RMW C-spill hybrid bound (`LoomisWhitneyGEMM.lean` `rmw_hybrid_cold_bound` / `rmw_double_cold_bound`):
// 2 * sqrt(b_a * b_b * b_c) * (w_once + sqrt(2) * w_rmw) / sqrt(m_domain) (cold zero-loss; warm - 2*p*M).
[[nodiscard]] double gemm_rmw_hybrid_io(
    double w_once,
    double w_rmw,
    double m_domain,
    double b_a = 2.,
    double b_b = 2.,
    double b_c = 2.,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_compulsory_fwd(const SdpaDesc& desc) noexcept;
[[nodiscard]] double sdpa_compulsory_bwd(const SdpaDesc& desc, bool allow_saved_p = false) noexcept;

[[nodiscard]] double sdpa_hk_fwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_hk_bwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_io_fwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sdpa_io_bwd_exact(
    const SdpaDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool allow_saved_p = false
) noexcept;

// Unified HBL contraction, Conv1d/2d/3d, and non-contraction (FFT, SSM, Sort/TopK, SpMM) IO bounds.
[[nodiscard]] HblContractionDesc conv_hbl_desc(
    double batch,
    double c_in,
    double c_out,
    double spatial_out,
    double kernel_vol,
    double groups = 1.,
    double b_x = 2.,
    double b_w = 2.,
    double b_y = 2.,
    double spatial_in = 0.,
    bool transposed = false,
    bool g_input = false,
    bool g_weight = false,
    double active_spatial_pairs = 0.,
    double active_kernel_vol = 0.,
    double active_spatial_in = 0.
) noexcept;

[[nodiscard]] double hbl_f_seg_exact(const HblContractionDesc& desc, double L) noexcept;
[[nodiscard]] double hbl_hk_exact(
    const HblContractionDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;
[[nodiscard]] double hbl_io_exact(
    const HblContractionDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false,
    bool backward = false
) noexcept;

[[nodiscard]] double fft_io_exact(
    const FftDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double ssm_scan_io_exact(
    const SsmScanDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double sort_topk_io_exact(
    const SortTopkDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

[[nodiscard]] double spmm_io_exact(
    const SpmmDesc& desc,
    double m_domain,
    double p_eff = 1.,
    bool warm_end = false
) noexcept;

// An immutable numerical snapshot. The dependency graph is reduced to its
// critical chains at compile time, so evaluating another machine needs no edges.
class Plan {
public:
    Plan(
        std::span<const Node> nodes,
        Boundary boundary,
        StorageScale scale = {},
        std::span<const double> parameter_reads = {}
    );
    [[nodiscard]] Estimate evaluate(const Machine& machine, Phase phase) const;
    [[nodiscard]] std::vector<Estimate> sweep(std::span<const Machine> machines, Phase phase) const;

private:
    std::vector<Costs> stages_;
    std::vector<std::uint8_t> stage_has_consumer_;
    Boundary boundary_;
    double forward_work_{};
    double backward_work_{};
    double persistent_backward_work_{};
    double forward_steps_{};
    double backward_steps_{};
    double forward_traffic_{};
    double store_traffic_{};
    double remat_traffic_{};
    double forward_compulsory_{};
    double forward_minimum_{};
    double store_minimum_{};
    double remat_minimum_{};
    double train_compulsory_{};
    double persistent_forward_{};
    double persistent_train_{};
    double eff_diff_inputs_{};
    double eff_trainable_params_{};
    double eff_diff_outputs_{};
    bool has_grad_{false};
    double monostate_fwd_excess_{};
    double monostate_max_fwd_{};
    double monostate_bwd_excess_{};
    double monostate_max_bwd_{};
    double monostate_max_persistent_bwd_{};
};

[[nodiscard]] double gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept;
[[nodiscard]] double sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept;
} // namespace proofline::graph
