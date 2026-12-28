#pragma once

#include <proofline/kernels/product_space.hpp>
#include <proofline/layout.hpp>

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace proofline::kernels {
using GemmSize = schedule::Count;

// A typed projection of a device and its selected precision. Policies are
// independent of target names, so custom hardware and calibrated rates replay.
struct GemmTarget {
    schedule::Machine machine;
    std::array<GemmSize, 3> atom;
    double element_bytes, mma_rate, l2_rate, l2_bytes, tmem_per_sm;
    bool tmem, async_copy, tma, grouped_mma, dynamic_registers;
    layout::Bytes banks, bank_width;
    // A manually supplied target may use the same width for both. Zero
    // means the catalogue format has no direct pointer ABI.
    double pointer_bytes = -1.;
    double workspace_bytes = std::numeric_limits<double>::infinity();
    std::string triton_restriction{};
    bool matrix_instruction = true;
    std::string cuda_restriction{};
    double l2_latency = -1.; // seconds; negative means use the device memory estimate
};

struct BankPolicy {
    layout::Bytes alignment, max_vector_bytes, phase_lane_bytes;
    std::vector<std::pair<std::string, layout::Swizzle>> permutations;
};

struct GemmAxes {
    bool tiles{}, block_k{}, sync_stages{}, async_stages{};
    bool warps{}, specialized_warps{}, split_k{};
    [[nodiscard]] bool any() const noexcept;
};

struct GemmPolicy {
    using Axis = std::vector<GemmSize>;
    using Pairs = std::vector<std::pair<GemmSize, GemmSize>>;
    using Thresholds = std::vector<std::pair<GemmSize, double>>;
    Pairs tiles;
    Axis block_k, sync_stages, async_stages, warps, specialized_warps, split_k;
    std::vector<schedule::Kind> modes;
    GemmSize oversize_floor, oversize_multiple, specialize_min_stages, specialize_n_cap,
        pipeline_min_stages;
    double async_efficiency, group_shallow_efficiency, group_deep_efficiency;
    Thresholds issue_by_area, loop_by_bytes;
    Pairs reference_m, reference_n;
    GemmSize default_m, default_n;
    std::vector<schedule::Metric> ranking;
    schedule::Locality locality;
    schedule::RegisterCosts registers;
    GemmSize max_split_waves, barrier_bytes;
    double bandwidth_floor, workspace_fraction;
    std::size_t reject_limit;
    double dominance_epsilon_us;
    // An explicitly supplied list overrides derivation for just that axis.
    GemmAxes derived{};
};

// A lowering fixes ownership, operand representation and live storage.
// Model permits analytical protocols that the executable starters do not.
enum class GemmBackend { Model, Triton, Cuda };

struct GemmRequest {
    GemmSize m, n, k, batch;
    GemmSize max_registers;
    std::size_t top_k;
    bool split = true;
    bool stream = true;
    bool specialize = true;
    bool exhaustive = false;
    GemmBackend backend = GemmBackend::Model;
    std::optional<double> max_workspace_bytes{};
};

struct BankAudit {
    GemmSize k;
    std::string mode;
    GemmSize padding;
    layout::Bytes vector_bytes, before, after;
};

struct GemmDomainInfo {
    GemmAxes derived{};
    occupancy::Capacity capacity{};
    std::array<GemmSize, 3> grain{};
    double operand_bytes{};
    double workspace_bytes{};
    std::size_t panels{};  // distinct (BM, BN, BK) with at least one launch
    std::size_t windows{}; // nonempty (panel, warps, mode, split) stage sets
    GemmSize max_stages{}, max_warps{}, max_split_k{};
    std::size_t priced{};             // actual score evaluations after exact dominance
    std::string unavailable_reason{}; // backend eligibility; Triton advisory for the model
    std::size_t price_bounds{};       // optimistic costs for entire intervals, not points
};

struct GemmSlice {
    ProductWindow resources{};
    GemmSize useful_stages{}, max_warps{}, max_split_k{};
    GemmSize padding{};
    double workspace_bytes{};
    std::vector<GemmSize> stages;
    std::string_view status;
    schedule::Reuse traversal{};
};

struct GemmPlan {
    schedule::Search ranking;
    schedule::Reference reference;
    GemmSize reference_m, reference_n;
    // Witnesses index the shortlist. Only latency-first policies may justify
    // discarding a two-stage split in favor of a faster zero-workspace launch.
    std::optional<std::pair<std::size_t, std::size_t>> dominated_split;
    GemmDomainInfo domain{};
};

// Exact-domain questions carry their own acceptance criteria. A recommendation
// can prioritize workspace, but a certificate minimizes latency and then
// maximizes occupancy over all permitted rows, including complete ties.
struct GemmConstraints {
    double minimum_occupancy_pct;
    double floor_us;
    std::optional<double> target_us{};
};

struct GemmDomain {
    schedule::Search enumeration;
    std::optional<std::size_t> witness;
};

class GemmPlanner {
public:
    GemmPlanner(GemmTarget target, GemmPolicy policy, const BankPolicy& layout);
    [[nodiscard]] GemmPlan search(const GemmRequest& request) const;
    [[nodiscard]] GemmPlan search(const GemmRequest&, schedule::GemmWidths) const;
    [[nodiscard]] GemmSlice inspect(
        const GemmRequest&,
        GemmSize,
        GemmSize,
        GemmSize,
        GemmSize,
        schedule::Kind,
        GemmSize,
        std::optional<schedule::GemmWidths>
    ) const;
    [[nodiscard]] GemmSlice inspect(
        const GemmRequest&,
        GemmSize m,
        GemmSize n,
        GemmSize k,
        GemmSize warps,
        schedule::Kind mode = schedule::Kind::data,
        GemmSize split_k = 1
    ) const;
    // The FX emitter owns a single data-parallel grid. Its FP8 epilogue
    // fixes the width of each scale column before checking launch limits.
    [[nodiscard]] std::optional<schedule::Candidate>
    triton_candidate(GemmRequest request, bool fp8_epilogue, double traffic_bytes = 0.) const;
    [[nodiscard]] std::optional<schedule::Tile>
    triton_tile(GemmRequest request, bool fp8_epilogue, double traffic_bytes = 0.) const;
    [[nodiscard]] GemmDomain
    feasibility(GemmRequest request, const GemmConstraints& constraints) const;
    [[nodiscard]] GemmDomain certificate(
        GemmRequest request,
        const GemmConstraints& constraints,
        std::array<double, 3> walls_us
    ) const;

    [[nodiscard]] GemmDomain certificate(
        GemmRequest,
        const GemmConstraints&,
        std::array<double, 3> walls_us,
        std::optional<schedule::GemmWidths>
    ) const;

    [[nodiscard]] const std::vector<BankAudit>&
    audits() const noexcept {
        return audits_;
    }

    // The CUDA scalar FMA strip uses the native pointer width and a
    // dense pitch, including K smaller than a matrix instruction atom.
    [[nodiscard]] BankAudit cuda_audit(GemmSize k) const;

private:
    [[nodiscard]] schedule::Domain domain(const GemmRequest&) const;
    [[nodiscard]] schedule::Gemm problem(const GemmRequest&) const;
    [[nodiscard]] GemmPlan solve(
        const GemmRequest&,
        bool fp8_epilogue,
        std::optional<schedule::GemmWidths> widths,
        const GemmConstraints* certificate,
        std::array<double, 3> walls_us
    ) const;

    GemmTarget target_;
    GemmPolicy policy_;
    BankPolicy banks_;
    std::vector<schedule::Block> blocks_;
    std::vector<schedule::InnerTile> inner_;
    std::vector<schedule::Strategy> strategies_;
    std::vector<BankAudit> audits_;
};
} // namespace proofline::kernels
