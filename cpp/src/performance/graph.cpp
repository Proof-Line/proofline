#include "proofline/graph.hpp"
#include "proofline/roofline.hpp"
#include "proofline/topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace proofline::graph {
namespace {

// Keep small activation terms when a trace also contains very large contractions.
struct Sum {
    double hi{};
    double lo{};

    void
    add(double x) noexcept {
        const double next = hi + x;
        lo += hi >= x ? (hi - next) + x : (x - next) + hi;
        hi = next;
    }

    [[nodiscard]] double
    value() const noexcept {
        return hi + lo;
    }
};

struct Depth {
    double forward{};
    double backward{};

    void
    join(Depth other) noexcept {
        forward = std::max(forward, other.forward);
        backward = std::max(backward, other.backward);
    }

    void
    append(const Costs& c) noexcept {
        forward += c.steps;
        backward += c.gradient_input ? c.gradient_steps : 0.;
    }
};

// Callers constructing graphs directly may supply sparse IDs and any insertion
// order. Resolve them only when the fast path (dense ID, topological order) fails.
Depth
unordered_depth(std::span<const Node> nodes) {
    const topology::Order order = topology::resolve(nodes);
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (const std::size_t i : order.order) {
        for (const std::size_t parent : order.parents[i]) {
            depth[i].join(depth[parent]);
        }
        depth[i].append(nodes[i].costs);
        longest.join(depth[i]);
    }
    return longest;
}

Depth
critical_depth(std::span<const Node> nodes) {
    // Reversing every edge preserves path weights. Compute both the forward
    // and activation-gradient longest paths together, without a transpose.
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Node& node = nodes[i];
        if (node.id != static_cast<Id>(i)) {
            return unordered_depth(nodes);
        }
        for (const Id parent : node.parents) {
            if (parent < 0 || parent >= node.id) {
                return unordered_depth(nodes);
            }
            depth[i].join(depth[static_cast<std::size_t>(parent)]);
        }
        depth[i].append(node.costs);
        longest.join(depth[i]);
    }
    return longest;
}

bool
valid(double x) noexcept {
    return x >= 0. && std::isfinite(x);
}

void
check_node(const Node& node) {
    const Costs& c = node.costs;
    if (!(valid(c.work)
          && valid(c.dx)
          && valid(c.dw)
          && valid(c.traffic)
          && valid(c.store_traffic)
          && valid(c.remat_traffic)
          && valid(c.tiled_traffic)
          && valid(c.tiled_backward)
          && valid(c.saved_bytes)
          && valid(c.recompute_work)
          && valid(c.steps)
          && valid(c.gradient_steps))) {
        throw std::invalid_argument(
            "DAG node "
            + std::to_string(node.id)
            + " requires finite nonnegative work, bytes and steps"
        );
    }
}

[[nodiscard]] double
gemm_segment_ratio(
    const GemmDesc& d,
    double m_domain,
    double s_bytes,
    bool backward,
    bool force_unmaterialized
) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.k <= 0. || d.batch <= 0.) {
        return 0.;
    }
    if (!std::isfinite(m_domain) || m_domain <= 0. || s_bytes <= 0.) {
        return 0.;
    }
    double mult = 1.0;
    if (backward) {
        if (d.aliased_ab) {
            mult = (d.g_a || d.g_b) ? 1.0 : 0.0;
        } else {
            mult = (d.g_a ? 1.0 : 0.0) + (d.g_b ? 1.0 : 0.0);
        }
    }
    if (mult <= 0.) {
        return 0.;
    }
    const double b_a = std::max(d.b_a, 1e-12);
    const double b_b = std::max(d.b_b, 1e-12);
    const double b_c = std::max(d.b_c, 1e-12);
    const double w_mul = mult * d.batch * d.m * d.n * d.k;
    const double L = m_domain + s_bytes;
    const bool materialized = backward || (d.output_materialized && !force_unmaterialized);

    if (materialized) {
        if (d.aliased_ab && !backward) {
            // Unconditional SYRK-sound aliased bound: handles symmetric upper-triangle
            // schedules computing only i <= j (constant 1/sqrt(2), matching nt=1 SYRK to 1.00x).
            const double b_x = std::min(b_a, b_b);
            const double f_seg = (2.0 * std::sqrt(2.0) / (b_x * std::sqrt(b_c))) * std::pow(L / 3.0, 1.5);
            return f_seg > 0. ? w_mul / f_seg : 0.;
        }
        const double f_seg = gemm_f_seg_exact(L, b_a, b_b, b_c);
        return f_seg > 0. ? w_mul / f_seg : 0.;
    }

    // Theorem 2.4: unmaterialized GEMM with nonlinear epilogue over K.
    const double b_prod = std::sqrt(b_a * b_b * b_c);
    const double part_mult = d.aliased_ab ? 2.0 : 1.0;
    const double comp_mult = d.aliased_ab ? 4.0 : 1.0;
    const double f_part = part_mult * std::pow((m_domain + L) / 3.0, 1.5) / b_prod;
    const double f_comp = comp_mult * (L * L) / (4.0 * d.k * b_a * b_b);
    const double f_seg = f_part + f_comp;
    return f_seg > 0. ? w_mul / f_seg : 0.;
}

[[nodiscard]] double
sdpa_k_read_row(const SdpaDesc& d, bool needs_v) noexcept {
    const double b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.);
    if (d.mla_shared_kv) {
        if (d.d_latent > 0.) {
            return d.d_latent * b_k + std::max(d.d_rope, 0.) * b_k;
        }
        return std::max(d.d_q * b_k, needs_v ? d.d_v * b_v : 0.);
    }
    return d.d_q * b_k + (needs_v ? d.d_v * b_v : 0.);
}

// Weighted mixed-precision, MLA, and AM-GM d_v-sliced forward quadratic coefficient.
// - Eliminates b_min collapse (up to 4x on BF16 Q/O + INT4 KV)
// - Eliminates DeepSeek-V3 MLA 1.889x overcount (`mla_shared_kv = true`)
// - Accounts for d_v-sliced FlashAttention when d_q * sqrt((b_q*b_k)/(b_o*b_v)) < d_v
//   (exact AM-GM minimum d_q * d_v * (sqrt(b_q*b_v) + sqrt(b_k*b_o))^2; recovers 4*d_q*d_v*b^2).
[[nodiscard]] double
sdpa_fwd_weighted_coeff(const SdpaDesc& d) noexcept {
    const double b_q = std::max(d.b_q, 0.);
    const double b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.);
    const double b_o = std::max(d.b_o, 0.);
    const double c_q = d.d_q * b_q + d.d_v * b_o;
    const double c_k = sdpa_k_read_row(d, true);
    double coeff = c_q * c_k;
    if (!d.mla_shared_kv && b_o > 0. && b_v > 0.) {
        const double s_star = d.d_q * std::sqrt((b_q * b_k) / (b_o * b_v));
        if (s_star < d.d_v) {
            const double s_term = std::sqrt(b_q * b_v) + std::sqrt(b_k * b_o);
            coeff = std::min(coeff, d.d_q * d.d_v * s_term * s_term);
        }
    }
    return coeff;
}

// Exact minimum backward quadratic coefficient across ALL 5 set partitions of {dQ, dK, dV},
// including {dQ} | {dK, dV} (`CausalFlashAttentionIO.lean` `bwdRowCoeff`) and d_v-slicing
// for the column-decoupled dV-only group.
[[nodiscard]] double
sdpa_bwd_weighted_coeff(const SdpaDesc& d) noexcept {
    if (!(d.g_q || d.g_k || d.g_v)) {
        return 0.;
    }
    const double b_q = std::max(d.b_q, 0.);
    const double b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.);
    const double b_o = std::max(d.b_o, 0.);
    const double b_do = d.b_do > 0. ? d.b_do : b_o;
    const double b_dq = d.b_dq > 0. ? d.b_dq : b_q;
    const double b_dk = d.b_dk > 0. ? d.b_dk : b_k;
    const double b_dv = d.b_dv > 0. ? d.b_dv : b_v;

    const auto group_price = [&](bool gq, bool gk, bool gv) noexcept -> double {
        if (!(gq || gk || gv))
            return 0.;
        const double x = d.d_q * b_q + d.d_v * b_do + (gq ? d.d_q * b_dq : 0.);
        const double y =
            sdpa_k_read_row(d, gq || gk) + (gk ? d.d_q * b_dk : 0.) + (gv ? d.d_v * b_dv : 0.);
        double price = x * y;
        if (!d.mla_shared_kv && !gq && !gk && gv && b_do > 0. && b_dv > 0.) {
            const double s_star = d.d_q * std::sqrt((b_q * b_k) / (b_do * b_dv));
            if (s_star < d.d_v) {
                const double s_term = std::sqrt(b_q * b_dv) + std::sqrt(b_k * b_do);
                price = std::min(price, d.d_q * d.d_v * s_term * s_term);
            }
        }
        return price;
    };

    if (d.g_q && d.g_k && d.g_v) {
        const double p_qkv = group_price(true, true, true);
        const double p_qk_v = group_price(true, true, false) + group_price(false, false, true);
        const double p_qv_k = group_price(true, false, true) + group_price(false, true, false);
        const double p_q_kv = group_price(true, false, false) + group_price(false, true, true);
        const double p_q_k_v =
            group_price(true, false, false)
            + group_price(false, true, false)
            + group_price(false, false, true);
        return std::min({p_qkv, p_qk_v, p_qv_k, p_q_kv, p_q_k_v});
    }
    if (d.g_q && d.g_k) {
        return std::min(
            group_price(true, true, false),
            group_price(true, false, false) + group_price(false, true, false)
        );
    }
    if (d.g_q && d.g_v) {
        return std::min(
            group_price(true, false, true),
            group_price(true, false, false) + group_price(false, false, true)
        );
    }
    if (d.g_k && d.g_v) {
        return std::min(
            group_price(false, true, true),
            group_price(false, true, false) + group_price(false, false, true)
        );
    }
    return group_price(d.g_q, d.g_k, d.g_v);
}

[[nodiscard]] double
sdpa_effective_bp(const SdpaDesc& d) noexcept {
    if (d.b_p > 0.)
        return d.b_p;
    return std::min({std::max(d.b_q, 0.), std::max(d.b_k, 0.), std::max(d.b_v, 0.), std::max(d.b_o, 0.)});
}

// Exact closed-form stationary segment budget S* = u* M in [M, 4M] for Theorem 2.4
// unmaterialized fused-epilogue GEMM (`LoomisWhitneyGEMM.lean`).
// Minimizes (f_part(S) + f_comp(S)) / S over all S > 0 via the strictly monotonic root
// (A_p / 2) * sqrt(2 + u) * (4 - u) = A_c * (u^2 - 1) on u in [1, 4].
[[nodiscard]] double
unmat_gemm_optimal_s(const GemmDesc& d, double m_domain) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0. || d.k <= 0.) {
        return m_domain;
    }
    const double b_a = std::max(d.b_a, 1e-12);
    const double b_b = std::max(d.b_b, 1e-12);
    const double b_c = std::max(d.b_c, 1e-12);
    const double part_mult = d.aliased_ab ? 2.0 : 1.0;
    const double comp_mult = d.aliased_ab ? 4.0 : 1.0;
    const double a_p = part_mult * std::sqrt(m_domain) / (3.0 * std::sqrt(3.0) * std::sqrt(b_a * b_b * b_c));
    const double a_c = comp_mult * m_domain / (4.0 * d.k * b_a * b_b);
    if (a_c <= 0.)
        return 4.0 * m_domain;
    if (a_p <= 0.)
        return m_domain;
    double lo = 1.0, hi = 4.0;
    for (int iter = 0; iter < 48; ++iter) {
        const double u = 0.5 * (lo + hi);
        const double deriv_num = 0.5 * a_p * std::sqrt(2.0 + u) * (u - 4.0) + a_c * (u * u - 1.0);
        if (deriv_num < 0.0) {
            lo = u;
        } else {
            hi = u;
        }
    }
    return 0.5 * (lo + hi) * m_domain;
}

[[nodiscard]] double
sdpa_segment_ratio(
    const SdpaDesc& d,
    double m_domain,
    double s_bytes,
    bool backward
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0. || s_bytes <= 0.) {
        return 0.;
    }
    if (d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0. || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    if (backward && !(d.g_q || d.g_k || d.g_v)) {
        return 0.;
    }
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double n_pairs = d.batch * d.h_q * act.pairs_per_head;
    const double raw_coeff = backward ? sdpa_bwd_weighted_coeff(d) : sdpa_fwd_weighted_coeff(d);
    if (n_pairs <= 0. || raw_coeff <= 0.) {
        return 0.;
    }
    const double L = m_domain + s_bytes;
    if (!d.allow_p_mat) {
        return (4.0 * raw_coeff * n_pairs) / (L * L);
    }
    const double b_p = sdpa_effective_bp(d);
    const double b_min = std::min({
        std::max(d.b_q, 0.),
        std::max(d.b_k, 0.),
        std::max(d.b_v, 0.),
        std::max(d.b_o, 0.)
    });
    const double b_ref = (b_p > 0. && b_min > 0.) ? std::min(b_p, b_min) : std::max(b_p, b_min);
    if (b_ref <= 0.) {
        return 0.;
    }
    const double l_words = L / b_ref;
    const double d_eff_sq = raw_coeff / (b_ref * b_ref);
    const double d_out =
        !backward
            ? d.d_v
            : ((d.g_v ? d.d_v : 0.) + ((d.g_q ? 1.0 : 0.) + (d.g_k ? 1.0 : 0.)) * d.d_q);
    const double f_seg = sdpa_f_seg_exact(l_words, d_out, d_eff_sq);
    return f_seg > 0. ? (n_pairs * d_out) / f_seg : 0.;
}

// Theorem 5.1 (guarded): multi-operator HK bound across GEMM + SDPA stages.
// Persistent multi-stage graphs may share inputs across stages (KTierHierarchyBounds.lean
// 8-dot-product 544 B < 640 B counterexample), so persistent multi-stage takes max across
// stages rather than summing independent ratios; sequential materialized stages use
// unified superadditive segment accumulation with zero -(p-1)*S cold dead zone.
[[nodiscard]] double
graph_hk_for_tier(
    std::span<const Costs> stages,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool include_backward,
    bool persistent_internal_unmat
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    if (persistent_internal_unmat && stages.size() > 1) {
        // Sound persistent guard: avoid summing overlapping-input persistent stages.
        double best = 0.;
        for (std::size_t idx = 0; idx < stages.size(); ++idx) {
            const Costs& c = stages[idx];
            const bool is_internal = (idx + 1 < stages.size());
            if (const auto* g = std::get_if<GemmDesc>(&c.contraction)) {
                GemmDesc tmp = *g;
                if (is_internal)
                    tmp.output_materialized = false;
                best = std::max(best, gemm_hk_exact(tmp, m_domain, p, warm_end, false));
                if (include_backward) {
                    best = std::max(best, gemm_hk_exact(*g, m_domain, p, warm_end, true));
                }
            } else if (const auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
                best = std::max(best, sdpa_hk_fwd_exact(*a, m_domain, p, warm_end));
                if (include_backward) {
                    best = std::max(best, sdpa_hk_bwd_exact(*a, m_domain, p, warm_end));
                }
            }
        }
        return best;
    }

    // Sequential materialized stages (or single stage): unified superadditive segment ratio.
    const std::array<double, 3> budgets{m_domain, 2.0 * m_domain, 4.0 * m_domain};
    double best = 0.;
    for (const double s : budgets) {
        Sum segments;
        for (const Costs& c : stages) {
            if (const auto* g = std::get_if<GemmDesc>(&c.contraction)) {
                segments.add(gemm_segment_ratio(*g, m_domain, s, false, false));
                if (include_backward) {
                    segments.add(gemm_segment_ratio(*g, m_domain, s, true, false));
                }
            } else if (const auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
                segments.add(sdpa_segment_ratio(*a, m_domain, s, false));
                if (include_backward) {
                    segments.add(sdpa_segment_ratio(*a, m_domain, s, true));
                }
            }
        }
        const double r = segments.value();
        if (r <= 0.) {
            continue;
        }
        double q_s = 0.;
        if (p == 1.0) {
            q_s = s * std::max(0.0, std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0);
        } else {
            q_s = s * std::max(0.0, r - 1.0) - (warm_end ? 2.0 * p * m_domain : 0.0);
        }
        best = std::max(best, q_s);
    }
    // Also never fall below single-stage exact closed-form optimum (e.g. unmaterialized S*).
    if (stages.size() == 1) {
        const Costs& c = stages.front();
        if (const auto* g = std::get_if<GemmDesc>(&c.contraction)) {
            best = std::max(best, gemm_hk_exact(*g, m_domain, p, warm_end, false));
            if (include_backward) {
                best = std::max(best, gemm_hk_exact(*g, m_domain, p, warm_end, true));
            }
        } else if (const auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
            best = std::max(best, sdpa_hk_fwd_exact(*a, m_domain, p, warm_end));
            if (include_backward) {
                best = std::max(best, sdpa_hk_bwd_exact(*a, m_domain, p, warm_end));
            }
        }
    }
    return best;
}

struct CheckpointItem {
    double saved{};
    double recompute{};
};

struct WaterfillResult {
    double extra_work{};
    double saved_bytes{};
    double stage_seconds{};
    std::size_t recomputed_count{};
};

} // namespace

SdpaActiveCounts
sdpa_active_counts(double n_q, double n_k, bool causal, bool bottom_right) noexcept {
    if (n_q <= 0. || n_k <= 0.) {
        return {0., 0., 0.};
    }
    if (!causal) {
        return {n_q * n_k, n_q, n_k};
    }
    if (!bottom_right) {
        // PyTorch default top-left causal mask: j <= i.
        if (n_q <= n_k) {
            return {0.5 * n_q * (n_q + 1.0), n_q, n_q};
        }
        return {n_k * n_q - 0.5 * n_k * (n_k - 1.0), n_q, n_k};
    }
    // FlashAttention-2/3 bottom-right causal mask: j <= i + n_k - n_q.
    if (n_q <= n_k) {
        return {n_q * n_k - 0.5 * n_q * (n_q - 1.0), n_q, n_k};
    }
    return {0.5 * n_k * (n_k + 1.0), n_k, n_k};
}

double
gemm_f_seg_exact(double L, double b_a, double b_b, double b_c) noexcept {
    if (!(L > 0. && std::isfinite(L) && b_a > 0. && b_b > 0. && b_c > 0.))
        return 0.;
    return (1. / std::sqrt(b_a * b_b * b_c)) * std::pow(L / 3., 1.5);
}

double
sdpa_f_seg_exact(double L, double d_out, double d_eff_sq) noexcept {
    if (L <= 0. || d_out <= 0. || d_eff_sq <= 0. || !std::isfinite(L)) {
        return 0.;
    }
    const auto eval_u = [L, d_out, d_eff_sq](double u) noexcept -> double {
        const double r = std::max(0.0, L - u);
        const double fused = (d_out * r * r) / (4.0 * d_eff_sq);
        const double mat = std::min(d_out * u, 0.5 * r * std::sqrt(std::max(0.0, u)));
        return fused + mat;
    };
    const double u_sw = std::clamp(
        L + 2.0 * d_out * d_out - 2.0 * d_out * std::sqrt(L + d_out * d_out),
        0.0,
        L
    );
    double best = std::max({eval_u(0.0), eval_u(u_sw), eval_u(L)});
    const double u_hi = L / 3.0;
    if (u_sw < u_hi) {
        const double l_32 = L * std::sqrt(L);
        const double kappa = (d_out * std::sqrt(L)) / (4.0 * d_eff_sq);
        const auto h = [l_32, kappa](double y) noexcept -> double {
            const double one_m = 1.0 - y * y;
            return l_32 * (kappa * one_m * one_m + 0.5 * one_m * y);
        };
        const auto hp = [l_32, kappa](double y) noexcept -> double {
            const double y2 = y * y;
            return l_32 * (-4.0 * kappa * y * (1.0 - y2) + 0.5 * (1.0 - 3.0 * y2));
        };
        double lo = std::sqrt(std::max(0.0, u_sw / L));
        double hi = 1.0 / std::sqrt(3.0);
        if (hp(lo) > 0.0) {
            for (int iter = 0; iter < 48; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (hp(mid) > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // Concavity on [0, 1/sqrt(3)] guarantees the tangent at `lo` upper-bounds the peak.
            const double upper = h(lo) + std::max(0.0, hp(lo)) * (hi - lo);
            best = std::max(best, upper);
        }
    }
    return best;
}

namespace {
// A warm level can keep some inputs resident and leave some outputs in
// place. Bound each direction separately, using the same read/write demand
// as the cold compulsory calculation and observed adjoints.
struct Transfers {
    double reads{}, writes{};

    [[nodiscard]] double
    external(double capacity = 0.) const noexcept {
        if (capacity <= 0.)
            return reads + writes;
        return std::max(0., reads - capacity) + std::max(0., writes - capacity);
    }
};

double
retained(double domain, double parallelism, bool warm_end) noexcept {
    return warm_end && domain > 0. && std::isfinite(domain) ? domain * parallelism : 0.;
}

Transfers
gemm_transfers(const GemmDesc& d, bool backward) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.batch <= 0.)
        return {};
    const double c = d.batch * d.m * d.n * std::max(d.b_c, 0.);
    if (d.k <= 0.) {
        if (!backward)
            return {0., d.output_materialized ? c : 0.};
        return {};
    }
    const double a = (d.a_param_fraction >= 0.5 ? 1. : d.batch) * d.m * d.k * std::max(d.b_a, 0.);
    const double b = (d.b_param_fraction >= 0.5 ? 1. : d.batch) * d.k * d.n * std::max(d.b_b, 0.);
    if (!backward)
        return {d.aliased_ab ? std::max(a, b) : a + b, d.output_materialized ? c : 0.};
    if (!(d.g_a || d.g_b))
        return {};
    if (d.aliased_ab)
        return {c + std::max(a, b), std::max(a, b)};
    // Fused dA+dB reads dC once. Each active gradient reads the other
    // operand and writes its own shape at that operand's storage width.
    return {c + (d.g_a ? b : 0.) + (d.g_b ? a : 0.), (d.g_a ? a : 0.) + (d.g_b ? b : 0.)};
}
} // namespace

double
gemm_compulsory_fwd(const GemmDesc& d) noexcept {
    return gemm_transfers(d, false).external();
}

double
gemm_compulsory_bwd(const GemmDesc& d) noexcept {
    return gemm_transfers(d, true).external();
}

double
gemm_hk_exact(
    const GemmDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool backward
) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.k <= 0. || d.batch <= 0.) {
        return 0.;
    }
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const bool materialized = backward || d.output_materialized;
    if (materialized) {
        // Sharp S = 2*M Hong-Kung segment bound (constant 2*sqrt(bA*bB*bC)/sqrt(M),
        // SYRK aliased 1/sqrt(2)): returns 0.0 when the entire GEMM fits in M (r <= 1),
        // exact 2*M*(ceil(r)-1) at p=1, and eliminates the -(p-1)*2*M cold parallel
        // dead zone (`gemm_parallel_cold_zero_deadzone`) when p > 1 and !warm_end.
        const double s = 2.0 * m_domain;
        const double r = gemm_segment_ratio(d, m_domain, s, backward, false);
        if (r <= 0.) {
            return 0.;
        }
        if (p == 1.0) {
            return std::max(0.0, s * std::max(0.0, std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0));
        }
        const double q_cold = s * std::max(0.0, r - 1.0);
        return warm_end ? std::max(0.0, q_cold - 2.0 * p * m_domain) : q_cold;
    }

    // Theorem 2.4 unmaterialized fused-epilogue GEMM (`unmat_gemm_io_lower`):
    // Exact closed-form stationary point S* = u* M in [M, 4M] plus lower bracket M
    // (small-W boundary safety), replacing the heuristic 7-point sweep.
    const double s_opt = unmat_gemm_optimal_s(d, m_domain);
    double best = 0.;
    for (const double s : {s_opt, m_domain}) {
        const double r = gemm_segment_ratio(d, m_domain, s, backward, false);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * std::max(0.0, std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * std::max(0.0, r - 1.0) - (warm_end ? 2.0 * p * m_domain : 0.0);
        best = std::max(best, q_s);
    }
    return best;
}

double
gemm_io_exact(
    const GemmDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool backward
) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.batch <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const double q_comp = gemm_transfers(d, backward).external(retained(m_domain, p, warm_end));
    const double q_hk = gemm_hk_exact(d, m_domain, p, warm_end, backward);
    // LoomisWhitneyGEMM.lean `gemm_cold_zero_loss_square_bound` &
    // `gemm_parallel_cold_zero_deadzone`: for any cold-start materialized
    // non-aliased GEMM, 4*bA*bB*bC*W^2 <= M*Q^2 with zero -2*M subtraction.
    double q_cold_zero_loss = 0.;
    if (!warm_end && !backward && !d.aliased_ab && d.output_materialized
        && d.k > 0. && std::isfinite(m_domain) && m_domain > 0.
        && d.b_a > 0. && d.b_b > 0. && d.b_c > 0.) {
        const double w_mul = d.batch * d.m * d.n * d.k;
        q_cold_zero_loss = 2.0 * std::sqrt((d.b_a * d.b_b * d.b_c) / m_domain) * w_mul;
    }
    return std::max({q_comp, q_hk, q_cold_zero_loss});
}

double
gemm_rmw_hybrid_io(
    double w_once,
    double w_rmw,
    double m_domain,
    double b_a,
    double b_b,
    double b_c,
    double p_eff,
    bool warm_end
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0. || b_a <= 0. || b_b <= 0. || b_c <= 0.) {
        return 0.;
    }
    const double w1 = std::max(0.0, w_once);
    const double w2 = std::max(0.0, w_rmw);
    const double p = std::max(1.0, p_eff);
    const double q_vol =
        (2.0 * std::sqrt(b_a * b_b * b_c) * (w1 + std::sqrt(2.0) * w2)) / std::sqrt(m_domain);
    return warm_end ? std::max(0.0, q_vol - 2.0 * p * m_domain) : q_vol;
}

namespace {
Transfers
sdpa_transfers(const SdpaDesc& d, bool backward, bool allow_saved_p = false) noexcept {
    if (d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0. || d.d_q <= 0. || d.d_v <= 0.)
        return {};
    if (backward && !(d.g_q || d.g_k || d.g_v))
        return {};
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double h_kv = d.h_kv > 0. ? d.h_kv : d.h_q;
    const double b_q = std::max(d.b_q, 0.), b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.), b_o = std::max(d.b_o, 0.);
    if (!backward) {
        return {
            d.batch * (d.h_q * act.n_q_eff * d.d_q * b_q
                      + h_kv * act.n_k_eff * sdpa_k_read_row(d, true)),
            d.batch * d.h_q * d.n_q * d.d_v * b_o
        };
    }
    const double b_do = d.b_do > 0. ? d.b_do : b_o;
    const double b_lse = std::max(d.b_lse, 0.);
    const double b_dq = d.b_dq > 0. ? d.b_dq : b_q;
    const double b_dk = d.b_dk > 0. ? d.b_dk : b_k;
    const double b_dv = d.b_dv > 0. ? d.b_dv : b_v;
    const double q_writes = d.batch * (
        (d.g_q ? d.h_q * d.n_q * d.d_q * b_dq : 0.)
        + (d.g_k ? h_kv * d.n_k * d.d_q * b_dk : 0.)
        + (d.g_v ? h_kv * d.n_k * d.d_v * b_dv : 0.)
    );
    const bool score_grad = d.g_q || d.g_k;
    // Saved-LSE + O-prepass compulsory read footprint (`sdpa_bwd_compulsory`).
    // Preserve exact backwards compatibility when b_do == 0 and b_lse == 0 (only 1 d_v*b_o term
    // when b_do was not independently specified, matching legacy sdpa_compulsory_bwd tests).
    const double q_row_read =
        (d.b_do > 0. || d.b_lse > 0.)
            ? (d.d_q * b_q + d.d_v * b_do + b_lse + (score_grad ? d.d_v * b_o : 0.))
            : (d.d_q * b_q + d.d_v * b_o);
    const double q_read_remat = d.batch * (
        d.h_q * act.n_q_eff * q_row_read
        + h_kv * act.n_k_eff * sdpa_k_read_row(d, score_grad)
    );
    if (!allow_saved_p) {
        return {q_read_remat, q_writes};
    }
    const double b_p = sdpa_effective_bp(d);
    const double n_pairs = d.batch * d.h_q * act.pairs_per_head;
    const double q_read_saved =
        n_pairs * b_p
        + d.batch * (
            d.h_q * act.n_q_eff * (d.d_v * b_do + (d.g_k ? d.d_q * b_q : 0.))
            + h_kv * act.n_k_eff * (
                d.mla_shared_kv
                    ? ((d.g_q || score_grad) ? sdpa_k_read_row(d, score_grad) : 0.)
                    : ((score_grad ? d.d_v * b_v : 0.) + (d.g_q ? d.d_q * b_k : 0.))
            )
        );
    return {std::min(q_read_remat, q_read_saved), q_writes};
}

} // namespace

double
sdpa_compulsory_fwd(const SdpaDesc& d) noexcept {
    return sdpa_transfers(d, false).external();
}

double
sdpa_compulsory_bwd(const SdpaDesc& d, bool allow_saved_p) noexcept {
    return sdpa_transfers(d, true, allow_saved_p).external();
}

double
sdpa_hk_fwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    double best = 0.;
    for (const double s : {m_domain, 2.0 * m_domain}) {
        const double r = sdpa_segment_ratio(d, m_domain, s, false);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * std::max(0.0, std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * std::max(0.0, r - 1.0) - (warm_end ? p * m_domain : 0.0);
        best = std::max(best, q_s);
    }
    return best;
}

double
sdpa_hk_bwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    double best = 0.;
    for (const double s : {m_domain, 2.0 * m_domain}) {
        const double r = sdpa_segment_ratio(d, m_domain, s, true);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * std::max(0.0, std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * std::max(0.0, r - 1.0) - (warm_end ? p * m_domain : 0.0);
        best = std::max(best, q_s);
    }
    return best;
}

double
sdpa_io_fwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    const double p = std::max(1.0, p_eff);
    const double q_comp = sdpa_transfers(d, false).external(retained(m_domain, p, warm_end));
    return std::max(q_comp, sdpa_hk_fwd_exact(d, m_domain, p, warm_end));
}

double
sdpa_io_bwd_exact(
    const SdpaDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool allow_saved_p
) noexcept {
    const double p = std::max(1.0, p_eff);
    const double q_comp = sdpa_transfers(d, true, allow_saved_p).external(retained(m_domain, p, warm_end));
    return std::max(q_comp, sdpa_hk_bwd_exact(d, m_domain, p, warm_end));
}

Plan::Plan(
    std::span<const Node> nodes,
    Boundary boundary,
    StorageScale scale,
    std::span<const double> parameter_reads
) {
    if (!valid(scale.weights)
        || scale.weights == 0.
        || !valid(scale.activations)
        || scale.activations == 0.
        || (!parameter_reads.empty() && parameter_reads.size() != nodes.size())) {
        throw std::invalid_argument("invalid DAG storage scale or parameter read dimensions");
    }
    boundary.inputs *= scale.activations;
    boundary.parameters *= scale.weights;
    boundary.outputs *= scale.activations;
    boundary.diff_inputs *= scale.activations;
    boundary.trainable_parameters *= scale.weights;
    boundary.diff_outputs *= scale.activations;
    boundary_ = boundary;
    if (!valid(boundary.inputs)
        || !valid(boundary.outputs)
        || !valid(boundary.parameters)
        || !valid(boundary.diff_inputs)
        || !valid(boundary.trainable_parameters)
        || !valid(boundary.diff_outputs)) {
        throw std::invalid_argument("DAG boundary byte counts must be finite and nonnegative");
    }
    const Depth depth = critical_depth(nodes);
    stages_.reserve(nodes.size());
    Sum work, backward, persistent_backward, traffic, store, remat;
    Sum forward_excess, store_excess;
    Sum mono_fwd_excess, mono_bwd_excess;
    double max_forward = 0.;
    double max_store = 0.;
    double max_persistent_backward = 0.;
    double mono_max_fwd = 0.;
    double mono_max_bwd = 0.;
    double mono_max_pers_bwd = 0.;
    bool any_dx = false;
    bool any_dw = false;
    for (const Node& node : nodes) {
        check_node(node);
        const std::size_t index = stages_.size();
        Costs& c = stages_.emplace_back(node.costs);
        const bool is_mono = std::holds_alternative<std::monostate>(c.contraction);
        if (scale.weights != 1. || scale.activations != 1.) {
            const double weights = parameter_reads.empty() ? 0. : parameter_reads[index];
            if (!valid(weights)) {
                throw std::invalid_argument(
                    "invalid DAG parameter bytes at node " + std::to_string(node.id)
                );
            }
            const double gradients = c.gradient_parameter ? weights : 0.;
            const double old_traffic = c.traffic;
            c.traffic = scale.bytes(c.traffic, weights);
            c.store_traffic = scale.bytes(c.store_traffic, gradients);
            c.remat_traffic = scale.bytes(c.remat_traffic, gradients);
            c.saved_bytes *= scale.activations;
            if (auto* g = std::get_if<GemmDesc>(&c.contraction)) {
                // Fix CE-11: Hong-Kung scales as sqrt(b_A * b_B * b_C), never linearly in weights.
                double af = std::clamp(g->a_param_fraction, 0.0, 1.0);
                double bf = std::clamp(g->b_param_fraction, 0.0, 1.0);
                if (af == 0.0 && bf == 0.0 && weights > 0.0) {
                    bf = 1.0;
                    g->b_param_fraction = 1.0;
                }
                const double s_a = af * scale.weights + (1.0 - af) * scale.activations;
                const double s_b = bf * scale.weights + (1.0 - bf) * scale.activations;
                const double s_c = scale.activations;
                g->b_a *= s_a;
                g->b_b *= s_b;
                g->b_c *= s_c;
                const double hk_scale = std::sqrt(s_a * s_b * s_c);
                c.tiled_traffic =
                    c.tiled_traffic > old_traffic
                        ? std::max(c.traffic, c.tiled_traffic * hk_scale)
                        : c.traffic;
                c.tiled_backward =
                    (c.gradient_input || c.gradient_parameter)
                        ? std::max(c.store_traffic, c.tiled_backward * hk_scale)
                        : 0.0;
            } else if (auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
                a->b_q *= scale.activations;
                a->b_k *= scale.activations;
                a->b_v *= scale.activations;
                a->b_o *= scale.activations;
                const double hk_scale = scale.activations * scale.activations;
                c.tiled_traffic =
                    c.tiled_traffic > old_traffic
                        ? std::max(c.traffic, c.tiled_traffic * hk_scale)
                        : c.traffic;
                c.tiled_backward =
                    (c.gradient_input || c.gradient_parameter)
                        ? std::max(c.store_traffic, c.tiled_backward * hk_scale)
                        : 0.0;
            } else {
                c.tiled_traffic = scale.bytes(c.tiled_traffic, weights);
                c.tiled_backward = scale.bytes(c.tiled_backward, gradients);
            }
        }
        const bool node_has_grad = c.gradient_input || c.gradient_parameter;
        work.add(c.work);
        backward.add(c.dx + c.dw);
        persistent_backward.add((c.gradient_input ? c.dx : 0.) + c.dw);
        traffic.add(c.traffic);
        store.add(node_has_grad ? c.store_traffic : 0.);
        remat.add(node_has_grad ? c.remat_traffic : 0.);
        if (c.tiled_traffic > c.traffic) {
            const double ex = c.tiled_traffic - c.traffic;
            forward_excess.add(ex);
            max_forward = std::max(max_forward, c.tiled_traffic);
            if (is_mono) {
                mono_fwd_excess.add(ex);
                mono_max_fwd = std::max(mono_max_fwd, c.tiled_traffic);
            }
        }
        if (node_has_grad && c.tiled_backward > c.store_traffic) {
            const double ex = c.tiled_backward - c.store_traffic;
            store_excess.add(ex);
            max_store = std::max(max_store, c.tiled_backward);
            if (is_mono) {
                mono_bwd_excess.add(ex);
                mono_max_bwd = std::max(mono_max_bwd, c.tiled_backward);
            }
        }
        if (node_has_grad && c.tiled_backward > c.traffic) {
            max_persistent_backward = std::max(max_persistent_backward, c.tiled_backward);
            if (is_mono) {
                mono_max_pers_bwd = std::max(mono_max_pers_bwd, c.tiled_backward);
            }
        }
        any_dx |= c.gradient_input;
        any_dw |= c.gradient_parameter || (c.dw > 0.);
    }
    forward_work_ = work.value();
    backward_work_ = backward.value();
    persistent_backward_work_ = persistent_backward.value();
    forward_steps_ = depth.forward;
    backward_steps_ = std::max(depth.backward, any_dw ? 1. : 0.);
    forward_traffic_ = traffic.value();
    store_traffic_ = store.value();
    remat_traffic_ = remat.value();
    monostate_fwd_excess_ = mono_fwd_excess.value();
    monostate_max_fwd_ = mono_max_fwd;
    monostate_bwd_excess_ = mono_bwd_excess.value();
    monostate_max_bwd_ = mono_max_bwd;
    monostate_max_persistent_bwd_ = mono_max_pers_bwd;

    has_grad_ = any_dx || any_dw;
    if (boundary_.has_grad_boundary) {
        eff_diff_inputs_ = boundary_.diff_inputs;
        eff_trainable_params_ = boundary_.trainable_parameters;
        eff_diff_outputs_ = boundary_.diff_outputs;
    } else {
        const bool first_dx = !nodes.empty() && nodes.front().costs.gradient_input;
        eff_diff_inputs_ = (any_dx && first_dx) ? boundary_.inputs : 0.;
        eff_trainable_params_ = any_dw ? boundary_.parameters : 0.;
        eff_diff_outputs_ = has_grad_ ? boundary_.outputs : 0.;
    }

    const double edges = boundary_.inputs + boundary_.outputs;
    const double full = edges + boundary_.parameters;
    const auto forward = forward_traffic(
        edges,
        boundary_.parameters,
        forward_traffic_,
        forward_excess.value(),
        max_forward
    );
    forward_compulsory_ = forward.compulsory;
    forward_minimum_ = forward.minimum;

    // Fix CE-9: exact 6-field backward compulsory (never charge 2*full when frozen/non-diff).
    const double grad_boundary =
        has_grad_ ? (eff_diff_outputs_ + eff_trainable_params_ + eff_diff_inputs_) : 0.;
    train_compulsory_ = forward_compulsory_ + grad_boundary;
    const double backward_base = forward_minimum_ + grad_boundary;
    // Fix CE-9: remat_minimum_ can never exceed store_minimum_ due to remat_excess.
    store_minimum_ = std::max({train_compulsory_, backward_base + store_excess.value(), max_store});
    remat_minimum_ = store_minimum_;

    // Persistence treats intermediate traffic as internal, keeping the most
    // expensive tile spill rather than summing each stage's excess.
    persistent_forward_ = std::max(full, max_forward);
    persistent_train_ = std::max(
        full + grad_boundary,
        max_forward + max_persistent_backward
    );
}

Estimate
Plan::evaluate(const Machine& machine, Phase phase) const {
    const double f = machine.throughput;
    const double bw = machine.bandwidth;
    const double tau = machine.step_seconds;
    const double dispatch = machine.dispatch_seconds;
    if (!(valid(f) && f > 0. && valid(bw) && bw > 0. && valid(tau) && valid(dispatch))) {
        throw std::invalid_argument(
            "DAG requires positive finite throughput and bandwidth, and finite nonnegative step "
            "and dispatch time"
        );
    }
    const bool train =
        phase == Phase::TrainRemat || phase == Phase::TrainStore || phase == Phase::TrainOptimal;
    const bool persistent = phase == Phase::PersistentForward || phase == Phase::PersistentTrain;
    const bool has_ktier = !machine.hierarchy.empty();

    // Evaluate all physical K-tier memory interfaces simultaneously (Theorem 3.4 & 5.1).
    struct TierSummary {
        std::vector<TierEstimate> tiers;
        std::string binding_tier;
        double comp_seconds{};
        double mem_seconds{};
        double main_compulsory{};
        double main_minimum{};
        double max_shelter_bytes{};
    };

    const auto eval_ktier = [&](Phase eval_phase, double extra_saved_bytes) -> TierSummary {
        TierSummary out;
        const bool is_pers =
            eval_phase == Phase::PersistentForward || eval_phase == Phase::PersistentTrain;
        const bool is_bwd =
            eval_phase == Phase::TrainStore
            || eval_phase == Phase::TrainRemat
            || eval_phase == Phase::TrainOptimal
            || eval_phase == Phase::PersistentTrain;
        const auto ifaces = machine.hierarchy.interfaces(machine.allow_peer_bypass);
        const double q_fwd_reads =
            boundary_.inputs
            + (is_pers ? boundary_.parameters : std::min(boundary_.parameters, forward_traffic_));
        const double q_fwd_writes = boundary_.outputs;
        const double q_reads = q_fwd_reads + (is_bwd && has_grad_ ? eff_diff_outputs_ : 0.);
        const double q_writes =
            q_fwd_writes
            + (is_bwd && has_grad_ ? (eff_trainable_params_ + eff_diff_inputs_) : 0.);

        bool found_main = false;
        double fallback_comp = 0.;
        double fallback_min = 0.;
        for (const resources::ResolvedInterface& iface : ifaces) {
            if (!(iface.bandwidth_bps > 0. && std::isfinite(iface.bandwidth_bps))) {
                continue;
            }
            const bool is_host = iface.tier_class == resources::TierClass::HostInterconnect;
            const bool is_warm =
                is_host
                || ((machine.cache_regime == resources::CacheRegime::Warm) && iface.persists_below);
            // Fix KTierHierarchyBounds.lean Limit.top unbounded warm-shelter bug:
            // non-finite capacity_below_aggregate (+inf) yields 0 warm debt, never coercing inf -> 0.
            const bool unbounded_below = !std::isfinite(iface.capacity_below_aggregate);
            const double m_agg = unbounded_below
                                     ? std::numeric_limits<double>::infinity()
                                     : iface.capacity_below_aggregate;
            double q_comp =
                is_warm
                    ? (unbounded_below
                           ? 0.
                           : (std::max(0., q_reads - m_agg) + std::max(0., q_writes - m_agg)))
                    : (q_reads + q_writes);
            if (extra_saved_bytes > 0.) {
                if (is_host) {
                    // Coupled VRAM/remat/PCIe spill (BinomialRematerialization.lean):
                    // static_live + sum (1 - r_i) s_i <= M_vram + q_spill => 2 * q_spill across host.
                    const double static_live =
                        boundary_.parameters
                        + (is_bwd && has_grad_ ? eff_trainable_params_ : 0.)
                        + boundary_.inputs
                        + boundary_.outputs;
                    const double q_spill =
                        unbounded_below ? 0. : std::max(0., static_live + extra_saved_bytes - m_agg);
                    q_comp = std::max(q_comp, 2.0 * q_spill);
                } else if (!unbounded_below) {
                    // Internal saved activations are produced and consumed inside the graph,
                    // so inner tiers (m_agg) shelter them in both Cold and Warm regimes.
                    q_comp += std::max(0., 2.0 * extra_saved_bytes - 2.0 * m_agg);
                }
            }
            double q_hk = graph_hk_for_tier(
                stages_,
                iface.capacity_below_domain,
                iface.effective_domains,
                is_warm,
                is_bwd && has_grad_,
                is_pers && stages_.size() > 1
            );
            // Honor explicit scalar Q_hk on legacy hand-built nodes without Contraction descriptors.
            if (iface.tier_class == resources::TierClass::MainMemory) {
                if (!is_bwd) {
                    const double legacy_hk =
                        is_pers
                            ? monostate_max_fwd_
                            : std::max(q_comp + monostate_fwd_excess_, monostate_max_fwd_);
                    if (monostate_max_fwd_ > 0.) {
                        q_hk = std::max(q_hk, legacy_hk);
                    }
                } else {
                    const double legacy_hk =
                        is_pers
                            ? (monostate_max_fwd_ + monostate_max_persistent_bwd_)
                            : std::max({
                                  q_comp + monostate_fwd_excess_ + monostate_bwd_excess_,
                                  monostate_max_fwd_,
                                  monostate_max_bwd_,
                              });
                    if (monostate_max_fwd_ > 0. || monostate_max_bwd_ > 0.) {
                        q_hk = std::max(q_hk, legacy_hk);
                    }
                }
            }
            const double q_tier =
                resources::align_up_line_bytes(iface.line_size_bytes, std::max(q_comp, q_hk));
            const double t_comp =
                resources::align_up_line_bytes(iface.line_size_bytes, q_comp) / iface.bandwidth_bps;
            const double t_tier = q_tier / iface.bandwidth_bps;
            out.tiers.push_back(
                TierEstimate{
                    iface.level_name,
                    q_comp,
                    q_hk,
                    q_tier,
                    iface.bandwidth_bps,
                    t_tier
                }
            );
            if (t_comp > out.comp_seconds) {
                out.comp_seconds = t_comp;
            }
            if (t_tier >= out.mem_seconds) {
                if (t_tier > out.mem_seconds || out.binding_tier.empty()) {
                    out.binding_tier = iface.level_name;
                }
                out.mem_seconds = t_tier;
                fallback_comp = q_comp;
                fallback_min = q_tier;
            }
            if (iface.tier_class == resources::TierClass::MainMemory) {
                out.main_compulsory = q_comp;
                out.main_minimum = q_tier;
                out.max_shelter_bytes = m_agg;
                found_main = true;
            }
        }
        if (!found_main) {
            out.main_compulsory = fallback_comp;
            out.main_minimum = fallback_min;
        }
        return out;
    };

    Estimate result;
    Sum forward_time, backward_time, store_backward_time, checkpoint_time;
    double remat_work = backward_work_;
    double remat_kept_saved = 0.;
    std::vector<CheckpointItem> checkpoint_items;
    if (phase == Phase::TrainOptimal) {
        checkpoint_items.reserve(stages_.size());
    }

    for (const Costs& c : stages_) {
        forward_time.add(
            roofline::evaluate(c.work, std::max(c.traffic, c.tiled_traffic), c.steps, f, bw, tau)
                .seconds
        );
        const bool gradients = c.gradient_input || c.gradient_parameter;
        if (!persistent && c.saved_bytes > 0. && c.recompute_work > 0. && gradients) {
            if (phase == Phase::TrainOptimal) {
                checkpoint_items.push_back({c.saved_bytes, c.recompute_work});
            } else {
                const double store = 2. * c.saved_bytes / bw;
                const double recompute = c.recompute_work / f;
                if (recompute < store) {
                    ++result.preferred_recomputations;
                    remat_work += c.recompute_work;
                } else {
                    remat_kept_saved += c.saved_bytes;
                }
                checkpoint_time.add(std::min(store, recompute));
            }
        }
        if (train) {
            if (gradients) {
                const double store_bwd_t =
                    roofline::evaluate(
                        c.dx + c.dw,
                        std::max(c.store_traffic, c.tiled_backward),
                        c.gradient_steps,
                        f,
                        bw,
                        tau
                    )
                        .seconds;
                store_backward_time.add(store_bwd_t);
                const double traffic = phase == Phase::TrainStore
                                           ? std::max(c.store_traffic, c.tiled_backward)
                                           : c.remat_traffic;
                backward_time.add(
                    roofline::evaluate(c.dx + c.dw, traffic, c.gradient_steps, f, bw, tau).seconds
                );
            }
        } else if (phase == Phase::PersistentTrain) {
            if (gradients) {
                backward_time.add(
                    roofline::evaluate(
                        (c.gradient_input ? c.dx : 0.) + c.dw,
                        c.remat_traffic,
                        c.gradient_steps,
                        f,
                        bw,
                        tau
                    )
                        .seconds
                );
            }
        }
    }

    // Exact O(n log n) fractional-knapsack water-filling for Phase::TrainOptimal,
    // coupled with VRAM capacity / HostInterconnect PCIe spill when a hierarchy is supplied.
    double optimal_checkpoint_stage = 0.;
    double optimal_saved_bytes = 0.;
    double optimal_recompute_work = 0.;
    double total_checkpoint_saved = 0.;
    for (const Costs& c : stages_) {
        const bool gradients = c.gradient_input || c.gradient_parameter;
        if (!persistent && c.saved_bytes > 0. && c.recompute_work > 0. && gradients) {
            total_checkpoint_saved += c.saved_bytes;
        }
    }
    if (phase == Phase::TrainOptimal && !checkpoint_items.empty()) {
        std::sort(
            checkpoint_items.begin(),
            checkpoint_items.end(),
            [](const CheckpointItem& a, const CheckpointItem& b) {
                return (a.recompute / a.saved) > (b.recompute / b.saved);
            }
        );
        const std::size_t n_items = checkpoint_items.size();
        std::vector<double> pref_s(n_items + 1, 0.);
        std::vector<double> pref_w(n_items + 1, 0.);
        for (std::size_t i = 0; i < n_items; ++i) {
            pref_s[i + 1] = pref_s[i] + checkpoint_items[i].saved;
            pref_w[i + 1] = pref_w[i] + checkpoint_items[i].recompute;
        }
        const double total_s = pref_s.back();
        const double total_w = pref_w.back();
        // If MainMemory has finite capacity and there is NO HostInterconnect spill port,
        // saved activations are hard-capped by free VRAM: sum (1 - r_i) s_i <= M_free.
        double s_upper = total_s;
        if (has_ktier) {
            const auto ifaces = machine.hierarchy.interfaces(machine.allow_peer_bypass);
            bool has_host_port = false;
            double vram_cap = std::numeric_limits<double>::infinity();
            for (const auto& iface : ifaces) {
                if (iface.tier_class == resources::TierClass::HostInterconnect
                    && std::isfinite(iface.bandwidth_bps) && iface.bandwidth_bps > 0.) {
                    has_host_port = true;
                }
                if (iface.tier_class == resources::TierClass::MainMemory
                    && std::isfinite(iface.domain_capacity_bytes)
                    && iface.domain_capacity_bytes > 0.) {
                    vram_cap = std::min(vram_cap, iface.domain_capacity_bytes);
                }
            }
            if (!has_host_port && std::isfinite(vram_cap)) {
                const double static_live =
                    boundary_.parameters + (has_grad_ ? eff_trainable_params_ : 0.)
                    + boundary_.inputs + boundary_.outputs;
                s_upper = std::clamp(vram_cap - static_live, 0., total_s);
            }
        }
        const double base_work = forward_work_ + backward_work_;
        const double serial_s = (forward_steps_ + backward_steps_) * tau;
        const auto saved_work_at = [&](double s_saved) -> double {
            const auto it = std::upper_bound(pref_s.begin(), pref_s.end(), s_saved);
            const std::size_t k =
                static_cast<std::size_t>(std::distance(pref_s.begin(), it)) - 1;
            double saved_w = pref_w[std::min(k, n_items)];
            if (k < n_items && checkpoint_items[k].saved > 0.) {
                const double frac = std::clamp(
                    (s_saved - pref_s[k]) / checkpoint_items[k].saved, 0., 1.
                );
                saved_w += frac * checkpoint_items[k].recompute;
            }
            return saved_w;
        };
        const auto compute_at = [&](double s_saved) -> double {
            return (base_work + std::max(0., total_w - saved_work_at(s_saved))) / f;
        };
        const auto mem_at = [&](double s_saved) -> double {
            if (has_ktier) {
                return eval_ktier(Phase::TrainOptimal, s_saved).mem_seconds;
            }
            return std::max(train_compulsory_ + 2.0 * s_saved, store_minimum_) / bw;
        };
        double best_s = s_upper;
        if (compute_at(s_upper) >= mem_at(s_upper)) {
            best_s = s_upper;
        } else if (mem_at(0.) >= compute_at(0.)) {
            best_s = 0.;
        } else {
            double lo = 0., hi = s_upper;
            for (int iter = 0; iter < 60; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (compute_at(mid) > mem_at(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            best_s = 0.5 * (lo + hi);
        }
        optimal_saved_bytes = best_s;
        optimal_recompute_work = std::max(0., total_w - saved_work_at(best_s));
        const auto it = std::upper_bound(pref_s.begin(), pref_s.end(), best_s + 1e-9);
        const std::size_t stored_full =
            static_cast<std::size_t>(std::distance(pref_s.begin(), it)) - 1;
        result.preferred_recomputations =
            stored_full >= n_items ? 0 : (n_items - stored_full);
        const double stage_recompute_s =
            std::max(0., compute_at(best_s) - base_work / f);
        const double stage_store_s =
            has_ktier
                ? std::max(
                      0.,
                      eval_ktier(Phase::TrainOptimal, best_s).mem_seconds
                          - eval_ktier(Phase::TrainOptimal, 0.).mem_seconds
                  )
                : (2.0 * best_s / bw);
        optimal_checkpoint_stage = std::max(stage_recompute_s, stage_store_s);
        // Never exceed per-node greedy checkpoint cost or zero-recompute store cost.
        Sum greedy_chk;
        for (const CheckpointItem& item : checkpoint_items) {
            greedy_chk.add(std::min(2.0 * item.saved / bw, item.recompute / f));
        }
        optimal_checkpoint_stage = std::min(optimal_checkpoint_stage, greedy_chk.value());
        (void)serial_s;
    }

    result.forward_work = forward_work_;
    result.backward_work = backward_work_;
    result.forward_steps = forward_steps_;
    result.backward_steps = backward_steps_;
    if (has_ktier) {
        const TierSummary fwd_tiers = eval_ktier(Phase::Forward, 0.);
        result.forward_floor =
            std::max({forward_work_ / f, fwd_tiers.mem_seconds, forward_steps_ * tau});
    } else {
        result.forward_floor =
            roofline::evaluate(forward_work_, forward_minimum_, forward_steps_, f, bw, tau).seconds;
    }
    result.forward_stages = forward_time.value();
    result.forward_eager = result.forward_stages + double(stages_.size()) * dispatch;
    result.work = forward_work_;
    result.steps = forward_steps_ + (train ? backward_steps_ : 0.);
    result.stage_traffic = forward_traffic_;
    result.stages = result.forward_stages;
    switch (phase) {
    case Phase::Forward:
        result.compulsory = forward_compulsory_;
        result.minimum_io = forward_minimum_;
        break;
    case Phase::TrainStore:
        result.work += backward_work_;
        result.compulsory = train_compulsory_;
        result.minimum_io = store_minimum_;
        result.stage_traffic += store_traffic_;
        break;
    case Phase::TrainRemat:
        result.work += remat_work;
        result.compulsory = train_compulsory_;
        result.minimum_io = remat_minimum_;
        result.stage_traffic += remat_traffic_;
        result.stages += checkpoint_time.value();
        break;
    case Phase::TrainOptimal:
        result.work += backward_work_ + (has_ktier ? optimal_recompute_work : 0.);
        result.compulsory = train_compulsory_;
        result.minimum_io = store_minimum_;
        result.stage_traffic += remat_traffic_;
        result.stages += optimal_checkpoint_stage;
        break;
    case Phase::PersistentForward:
        result.minimum_io = result.compulsory = persistent_forward_;
        result.steps = stages_.empty() ? 0. : 1.;
        break;
    case Phase::PersistentTrain:
        result.work += persistent_backward_work_;
        result.minimum_io = result.compulsory = persistent_train_;
        result.steps = stages_.empty() ? 0. : 2.;
        break;
    }
    result.stages += backward_time.value();
    if (phase == Phase::TrainOptimal) {
        // Storing all activations is a feasible schedule when VRAM permits (or spills via host);
        // keep TrainOptimal stage sum <= TrainStore stage sum before clamping with result.floor.
        result.stages = std::min(result.stages, result.forward_stages + store_backward_time.value());
    }

    if (has_ktier) {
        const double active_saved =
            phase == Phase::TrainOptimal
                ? optimal_saved_bytes
                : (phase == Phase::TrainStore
                       ? total_checkpoint_saved
                       : (phase == Phase::TrainRemat ? remat_kept_saved : 0.));
        const TierSummary active = eval_ktier(phase, active_saved);
        result.tiers = active.tiers;
        result.binding_tier = active.binding_tier;
        result.compulsory = active.main_compulsory;
        result.minimum_io = active.main_minimum;
        result.compute_seconds = result.work / f;
        result.memory_seconds = active.comp_seconds;
        result.tiled_seconds = active.mem_seconds;
        result.serial_seconds = result.steps * tau;
        result.floor =
            std::max({result.compute_seconds, result.tiled_seconds, result.serial_seconds});
    } else {
        const roofline::Bound floor =
            roofline::evaluate(result.work, result.minimum_io, result.steps, f, bw, tau);
        result.compute_seconds = floor.compute;
        result.memory_seconds = result.compulsory / bw;
        result.tiled_seconds = floor.memory;
        result.serial_seconds = floor.serial;
        result.floor = floor.seconds;
        result.binding_tier = "main_memory";
    }
    if (!persistent) {
        result.stages = std::max(result.stages, result.floor);
    }
    if (!std::isfinite(result.stages) || !std::isfinite(result.floor)) {
        throw std::overflow_error("DAG estimate exceeds finite precision");
    }
    return result;
}

std::vector<Estimate>
Plan::sweep(std::span<const Machine> machines, Phase phase) const {
    std::vector<Estimate> results;
    results.reserve(machines.size());
    for (const Machine& machine : machines) {
        results.push_back(evaluate(machine, phase));
    }
    return results;
}

double
gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept {
    if (m <= 0. || n <= 0. || k <= 0. || batch <= 0. || fast_bytes <= 0. || !std::isfinite(fast_bytes)) {
        return compulsory;
    }
    const double b = std::max(element_bytes, 1e-12);
    const GemmDesc desc{
        .m = m,
        .n = n,
        .k = k,
        .batch = batch,
        .b_a = b,
        .b_b = b,
        .b_c = b,
        .aliased_ab = false,
        .output_materialized = true,
    };
    return std::max(compulsory, gemm_hk_exact(desc, fast_bytes, 1.0, false, false));
}

double
sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept {
    if (heads <= 0.
        || queries <= 0.
        || keys <= 0.
        || dimension <= 0.
        || fast_bytes <= 0.
        || !std::isfinite(fast_bytes)) {
        return compulsory;
    }
    const double b = std::max(element_bytes, 1e-12);
    const SdpaDesc desc{
        .batch = 1.0,
        .h_q = heads,
        .h_kv = heads,
        .n_q = queries,
        .n_k = keys,
        .d_q = dimension,
        .d_v = dimension,
        .b_q = b,
        .b_k = b,
        .b_v = b,
        .b_o = b,
        .causal = causal,
        .bottom_right = false,
    };
    return std::max(compulsory, sdpa_hk_fwd_exact(desc, fast_bytes, 1.0, false));
}
} // namespace proofline::graph
