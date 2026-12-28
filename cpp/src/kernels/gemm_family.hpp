#pragma once

#include "gemm_cost.hpp"
#include <proofline/kernels/codegen.hpp>
#include <proofline/kernels/gemm_search.hpp>

#include <algorithm>
#include <bit>
#include <numeric>

namespace proofline::kernels::selection {
class Certificate;
}

namespace proofline::kernels::gemm_family {
using schedule::Block;
using schedule::Count;
using schedule::Kind;
using schedule::gemm::Grid;

BankAudit audit_bank_layout(Count, const GemmTarget&, const BankPolicy&);

inline Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

inline bool
power(Count value) {
    return value > 0 && std::has_single_bit(static_cast<std::uint64_t>(value));
}

inline bool
contains(const auto& values, const auto& item) {
    return std::ranges::find(values, item) != std::ranges::end(values);
}

inline double
issue_efficiency(const GemmPolicy& policy, Count m, Count n) {
    for (const auto& [area, value] : policy.issue_by_area)
        if (m <= area / n)
            return value;
    return 1.;
}

// The template's binary lane mapping sets the stride, while operand
// demand and the allocation inverse determine the end of each axis.
inline std::array<Count, 3>
grains(const GemmTarget& target, GemmBackend backend, double width) {
    if (backend == GemmBackend::Cuda)
        return {1, 1, 1}; // One scalar FMA, independent of the target's matrix ISA.
    const bool triton = backend == GemmBackend::Triton;
    const auto [am, an, ak] = target.atom;
    // Small tiles on a grouped machine lower through the warp path.
    // Specialized launches below require complete consumer groups.
    const bool warp = triton || target.grouped_mma;
    return {
        warp ? 16 : dot_grain(am),
        warp ? 16 : dot_grain(an),
        dot_grain(ak, triton && width == 1. ? 32 : 16)
    };
}

inline double
operand_bytes(const GemmTarget& target, GemmBackend backend) {
    return backend != GemmBackend::Model && target.pointer_bytes >= 0. ? target.pointer_bytes
                                                                       : target.element_bytes;
}

inline const std::string&
restriction(const GemmTarget& target, GemmBackend backend) {
    return backend == GemmBackend::Cuda ? target.cuda_restriction : target.triton_restriction;
}

inline ProductLayout
layout_for(
    const GemmTarget& target,
    const GemmPolicy& policy,
    GemmBackend backend,
    bool split = false
) {
    const double width = operand_bytes(target, backend);
    auto costs = policy.registers;
    if (backend == GemmBackend::Cuda) {
        // The FMA starter reads one A and B scalar at a time from the
        // loaded strip. Its fixed temporaries are covered by the base.
        costs.fragment_k = 0;
        return {width, width, costs};
    }
    const bool triton = backend == GemmBackend::Triton;
    if (triton)
        costs.fragment_k = occupancy::unbounded_registers;
    // The second-stage reducer reads FP32 partials, even for BF16 inputs.
    return {
        width,
        width,
        costs,
        !triton && target.tma ? policy.barrier_bytes : 0,
        target.tmem && target.matrix_instruction,
        target.tmem_per_sm,
        triton ? (split ? 4. : width) : 0.
    };
}

struct Reduction {
    Count iterations;
    Count max_split;
    Count stream_steps;
    schedule::Partitions parts;
    double split_bytes;
    double stream_bytes;

    [[nodiscard]] Count
    useful(Kind mode, Count split) const {
        return mode == Kind::stream ? stream_steps : ceil_div(iterations, split);
    }

    // ceil(iterations / split) >= depth, solved for split. A fixed
    // launch prices all its partitions without a masked rectangle.
    [[nodiscard]] Count
    last_split(Count depth) const {
        return depth == 1 ? max_split : std::min(max_split, (iterations - 1) / (depth - 1));
    }
};

struct Family {
    const GemmTarget& target;
    const GemmPolicy& policy;
    const GemmRequest& q;
    const schedule::gemm::Problem& work;
    const schedule::Domain& domain;
    const BankPolicy& banks;
    const ProductSpace space, split_space;
    const std::array<Count, 3> grain;
    Count scale_columns;

    [[nodiscard]] bool
    async() const {
        return q.backend != GemmBackend::Cuda && (target.async_copy || target.tma);
    }

    [[nodiscard]] bool
    derived_stages() const {
        return async() ? policy.derived.async_stages : policy.derived.sync_stages;
    }

    [[nodiscard]] bool
    derives_teams(Kind mode) const {
        return mode == Kind::specialized ? policy.derived.specialized_warps : policy.derived.warps;
    }

    [[nodiscard]] const auto&
    explicit_teams(Kind mode) const {
        return mode == Kind::specialized ? policy.specialized_warps : policy.warps;
    }

    [[nodiscard]] bool
    enabled(Kind mode) const {
        switch (mode) {
        case Kind::data:
            return true;
        case Kind::split:
            return q.split && q.backend != GemmBackend::Cuda;
        case Kind::stream:
            return q.stream && q.backend == GemmBackend::Model;
        case Kind::specialized:
            return q.specialize
                   && q.backend == GemmBackend::Model
                   && target.grouped_mma
                   && target.dynamic_registers
                   && target.atom[0] >= 16;
        }
        return false;
    }

    [[nodiscard]] Reduction
    reduction(const Block& b, Count k, const Grid& g) const {
        const Count iters = ceil_div(q.k, k);
        const double split_bytes = double(q.batch) * q.m * q.n * sizeof(float);
        Count max_split = iters;
        const double bound = domain.workspace_limit_bytes / split_bytes;
        if (bound < double(max_split))
            max_split = static_cast<Count>(bound);
        if (policy.max_split_waves && ceil_div(g.ctas, target.machine.sms) > policy.max_split_waves)
            max_split = 0;
        Reduction r{iters, max_split, 0, {}, split_bytes, 0.};
        if (iters >= 2 && enabled(Kind::stream) && contains(policy.modes, Kind::stream)) {
            r.parts = schedule::partition(g.ctas, iters, target.machine.sms);
            // partition() already checked this product for overflow.
            r.stream_steps = std::min(iters, ceil_div(g.ctas * iters, target.machine.sms));
            r.stream_bytes = double(r.parts.partials) * b.m * b.n * sizeof(float);
        }
        return r;
    }

    [[nodiscard]] Count
    team_limit(const Block& b, Kind mode) const {
        const Count available = space.capacity().warps;
        if (mode == Kind::specialized) {
            const Count groups_m = b.m / target.atom[0];
            const Count groups_n = b.n / std::min(target.atom[1], policy.specialize_n_cap);
            if (!groups_m || !groups_n)
                return 0;
            const Count unit = policy.registers.producer_warps;
            const Count cap = available / unit;
            if (cap < 2)
                return 0;
            const Count groups =
                groups_m >= ceil_div(cap - 1, groups_n) ? cap - 1 : groups_m * groups_n;
            return (groups + 1) * unit;
        }
        if (q.backend == GemmBackend::Cuda) {
            // Flat ownership: the last warp may have a masked tail,
            // but another wholly idle warp owns no output.
            const Count lanes = target.machine.limits.warp_size;
            if (b.m >= ceil_div(available * lanes, b.n))
                return available;
            return ceil_div(b.m * b.n, lanes);
        }
        if (q.backend == GemmBackend::Triton || derives_teams(mode))
            return std::min<Count>(available, dot_warp_limit(b.m, b.n));
        return available;
    }

    [[nodiscard]] std::vector<Count>
    teams(const Block& b, Kind mode) const {
        if (!derives_teams(mode))
            return explicit_teams(mode);
        const Count limit = team_limit(b, mode);
        if (q.backend == GemmBackend::Cuda) {
            std::vector<Count> result(limit);
            std::iota(result.begin(), result.end(), Count{1});
            return result;
        }
        if (mode != Kind::specialized)
            return bounded_doublings(1, 0, limit);
        std::vector<Count> result;
        const Count unit = policy.registers.producer_warps;
        for (Count i = 2; i <= limit / unit; ++i)
            result.push_back(i * unit);
        return result;
    }

    [[nodiscard]] Count
    min_stage(Kind mode) const {
        return mode == Kind::specialized ? policy.specialize_min_stages : 1;
    }

    void
    stages(Kind mode, const ProductWindow& window, Count useful, auto&& visit) const {
        const Count first = min_stage(mode);
        if (derived_stages()) {
            const Count end = std::min(window.max_stages, useful);
            for (Count depth = first; depth <= end; ++depth)
                visit(depth, depth == first);
        } else {
            // A pinned deep pipeline still pays full cost when the tail
            // has fewer useful steps than its declared buffers.
            const auto& values = async() ? policy.async_stages : policy.sync_stages;
            const Count minimum = std::accumulate(
                values.begin(),
                values.end(),
                std::numeric_limits<Count>::max(),
                [&](Count a, Count b) { return b >= first ? std::min(a, b) : a; }
            );
            for (const Count value : values)
                if (value >= first && value <= window.max_stages)
                    visit(value, value == minimum);
        }
    }

    void
    blocks(Count min_k, auto&& visit) const {
        const auto append = [&](Count m, Count n) {
            if (q.backend == GemmBackend::Triton && (m < 16 || n < 16 || !power(m) || !power(n)))
                return;
            visit(Block{m, n, issue_efficiency(policy, m, n), true});
        };
        if (!policy.derived.tiles) {
            for (const auto& b : domain.blocks) {
                if (!scale_columns || scale_columns == b.n)
                    append(b.m, b.n);
            }
            return;
        }
        const Count floor_n = scale_columns ? scale_columns : grain[1];
        const Count last_m = space.max_rows(floor_n, min_k);
        for (Count m : bounded_doublings(grain[0], q.m, last_m)) {
            if (scale_columns) {
                append(m, scale_columns);
                continue;
            }
            const Count last_n = space.max_columns(m, min_k);
            for (Count n : bounded_doublings(grain[1], q.n, last_n))
                append(m, n);
        }
    }

    [[nodiscard]] bool
    legal_k(Count k) const {
        if (q.backend == GemmBackend::Triton && (!power(k) || k < grain[2]))
            return false;
        if (policy.derived.block_k)
            return k % grain[2] == 0 && power(k / grain[2]) && (k == grain[2] || (k / 2) < q.k);
        return (q.backend == GemmBackend::Cuda || k % target.atom[2] == 0)
               && contains(policy.block_k, k);
    }

    [[nodiscard]] bool
    legal_team(const Block& b, Kind mode, Count w) const {
        if (w > team_limit(b, mode))
            return false;
        if (mode == Kind::specialized) {
            const Count unit = policy.registers.producer_warps;
            if (w <= unit || (derives_teams(mode) && w % unit))
                return false;
        } else if (
            q.backend != GemmBackend::Cuda
            && (q.backend == GemmBackend::Triton || derives_teams(mode))
            && !power(w)
        ) {
            return false;
        }
        return derives_teams(mode) || contains(explicit_teams(mode), w);
    }

    [[nodiscard]] ProductWindow
    window(const ProductPanel& p, Count w, Kind mode) const {
        const auto& storage = mode == Kind::split ? split_space : space;
        return storage.window(p, w, mode == Kind::specialized, q.max_registers);
    }

    [[nodiscard]] GemmSlice
    slice(Count m, Count n, Count k, Count w, Kind mode, Count split) const {
        const Block b{m, n, issue_efficiency(policy, m, n), true};
        const auto grid = schedule::gemm::grid(work, target.machine, domain, b);
        const auto r = reduction(b, k, grid);
        GemmSlice answer{};
        answer.traversal = grid.reuse;
        answer.padding =
            q.backend == GemmBackend::Model ? audit_bank_layout(k, target, banks).padding : 0;
        answer.resources = window({m, n, k, answer.padding}, w, mode);
        answer.max_warps = team_limit(b, mode);
        answer.max_split_k = q.backend == GemmBackend::Cuda ? 1 : r.max_split;
        answer.useful_stages = r.useful(mode, split);
        answer.workspace_bytes = mode == Kind::stream  ? r.stream_bytes
                                 : mode == Kind::split ? r.split_bytes * split
                                                       : 0.;
        const auto legal = [](Count x, Count base, Count demand) {
            return x % base == 0 && power(x / base) && (x == base || (x / 2) < demand);
        };
        const auto status = [&]() -> std::string_view {
            if (!enabled(mode) || !contains(policy.modes, mode))
                return "mode";
            if (q.backend == GemmBackend::Triton && (m < 16 || n < 16 || !power(m) || !power(n)))
                return "shape";
            if (policy.derived.tiles) {
                if (!legal(m, grain[0], q.m) || !legal(n, grain[1], q.n))
                    return "shape";
            } else if (!contains(policy.tiles, std::pair{m, n})) {
                return "policy";
            }
            if (!legal_k(k))
                return policy.derived.block_k ? "shape" : "policy";
            if (mode == Kind::stream && r.iterations < 2)
                return "mode";
            if (mode == Kind::split ? split < 2 || split > r.iterations : split != 1)
                return "split_k";
            if (mode == Kind::split && !policy.derived.split_k && !contains(policy.split_k, split))
                return "policy";
            if (answer.workspace_bytes > domain.workspace_limit_bytes)
                return "workspace";
            if (mode == Kind::split && split > r.max_split)
                return "policy";
            if (answer.resources.tmem_bytes > target.tmem_per_sm)
                return "tmem";
            if (answer.resources.storage_stages < min_stage(mode))
                return "shared_memory";
            if (!legal_team(b, mode, w))
                return "team";
            if (!answer.resources.max_stages)
                return "registers";
            stages(mode, answer.resources, answer.useful_stages, [&](Count depth, bool) {
                answer.stages.push_back(depth);
            });
            if (answer.stages.empty())
                return derived_stages() ? "reduction" : "policy";
            return "feasible";
        };
        answer.status = status();
        return answer;
    }

    void enumerate(GemmPlan&, selection::Certificate*) const;
};

inline Family
family(
    const GemmTarget& target,
    const GemmPolicy& policy,
    const GemmRequest& q,
    const schedule::gemm::Problem& work,
    const schedule::Domain& domain,
    const BankPolicy& banks,
    bool fp8_epilogue
) {
    // Each FP8 scale column has a single writer, including one masked
    // tile for short outputs. Bind its width before deriving any bounds.
    const Count scale =
        fp8_epilogue ? std::bit_ceil(static_cast<unsigned>(std::clamp<Count>(q.n, 16, 128))) : 0;
    const auto space = [&](bool split) {
        ProductLayout layout = layout_for(target, policy, q.backend, split);
        if (q.backend == GemmBackend::Model) {
            layout.left_bytes = work.bytes.left;
            layout.right_bytes = work.bytes.right;
        }
        return ProductSpace(target.machine.limits, layout);
    };
    return {
        target,
        policy,
        q,
        work,
        domain,
        banks,
        space(false),
        space(true),
        grains(target, q.backend, operand_bytes(target, q.backend)),
        scale
    };
}

} // namespace proofline::kernels::gemm_family
