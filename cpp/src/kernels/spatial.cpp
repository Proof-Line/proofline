#include "proofline/kernels/spatial.hpp"
#include "proofline/decimal.hpp"
#include "proofline/topology.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace proofline::kernels {
namespace {
using Count = SpatialCount;
using Node = SpatialNode;
using Role = SpatialRole;
using Ids = std::span<const fusion::Id>;

Count
affine(Count scale, Count size, Count bias) {
    if (size < 0
        || scale <= 0
        || bias < 0
        || size > (std::numeric_limits<Count>::max() - bias) / scale)
        throw std::overflow_error("spatial extent outside 64-bit range");
    return scale * size + bias;
}

Count
ceil_div(Count x, Count y) {
    return x / y + (x % y != 0);
}

double
area(Plane x) {
    return static_cast<double>(x[0]) * x[1];
}

void
join(Plane& x, Plane y) {
    for (int d = 0; d < 2; ++d)
        x[d] = std::max(x[d], y[d]);
}

Plane
support(const Node& node) {
    Plane effective{};
    for (int d = 0; d < 2; ++d)
        effective[d] = affine(node.dilation[d], node.kernel[d] - 1, 1);
    return effective;
}

Count
scaled(Count length, Count input, Count output) {
    const double extent = std::ceil(length * (static_cast<double>(output) / input));
    if (!(extent >= 0 && extent < static_cast<double>(std::numeric_limits<Count>::max())))
        throw std::overflow_error("resampled extent outside 64-bit range");
    return static_cast<Count>(extent);
}

// A trial group can be a proper subset of the whole graph. Resolve internal
// dependencies once; a repeated tile evaluation then needs only two linear passes.
struct Group {
    std::vector<const Node*> ops;
    topology::Order graph;
    std::vector<bool> sink;

    explicit Group(std::vector<const Node*> selected)
        : ops(std::move(selected)),
          sink(ops.size(), true) {
        struct Edges {
            fusion::Id id;
            fusion::Group parents;
        };

        std::unordered_set<fusion::Id> members;
        for (const Node* n : ops) {
            members.emplace(n->id);
            if (n->role == Role::Stencil) {
                for (int d = 0; d < 2; ++d) {
                    if (n->stride[d] <= 0 || n->kernel[d] <= 0 || n->dilation[d] <= 0)
                        throw std::invalid_argument("stencil geometry must be positive");
                }
            }
        }
        std::vector<Edges> edges;
        edges.reserve(ops.size());
        for (const Node* n : ops) {
            Edges& edge = edges.emplace_back(n->id, fusion::Group{});
            for (const fusion::Id p : n->parents)
                if (members.contains(p))
                    edge.parents.push_back(p);
        }
        graph = topology::resolve(edges);
        for (const auto& parents : graph.parents)
            for (const std::size_t p : parents)
                sink[p] = false;
    }

    void
    forward(Plane tile, Halo& halo, SpatialShape& radius) const {
        halo.radius = 0;
        halo.ratio = 1;
        halo.height = tile[0];
        halo.width = tile[1];
        halo.needs.assign(ops.size(), tile);
        halo.strides.assign(ops.size(), {1, 1});
        radius.assign(ops.size(), 0);
        for (auto it = graph.order.rbegin(); it != graph.order.rend(); ++it) {
            const std::size_t i = *it;
            const Node& n = *ops[i];
            Plane need = halo.needs[i], step = halo.strides[i];
            if (n.role == Role::Stencil) {
                const Plane k = support(n);
                for (int d = 0; d < 2; ++d) {
                    need[d] = affine(n.stride[d], need[d] - 1, k[d]);
                    step[d] = affine(n.stride[d], step[d], 0);
                }
                radius[i] = affine(1, radius[i], std::max(k[0], k[1]) / 2);
            }
            halo.height = std::max(halo.height, need[0]);
            halo.width = std::max(halo.width, need[1]);
            halo.radius = std::max(halo.radius, radius[i]);
            halo.ratio = std::max(halo.ratio, area(need) / (area(tile) * area(step)));
            for (const std::size_t p : graph.parents[i]) {
                join(halo.needs[p], need);
                join(halo.strides[p], step);
                radius[p] = std::max(radius[p], radius[i]);
            }
        }
    }

    // Propagate dX requirements in forward graph order. Only entries are
    // seeded: a downstream pointwise operation must preserve stride contraction.
    void
    backward(Plane tile, Halo& halo, SpatialShape& radius) const {
        halo.height = halo.width = halo.radius = 0;
        halo.ratio = 1;
        radius.assign(ops.size(), 0);
        halo.needs.resize(ops.size());
        for (const std::size_t i : graph.order) {
            const Node& n = *ops[i];
            Plane need = graph.parents[i].empty() ? tile : Plane{};
            for (const std::size_t p : graph.parents[i]) {
                join(need, halo.needs[p]);
                radius[i] = std::max(radius[i], radius[p]);
            }
            Plane base = need;
            if (n.role == Role::Stencil) {
                const Plane k = support(n);
                for (int d = 0; d < 2; ++d) {
                    base[d] = ceil_div(need[d], n.stride[d]);
                    need[d] = ceil_div(affine(1, need[d], k[d] - 1), n.stride[d]);
                    if (n.output_cap[d] > 0)
                        need[d] = std::min(need[d], n.output_cap[d]);
                }
                radius[i] = affine(1, radius[i], std::max(k[0], k[1]) / 2);
            } else if (n.role == Role::Upsample) {
                const auto& in = n.sample_input;
                const auto& out = n.sample_output;
                const std::size_t axes = std::min<std::size_t>(2, std::min(in.size(), out.size()));
                if (axes && std::all_of(in.end() - axes, in.end(), [](Count x) { return x > 0; })) {
                    for (std::size_t j = 1; j <= axes; ++j) {
                        base[2 - j] = scaled(need[2 - j], in[in.size() - j], out[out.size() - j]);
                        need[2 - j] =
                            std::min(out[out.size() - j], affine(2, n.support, base[2 - j]));
                    }
                }
                radius[i] = affine(1, radius[i], n.support);
            }
            halo.needs[i] = need;
            halo.radius = std::max(halo.radius, radius[i]);
            halo.ratio = std::max(halo.ratio, area(need) / std::max(1., area(base)));
            if (sink[i]) {
                halo.height = std::max(halo.height, need[0]);
                halo.width = std::max(halo.width, need[1]);
            }
        }
        if (ops.empty())
            halo.height = halo.width = 1;
    }
};

Group
select(const std::unordered_map<fusion::Id, Node>& nodes, Ids ids) {
    std::vector<const Node*> selected;
    selected.reserve(ids.size());
    for (const fusion::Id id : ids)
        selected.push_back(&nodes.at(id));
    return Group(std::move(selected));
}

double
overhead_pct(double ratio) {
    return decimal::round_scaled(std::max(0., (ratio - 1) * 100), 10);
}

struct Grid {
    Count h{}, w{}, c{}, d{}, batch{1};
    bool nchw{};

    void
    observe(const SpatialShape& shape, bool bound, bool gradient = false, bool resample = false) {
        if (shape.size() != 4
            && !(gradient && (shape.size() == 5 || (resample && shape.size() == 3))))
            return;
        nchw = true;
        c = std::max(c, shape[1]);
        if (bound || !h) {
            if (shape.size() == 5)
                d = std::max(d, shape[2]);
            h = std::max(h, shape.size() == 3 ? Count{1} : shape[shape.size() - 2]);
            w = std::max(w, shape.back());
        }
        if (bound)
            batch = std::max(batch, shape.front());
    }

    void
    normalize() {
        h = std::max<Count>(1, h);
        w = std::max<Count>(1, w);
        c = std::max<Count>(1, c);
    }
};

double
gradient_area(const Node& n, Plane tile) {
    if (n.role == Role::Upsample) {
        const auto& in = n.sample_input;
        const auto& out = n.sample_output;
        if (in.size() < 2 || out.size() < 2 || in[in.size() - 2] <= 0 || in.back() <= 0)
            return area(tile);
        // Price work at the source/output ratio; the interpolator rounds
        // spatial support independently when propagating the halo.
        return std::ceil(tile[0] * double(out[out.size() - 2]) / in[in.size() - 2])
               * std::ceil(tile[1] * double(out.back()) / in.back());
    }
    return area(
        {ceil_div(tile[0], std::max<Count>(1, n.stride[0])),
         ceil_div(tile[1], std::max<Count>(1, n.stride[1]))}
    );
}

void
usage(
    SpatialTile& t,
    const SpatialPolicy& p,
    const occupancy::Limits& cap,
    Count registers,
    double bytes
) {
    const occupancy::Result occ =
        occupancy::evaluate(cap, {registers, t.warps * cap.warp_size, bytes});
    t.infeasible |= occ.infeasible;
    t.registers = occ.quantized_regs;
    t.next_cliff = occ.next_reg_cliff;
    t.limiter = occupancy::primary_limiter(cap, occ);
    t.smem_kb = decimal::round_scaled(bytes / 1024, 100);
    t.occupancy_pct =
        t.infeasible ? 0.
                     : decimal::round_scaled(
                           cap.supported ? occ.occupancy_pct : 100 * p.fallback_occupancy_fraction,
                           10
                       );
}

void
plan(
    SpatialTile& t,
    const Group& g,
    const Grid& grid,
    const SpatialPolicy& p,
    const schedule::Machine& machine,
    Count registers,
    Count buffers,
    bool gradient
) {
    const auto& tiles = gradient ? p.gradient_tiles : p.tiles;
    const auto& channels = gradient ? p.gradient_channels : p.channels;
    const Count depth = std::max<Count>({1, t.depth, t.required_depth});
    // The blueprint register target limits forward fusion. dX is a distinct
    // kernel: its larger register estimate raises a spill-risk warning, while
    // actual admission follows the hardware grant for each warp team.
    const Count register_budget = gradient ? occupancy::unbounded_registers : p.max_registers;
    const schedule::Spatial request{
        grid.h,
        grid.w,
        grid.c,
        grid.batch,
        buffers,
        p.element_bytes * depth,
        register_budget,
        p.bandwidth_floor,
        p.occupancy_floor,
        p.saturation_pct,
        p.reject_limit
    };
    const schedule::SpatialDomain domain{
        .tiles = tiles,
        .channels = channels,
        .warps = p.warps,
        .alternatives = gradient ? 0 : p.alternatives,
        .preferred_shared_bytes = gradient ? p.preferred_smem_fraction * machine.limits.smem_per_sm
                                           : p.preferred_forward_bytes,
        .monotone_halo = true,
        .binary_warps = true,
        .preferred_overhead_pct =
            gradient ? std::numeric_limits<double>::infinity() : p.preferred_overhead_pct
    };
    // Each solve owns its scratch. Traversing the physical plane envelope
    // reuses the per-node arrays and leaves this DAG snapshot immutable.
    Halo halo;
    SpatialShape radius;
    const auto extent = [&](Count h, Count w) {
        const Plane tile{h, w};
        if (gradient)
            g.backward(tile, halo, radius);
        else
            g.forward(tile, halo, radius);
        double work = 0;
        for (std::size_t i = 0; i < g.ops.size(); ++i) {
            const Node& n = *g.ops[i];
            const double base =
                gradient ? gradient_area(n, tile) : area(tile) * area(halo.strides[i]);
            work += (gradient ? n.gradient_work : n.work)
                    * std::max(1., area(halo.needs[i]) / std::max(1., base));
        }
        // dY can be smaller than dX after a strided stencil. Each buffer
        // must accommodate both, even when the reported input halo shrinks.
        return schedule::Extent{
            h,
            w,
            std::max(h, halo.height),
            std::max(w, halo.width),
            registers,
            halo.ratio,
            work
        };
    };
    schedule::SpatialReport report = schedule::solve_spatial(request, machine, domain, extent);
    t.coverage = report.coverage;
    t.candidates = std::move(report.extents);
    t.frontier = std::move(report.frontier);
    t.infeasible = t.frontier.points.empty();
    // With no legal point retain the actual measured demand for diagnostics.
    // In particular a query outside the domain must never become a successful
    // launch through a separate fallback tile.
    schedule::SpatialTile choice;
    if (t.infeasible) {
        const Count ct =
            channels.empty()
                ? 1
                : std::min(grid.c, *std::min_element(channels.begin(), channels.end()));
        const auto& e = t.candidates.front();
        choice = {
            0,
            ct,
            p.warps.empty() ? 1 : p.warps.front(),
            e.required_h * double(e.required_w) * request.element_bytes * buffers * ct
        };
    } else {
        choice = t.frontier.points.front().tile;
    }
    const schedule::Extent& e = t.candidates[choice.extent];
    t.h = e.h;
    t.w = e.w;
    t.channels = choice.channels;
    t.warps = choice.warps;
    t.work = e.work;
    t.overhead_pct = overhead_pct(e.halo);
    if (gradient)
        g.backward({t.h, t.w}, halo, radius);
    t.required_h = gradient ? halo.height : e.required_h;
    t.required_w = gradient ? halo.width : e.required_w;
    usage(t, p, machine.limits, registers, choice.smem_bytes);
}
} // namespace

Halo
spatial_extent(std::span<const SpatialNode> nodes, Plane tile, bool backward) {
    std::vector<const Node*> ops;
    for (const Node& n : nodes)
        ops.push_back(&n);
    Group g(std::move(ops));
    for (Count& axis : tile)
        axis = std::max<Count>(1, axis);
    Halo halo;
    SpatialShape radius;
    if (backward)
        g.backward(tile, halo, radius);
    else
        g.forward(tile, halo, radius);
    return halo;
}

SpatialModel::SpatialModel(
    std::vector<SpatialNode> nodes,
    SpatialPolicy policy,
    schedule::Machine machine
)
    : policy_(std::move(policy)),
      machine_(machine) {
    if (machine_.limits.warp_size <= 0
        || machine_.limits.max_warps <= 0
        || policy_.threads <= 0
        || !(policy_.element_bytes > 0))
        throw std::invalid_argument("expected positive hardware geometry and element size");
    nodes_.reserve(nodes.size());
    for (Node& node : nodes)
        if (!nodes_.emplace(node.id, std::move(node)).second)
            throw std::invalid_argument("duplicate operation in spatial model");
}

SpatialTile
SpatialModel::forward(Ids ids) const {
    const Group g = select(nodes_, ids);
    const SpatialPolicy& p = policy_;
    const occupancy::Limits& cap = machine_.limits;
    Grid grid;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (g.sink[i])
            grid.observe(g.ops[i]->output, true);

    SpatialTile t;
    Count stencils = 0, norms = 0;
    const Node* first = nullptr;
    bool shared = true;
    for (const Node* n : g.ops) {
        grid.observe(n->output, false);
        for (const auto& x : n->inputs)
            grid.observe(x, false);
        if (n->role == Role::Stencil) {
            if (!first)
                first = n;
            shared &= n->signature && n->signature == first->signature;
            ++stencils;
        }
        norms += n->role == Role::Norm;
        t.spatial |= n->role == Role::Upsample;
        t.work += n->work;
    }
    grid.normalize();
    t.spatial = (t.spatial || stencils) && grid.nchw;
    if (stencils) {
        Halo halo;
        SpatialShape radius;
        g.forward({1, 1}, halo, radius);
        t.radius = halo.radius;
    }
    const Count buffers = t.radius >= 2 ? 3 : 2;
    Count body = static_cast<Count>(ids.size());
    // Repeated kernels on parallel branches are not a rolled recurrence.
    if (shared && stencils >= 2 && t.radius / stencils >= std::max<Count>(1, first->radius)) {
        t.steps = stencils;
        body = body / stencils + 2;
        stencils = 1;
        norms = std::min<Count>(norms, 2);
    }
    const Count registers = p.register_base
                            + body * p.registers_per_op
                            + stencils * p.registers_per_stencil
                            + norms * p.registers_per_norm
                            + t.radius * p.registers_per_halo;
    if (t.spatial) {
        plan(t, g, grid, p, machine_, registers, buffers, false);
    } else {
        t.channels =
            grid.nchw ? std::min(p.max_pointwise_channels, grid.c) : p.max_pointwise_channels;
        t.warps = p.threads / cap.warp_size;
        usage(t, p, cap, registers, double(t.channels) * buffers * 4 * p.element_bytes);
    }
    return t;
}

SpatialTile
SpatialModel::backward(Ids ids, bool spatial, Count radius, Count registers) const {
    const Group g = select(nodes_, ids);
    const auto& p = policy_;
    const occupancy::Limits& cap = machine_.limits;
    const bool resample = std::any_of(g.ops.begin(), g.ops.end(), [](const Node* n) {
        return n->role == Role::Upsample;
    });
    Grid grid;
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (g.graph.parents[i].empty())
            for (const auto& x : g.ops[i]->inputs)
                grid.observe(x, true, true, resample);
    for (const Node* n : g.ops)
        grid.observe(n->output, false, true);
    grid.normalize();
    SpatialTile t;
    t.spatial = spatial || resample;
    t.registers = registers;
    t.radius = radius;
    const Count buffers = radius >= 2 ? 5 : 4;
    t.depth = t.required_depth = std::min(p.depth, grid.d);
    if (grid.d) {
        for (const Node* n : g.ops) {
            const auto& in = n->sample_input;
            const auto& out = n->sample_output;
            if (n->role == Role::Upsample && in.size() == 3 && out.size() == 3 && in[0] > 0)
                t.required_depth = std::min(
                    out[0],
                    affine(2, n->support > 0 ? 1 : 0, scaled(t.depth, in[0], out[0]))
                );
        }
    }
    if (t.spatial) {
        plan(t, g, grid, p, machine_, registers, buffers, true);
    } else {
        t.channels = std::min(grid.c, p.max_pointwise_channels);
        t.warps = p.threads / cap.warp_size;
        for (const Node* n : g.ops)
            t.work += n->gradient_work;
        usage(t, p, cap, registers, double(buffers) * t.channels * 4 * p.element_bytes);
    }
    return t;
}
} // namespace proofline::kernels
