#include "machine_tiles.hpp"

#include "proofline/kernels/kernel_catalog.hpp"
#include "proofline/kernels/product_space.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace proofline::transformation::machine {
namespace {
using kernels::ProductPanel;
using kernels::ProductSpace;
using occupancy::Count;

double
issue(double area) {
    for (const auto& [bound, rate] : kernels::builtin_gemm_policy().issue_by_area)
        if (area <= bound)
            return rate;
    return 1.;
}

double
loop(double row_bytes) {
    for (const auto& [bound, rate] : kernels::builtin_gemm_policy().loop_by_bytes)
        if (row_bytes < bound)
            return rate;
    return 1.;
}

// Only quantities used to construct the allocation envelope participate
// in reuse. Rates, observations and the objective belong to each price.
struct Geometry {
    occupancy::Limits limits;
    Count m, n, k;
    double element, tmem;
    bool operator==(const Geometry&) const = default;
};

Geometry
geometry(const Target& target) {
    auto limits = target.limits;
    if (target.shared_bytes > 0) {
        if (limits.warp_size == 0) {
            // A rates-only profile can advertise a scratch budget without
            // defining a thread hierarchy. Admit one opaque workgroup and
            // apply the byte bound alone, with no register quantization.
            limits =
                {1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, target.shared_bytes, target.shared_bytes, false};
        } else {
            limits.smem_per_sm = std::min(limits.smem_per_sm, target.shared_bytes);
            limits.smem_per_cta = std::min(limits.smem_per_cta, limits.smem_per_sm);
        }
    }
    const auto* arch = target.constraints ? &target.constraints->architecture() : nullptr;
    // One vector load per lane fills the smallest square streaming panel.
    // The target instruction may impose a larger or non-binary grain.
    const auto grain =
        arch && arch->max_vec_load_bytes > 0
            ? static_cast<Count>(std::ceil(
                  std::sqrt(
                      double(limits.warp_size)
                      * std::max(1., double(arch->max_vec_load_bytes) / target.element_bytes)
                  )
              ))
            : kernels::dot_grain(1);
    const auto edge = [&](Count atom) {
        return kernels::dot_grain(std::max<Count>(1, atom), grain);
    };
    const bool tmem = arch && arch->has_tmem && target.atom.family.starts_with("tcgen05");
    return {
        limits,
        edge(target.atom.m),
        edge(target.atom.n),
        edge(target.atom.k),
        double(target.element_bytes),
        tmem ? target.constraints->profile().device().tensor_memory_bytes : 0.
    };
}

Panel
project(const ProductSpace& space, const Geometry& geometry, ProductPanel tile) {
    const auto& limits = geometry.limits;
    Panel panel{
        double(tile.k),
        (double(tile.m) + tile.n) * tile.k * geometry.element,
        loop(tile.k * geometry.element)
    };
    // At fixed M,N,K all teams issue the same arithmetic and request the
    // same panels. The highest one-stage residency weakly dominates at
    // every depth: shared memory imposes the same extra cap on all teams.
    Count resident = 0, team = 0, max_stages = 0;
    for (Count warps = 1; warps <= space.capacity().warps; ++warps) {
        // A larger team cannot beat the incumbent once the warp slots
        // alone would reduce co-residency.
        if (resident && (!limits.supported || warps > limits.max_warps / resident))
            break;
        const auto window = space.window(tile, warps);
        if (!window.max_stages)
            continue;
        const auto allocation = occupancy::evaluate(
            limits,
            {window.registers, warps * limits.warp_size, window.stage_bytes}
        );
        Count count = limits.supported ? allocation.resident_ctas : 1;
        if (window.tmem_bytes > 0.)
            count = std::min<double>(count, std::floor(geometry.tmem / window.tmem_bytes));
        if (count >= resident) {
            resident = count;
            team = warps;
            max_stages = window.max_stages;
        }
    }
    // A residency interval has constant issue rate and increasing flight
    // capacity. Price its right endpoint, clipped to the actual K steps.
    // A non-pipelined implementation has its own rate and is priced separately.
    while (resident > 0) {
        const auto end =
            static_cast<Count>(occupancy::shared_capacity(limits, resident) / panel.bytes);
        if (end > 0 && (panel.bands.empty() || end > panel.bands.back().last))
            panel.bands.push_back(
                {double(end),
                 double(resident),
                 limits.supported ? double(resident * team) / limits.max_warps : 1.}
            );
        if (end >= max_stages)
            break;
        --resident;
    }
    return panel;
}

// Once a library kernel streams a full instruction fragment, further
// growth of K only doubles panel storage. Stage s at twice the depth
// consumes the same allocation as stage 2s at the previous depth, so
// the register/warp projection and its optimal team are unchanged.
Panel
deepen(const Panel& previous, double element) {
    Panel panel{2. * previous.k, 2. * previous.bytes, loop(2. * previous.k * element)};
    for (const StageBand& band : previous.bands) {
        const double last = std::floor(.5 * band.last);
        if (last > 0. && (panel.bands.empty() || last > panel.bands.back().last))
            panel.bands.push_back({last, band.resident, band.occupancy});
    }
    return panel;
}

LibrarySpace
derive(const Geometry& geometry) {
    LibrarySpace result;
    const auto& limits = geometry.limits;
    if (!limits.warp_size || !limits.smem_per_sm)
        return result;
    const auto& policy = kernels::builtin_gemm_policy();
    ProductSpace space(
        limits,
        {geometry.element, geometry.element, policy.registers, 0, geometry.tmem > 0., geometry.tmem}
    );
    result.minimum_m = geometry.m;
    result.minimum_n = geometry.n;
    result.minimum_k = geometry.k;
    for (const Count m :
         kernels::bounded_doublings(geometry.m, 0, space.max_rows(geometry.n, geometry.k))) {
        for (const Count n :
             kernels::bounded_doublings(geometry.n, 0, space.max_columns(m, geometry.k))) {
            OutputTile output{double(m), double(n), issue(double(m) * n)};
            for (const Count k : kernels::bounded_doublings(geometry.k, 0, space.max_depth(m, n))) {
                const bool reuse = !output.panels.empty()
                                   && (geometry.tmem > 0.
                                       || output.panels.back().k >= policy.registers.fragment_k);
                Panel panel = reuse ? deepen(output.panels.back(), geometry.element)
                                    : project(space, geometry, {m, n, k});
                if (panel.bands.empty())
                    break; // Larger K cannot use fewer registers or less storage.
                output.panels.push_back(std::move(panel));
            }
            if (!output.panels.empty())
                result.outputs.push_back(std::move(output));
        }
    }
    // For a fixed issue rate, rounding to a larger dyadic area cannot
    // improve the work lower bound. Keep its smallest representative.
    for (const OutputTile& group : result.outputs) {
        const double multiple = group.m * group.n / (geometry.m * double(geometry.n));
        const auto row =
            std::ranges::find(result.wave_floors, group.efficiency, &WaveFloor::efficiency);
        if (row == result.wave_floors.end())
            result.wave_floors.push_back({multiple, group.efficiency});
        else
            row->multiple = std::min(row->multiple, multiple);
    }
    return result;
}
} // namespace

Tiles::Tiles(const Target& target) {
    const auto& policy = kernels::builtin_gemm_policy();
    cache_capacity = target.cache_bytes * policy.locality.capacity_fraction;
    cache_rate = target.cache_bandwidth > 0 ? target.cache_bandwidth : 2.5 * target.bandwidth;
    bandwidth_floor = policy.bandwidth_floor;
    workspace_limit = target.cache_bytes * policy.workspace_fraction;
    if (target.constraints && !target.constraints->profile().device().unified_memory)
        vram_limit = target.constraints->profile().usable_vram_bytes();
}

Tiles
tiles(const Target& target) {
    Tiles result(target);
    if (!(target.peak_flops > 0 && target.bandwidth > 0 && target.element_bytes))
        return result;

    // Common adjacent projections share one geometry; a cast can alternate
    // between two arithmetic layouts. Each returned price scope owns its
    // immutable projection even after another query displaces it.
    struct Entry {
        Geometry geometry;
        std::shared_ptr<const LibrarySpace> space;
    };

    thread_local std::array<Entry, 2> previous{};
    const Geometry key = geometry(target);
    if (!previous.front().space || previous.front().geometry != key) {
        if (!previous.back().space || previous.back().geometry != key)
            previous.back() = {key, std::make_shared<const LibrarySpace>(derive(key))};
        std::swap(previous.front(), previous.back());
    }
    result.library = previous.front().space;
    return result;
}

double
tile_efficiency(double area, double panel_row_bytes, bool pipelined) {
    return issue(area) * (pipelined ? loop(panel_row_bytes) : 1.);
}

std::optional<Tile>
emitted_tile(
    const Target& target,
    Count rows,
    Count columns,
    Count depth,
    Count stages,
    Count warps,
    PanelStorage storage
) {
    if (rows <= 0
        || columns <= 0
        || depth <= 0
        || stages <= 0
        || warps <= 0
        || !storage.element_bytes)
        return {};
    const auto& limits = target.limits;
    const double element = storage.element_bytes;
    const bool cuda = storage.fixed_bytes > 0;
    const double left = element * (cuda || stages == 1 ? 1 : storage.lhs_count);
    const double area = double(rows) * columns;
    const double scratch =
        cuda ? storage.fixed_bytes
             : std::max((left * rows + element * columns) * depth * stages, area * element);
    if (limits.smem_per_cta > 0 && scratch > limits.smem_per_cta)
        return {};
    const double capacity = target.shared_bytes > 0 ? target.shared_bytes : limits.smem_per_sm;
    if (capacity > 0 && scratch > capacity)
        return {};
    const double rate = tile_efficiency(area, depth * element, stages > 1);
    Tile tile{
        double(rows),
        double(columns),
        double(depth),
        rate,
        scratch,
        1.,
        1.,
        double(stages),
        double(warps)
    };
    if (!limits.warp_size)
        return tile;
    if (warps > limits.max_threads / limits.warp_size)
        return {};
    auto costs = kernels::builtin_gemm_policy().registers;
    if (!cuda)
        costs.fragment_k = occupancy::unbounded_registers;
    const ProductSpace space(limits, {left, element, costs, 0, false, 0., cuda ? 0. : element});
    const auto window = space.window({rows, columns, depth}, warps);
    const auto allocation =
        occupancy::evaluate(limits, {window.registers, warps * limits.warp_size, scratch});
    if (allocation.infeasible)
        return {};
    if (limits.supported) {
        tile.resident = std::min<double>(
            allocation.resident_ctas,
            std::floor(capacity / allocation.allocated_smem)
        );
        if (tile.resident < 1.)
            return {};
        tile.occupancy = tile.resident * allocation.warps_per_cta / limits.max_warps;
    }
    return tile;
}

} // namespace proofline::transformation::machine
