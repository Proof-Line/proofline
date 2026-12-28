#include "machine_chain.hpp"
#include "machine_tiles.hpp"
#include "proofline/graph.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace proofline::transformation::machine {
namespace {

// Only numeric shape literals enter the emitted table. Other observations
// (e.g. those of a projection in the same function) stay in their own domain.
struct Shape {
    std::string tuple;
    bool batched;
    std::vector<compiler::Dimension> axes;
};

std::optional<Shape>
parse_shape(std::string_view text) {
    const auto count = std::ranges::count(text, ',') + 1;
    if (count != 4 && count != 5)
        return {};
    Shape shape{"(", count == 5};
    for (auto i = 0; i < count; ++i) {
        compiler::Dimension axis;
        const auto end = text.data() + text.size();
        const auto [pos, error] = std::from_chars(text.data(), end, axis);
        if (error != std::errc{})
            return {};
        shape.axes.push_back(axis);
        shape.tuple += std::to_string(axis);
        if (i + 1 == count) {
            shape.tuple += ')';
            return pos == end ? std::optional{shape} : std::nullopt;
        }
        if (pos == end || *pos != ',')
            return {};
        shape.tuple += ", ";
        text.remove_prefix(pos - text.data() + 1);
    }
    return {};
}

using Samples = std::map<std::string, std::map<std::string, double>>;

void
observations(std::ostream& out, const Samples& table, const std::string& site) {
    constexpr std::array names{"original", "work", "tiled", "alternate", "reassociate", "memory"};
    const auto row = table.find(site);
    out << '(';
    for (const char* name : names) {
        if (row != table.end() && row->second.contains(name))
            out << row->second.at(name);
        else
            out << "None";
        out << ", ";
    }
    out << ')';
}

std::string
forced(std::string_view name, std::string_view site, bool hardware) {
    if (name == "original")
        return "left";
    if (name == "reassociate" || name == "alternate")
        return "not left";
    if (name == "work")
        return "wl < wr";
    if (name == "memory")
        return "memory_order";
    if (hardware && name == "tiled")
        return "lhs < rhs";
    throw std::invalid_argument(
        std::string(site)
        + ": unknown choice '"
        + std::string(name)
        + "'; available: original, reassociate, work, alternate, memory"
        + (hardware ? ", tiled" : "")
    );
}

bool
emit_requests(std::ostream& out, const Target& target, const std::string& site, bool hardware) {
    const std::string prefix = site + '@';
    std::ostringstream general;
    for (auto it = target.choices.lower_bound(prefix);
         it != target.choices.end() && it->first.starts_with(prefix);
         ++it) {
        if (const auto shape = parse_shape(std::string_view(it->first).substr(prefix.size()))) {
            // Specializations with a known batch precede the general shape.
            (shape->batched ? out : general)
                << (shape->batched ? "    if (batch, m, k, n, p) == " : "    if (m, k, n, p) == ")
                << shape->tuple
                << ":\n        return "
                << forced(it->second, it->first, hardware)
                << "\n";
        }
    }
    out << general.str();
    const auto it = target.choices.find(site);
    if (it == target.choices.end())
        return false;
    out << "    return " << forced(it->second, site, hardware) << "\n";
    return true;
}

bool
emit_observations(
    std::ostream& out,
    const Samples& table,
    const std::string& site,
    std::string_view name
) {
    const std::string prefix = site + '@';
    const auto first = table.lower_bound(prefix);
    const bool shapes = first != table.end() && first->first.starts_with(prefix);
    if (!shapes && !table.contains(site))
        return false;
    if (shapes) {
        out << "    " << name << "_table = {\n";
        for (auto it = first; it != table.end() && it->first.starts_with(prefix); ++it) {
            if (const auto shape = parse_shape(std::string_view(it->first).substr(prefix.size()))) {
                out << "        " << shape->tuple << ": ";
                observations(out, table, it->first);
                out << ",\n";
            }
        }
        out << "    }\n";
    }
    out << "    " << name << " = ";
    if (shapes)
        out << name << "_table.get((batch, m, k, n, p), " << name << "_table.get((m, k, n, p), ";
    observations(out, table, site);
    out << (shapes ? "))\n" : "\n");
    return true;
}

// Serialize the hardware projection once. Each panel keeps one single-stage
// point and the end of each residency interval. At runtime a shorter K clips
// the last interval, including counts between the precomputed endpoints.
void
emit_tiles(std::ostream& out, const LibrarySpace& library) {
    out << '(';
    for (const OutputTile& group : library.outputs) {
        out << '(' << group.m << ',' << group.n << ',' << group.efficiency << ",(";
        for (const Panel& panel : group.panels) {
            out << '(' << panel.k << ',' << panel.pipelined_efficiency << ",(";
            const auto band = [&](double last, double resident) {
                out << '(' << last << ',' << resident << "),";
            };
            band(1., panel.bands.front().resident);
            for (const StageBand& row : panel.bands)
                if (row.last > 1.)
                    band(row.last, row.resident);
            out << ")),";
        }
        out << ")),";
    }
    out << ')';
}

void
emit_gemm(std::ostream& out, const Target& target) {
    const Tiles domain = tiles(target);
    const LibrarySpace& library = *domain.library;
    const auto sms = std::max<std::size_t>(1, target.sms);
    const double scalar = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    const bool calibrated = uses_ktier(target);
    out
        << "    def gemm(rows: int, inner: int, cols: int) -> tuple[float, int]:\n"
        << "        from math import ceil\n"
        << "        if not rows or not cols or not batch:\n"
        << "            return 0.0, 0\n"
        << "        width = "
        << target.element_bytes
        << "\n"
        << "        bandwidth = "
        << target.bandwidth
        << "\n"
        << "        cache_rate = "
        << domain.cache_rate
        << "\n"
        << "        scalar = "
        << scalar
        << "\n"
        << "        launch = "
        << target.launch_us
        << "\n"
        << "        sms = "
        << sms
        << "\n";
    if (calibrated) {
        const auto cal = resolved_calibration(target);
        const double a_comp = std::exp(cal.theta[0]);
        const double a_dram = std::exp(cal.theta[1]);
        const double a_l2 = std::exp(cal.theta[2]);
        const double a_launch = std::exp(cal.theta[3]);
        const double a_span = std::exp(cal.theta[4]);
        const bool warm = target.cache_regime == resources::CacheRegime::Warm;
        const auto hierarchy = resolved_hierarchy(target);
        const auto capacities = calibration::persistent_capacities(hierarchy);
        out << "        tiers = (";
        for (std::size_t i = 0; i < hierarchy.tiers.size(); ++i) {
            const auto& tier = hierarchy.tiers[i];
            const bool last = i + 1 == hierarchy.tiers.size();
            const auto count = std::max<std::size_t>(1, tier.num_domains);
            const auto ports = count * std::max<std::size_t>(1, tier.sub_ports_per_domain);
            const double cap = (warm && tier.persists_across_launches) ? count * capacities[i] : 0.;
            const double bandwidth = std::isfinite(tier.bandwidth_bps) ? tier.bandwidth_bps : 0.;
            const double half = std::isfinite(tier.q_half_bytes) ? tier.q_half_bytes : 0.;
            const double latency = std::isfinite(tier.latency_s) ? tier.latency_s : 0.;
            const bool outer =
                !last && hierarchy.tiers[i + 1].tier_class == resources::TierClass::MainMemory;
            out
                << '('
                << static_cast<int>(tier.tier_class)
                << ','
                << ports
                << ','
                << bandwidth
                << ','
                << half
                << ','
                << latency
                << ','
                << (last || !std::isfinite(cap) ? -1. : cap)
                << ','
                << (outer ? "True" : "False")
                << "),";
        }
        out
            << ")\n"
            << "        p_cm, p_mem = "
            << cal.p_cm
            << ", "
            << cal.p_mem
            << "\n"
            << "        a_comp, a_dram, a_l2, a_launch, a_span = "
            << a_comp
            << ", "
            << a_dram
            << ", "
            << a_l2
            << ", "
            << a_launch
            << ", "
            << a_span
            << "\n"
            << "        warm = "
            << (warm ? "True" : "False")
            << "\n"
            << R"py(        def lp(vals: tuple[float, ...], p: float) -> float:
            mx = max(vals)
            if mx <= 0.0:
                return 0.0
            if p >= 50.0:
                return mx
            return mx * sum((v / mx) ** p for v in vals if v > 0.0) ** (1.0 / p)
        def memory(req: float, ws: float, act: float, hk: float):
            terms = [0.0] * 4
            remaining, latency = 1.0, 0.0
            for role, ports, rate, half, delay, cap, outer in tiers:
                if rate > 0 and req > 0:
                    active = min(1.0, max(1.0 / ports, act / ports)) if act else 1.0
                    sat = (half / rate) * 1e6 * remaining
                    terms[role] = max(terms[role], sat + (req / (rate * active)) * 1e6)
                hit = 1.0 if cap < 0 else (1.0 / (1.0 + (ws / cap) ** 4) if cap and ws else 0.0)
                latency += remaining * hit * delay
                remaining *= 1.0 - hit
                req *= 1.0 - hit
                if outer:
                    req = max(req, hk * (1.0 - hit) if warm else hk)
            return terms, latency * 1e6
        def eval_step(tc: float, demand, steps: int = 0, streams: int = 1, waves: float = 1.0, fill: float = 1.0):
            (local, cache, dram, host), latency = demand
            tm = lp((local, a_l2 * cache, a_dram * (dram / fill), a_dram * host), p_mem)
            ts = (latency / waves) * (steps / streams)
            return lp((a_comp * tc, tm, a_span * ts), p_cm) + a_launch * launch
)py";
    }
    out << R"py(        scale = width * batch
        a, b, c = scale * rows * inner, scale * inner * cols, scale * rows * cols
        compulsory = a + b + c
        outputs = batch * rows * cols
)py";
    if (domain.cache_capacity > 0.) {
        // graph::gemm_io: a materialized segment transfers 2M bytes.
        // Match its integer segment count even on tiny custom caches.
        const double segment = 2. * domain.cache_capacity;
        const double width = target.element_bytes;
        const double products =
            graph::gemm_f_seg_exact(domain.cache_capacity + segment, width, width, width);
        if (products > 0. && std::isfinite(products)) {
            out
                << "        chunks = outputs * inner / "
                << products
                << "\n"
                << "        cache_bound = max(compulsory, "
                << segment
                << " * (ceil(chunks) - 1))\n";
        } else {
            out << "        cache_bound = compulsory\n";
        }
    } else {
        out << "        cache_bound = float('inf')\n";
    }
    out
        << "        streaming = rows == 1 or cols == 1 or inner <= 1\n"
        << "        if "
        << (library.outputs.empty() ? "True" : "streaming")
        << ":\n"
        << "            requested = compulsory if streaming else c * (2 * inner + 1)\n"
        << "            dram = min(requested, cache_bound)\n";
    if (calibrated)
        out << "            return eval_step(1e6 * (2 * outputs * inner / scalar), "
               "memory(requested, requested, 0, dram)), 0\n";
    else
        out
            << "            seconds = max(2 * outputs * inner / scalar, dram / bandwidth, 0 if "
               "streaming else requested / cache_rate)\n"
            << "            return launch + 1e6 * seconds, 0\n";
    if (library.outputs.empty())
        return;
    out
        << "        peak = "
        << target.peak_flops
        << "\n"
        << "        min_m, min_n, min_k = "
        << library.minimum_m
        << ", "
        << library.minimum_n
        << ", "
        << library.minimum_k
        << "\n"
        << "        vram_limit = "
        << domain.vram_limit
        << "\n"
        << "        workspace_limit = "
        << domain.workspace_limit
        << "\n"
        << "        inflight = "
        << target.bandwidth * target.dram_seconds / sms
        << "\n"
        << "        bw_floor = "
        << domain.bandwidth_floor
        << "\n"
        << "        tiles = ";
    emit_tiles(out, library);
    out << R"py(
        fastest, storage = float('inf'), 0
        bound = 1 + (inner - 1) // min_k
        def partitions():
            yield 1
            count = 2
            saturated = max(sms / batch, inflight * sms / (scale * (rows + cols) * min_k))
)py";
    if (calibrated) {
        const auto hierarchy = resolved_hierarchy(target);
        if (target.cache_regime == resources::CacheRegime::Warm
            && !std::ranges::is_sorted(hierarchy.tiers, {}, &resources::MemoryTier::latency_s))
            out << "            saturated = bound\n";
    }
    out << R"py(            while count <= bound:
                yield count
                if count < saturated:
                    count += 1
                elif count == bound:
                    break
                else:
                    count = 1 + (bound - 1) // ((bound - 1) // count)
        for split in partitions():
            workspace, spill, reduction = 0, 0, 0.0
            if split > 1:
                workspace = outputs * split * max(4, width)
                if vram_limit and workspace > vram_limit:
                    break
                spill = workspace if workspace > workspace_limit else 0
)py";
    if (calibrated)
        out << R"py(                reduction = eval_step(1e6 * (outputs * (split - 1) / scalar), memory(workspace + c, workspace + c, 0, c + spill))
                ws = compulsory + workspace
                ideal = memory(a + b + workspace, ws, 0, a + b + spill)
                if reduction + eval_step(1e6 * (2 * outputs * inner / peak), ideal) >= fastest:
                    break
)py";
    else
        out << R"py(                reduction = launch * 1e-6 + max(outputs * (split - 1) / scalar,
                                               (c + spill) / bandwidth, (workspace + c) / cache_rate)
                main_floor = max(2 * outputs * inner / peak, (a + b + spill) / bandwidth, (a + b + workspace) / cache_rate)
                if main_floor + reduction >= fastest:
                    break
)py";
    out << R"py(            for bm, bn, efficiency, panels in tiles:
                if (bm > min_m and bm // 2 >= rows) or (bn > min_n and bn // 2 >= cols):
                    continue
                mt, nt = (rows + bm - 1) // bm, (cols + bn - 1) // bn
                grid = batch * mt * nt / sms
                blocks = grid * split
                waves = (batch * mt * nt * split + sms - 1) // sms
                unit = 2 * sms * waves * bm * bn / peak
                requested = a * nt + b * mt + c
                req = requested - c + workspace if split > 1 else requested
                dram = min(requested, cache_bound)
                outer = max(0, dram - c + spill) if split > 1 else dram
)py";
    if (calibrated)
        out << R"py(                demand = memory(req, compulsory + workspace, min(sms, batch * mt * nt * split), outer)
                shortest = (inner + split * min_k - 1) // (split * min_k)
                compute_floor = unit * shortest * min_k / efficiency
                if eval_step(1e6 * compute_floor, demand, 1, 1, max(1, grid)) + reduction >= fastest:
                    continue
)py";
    else
        out << R"py(                l2 = req / cache_rate
                if max(l2, outer / bandwidth) + reduction >= fastest:
                    continue
)py";
    out << R"py(                floor = bw_floor * min(1, blocks)
                panel = (rows / mt + cols / nt) * width
                for depth, loop, bands in panels:
                    if (depth > min_k and depth // 2 >= inner) or (split > 1 and depth * (split - 1) >= inner):
                        break
                    steps = (inner + split * depth - 1) // (split * depth)
                    work = unit * steps * depth
)py";
    if (!calibrated)
        out << R"py(                    if work / efficiency + reduction >= fastest:
                        break
)py";
    out << R"py(                    for last, resident in bands:
                        stages = min(steps, last)
                        compute = work / (efficiency if stages == 1 else efficiency * loop)
                        streams = stages
                        fill = 1.0
                        if inflight > 0:
                            active = stages * (panel * min(inner, depth)) * min(blocks, resident) / inflight
                            fill = min(1.0, max(floor, active))
)py";
    if (calibrated)
        out << R"py(                        price = eval_step(1e6 * compute, demand, steps, streams, max(1, grid), fill) + reduction
)py";
    else
        out
            << "                        span = steps * ("
            << target.dram_seconds
            << " / max(1, grid)) / streams\n"
            << "                        price = max(compute, l2, span, outer / (bandwidth * fill)) "
               "+ reduction\n";
    out << R"py(                        if price < fastest:
                            fastest, storage = price, workspace
                        if steps <= last:
                            break
)py";
    out
        << "        return "
        << (calibrated ? "fastest" : "launch + 1e6 * fastest")
        << ", storage\n";
}

} // namespace

bool
chain_has_profile(const Target* target, const std::string& site) {
    if (!target)
        return false;
    const std::string prefix = site + '@';
    const auto applies = [&](const auto& table) {
        const auto first = table.lower_bound(prefix);
        return table.contains(site) || (first != table.end() && first->first.starts_with(prefix));
    };
    return applies(target->choices)
           || applies(target->measurements)
           || applies(target->peak_measurements);
}

std::optional<products::Predicate>
chain_predicate(
    const Target* target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left,
    rewrites::ChainObjective objective
) {
    using products::Predicate;
    using products::Rule;
    const bool hardware = target && target->peak_flops > 0 && target->bandwidth > 0;
    const bool work_first = prefer_work(objective, target);
    // Unknown shapes admit an algebraic comparison when each product has
    // affine work in MACs. Nonlinear custom formulas still use the native
    // evaluator on linked shapes; an unpriced shape keeps the original.
    const auto fallback = [&]() {
        return policy.contraction.nonnegative_degree("macs").value_or(2) <= 1 ? Rule::Improve
                                                                              : Rule::Original;
    };
    if (!chain_has_profile(target, site)) {
        if (work_first)
            return Predicate{fallback()};
        if (hardware)
            return Predicate{Rule::Original};
        if (target && (target->objective == Objective::Memory || target->memory_budget))
            return std::nullopt;
        return Predicate{Rule::Improve};
    }

    Predicate predicate{Rule::Original};
    if (const auto pin = target->choices.find(site); pin != target->choices.end()) {
        const auto& request = pin->second;
        if (request == "work")
            predicate.fallback = Rule::Work;
        else if (request == "alternate" || request == "reassociate")
            predicate.fallback = Rule::Alternate;
        else if (request == "memory" && !hardware)
            return std::nullopt;
        else
            (void)forced(request, site, hardware);
    } else if (work_first) {
        predicate.fallback = fallback();
    } else {
        const auto generic = [&](const Samples& samples) -> std::optional<double> {
            const auto row = samples.find(site);
            if (row == samples.end() || !row->second.contains("reassociate"))
                return {};
            return row->second.at("reassociate");
        };
        // The native selector applies concrete observations before the
        // generic alias and includes dispatch cost and the memory objective.
        const auto wins = [&](const char* name) {
            Variant alternate{name};
            alternate.measured_us = generic(target->measurements);
            alternate.measured_peak_bytes = generic(target->peak_measurements);
            const auto decision = choose(*target, site, {{"original"}, alternate});
            if ((target->objective == Objective::Memory || target->memory_budget)
                && (!peak(decision.variants.front()) || !peak(decision.variants.back())))
                return false;
            return decision.selected != 0;
        };
        const bool arithmetic = wins("work");
        const bool other = wins("alternate") && (!hardware || wins("tiled"));
        if (arithmetic && other)
            predicate.fallback = Rule::Alternate;
        else if (arithmetic || other)
            predicate.fallback = arithmetic ? Rule::Work : Rule::Other;
    }
    const std::string prefix = site + '@';
    std::set<std::string> keys;
    const auto collect = [&](const auto& table) {
        for (auto it = table.lower_bound(prefix);
             it != table.end() && it->first.starts_with(prefix);
             ++it)
            keys.insert(it->first.substr(prefix.size()));
    };
    collect(target->choices);
    if (!work_first) {
        collect(target->measurements);
        collect(target->peak_measurements);
    }
    for (const auto& key : keys) {
        const auto shape = parse_shape(key);
        if (!shape)
            continue;
        const bool selected = price_profile_shape(*target, site, policy, left, shape->axes);
        predicate.overrides.emplace(shape->axes, selected);
    }
    return predicate;
}

std::string
render_chain_predicate(
    const products::Predicate& decision,
    bool left,
    const rewrites::RewritePolicy& policy,
    rewrites::ChainObjective objective
) {
    using products::Rule;
    // The interval solver takes the earliest split on ties. A work pin
    // therefore differs from an ordinary strict improvement on a tie.
    const std::string work = left ? "not batch or m * n * (k + p) >= k * p * (m + n)"
                                  : "batch and m * n * (k + p) < k * p * (m + n)";
    std::string predicate;
    switch (decision.fallback) {
    case Rule::Original:
        break;
    case Rule::Alternate:
        predicate = "True";
        break;
    case Rule::Improve:
        if (objective == rewrites::ChainObjective::Work) {
            // The final write and the two constant terms cancel. Emit only
            // numeric coefficients from the tape, never user expression text.
            const double coeff = policy.contraction.evaluate(std::array{1., 1., 0.})
                                 - policy.contraction.evaluate(std::array{0., 1., 0.});
            std::ostringstream comparison;
            comparison.imbue(std::locale::classic());
            comparison
                << std::setprecision(17)
                << "batch and m * n * ("
                << coeff
                << " * (k + p) + "
                << policy.write_cost
                << ")"
                << (left ? " > " : " < ")
                << "k * p * ("
                << coeff
                << " * (m + n) + "
                << policy.write_cost
                << ")";
            predicate = comparison.str();
        } else {
            predicate = left ? "batch and m * n * (k + p) > k * p * (m + n)"
                             : "batch and m * n * (k + p) < k * p * (m + n)";
        }
        break;
    case Rule::Work:
        predicate = work;
        break;
    case Rule::Other:
        predicate = "not (" + work + ")";
        break;
    }
    std::array<std::array<std::string, 2>, 2> rows;
    for (const auto& [axes, selected] : decision.overrides) {
        auto& row = rows[axes.size() == 5][selected];
        if (!row.empty())
            row += ", ";
        row += "(";
        for (std::size_t n = 0; n < axes.size(); ++n)
            row += (n ? ", " : "") + std::to_string(axes[n]);
        row += ")";
    }
    // Apply the less-specific key first, then let an explicit batch win.
    // Constant membership tests compile to a single frozen lookup table.
    for (int batched : {0, 1}) {
        const std::string key = batched ? "(batch, m, k, n, p)" : "(m, k, n, p)";
        const auto& [keep, change] = rows[batched];
        if (!keep.empty() && !predicate.empty()) {
            const std::string miss = key + " not in {" + keep + "}";
            predicate = predicate == "True" ? miss : miss + " and (" + predicate + ")";
        }
        if (!change.empty() && predicate != "True") {
            const std::string hit = key + " in {" + change + "}";
            predicate = predicate.empty() ? hit : hit + " or (" + predicate + ")";
        }
    }
    return predicate;
}

std::string
chain_dispatch(std::string_view name, const Target* target, std::string_view site) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const bool hardware =
        target && target->peak_flops > 0 && target->bandwidth > 0 && target->element_bytes;
    const std::string key(site);
    const bool specialized = chain_has_profile(target, key);
    const bool memory = target && target->objective == Objective::Memory;
    const bool constrained = target && target->memory_budget;
    if (hardware)
        out
            << "from functools import lru_cache as "
            << name
            << "_cache\n\n"
            << '@'
            << name
            << "_cache(maxsize=256)\n";
    out
        << "def "
        << name
        << "(m: int, k: int, n: int, p: int, left: bool, batch: int = 1) -> bool:\n"
        << "    wl, wr = batch * m * n * (k + p), batch * k * p * (m + n)\n";
    if (!hardware && !memory && !constrained && !specialized) {
        out << "    return left if wl == wr else wl < wr\n";
        return out.str();
    }
    if (hardware) {
        emit_gemm(out, *target);
        out << R"py(    a, sa = gemm(m, k, n)
    b, sb = gemm(m, n, p)
    c, sc = gemm(k, n, p)
    d, sd = gemm(m, k, p)
    lhs, rhs = a + b, c + d
)py";
    } else {
        out << "    lhs, rhs = wl, wr\n";
    }
    out
        << "    lhs_peak = batch * "
        << target->element_bytes
        << " * m * n"
        << (hardware ? " + max(sa, sb)" : "")
        << "\n"
        << "    rhs_peak = batch * "
        << target->element_bytes
        << " * k * p"
        << (hardware ? " + max(sc, sd)" : "")
        << "\n"
        << "    if lhs_peak == rhs_peak:\n"
        << "        memory_order = left if lhs == rhs else lhs < rhs\n"
        << "    else:\n"
        << "        memory_order = lhs_peak < rhs_peak\n";
    if (emit_requests(out, *target, key, hardware))
        return out.str();
    const bool timed = emit_observations(out, target->measurements, key, "times");
    const bool measured =
        (memory || constrained) && emit_observations(out, target->peak_measurements, key, "peaks");
    if (timed || measured) {
        // A metric for a concrete alternative wins over its generic alias.
        // On ties the interval DP chooses the earliest split (right tree).
        out << "    index = 1 if (wr <= wl if left else wl < wr) else ";
        if (hardware)
            out << "2 if (rhs <= lhs if left else lhs < rhs) else ";
        out << R"py(3
    def resolve(row):
        original, alternate = row[0], row[index]
        if alternate is None:
            alternate = row[4]
        if memory_order == left:
            if original is None:
                original = row[5]
        elif alternate is None:
            alternate = row[5]
        return original, alternate
)py";
    }
    if (memory || constrained) {
        out << "    current, other = (lhs_peak, rhs_peak) if left else (rhs_peak, lhs_peak)\n";
        if (measured)
            out
                << "    ref, alt = resolve(peaks)\n"
                << "    current = current if ref is None else ref\n"
                << "    other = other if alt is None else alt\n";
        if (memory)
            out << "    if current != other:\n";
        else
            out
                << "    if current != other and max(current, other) > "
                << *target->memory_budget
                << ":\n";
        out << "        return (not left) if other < current else left\n";
    }
    if (timed)
        out
            << "    before, after = resolve(times)\n"
            << "    if before is not None and after is not None:\n"
            << "        return (not left) if after + "
            << target->dispatch_us
            << " < before else left\n";
    if (hardware) {
        out << "    before, after = (lhs, rhs) if left else (rhs, lhs)\n";
        if (target->minimum_gain && !memory) {
            if (constrained)
                out << "    if current <= " << *target->memory_budget << ":\n    ";
            out << "    before *= " << 1. - target->minimum_gain << "\n";
        }
        out
            << "    return (not left) if after + "
            << target->dispatch_us
            << " < before else left\n";
    } else {
        if (memory || constrained)
            out
                << "    if wl == wr and lhs_peak != rhs_peak:\n"
                << "        return lhs_peak < rhs_peak\n";
        out << "    return left if wl == wr else wl < wr\n";
    }
    return out.str();
}

} // namespace proofline::transformation::machine
