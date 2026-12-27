#include "gemm_cost.hpp"
#include "spatial_domain.hpp"
#include <proofline/decimal.hpp>
#include <proofline/roofline.hpp>
#include <proofline/schedule.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::schedule {
namespace {
void
require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

Count
multiply(Count x, Count y) {
    if (x != 0 && y > std::numeric_limits<Count>::max() / x) {
        throw std::overflow_error("schedule grid exceeds the range of a 64-bit tile count");
    }
    return x * y;
}

void
validate(const Machine& m) {
    require(
        m.sms > 0 && m.limits.warp_size > 0 && m.limits.max_warps > 0,
        "schedule requires positive SM and warp counts"
    );
    require(
        m.bandwidth > 0 && m.dram_latency > 0 && m.alu_rate > 0 && m.launch >= 0,
        "schedule requires positive hardware rates and nonnegative launch latency"
    );
}

// A wave advances by a fixed number of CTAs. Quotient and remainder
// advance the column and group boundaries without per-wave division.
struct Phase {
    Count period, step, remainder, offset{};

    Phase(Count period, Count width)
        : period(period),
          step(width / period),
          remainder(width % period) {}

    Count
    advance() {
        offset += remainder;
        if (offset < period)
            return step;
        offset -= period;
        return step + 1;
    }
};

// Number of distinct M and N tiles touched by a contiguous grouped-order
// launch interval [begin, end). At most two partial groups and a full middle.
std::pair<Count, Count>
footprint(Count begin, Count end, Count rows, Count cols, Count group) {
    const Count size = group * cols;
    const Count first = begin / size;
    const Count last = (end - 1) / size;
    const Count offset = begin % size;
    const Count finish = (end - 1) % size;
    const Count first_height = std::min(group, rows - first * group);
    if (first == last) {
        return {
            std::min(first_height, end - begin),
            finish / first_height - offset / first_height + 1
        };
    }
    const Count last_height = std::min(group, rows - last * group);
    const Count distinct_rows = std::min(first_height, size - offset)
                                + (last - first - 1) * group
                                + std::min(last_height, finish + 1);
    const Count overlap_gap = offset / first_height - (finish / last_height + 1);
    return {distinct_rows, last - first > 1 ? cols : cols - std::max<Count>(0, overlap_gap)};
}
} // namespace

Reuse
grouped_reuse(
    Count tiles_m,
    Count tiles_n,
    double row_bytes,
    double col_bytes,
    Count sms,
    double l2_bytes,
    const Locality& locality
) {
    require(
        tiles_m > 0 && tiles_n > 0 && sms > 0 && locality.waves > 0,
        "grouped reuse requires a nonempty tile grid and sample domain"
    );
    if (tiles_m == 1 && tiles_n == 1)
        return {1, 0};

    const bool derive = locality.groups.empty();
    if (l2_bytes <= 0) {
        const Count requested =
            derive || std::ranges::contains(locality.groups, locality.fallback_group)
                ? std::max<Count>(1, locality.fallback_group)
                : locality.groups.front();
        return {tiles_m > 1 && tiles_n > 1 ? std::min(requested, tiles_m) : 1, 0};
    }
    const Count tiles = multiply(tiles_m, tiles_n);
    const Count observed = locality.waves >= ceil_div(tiles, sms) ? tiles : locality.waves * sms;
    const Count full = observed / sms, tail = observed % sms;
    const double cap = l2_bytes * locality.capacity_fraction;
    const double bytes = row_bytes + col_bytes;
    const auto saving = [&](Count width, Count rows, Count cols) {
        const double unique = rows * row_bytes + cols * col_bytes;
        return std::max(0., width * bytes - unique) * (unique > cap ? cap / unique : 1.);
    };
    // Preserve binary64 accumulation order, including for explicit-grid replay.
    double naive = 0.;
    for (Count i = 0; i < full; ++i)
        naive += sms * bytes;
    naive = std::max(naive + tail * bytes, 1.);
    const auto reuse = [&](double saved) { return std::min(locality.reuse_cap, saved / naive); };
    const auto score = [&](double saved, Count group) {
        const double bonus =
            tiles > sms ? locality.group_bonus * std::min(group, locality.fallback_group) : 0.;
        return reuse(saved) + bonus;
    };
    Reuse best{};
    double best_score = -1.;
    const auto evaluate = [&](Count group) {
        double saved = 0.;
        const Count span = group * tiles_n;
        const Count regular = std::min(full, (tiles_m / group) * span / sms);
        if (regular) {
            Phase groups(span, sms), columns(group, sms);
            for (Count i = 0; i < regular; ++i) {
                const Count start = groups.offset;
                const Count crossed = groups.advance();
                const Count visited = columns.advance();
                const Count rows = crossed ? std::min(group, span - start)
                                                 + (crossed - 1) * group
                                                 + std::min(group, groups.offset)
                                           : std::min(group, sms);
                const Count cols = std::min(tiles_n, visited + (columns.offset != 0));
                saved += saving(sms, rows, cols);
            }
        }
        // The clipped final group changes the column stride.
        for (Count begin = regular * sms; begin < observed;) {
            const Count end = begin + std::min(sms, observed - begin);
            const auto [rows, cols] = footprint(begin, end, tiles_m, tiles_n, group);
            saved += saving(end - begin, rows, cols);
            begin = end;
        }
        const double next = score(saved, group);
        if (next > best_score || (derive && next == best_score && group < best.group)) {
            best_score = next;
            best = {group, reuse(saved)};
        }
    };
    if (!derive) {
        Count previous = 0;
        for (const Count requested : locality.groups) {
            require(requested > 0, "group size must be positive");
            const Count group = std::min(requested, tiles_m);
            if (group != previous)
                evaluate(group);
            previous = group;
        }
        return best;
    }

    if (tiles <= sms || tiles_m == 1) {
        evaluate(1);
        return best;
    }

    // A group of height h contributes at most h rows per column. Inside
    // regular groups, w consecutive tiles visit >= min(h,w) distinct rows
    // and >= min(N,ceil(w/h)) columns. A short last group can cut the row
    // count. Bound its savings by the cheapest rectangle containing w tiles.
    struct Rectangle {
        Count rows;
        double saved;
    };

    const auto rectangle = [&](Count width) {
        Rectangle largest{1, 0.};
        for (Count r = ceil_div(width, tiles_n); r <= tiles_m;) {
            const Count c = ceil_div(width, r);
            const double value = saving(width, r, c);
            if (value > largest.saved)
                largest = {r, value};
            if (c == 1)
                break;
            r = (width - 1) / (c - 1) + 1; // first row count needing fewer columns
        }
        return largest;
    };
    // A perfectly packed wave is an optimistic bound. Its height is a
    // useful first probe; only real traversals can become the incumbent.
    const auto [seed, full_limit] = rectangle(sms);
    const double tail_limit = tail ? rectangle(tail).saved : 0.;
    evaluate(seed);
    const auto ceiling = [&](Count lo, Count hi) {
        const Count height = std::min(lo, sms);
        // Every h in [lo,hi] covers at least floor(M/hi)*lo full-height
        // rows. A final group shorter than height has at most height-1 rows.
        const Count regular = std::max(tiles_m - height + 1, (tiles_m / hi) * lo) * tiles_n;
        const auto bound = [&](Count width) {
            const Count rows = std::max(ceil_div(width, tiles_n), std::min(width, height));
            return saving(width, rows, std::min(tiles_n, ceil_div(width, hi)));
        };
        const Count prefix = std::min(full, regular / sms);
        const double normal = std::min(full_limit, bound(sms));
        double saved = 0.;
        for (Count i = 0; i < prefix; ++i)
            saved += normal;
        for (Count i = prefix; i < full; ++i)
            saved += full_limit;
        if (tail)
            saved += observed > regular ? tail_limit : std::min(tail_limit, bound(tail));
        return score(saved, hi);
    };
    // Every height >= observed has the same sampled footprint. The bonus
    // can still increase up to fallback_group. Keep the first height on ties.
    Count upper = std::min(tiles_m, std::max(observed, locality.fallback_group));
    // Height sms gives one column and sms rows per complete wave. Taller
    // groups cannot reuse rows unless the final short group is seen.
    if (tiles_m >= sms
        && locality.fallback_group <= sms
        && (tiles_m - sms + 1) * tiles_n >= observed)
        upper = sms;
    const auto search = [&](auto&& self, Count lo, Count hi) -> void {
        const double limit = ceiling(lo, hi);
        if (limit < best_score || (limit == best_score && lo >= best.group))
            return;
        if (lo == hi) {
            if (lo != seed)
                evaluate(lo);
            return;
        }
        const Count mid = lo + (hi - lo) / 2;
        self(self, lo, mid);
        self(self, mid + 1, hi);
    };
    search(search, 1, upper);
    return best;
}

Partitions
partition(Count tiles, Count iterations, Count workers) {
    require(tiles > 0 && iterations > 0 && workers > 0, "Stream-K counts must be positive");
    const Count work = multiply(tiles, iterations);
    workers = std::min(work, workers);
    const Count chunk = work / workers;
    const Count extra = work % workers;
    const double balance =
        static_cast<double>(work) / (static_cast<double>(workers) * ceil_div(work, workers));
    // Each CTA boundary strictly inside an output tile creates one FP32
    // partial. Count runs on the same tile instead of materializing per-tile state.
    Count partials = 0, max_partials = 0, last = -1, run = 0;
    Count boundary = 0;
    for (Count worker = 1; worker < workers; ++worker) {
        boundary += chunk + (worker <= extra);
        if (boundary % iterations) {
            const Count tile = boundary / iterations;
            ++partials;
            run = tile == last ? run + 1 : 1;
            last = tile;
            max_partials = std::max(max_partials, run);
        }
    }
    return {partials, balance, max_partials};
}

namespace gemm {
Grid
grid(const Problem& p, const Machine& machine, const Domain& domain, const Block& block) {
    const Count m = ceil_div(p.m, block.m), n = ceil_div(p.n, block.n);
    const double tail =
        (double(p.m) / (double(m) * block.m)) * (double(p.n) / (double(n) * block.n));
    const auto reuse = grouped_reuse(
        m,
        n,
        block.m * (p.k * p.bytes.left),
        block.n * (p.k * p.bytes.right),
        machine.sms,
        p.l2_bytes,
        domain.locality
    );
    const double a = double(p.batch) * p.m * p.k * p.bytes.left;
    const double b = double(p.batch) * p.k * p.n * p.bytes.right;
    const double reads = n * a + m * b;
    return {
        multiply(multiply(m, n), p.batch),
        tail,
        reuse,
        reads,
        std::max(a + b, reads * (1 - reuse.ratio))
    };
}

Count
register_demand(const Tile& t, const Machine& machine, const Domain& d, const Problem& p) {
    const bool specialized = t.strategy.kind == Kind::specialized;
    const RegisterCosts& costs = d.registers;
    if (p.has_tmem) {
        return specialized ? costs.specialized_tmem : costs.tmem;
    }
    const Count consumers =
        specialized ? std::max(costs.producer_warps, t.strategy.warps - costs.producer_warps)
                    : t.strategy.warps;
    const double threads = double(consumers) * machine.limits.warp_size;
    const double accumulator = std::ceil((double(t.m) * t.n) / threads);
    const double fragment =
        std::ceil(p.panel(t.m, t.n) * std::min(t.k, costs.fragment_k) / (threads * sizeof(float)));
    const double demand = accumulator + fragment + (specialized ? costs.specialized : costs.base);
    if (!(demand > 0 && demand < double(std::numeric_limits<Count>::max()))) {
        throw std::overflow_error("register estimate exceeds the representable range");
    }
    return static_cast<Count>(demand);
}

void
reject(
    Search& out,
    const Domain& d,
    const Tile& t,
    Count regs,
    double smem,
    std::string_view bucket
) {
    ++out.histogram[bucket];
    if (out.rejected.size() < d.reject_limit
        && std::none_of(out.rejected.begin(), out.rejected.end(), [&](const Rejection& r) {
               return r.bucket == bucket
                      && r.tile.m == t.m
                      && r.tile.n == t.n
                      && r.tile.k == t.k
                      && r.tile.strategy.kind == t.strategy.kind
                      && r.tile.strategy.split == t.strategy.split;
           })) {
        out.rejected.push_back({t, regs, smem, bucket});
    }
}

// One accounting model for all strategies. Split-K writes the complete
// workspace before reduction; Stream-K only stages disjoint boundary fixups.
struct Work {
    Count ctas;
    Count waves;
    double wave;
    double workspace;
    double main_dram;
    double main_l2;
    double reduce_flops;
    double reduce_dram;
    double reduce_l2;
};

Work
stage_work(
    const Problem& p,
    const Machine& machine,
    const Domain& d,
    const Grid& g,
    const Tile& t,
    Count iterations,
    const Partitions& parts,
    WaveModel model
) {
    const bool stream = t.strategy.kind == Kind::stream;
    const bool split = t.strategy.kind == Kind::split;
    const Count sk = t.strategy.split;
    const Count ctas =
        stream ? std::min(machine.sms, multiply(g.ctas, iterations)) : multiply(g.ctas, sk);
    const Count waves = ceil_div(ctas, machine.sms);
    const Count steps = ceil_div(iterations, sk);
    const double balance = stream ? parts.balance : double(iterations) / (double(sk) * steps);
    const double wave =
        split && model == WaveModel::Balanced
            ? (double(g.ctas) * iterations) / (split_cost(waves, steps) * machine.sms)
            : (double(ctas) / (double(waves) * machine.sms)) * balance;
    const double outputs = double(p.batch) * p.m * p.n;
    const double c = outputs * p.bytes.output;
    const double partials =
        stream ? double(parts.partials) * t.m * t.n : (split ? sk * outputs : 0.0);
    const double workspace = partials * sizeof(float);
    const double spill = workspace > d.workspace_fraction * p.l2_bytes ? workspace : 0.0;
    if (split) {
        return {
            ctas,
            waves,
            wave,
            workspace,
            g.dram + spill,
            g.reads + workspace,
            (sk - 1) * outputs,
            spill + c,
            workspace + c
        };
    }
    return {
        ctas,
        waves,
        wave,
        workspace,
        g.dram + c,
        g.reads + c,
        partials,
        2 * spill,
        2 * workspace
    };
}

std::optional<Candidate>
score(
    Search& out,
    const Problem& p,
    const Problem& allocation,
    const Machine& m,
    const Domain& d,
    const Block& b,
    const InnerTile& inner,
    const Strategy& s,
    const Grid& g,
    Count iterations,
    const Partitions& parts
) {
    ++out.attempted;
    const Tile tile{b.m, b.n, inner.k, s};
    const double tmem = p.has_tmem ? double(b.m) * b.n * sizeof(float) : 0;
    if (tmem > p.tmem_per_sm) {
        reject(out, d, tile, 0, 0, "tmem_limit");
        return std::nullopt;
    }
    const Count regs = register_demand(tile, m, d, allocation);
    const Count threads = multiply(s.warps, m.limits.warp_size);
    const double smem = allocation.panel(b.m, b.n) * (double(inner.k) + inner.padding) * s.stages
                        + double(s.stages) * d.barrier_bytes;
    const auto occ = occupancy::evaluate(m.limits, {regs, threads, smem});
    auto limiter = occupancy::primary_limiter(m.limits, occ);
    if (occ.infeasible || occ.quantized_regs > d.max_registers) {
        reject(out, d, tile, regs, smem, occ.infeasible ? limiter : "max_regs_cap");
        return std::nullopt;
    }
    const auto allocation_state = launch(p, m, d, b, inner, s, g, iterations, occ, smem, tmem);
    const Candidate candidate =
        price(p, m, d, g, tile, iterations, parts, allocation_state, WaveModel::Archived);
    // Explicit, archived experiments deliberately visit all requested
    // strategies. Report an over-budget trial even if its CTA fits.
    if (candidate.workspace > d.workspace_limit_bytes) {
        reject(out, d, tile, regs, smem, "workspace_cap_exceeded");
        return std::nullopt;
    }
    return candidate;
}

Launch
launch(
    const Problem& p,
    const Machine& m,
    const Domain& d,
    const Block& b,
    const InnerTile& inner,
    const Strategy& s,
    const Grid& g,
    Count iterations,
    const occupancy::Result& occ,
    double smem,
    double tmem
) {
    auto limiter = occupancy::primary_limiter(m.limits, occ);
    Count resident = m.limits.supported ? occ.resident_ctas : 1;
    if (tmem > 0 && p.tmem_per_sm / tmem < resident) {
        resident = static_cast<Count>(p.tmem_per_sm / tmem);
        limiter = "tmem";
    }
    const double occ_pct = std::min(100.0, 100.0 * resident * s.warps / m.limits.max_warps);
    const double inflight =
        resident * p.panel(b.m, b.n) * inner.k * std::max<Count>(1, s.stages - 1);
    const auto hiding = occupancy::inflight(inflight, m.bandwidth, m.dram_latency, m.sms);
    const double ratio = decimal::round_scaled(std::min(1.0, hiding.ratio), 1000.0);
    const double bandwidth = m.bandwidth * std::max(d.bandwidth_floor, ratio);
    const double loop = iterations == 1 ? 1.0 : inner.loop_efficiency;
    const double pipe = iterations == 1 ? s.single_iteration_efficiency : s.pipeline_efficiency;
    const double k_tail = double(p.k) / (double(iterations) * inner.k);
    const double flops = 2.0 * p.batch * p.m * p.n * p.k;
    const double rate = p.mma_rate * b.issue_efficiency * loop * pipe;
    return {
        occ.quantized_regs,
        resident,
        occ.next_reg_cliff,
        smem,
        tmem,
        occ_pct,
        limiter,
        ratio,
        hiding.sufficient,
        bandwidth,
        flops / rate,
        g.tail * k_tail
    };
}

Candidate
price(
    const Problem& p,
    const Machine& m,
    const Domain& d,
    const Grid& g,
    const Tile& tile,
    Count iterations,
    const Partitions& parts,
    const Launch& l,
    WaveModel model
) {
    const double bandwidth = l.bandwidth;
    const Work work = stage_work(p, m, d, g, tile, iterations, parts, model);
    const double compute = l.compute / (work.wave * l.tail);
    const double dram = std::max(work.main_dram / bandwidth, l.sequential_loads);
    const double l2 = work.main_l2 / p.l2_rate;
    const bool split = tile.strategy.kind == Kind::split;
    const double reduction = std::max(
        {work.reduce_flops / m.alu_rate,
         work.reduce_dram / (split ? m.bandwidth : bandwidth),
         work.reduce_l2 / p.l2_rate,
         split ? m.launch : 0.0}
    );
    const double total = std::max({compute, dram, l2, m.launch}) + reduction;
    const std::array times{compute, dram, l2, reduction, m.launch};
    const Binding binding =
        static_cast<Binding>(std::max_element(times.begin(), times.end()) - times.begin());
    return Candidate{
        tile,
        g.reuse.group,
        work.ctas,
        work.waves,
        l.registers,
        l.resident,
        l.next_cliff,
        l.smem,
        l.tmem,
        l.occupancy,
        l.limiter,
        decimal::round_scaled(work.wave, 10000.0),
        l.ratio,
        l.sufficient,
        g.reuse.ratio,
        work.workspace,
        work.main_dram + work.reduce_dram,
        reduction * 1e6,
        total * 1e6,
        binding
    };
}

double
cost(const Candidate& row, Metric metric) {
    switch (metric) {
    case Metric::latency:
        return row.latency_us;
    case Metric::workspace:
        return row.workspace;
    case Metric::occupancy:
        return -row.occupancy;
    case Metric::wave:
        return -row.wave_efficiency;
    }
    throw std::invalid_argument("unrecognized schedule objective");
}

bool
better(const Candidate& a, const Candidate& b, const std::vector<Metric>& ranking) {
    for (Metric m : ranking) {
        const double left = cost(a, m), right = cost(b, m);
        if (left != right) {
            return left < right;
        }
    }
    return false;
}

// A displayed signature fixes (BM, BN, mode, split), so reducing its K,
// launch and pipeline axes eagerly leaves every possible top-k unchanged.
// Tie order uses the original winning row, not the first row in its group.
void
shortlist(
    Search& out,
    std::vector<Winner>& winners,
    std::size_t k,
    const std::vector<Metric>& ranking
) {
    std::sort(winners.begin(), winners.end(), [&](const Winner& a, const Winner& b) {
        if (better(a.row, b.row, ranking))
            return true;
        if (better(b.row, a.row, ranking))
            return false;
        return a.index < b.index;
    });
    std::array<bool, 4> represented{};
    std::array<const Candidate*, 3> alternatives{};
    std::set<std::tuple<Kind, Count, Count, Count>> selected;
    for (const auto& winner : winners) {
        const Candidate& row = winner.row;
        const Kind kind = row.tile.strategy.kind;
        const auto i = static_cast<std::size_t>(kind);
        if (out.candidates.size() < k
            && selected.emplace(kind, row.tile.m, row.tile.n, row.tile.strategy.split).second) {
            out.candidates.push_back(row);
            represented[i] = true;
        } else if (kind != Kind::specialized && !represented[i]) {
            alternatives[i] = &row;
            represented[i] = true;
        }
    }
    out.selected = out.candidates.size();
    for (const Candidate* candidate : alternatives) {
        if (candidate)
            out.candidates.push_back(*candidate);
    }
}
} // namespace gemm

Reference
reference(const Gemm& p, const Machine& m, Count bm, Count bn) {
    return gemm::reference(gemm::Problem(p), m, bm, bn);
}

Reference
gemm::reference(const Problem& p, const Machine& m, Count bm, Count bn) {
    validate(m);
    for (double width : {p.bytes.left, p.bytes.right, p.bytes.output})
        require(width > 0. && std::isfinite(width), "GEMM requires finite positive operand widths");
    require(
        p.m > 0
            && p.n > 0
            && p.k > 0
            && p.batch > 0
            && p.element_bytes > 0
            && p.mma_rate > 0
            && bm > 0
            && bn > 0,
        "invalid reference tile or GEMM shape"
    );
    const Count rows = ceil_div(p.m, bm), cols = ceil_div(p.n, bn);
    const Count ctas = multiply(multiply(p.batch, rows), cols);
    const double wave = double(ctas) / (double(ceil_div(ctas, m.sms)) * m.sms);
    const double x = double(p.m) / (double(rows) * bm), y = double(p.n) / (double(cols) * bn);
    const double work = 2.0 * p.batch * p.m * p.n * p.k;
    const double bytes = p.batch * (p.panel(p.m, p.n) * p.k + double(p.m) * p.n * p.bytes.output);
    const auto bound = roofline::evaluate(work, bytes, 1, p.mma_rate, m.bandwidth, m.launch);
    const double time = std::max({bound.compute / (wave * x * y), bound.memory, bound.serial});
    const double epilogue = 2.0 * p.batch * p.m * p.n * p.bytes.output;
    return {ctas, wave, x, y, time * 1e6, epilogue, (epilogue / m.bandwidth + m.launch) * 1e6};
}

Search
search(const Gemm& p, const Machine& machine, const Domain& d, std::size_t top_k) {
    return search_with_warp_limit(p, machine, d, top_k, nullptr, p.element_bytes);
}

Search
search_with_warp_limit(
    const Gemm& p,
    const Machine& machine,
    const Domain& d,
    std::size_t top_k,
    WarpLimit limit,
    double operand_bytes
) {
    return gemm::search(
        gemm::Problem(p),
        machine,
        d,
        top_k,
        limit,
        {operand_bytes, operand_bytes, operand_bytes}
    );
}

Search
gemm::search(
    const Problem& p,
    const Machine& machine,
    const Domain& d,
    std::size_t top_k,
    WarpLimit limit,
    GemmWidths widths
) {
    validate(machine);
    const Problem allocation(p, widths);
    require(
        p.m > 0
            && p.n > 0
            && p.k > 0
            && p.batch > 0
            && p.element_bytes > 0
            && widths.left > 0
            && widths.right > 0
            && p.mma_rate > 0
            && p.l2_rate > 0,
        "GEMM requires positive dimensions, byte width and rates"
    );
    require(
        d.registers.producer_warps > 0 && d.registers.fragment_k > 0 && d.bandwidth_floor > 0,
        "invalid register or bandwidth model"
    );
    Search result;
    std::map<std::pair<Kind, Count>, std::size_t> signatures;
    std::vector<std::size_t> slots;
    for (const Strategy& s : d.strategies) {
        require(
            s.warps > 0
                && s.stages > 0
                && s.split > 0
                && s.pipeline_efficiency > 0
                && s.single_iteration_efficiency > 0
                && s.kind >= Kind::data
                && s.kind <= Kind::specialized,
            "invalid schedule strategy"
        );
        slots.push_back(
            signatures.emplace(std::pair{s.kind, s.split}, signatures.size()).first->second
        );
    }
    std::vector<Winner> winners;
    std::vector<std::optional<Winner>> local(signatures.size());
    if (top_k) {
        winners.reserve(d.blocks.size() * signatures.size());
    } else {
        result.candidates.reserve(d.blocks.size() * d.inner.size() * d.strategies.size());
    }
    std::vector<Strategy> launch_strategies;
    for (const Block& b : d.blocks) {
        require(b.m > 0 && b.n > 0 && b.issue_efficiency > 0, "invalid tile or issue efficiency");
        const Grid g = grid(p, machine, d, b);
        if (limit) {
            // Fragment ownership depends only on the output tile. Resolve it
            // once, outside the K-panel and occupancy loops.
            const Count max_warps = limit(b.m, b.n);
            require(max_warps > 0, "warp limit must be positive");
            launch_strategies = d.strategies;
            for (auto& strategy : launch_strategies)
                strategy.warps = std::min(strategy.warps, max_warps);
        }
        const auto& strategies = limit ? launch_strategies : d.strategies;
        for (const InnerTile& inner : d.inner) {
            require(
                inner.k > 0 && inner.padding >= 0 && inner.loop_efficiency > 0,
                "invalid K tile"
            );
            const Count iterations = ceil_div(p.k, inner.k);
            Partitions parts{};
            for (std::size_t i = 0; i < strategies.size(); ++i) {
                const Strategy& s = strategies[i];
                if (s.kind == Kind::specialized && !b.specialize) {
                    continue;
                }
                if (s.kind == Kind::split
                    && (iterations < s.split
                        || (!d.exhaustive && ceil_div(g.ctas, machine.sms) > d.max_split_waves))) {
                    continue;
                }
                if (s.kind == Kind::stream) {
                    if (iterations < 2 || (!d.exhaustive && g.ctas % machine.sms == 0)) {
                        continue;
                    }
                    if (parts.balance == 0) {
                        parts = partition(g.ctas, iterations, machine.sms);
                    }
                }
                const auto row =
                    score(result, p, allocation, machine, d, b, inner, s, g, iterations, parts);
                if (!row)
                    continue;
                ++result.feasible;
                if (!top_k) {
                    result.candidates.push_back(*row);
                    continue;
                }
                std::optional<Winner>& best = local[slots[i]];
                if (!best || better(*row, best->row, d.ranking))
                    best = Winner{*row, result.feasible};
            }
        }
        for (auto& best : local) {
            if (best) {
                winners.push_back(*best);
                best.reset();
            }
        }
    }
    result.selected = result.feasible;
    if (top_k) {
        shortlist(result, winners, top_k, d.ranking);
    }
    return result;
}

namespace {
using Plane = std::array<Count, 2>;
using spatial_detail::fitting;

// Score one legal launch class at a time. The three-dimensional skyline,
// not the full (plane, channel, warp) product, is the live search state.
class SpatialSweep {
    const Spatial& p;
    const Machine& m;
    const SpatialDomain& domain;
    spatial_detail::WarpDomain warps;
    const spatial_detail::Counts channels;
    const double inflight_bytes;
    bool preferred{};
    bool keep_all_ties{};

    void
    reject(SpatialTile tile) {
        if (result.frontier.rejected.size() < p.reject_limit)
            result.frontier.rejected.push_back(tile);
    }

    void
    offer(const SpatialPoint& point, double halo) {
        std::vector<SpatialPoint>& points = result.frontier.points;
        std::size_t ties = 0;
        for (const SpatialPoint& old : points) {
            if (old.latency_us > point.latency_us)
                break;
            const double other = result.extents[old.tile.extent].halo;
            if (other > halo || old.occupancy < point.occupancy)
                continue;
            if (old.latency_us < point.latency_us
                || other < halo
                || old.occupancy > point.occupancy)
                return;
            // Each displayed alternative describes a distinct tile. All
            // exact ties share any future dominator, so the first requested
            // distinct representatives suffice even for launch-bound grids.
            if (!keep_all_ties
                && ((old.tile.extent == point.tile.extent
                     && old.tile.channels == point.tile.channels)
                    || ++ties > domain.alternatives))
                return;
        }
        std::erase_if(points, [&](const SpatialPoint& old) {
            const double other = result.extents[old.tile.extent].halo;
            return point.latency_us <= old.latency_us
                   && halo <= other
                   && point.occupancy >= old.occupancy
                   && (point.latency_us < old.latency_us
                       || halo < other
                       || point.occupancy > old.occupancy);
        });
        const auto rank = [&](const SpatialPoint& row) {
            return std::array{row.latency_us, result.extents[row.tile.extent].halo, -row.occupancy};
        };
        points.insert(
            std::upper_bound(
                points.begin(),
                points.end(),
                point,
                [&](const auto& a, const auto& b) { return rank(a) < rank(b); }
            ),
            point
        );
    }

public:
    SpatialReport result;
    const Count minimum_channels;

    SpatialSweep(
        const Spatial& problem,
        const Machine& machine,
        const SpatialDomain& query,
        bool explicit_rows = false
    )
        : p(problem),
          m(machine),
          domain(query),
          warps(m.limits, p, domain),
          channels(spatial_detail::axis(domain.channels, p.channels)),
          inflight_bytes(occupancy::inflight(0, m.bandwidth, m.dram_latency, m.sms).required),
          keep_all_ties(explicit_rows),
          minimum_channels(
              channels.empty() ? 1 : *std::min_element(channels.begin(), channels.end())
          ) {
        validate(m);
        require(
            p.h > 0
                && p.w > 0
                && p.channels > 0
                && p.batch > 0
                && p.buffers >= 0
                && p.element_bytes > 0
                && std::isfinite(p.element_bytes)
                && p.bandwidth_floor > 0
                && p.occupancy_floor > 0
                && p.occupancy_floor <= 1
                && p.saturation_pct > 0,
            "invalid spatial problem or model"
        );
        result.coverage = {
            .shared_bytes = warps.capacity.shared_bytes,
            .warp_limit = warps.capacity.warps,
            .derive_tiles = !explicit_rows && query.tiles.empty(),
            .derive_channels = channels.empty(),
            .derive_warps = domain.warps.empty(),
            .binary_warps = domain.binary_warps
        };
    }

    // Return whether the smallest queried channel width fits. Only native,
    // monotone halo propagation can use this to bound the next row.
    bool
    visit(const Extent& e, std::size_t i) {
        require(
            e.h > 0
                && e.w > 0
                && e.required_h > 0
                && e.required_w > 0
                && std::isfinite(e.halo)
                && std::isfinite(e.work),
            "invalid spatial extent"
        );
        SpatialCoverage& counts = result.coverage;
        ++counts.planes;
        const double plane = double(e.required_h) * e.required_w * p.element_bytes;
        const double storage = plane * p.buffers;
        const Count max_c = fitting(p.channels, storage, counts.shared_bytes);
        if (max_c < minimum_channels) {
            reject({i, minimum_channels, 0, storage * minimum_channels});
            return false;
        }
        const spatial_detail::Launches& profile = warps.at(e.registers);
        for (Count nw : profile.excluded) {
            if (result.frontier.rejected.size() >= p.reject_limit)
                break;
            reject({i, minimum_channels, nw, storage * minimum_channels});
        }
        if (!profile.count)
            return true;
        counts.max_warps = std::max(counts.max_warps, profile.max_warps);
        ++counts.fitting_planes;
        const Count grid = multiply(multiply(p.batch, ceil_div(p.h, e.h)), ceil_div(p.w, e.w));
        const double traffic =
            double(p.batch) * p.h * p.w * p.channels * p.element_bytes * (e.halo + 1);
        const bool halo_fits = decimal::round_scaled(std::max(0., e.halo - 1.) * 100., 10.)
                               <= domain.preferred_overhead_pct;
        const auto score = [&](Count ct) {
            const double smem = storage * ct;
            if (ct > max_c) {
                reject({i, ct, 0, smem});
                return;
            }
            counts.max_channels = std::max(counts.max_channels, ct);
            counts.feasible += profile.count;
            if (domain.preferred_shared_bytes > 0) {
                const bool fits = halo_fits && smem <= domain.preferred_shared_bytes;
                if (preferred && !fits)
                    return;
                if (fits && !preferred) {
                    preferred = true;
                    result.frontier.points.clear();
                }
            }
            const Count ctas = multiply(grid, ceil_div(p.channels, ct));
            const double wave = double(ctas) / (double(ceil_div(ctas, m.sms)) * m.sms);
            for (const spatial_detail::Launch& launch : warps.active(profile, smem)) {
                ++counts.scored;
                const Count resident = std::max<Count>(1, launch.resident);
                const double ratio = decimal::round_scaled(
                    std::min(1.0, plane * ct * resident / inflight_bytes),
                    1000
                );
                const double occupancy =
                    std::clamp(launch.occupancy / p.saturation_pct, p.occupancy_floor, 1.0);
                const auto bound = roofline::evaluate(
                    e.work,
                    traffic,
                    1,
                    m.alu_rate * occupancy,
                    m.bandwidth * std::max(ratio, p.bandwidth_floor),
                    m.launch
                );
                const double score = std::max({bound.compute / wave, bound.memory, bound.serial});
                offer(
                    {{i, ct, launch.warps, smem},
                     launch.quantized,
                     launch.resident,
                     ctas,
                     launch.occupancy,
                     wave,
                     ratio,
                     score * 1e6},
                    e.halo
                );
            }
        };
        if (channels.empty()) {
            for (Count ct = max_c; ct > 0; --ct)
                score(ct);
        } else {
            for (Count ct : channels)
                score(ct);
        }
        return true;
    }
};
} // namespace

SpatialReport
solve_spatial(
    const Spatial& p,
    const Machine& m,
    const SpatialDomain& domain,
    const std::function<Extent(Count, Count)>& measure,
    const std::function<void()>& retain
) {
    SpatialSweep sweep(p, m, domain);
    SpatialReport& out = sweep.result;
    const auto visit = [&](Count h, Count w) {
        const std::size_t i = out.extents.size();
        const Extent& e = out.extents.emplace_back(measure(h, w));
        require(
            e.h == h && e.w == w && e.required_h >= h && e.required_w >= w,
            "spatial storage must cover the output plane"
        );
        const bool fits = sweep.visit(e, i);
        if (retain && !out.frontier.points.empty() && out.frontier.points.front().tile.extent == i)
            retain();
        return fits;
    };
    if (!domain.tiles.empty()) {
        std::set<Plane> seen;
        for (const Plane& tile : domain.tiles) {
            require(tile[0] > 0 && tile[1] > 0, "tile extents must be positive");
            const Plane clipped{std::min(p.h, tile[0]), std::min(p.w, tile[1])};
            if (seen.insert(clipped).second)
                visit(clipped[0], clipped[1]);
        }
    } else {
        // Even a zero-halo output occupies h*w cells. A graph callback
        // supplies the true footprint; never infer monotonicity for opaque
        // Python operators. The native DAG is monotone in both dimensions.
        const double cell = p.element_bytes * p.buffers * sweep.minimum_channels;
        const Count budget = out.coverage.shared_bytes;
        const Count max_h = fitting(p.h, cell, budget);
        if (!max_h)
            visit(1, 1); // record the smallest impossible request
        Count width = p.w;
        for (Count h = 1; h <= max_h && width; ++h) {
            width = fitting(width, h * cell, budget);
            for (Count w = 1; w <= width; ++w) {
                if (!visit(h, w) && domain.monotone_halo) {
                    width = w - 1;
                    break;
                }
            }
        }
    }
    return std::move(sweep.result);
}

Frontier
spatial(
    const Spatial& p,
    const Machine& m,
    std::span<const Extent> extents,
    std::span<const Count> channels,
    std::span<const Count> warps
) {
    const SpatialDomain domain{{}, channels, warps, 0};
    SpatialSweep sweep(p, m, domain, true);
    std::set<Plane> seen;
    sweep.result.extents.assign(extents.begin(), extents.end());
    for (std::size_t i = 0; i < extents.size(); ++i) {
        const Extent& e = extents[i];
        if (seen.insert({e.h, e.w}).second)
            sweep.visit(e, i);
    }
    return std::move(sweep.result.frontier);
}
} // namespace proofline::schedule
