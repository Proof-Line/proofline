#include <proofline/evidence/ptx_program.hpp>

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace proofline::ptx {

SiteProgram::SiteProgram(Adjacency successors, Blocks offsets)
    : edges_(std::move(successors)),
      offsets_(std::move(offsets)),
      flow_(analyze_cfg(edges_)) {
    if (offsets_.size() != edges_.size()
        || offsets_.front() != 0
        || !std::is_sorted(offsets_.begin(), offsets_.end()))
        throw std::invalid_argument("expected ordered site offsets for every block including EXIT");
}

Block
SiteProgram::block(std::size_t site) const {
    if (site >= size())
        throw std::out_of_range("instruction outside PTX program");
    return std::upper_bound(offsets_.begin(), offsets_.end(), site) - offsets_.begin() - 1;
}

namespace {
// A two-bit set of possible values when the wait succeeds. Union makes
// conflicting paths (including odd inversion cycles and overwrites from
// unrelated predicates) permanently ambiguous.
constexpr unsigned positive = 1u;
constexpr unsigned negative = 2u;
constexpr unsigned unknown = positive | negative;

unsigned
invert_bits(unsigned values) noexcept {
    return ((values & positive) << 1) | ((values & negative) >> 1);
}

bool
is_wait_spin(const SiteProgram& program, const Loop& loop, std::span<const PollSite> code) {
    bool has_wait = false;
    std::unordered_map<std::string_view, std::size_t> reg_index;
    const auto intern_reg = [&](std::string_view name) {
        if (!name.empty())
            reg_index.try_emplace(name, reg_index.size());
    };
    for (const Block block : loop.blocks) {
        for (const std::size_t site : program.sites(block)) {
            const PollSite& ins = code[site];
            if (ins.kind == PollKind::Excluded)
                return false;
            if (ins.kind == PollKind::Wait)
                has_wait = true;
            intern_reg(ins.destination);
            intern_reg(ins.predicate);
        }
    }
    if (!has_wait || reg_index.empty())
        return false;

    const std::size_t n_regs = reg_index.size();
    const std::unordered_set<Block> body(loop.blocks.begin(), loop.blocks.end());
    std::unordered_map<Block, std::vector<unsigned>> in_state;
    std::deque<Block> worklist;
    std::unordered_set<Block> queued;

    // Outside-loop entries at every loop header leave all predicates unknown
    // (unrelated to this iteration's wait).
    for (const Block header : loop.headers) {
        in_state[header] = std::vector<unsigned>(n_regs, unknown);
        if (queued.insert(header).second)
            worklist.push_back(header);
    }
    if (worklist.empty() && !loop.blocks.empty()) {
        in_state[loop.blocks.front()] = std::vector<unsigned>(n_regs, unknown);
        worklist.push_back(loop.blocks.front());
        queued.insert(loop.blocks.front());
    }

    const auto transfer = [&](Block block, std::vector<unsigned> state) {
        for (const std::size_t site : program.sites(block)) {
            const PollSite& ins = code[site];
            switch (ins.kind) {
            case PollKind::Wait:
                if (!ins.destination.empty())
                    state[reg_index.at(ins.destination)] = positive;
                break;
            case PollKind::Copy:
                if (!ins.destination.empty()) {
                    const unsigned src =
                        ins.predicate.empty() ? unknown : state[reg_index.at(ins.predicate)];
                    state[reg_index.at(ins.destination)] = ins.negated ? invert_bits(src) : src;
                }
                break;
            case PollKind::Other:
                if (!ins.destination.empty())
                    state[reg_index.at(ins.destination)] = unknown;
                break;
            default:
                break;
            }
        }
        return state;
    };

    while (!worklist.empty()) {
        const Block block = worklist.front();
        worklist.pop_front();
        queued.erase(block);
        const std::vector<unsigned> out = transfer(block, in_state.at(block));
        for (const Block succ : program.successors(block)) {
            if (!body.contains(succ))
                continue;
            auto [it, inserted] = in_state.try_emplace(succ, out);
            bool changed = inserted;
            if (!inserted) {
                for (std::size_t k = 0; k < n_regs; ++k) {
                    const unsigned joined = it->second[k] | out[k];
                    if (joined != it->second[k]) {
                        it->second[k] = joined;
                        changed = true;
                    }
                }
            }
            if (changed && queued.insert(succ).second)
                worklist.push_back(succ);
        }
    }

    for (const Block block : loop.blocks) {
        const auto sites = program.sites(block);
        if (sites.empty())
            continue;
        const auto state_it = in_state.find(block);
        if (state_it == in_state.end())
            continue;
        const PollSite& branch = code[sites.back()];
        if (branch.kind != PollKind::Branch || branch.predicate.empty())
            continue;
        const auto reg_it = reg_index.find(branch.predicate);
        if (reg_it == reg_index.end())
            continue;
        const std::vector<unsigned> out = transfer(block, state_it->second);
        const unsigned values = out[reg_it->second];
        if (values != positive && values != negative)
            continue;
        const bool exits_on_ready = (values == positive) != branch.negated;
        if (!exits_on_ready && std::ranges::find(loop.latches, block) != loop.latches.end())
            return true;
        // The inverse spelling branches out when ready, falling through to
        // a separate unconditional back edge.
        if (exits_on_ready
            && branch.target
            && !body.contains(*branch.target)
            && std::ranges::any_of(program.successors(block), [&](Block successor) {
                   return body.contains(successor);
               }))
            return true;
    }
    return false;
}
} // namespace

std::vector<bool>
SiteProgram::wait_spins(std::span<const PollSite> code) const {
    if (code.size() != size())
        throw std::invalid_argument("expected one polling role per PTX instruction");
    std::vector<bool> flags;
    flags.reserve(flow_.loops.size());
    for (const Loop& loop : flow_.loops)
        flags.push_back(is_wait_spin(*this, loop, code));
    return flags;
}

} // namespace proofline::ptx
