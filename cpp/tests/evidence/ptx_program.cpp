#include <proofline/evidence/ptx_program.hpp>

#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::ptx;
    const SiteProgram program({{1, 2}, {2}, {1, 4}, {4}, {}}, {0, 3, 5, 6, 8});
    assert(program.block(4) == 1 && program.block(7) == 3);
    assert(program.flow().dominates(0, 2) && !program.reachable(3));
    const auto solve = [&](std::size_t budget) {
        return forward_flow(
            program,
            0u,
            budget,
            [](Block block, unsigned state) { return state | (1u << block); },
            [](Block from, Block to, unsigned state) {
                return from == 0 && to == 2 ? state | 16u : state;
            },
            [](unsigned& current, unsigned candidate) {
                unsigned previous = current;
                current |= candidate;
                return current != previous;
            }
        );
    };
    const FlowResult<unsigned> result = solve(10);
    assert(result.converged && result.steps == 5 && !result.inputs[3]);
    assert(*result.inputs[1] == 23 && *result.inputs[2] == 23);
    assert(!solve(4).converged && solve(5).converged);
    const SiteProgram poll({{0, 1}, {}}, {0, 4});
    std::vector<PollSite> code{
        {PollKind::Wait, "ready"},
        {PollKind::Copy, "done", "ready"},
        {PollKind::Copy, "again", "done", true},
        {PollKind::Branch, "", "again", false, 0}
    };
    assert(poll.wait_spins(code) == std::vector<bool>{true});
    code[1] = {PollKind::Copy, "ready", "ready", true};
    code[2].predicate = "ready";
    assert(poll.wait_spins(code) == std::vector<bool>{false});

    // Regression: overwriting a wait predicate with an unrelated predicate (Copy or Other)
    // must kill wait-readiness instead of retaining stale readiness by name.
    const SiteProgram overwrite({{0, 1}, {}}, {0, 3});
    const std::vector<PollSite> clobbered_copy{
        {PollKind::Wait, "p"},
        {PollKind::Copy, "p", "unrelated", false},
        {PollKind::Branch, "", "p", true, 0}
    };
    assert(overwrite.wait_spins(clobbered_copy) == std::vector<bool>{false});
    const std::vector<PollSite> clobbered_other{
        {PollKind::Wait, "p"},
        {PollKind::Other, "p"},
        {PollKind::Branch, "", "p", true, 0}
    };
    assert(overwrite.wait_spins(clobbered_other) == std::vector<bool>{false});

    try {
        const SiteProgram malformed({{1}, {}}, {2, 3});
        return 1;
    } catch (const std::invalid_argument&) {}
}
