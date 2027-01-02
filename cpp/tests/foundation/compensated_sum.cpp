#include "proofline/foundation/compensated_sum.hpp"

#include <cassert>

int
main() {
    using proofline::foundation::CompensatedSum;
    constexpr double large = 0x1p53;
    CompensatedSum branch;
    branch.add(large);
    branch.add(1.);
    assert(branch.value() == large);

    CompensatedSum total;
    total.add(1.);
    total.add(branch);
    assert(total.value() == large + 2.);

    // Cancellation reveals the term below one ulp of the partial result.
    branch.add(-large);
    assert(branch.value() == 1.);
    branch.add(branch);
    assert(branch.value() == 2.);
}
