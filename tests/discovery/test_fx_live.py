"""Live algebraic rewrites keep program effects separate from pricing probes."""

import pytest
import torch
from torch import fx, nn


class _Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 16)
        self.second = nn.Linear(16, 4)

    def forward(self, x):
        x.add_(1)
        torch.rand_like(x)
        return self.second(self.first(x))


@pytest.mark.parametrize("passes", [("linear_chain",), ("merge",)])
def test_live_passes_keep_unused_writes_and_random_draws(passes):
    from proofline.discovery.fx_passes import RewriteSession

    model = _Chain().eval()
    gm = fx.symbolic_trace(model)
    session = RewriteSession(gm, 1.0)
    session.apply(passes)
    assert session.n_linear_chain == int("linear_chain" in passes)
    assert (
        len([n for n in gm.graph.nodes if n.op == "call_module"])
        == 2 - session.n_linear_chain
    )

    x = torch.zeros(3, 4)
    actual = x.clone()
    with torch.random.fork_rng(devices=[]):
        expected = model(x)
        after = torch.rand(3)
    torch.testing.assert_close(gm(actual), expected)
    assert torch.equal(actual, x) and actual._version == x._version
    assert torch.equal(torch.rand(3), after)
