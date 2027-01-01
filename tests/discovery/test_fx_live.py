"""Live algebraic rewrites keep program effects separate from pricing probes."""

import pytest
import torch
from torch import fx, nn

from proofline import discover_fx_rewrites as discover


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


@pytest.mark.parametrize("verify", [False, True])
def test_capture_must_precede_pricing_and_rewriting(verify):
    class Hidden(nn.Module):
        def forward(self, x):
            if torch.is_tensor(x):
                x.add_(1)
            return x + 2

    x = torch.zeros(4)
    with pytest.raises(ValueError, match="Eager-to-FX capture refuted"):
        discover(Hidden(), x, verify_numeric=verify)
    assert x.eq(0).all() and x._version == 0

    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        with torch.inference_mode(), pytest.raises(ValueError, match="tangents"):
            discover(nn.Identity(), dual, verify_numeric=verify)
        assert torch.autograd.forward_ad.unpack_dual(dual).tangent is not None
    assert x.eq(0).all() and x._version == 0


@pytest.mark.parametrize("verify", [False, True])
def test_live_discovery_evaluates_the_original_dtype_and_restores_the_stream(verify):
    model = _Chain().double()
    x = torch.ones(3, 4, dtype=torch.float64)
    state = torch.get_rng_state()
    candidate, report = discover(model, x, "h100", dtype="bf16", verify_numeric=verify)
    assert torch.equal(torch.get_rng_state(), state)
    assert x.eq(1).all() and x._version == 0 and model.training
    assert report["capture"]["input_dtypes"] == ["torch.float64"]
    assert report["counts"]["consecutive_linear_chain_collapses"] == 1
    assert not report["deployment_authorized"]
    assert report["promoted"] is verify
    parity = report["numerical_parity"]
    if verify:
        assert parity["passed"] and parity["checked_calls"] == 2
        assert "max_abs_diff_fp32" not in parity
        assert isinstance(candidate, fx.GraphModule)
    else:
        assert not parity["checked"]
        assert report["kept_original_reason"] == "numerical_parity_not_checked"
        assert isinstance(candidate, _Chain)
    assert candidate is not model and not candidate.training
    a, b = x.clone(), x.clone()
    for _ in range(2):
        with torch.random.fork_rng(devices=[]):
            expected = model(a)
            after = torch.rand(3)
        torch.testing.assert_close(candidate(b), expected)
        assert torch.equal(b, a) and a._version == b._version
        assert torch.equal(torch.rand(3), after)


def test_an_exported_residual_still_owns_storage_after_linear_folding():
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            return x + self.proj(x)

    x = torch.randn(2, 4, 8)
    model = Residual()
    opt, report = discover(model, x, verify_numeric=True)
    assert report["counts"]["residual_identity_folds"] == 1
    assert report["numerical_parity"]["passed"] and report["promoted"]
    assert isinstance(opt, fx.GraphModule)
    out = opt(x)
    assert out._base is None
    torch.testing.assert_close(out, model(x))


def test_same_values_in_a_nested_output_do_not_override_a_dropped_write(monkeypatch):
    from proofline.discovery.fx_passes import RewriteSession

    class Write(nn.Module):
        def forward(self, x):
            x.add_(0)
            return (x + 1, {"twice": x * 2})

    def drop_write(session, passes):
        graph = session.graph.graph
        graph.erase_node(next(n for n in graph.nodes if n.target == "add_"))
        session.graph.recompile()

    model = Write()
    x = torch.ones(2, 4)
    monkeypatch.setattr(RewriteSession, "apply", drop_write)
    candidate, report = discover(model, x, verify_numeric=True)
    parity = report["numerical_parity"]
    assert parity["checked"] and not parity["passed"]
    assert parity["verdict"] == "STATE_DRIFT" and parity["max_abs_diff"] == 0
    assert not report["promoted"] and isinstance(candidate, Write)
    assert x._version == 0
    candidate(x)
    assert x._version == 1
