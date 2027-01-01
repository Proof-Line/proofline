"""An FX rewrite starts with a private, checked capture of the eager program."""

import pytest
import torch
from torch import nn

from proofline import optimize_fx_module, verify_fx_equivalence


class _ReadState(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4), requires_grad=False)
        self.weight.add_(1).add_(2)
        self.register_buffer(
            "values", torch.frombuffer(bytearray(20), offset=4, dtype=torch.float32)
        )
        self.values.add_(1).add_(2).add_(3)

    def forward(self, x):
        return x + self.weight + self.values


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_trace_and_shape_probe_preserve_original_allocation_and_counters(semantics):
    ref = _ReadState()
    x = torch.zeros(4)
    opt, _ = optimize_fx_module(ref, x, semantics=semantics)
    assert isinstance(opt, torch.fx.GraphModule)
    assert torch.equal(ref(x), opt(x))
    assert opt.weight._version == ref.weight._version == 2
    assert opt.values._version == ref.values._version == 3
    assert opt.values.data_ptr() % 64 == ref.values.data_ptr() % 64
    assert not opt.values.untyped_storage().resizable()
    opt.weight.add_(1)
    opt.values.add_(1)
    assert ref.weight.eq(3).all() and ref.values.eq(6).all()


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
@pytest.mark.parametrize("buffer", [True, False])
def test_no_address_reads_before_checking_the_original_capture(semantics, buffer):
    if not hasattr(torch, "_lazy_clone") or not hasattr(torch._C, "_is_cow_tensor"):
        pytest.skip("COW is not available in this Torch")
    x = torch.ones(4)
    owner = torch.zeros_like(x)
    lazy = torch._lazy_clone(owner)
    model = nn.Identity()
    if buffer:
        model.register_buffer("state", lazy)
    with pytest.raises(ValueError, match="snapshot"):
        optimize_fx_module(model, x if buffer else lazy, semantics=semantics)
    assert torch._C._is_cow_tensor(owner) and torch._C._is_cow_tensor(lazy)
    assert owner._version == lazy._version == 0


@pytest.mark.parametrize("check", [optimize_fx_module, verify_fx_equivalence])
def test_reject_non_local_state_before_tracing_either_branch(check):
    events = []

    class Closure(nn.Module):
        def forward(self, x):
            events.append(1)
            return x + 1

    class ClassCache(nn.Module):
        history = []

        def forward(self, x):
            self.history.append(1)
            return x + 1

    hooked = nn.ReLU()
    hooked.register_forward_hook(lambda *args: events.append(2))
    for m in (Closure(), ClassCache(), hooked):
        with pytest.raises(ValueError, match="isolate"):
            check(m, torch.zeros(4))
        assert not events and not ClassCache.history

    class Meta(type):
        def __getattribute__(cls, name):
            events.append(name)
            return super().__getattribute__(name)

    class Custom(nn.Module, metaclass=Meta):
        def forward(self, x):
            return x

    model = Custom()
    events.clear()
    with pytest.raises(ValueError, match="isolate"):
        check(model, torch.zeros(4))
    assert not events


class _LostWrite(nn.Module):
    def forward(self, x):
        if torch.is_tensor(x):
            x.add_(1)
        return x + 2


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
@pytest.mark.parametrize("verify", [False, True])
def test_failed_capture_never_reaches_planning_or_becomes_its_own_reference(
    monkeypatch, semantics, verify
):
    from proofline.compiler import fx_rewrites

    def forbidden(*args, **kwargs):
        pytest.fail("a failed eager-to-FX check cannot enter the rewrite solver")

    monkeypatch.setattr(fx_rewrites, "_plan", forbidden)
    model = _LostWrite()
    x = torch.zeros(2)
    assert torch.fx.symbolic_trace(model)(x).eq(2).all()
    opt, stats = optimize_fx_module(
        model, x, semantics=semantics, verify=verify, tcb="required"
    )
    assert not isinstance(opt, torch.fx.GraphModule)
    assert opt is not model and x._version == 0 and x.eq(0).all()
    assert stats["capture_refuted"] == 1 and stats["verification_fallback"] == 2
    assert not stats.get("tcb_verified") and not stats.get("verification_passed")
    assert opt(x).eq(3).all() and x._version == 1
    assert opt(x).eq(4).all() and x._version == 2


def test_capture_diagnosis_does_not_compare_the_reference_with_its_fallback():
    r = verify_fx_equivalence(_LostWrite(), torch.zeros(2))
    assert not r.passed and r.verdict == "CAPTURE_DRIFT"
    assert r.failures[0].check == "capture_refuted"


def test_observed_capture_is_not_a_rewrite_proof():
    class Repeat(nn.Module):
        def forward(self, x):
            return torch.sin(x) + torch.sin(x)

    x = torch.randn(4)
    opt, stats = optimize_fx_module(
        Repeat(), x, semantics="exact", verify=True, tcb="off"
    )
    assert isinstance(opt, torch.fx.GraphModule) and stats["cse_eliminated"] == 1
    assert stats["verification_passed"] == 1 and "tcb_verified" not in stats
    evidence = opt.meta["proofline_capture"]
    assert evidence["kind"] == "sampled" and evidence["scope"] == "eager_to_fx"
    assert evidence["checked_calls"] == 2 and evidence["deployment_authorized"] is False
    assert stats["capture_checked_calls"] == 2
    assert torch.equal(opt(x), Repeat()(x))


def test_tolerance_cannot_excuse_drift_before_rewriting():
    class Tiny(nn.Module):
        def forward(self, x):
            return x + (1e-7 if torch.is_tensor(x) else 0.0)

    x = torch.zeros(4)
    opt, stats = optimize_fx_module(Tiny(), x, verify=True)
    assert torch.equal(opt(x), Tiny()(x))
    assert stats["capture_refuted"] == 1
