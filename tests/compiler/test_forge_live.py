"""Live Forge evidence starts with the unmodified eager evaluation sample."""

import pytest
import torch
from torch import nn

from proofline import lower_fx_module_to_triton as lower


@pytest.mark.parametrize("verify", [False, True])
def test_no_lowering_without_a_faithful_capture(verify, monkeypatch):
    from proofline.compiler import fx_triton_codegen

    class Hidden(nn.Module):
        def forward(self, x):
            if torch.is_tensor(x):
                x.add_(1)
            return x + 2

    class ReadAddress(nn.Module):
        def forward(self, x):
            if torch.is_tensor(x) and x.data_ptr() % 16:
                return x + 1
            return x + 2

    def unexpected(*args, **kwargs):
        pytest.fail("A failed capture reached lowering")

    monkeypatch.setattr(fx_triton_codegen, "lower_program", unexpected)
    x = torch.frombuffer(bytearray(36), offset=4, dtype=torch.float32)
    assert x.data_ptr() % 16
    for model in (Hidden(), ReadAddress()):
        with pytest.raises(ValueError, match="Eager-to-FX capture refuted"):
            lower(model, x, verify_cpu=verify)
        assert x._version == 0 and x.eq(0).all()


@pytest.mark.parametrize("verify", [False, True])
def test_check_actual_operands_before_projection(verify):
    x = torch.ones(2, 4)
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        dual = ad.make_dual(x, torch.ones_like(x))
        with torch.inference_mode(), pytest.raises(ValueError, match="tangents"):
            lower(nn.ReLU(), dual, verify_cpu=verify)
        assert ad.unpack_dual(dual).tangent is not None

    x.requires_grad_().register_post_accumulate_grad_hook(lambda _: None)
    with pytest.raises(ValueError, match="hooks"):
        lower(nn.ReLU(), x, verify_cpu=verify)
    assert x._post_accumulate_grad_hooks and x._version == 0


@pytest.mark.parametrize("verify", [False, True])
def test_check_shared_backing_before_touching_either_pointer(verify):
    if not hasattr(torch, "_lazy_clone") or not hasattr(torch._C, "_is_cow_tensor"):
        pytest.skip("COW is not available in this Torch")
    x = torch.zeros(2, 4)
    lazy = torch._lazy_clone(x)
    with pytest.raises(ValueError, match="materialized storage"):
        lower(nn.ReLU(), lazy, verify_cpu=verify)
    assert torch._C._is_cow_tensor(x) and torch._C._is_cow_tensor(lazy)
    assert x._version == lazy._version == 0


@pytest.mark.parametrize("verify", [False, True])
def test_inference_capture_keeps_the_caller_out_of_all_probes(verify, monkeypatch):
    from proofline.discovery import accuracy_pareto

    class Chain(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.register_buffer("step", torch.zeros(1))

        def forward(self, x):
            self.step.add_(1)
            torch.rand_like(x)
            x.add_(1)
            return self.proj(x) + (1 if self.training else 2)

    model = Chain().double()
    x = torch.ones(2, 4, dtype=torch.float64)
    rng = torch.get_rng_state()
    probes = []

    def probe(module, sample, **kwargs):
        assert not module.training
        assert sample.eq(1).all() and module.step.eq(0).all()
        probes.append(module(sample))
        return {}

    monkeypatch.setattr(accuracy_pareto, "solve_mixed_precision_pareto", probe)
    with torch.inference_mode():
        report = lower(model, x, dtype="bf16", max_rel_error=0.01, verify_cpu=verify)
    assert len(probes) == 1 and model.training
    assert model.step._version == 0 and model.step.eq(0).all()
    assert x._version == 0 and x.eq(1).all()
    assert torch.equal(torch.get_rng_state(), rng)
    capture = report["capture"]
    assert capture["input_dtypes"] == ["torch.float64"]
    assert capture["mode"] == "eval_no_grad" and capture["checked_calls"] == 2
    assert not report["deployment_authorized"]
    assert report["cpu_semantic_parity"].get("skipped", False) is not verify
