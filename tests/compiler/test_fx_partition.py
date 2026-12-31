"""Exercise the native FX contract through the live capture and backend adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
from proofline.compiler.lowering.partition import _partition_fx_graph


def _groups(model: nn.Module) -> list[dict[str, Any]]:
    gm: fx.GraphModule = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(torch.randn(4, 8))
    return _partition_fx_graph(gm)


def test_branch_exits_and_cycle_with_fallback() -> None:
    class Branch(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a: torch.Tensor = x.relu()
            c: torch.Tensor = a.sin()
            b: torch.Tensor = x * x
            return a + b + c, a

    groups: list[dict[str, Any]] = _groups(Branch())
    assert [g["pattern"] for g in groups] == [
        "fused_pointwise_dag",
        "unfused_fallback",
        "fused_pointwise_dag",
    ]
    assert [n.name for n in groups[0]["out_nodes"]] == ["relu", "add"]
    assert [n.name for n, _ in groups[-1]["ext_inputs"]] == ["add", "sin"]


def test_reduction_cannot_request_its_own_residual_as_launcher_input() -> None:
    class Residual(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual: torch.Tensor = x + x
            return torch.softmax(residual, dim=-1) + residual

    groups: list[dict[str, Any]] = _groups(Residual())
    assert groups[0]["save_residual"]
    assert groups[0]["epilogue"] == []
    assert len(groups) == 2
    report: dict[str, Any] = lower_fx_module_to_triton(
        Residual(), torch.randn(4, 8), "h100", dtype="fp32"
    )
    assert report["cpu_semantic_parity"]["verified"]
    assert report["summary"]["combined_ast_valid"]


def test_mutation_preserves_intervening_observation_order() -> None:
    class Write(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a: torch.Tensor = x.relu()
            x.add_(2.0)
            return a * x

    assert [group["pattern"] for group in _groups(Write())] == [
        "fused_pointwise_dag",
        "unfused_fallback",
        "fused_pointwise_dag",
    ]


def test_live_lowering_keeps_per_call_buffer_effects_in_the_launcher() -> None:
    class Counter(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            if self.count.shape[0] == 1:
                self.count.add_(1)
            return x + self.count

    original = Counter()
    report = lower_fx_module_to_triton(original, torch.zeros(4, 8), "h100", dtype="fp32")
    assert not original.count.item()
    assert "add_(1)" in report["combined_code"]
    assert report["summary"]["n_fallback_ops"] >= 1
    assert report["cpu_semantic_parity"]["verified"]


@pytest.mark.parametrize("verify", [True, False])
def test_live_lowering_isolates_mutable_inputs_and_rng(verify: bool) -> None:
    class Dirty(nn.Module):
        def forward(self, x):
            return x.add_(torch.rand_like(x))

    x = torch.zeros(4, 8)
    state = torch.random.get_rng_state()
    report = lower_fx_module_to_triton(Dirty(), x, "h100", dtype="fp32", verify_cpu=verify)
    assert not x.any() and torch.equal(state, torch.random.get_rng_state())
    assert report["cpu_semantic_parity"]["verified"] is (True if verify else None)


@pytest.mark.parametrize("verify", [True, False])
def test_live_lowering_does_not_bind_a_factory_to_a_nonexistent_state_slot(verify: bool) -> None:
    class Accumulate(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            y = x + self.count
            self.count.copy_(torch.ones(1))
            return y

    model = Accumulate()
    x = torch.zeros(4, 8)
    report = lower_fx_module_to_triton(model, x, "h100", dtype="fp32", verify_cpu=verify)
    code = report["combined_code"]
    assert "_tensor_constant" not in code and "torch.ones(" in code
    assert report["cpu_semantic_parity"]["verified"] is (True if verify else None)
    assert not model.count.item() and not x.any()


@pytest.mark.parametrize("verify", [True, False])
def test_live_lowering_executes_device_qualified_factory_fallback(verify: bool, tmp_path: Path) -> None:
    import ast
    import runpy

    class Workspace(nn.Module):
        def forward(self, x):
            return torch.zeros(1, device=torch.device("cpu")).add_(x)

    original = Workspace()
    x = torch.ones(1)
    report = lower_fx_module_to_triton(original, x, "h100", dtype="fp32", verify_cpu=verify)
    # This graph is all fallback. Run the actual launcher without the optional
    # Triton imports; parsing it alone cannot catch an unbound device name.
    tree = ast.parse(report["combined_code"])
    (launcher,) = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_fused_module")
    path = tmp_path / "launcher.py"
    path.write_text("from __future__ import annotations\nimport torch\n" + ast.unparse(launcher))
    run = runpy.run_path(str(path))["run_fused_module"]
    first = run(original, x)
    second = run(original, x)
    assert first.item() == second.item() == 1 and first.data_ptr() != second.data_ptr()


def test_live_lowering_does_not_fall_back_to_the_original_on_copy_failure() -> None:
    class Uncopyable(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def __deepcopy__(self, memo):
            raise RuntimeError("no snapshot")

        def forward(self, x):
            self.count.add_(1)
            return x + self.count

    model = Uncopyable()
    with pytest.raises(RuntimeError, match="no snapshot"):
        lower_fx_module_to_triton(model, torch.zeros(4, 8), "h100")
    assert model.count.item() == 0


@pytest.mark.parametrize("family", ["pointwise_dag", "gemm_epilogue", "rowwise_reduction"])
def test_fused_launcher_resolves_lazy_signs_before_passing_pointers(family: str, tmp_path: Path) -> None:
    import ast
    import runpy
    from types import SimpleNamespace

    x = torch.ones(32, 32)
    model, shapes = {
        "pointwise_dag": (nn.ReLU(), [(32, 32)]),
        "gemm_epilogue": (nn.Sequential(nn.Linear(32, 32)), [(32, 32), (32, 32), (32,)]),
        "rowwise_reduction": (nn.Sequential(nn.LayerNorm(32)), [(32, 32), (32,), (32,)]),
    }[family]
    code = lower_fx_module_to_triton(model, x, "h100", dtype="fp32")["combined_code"]
    name = f"k0_fused_{family}"
    tree = ast.parse(code)
    (launch,) = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == f"launch_{name}")
    # Exercise the emitted Python up to the kernel boundary without a GPU.
    # The kernel sees bytes at pointers, not the Tensor's lazy sign bit.
    seen = []

    class Inspect:
        def __getitem__(self, grid):
            def check(*args, **kwargs):
                seen.extend(args[:len(shapes)])
            return check

    path = tmp_path / "launcher.py"
    path.write_text("import torch\n" + ast.unparse(launch))
    env = {f"{name}_kernel": Inspect(), "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)}
    run = runpy.run_path(str(path), init_globals=env)[launch.name]
    inputs = [torch._neg_view(torch.full(shape, float(i + 1))) for i, shape in enumerate(shapes)]
    run(*inputs)
    assert len(seen) == len(inputs)
    for tensor, original in zip(seen, inputs, strict=True):
        assert not tensor.is_neg() and original.is_neg()
        torch.testing.assert_close(tensor.reshape(original.shape), original)


def test_live_binding_preserves_lazy_input_aliases() -> None:
    from proofline.compiler.fx_triton_codegen import LiveModule, bind_live
    from proofline.scheduling.defaults import kernel_target

    class Combine(nn.Module):
        def forward(self, base, view):
            return base + view

    base = torch.ones(4, 8)
    live = LiveModule(Combine(), (base, torch._neg_view(base)))
    samples = bind_live(live, kernel_target("h100", caller="test"), "fp32").samples
    assert samples[0].untyped_storage() is samples[1].untyped_storage()
    assert samples[0].untyped_storage() is not base.untyped_storage()
    assert samples[1].is_neg()


def test_live_probe_preserves_repeated_input_objects() -> None:
    from proofline.compiler.fx_triton_codegen import LiveModule, bind_live
    from proofline.scheduling.defaults import kernel_target

    class Combine(nn.Module):
        def forward(self, x, y):
            return x + y

    x = torch.ones(4, 8, dtype=torch.float64)
    live = LiveModule(Combine(), (x, x))
    samples = bind_live(live, kernel_target("h100", caller="test"), "fp32").samples
    assert samples[0] is samples[1] and samples[0] is not x


@pytest.mark.parametrize("entry", ["forge", "discovery"])
def test_fp32_probe_cannot_split_aliased_inputs(entry: str) -> None:
    from proofline.discovery.fx import discover_fx_rewrites

    class Effect(nn.Module):
        def forward(self, x, y):
            x.add_(1.)
            return y

    x = torch.zeros(4, 8, dtype=torch.float64)
    inputs = x, x[:]
    with pytest.raises(fx.proxy.TraceError, match="alias"):
        if entry == "forge":
            lower_fx_module_to_triton(Effect(), inputs, "h100", dtype="fp32", verify_cpu=True)
        else:
            discover_fx_rewrites(Effect(), inputs, "h100", verify_numeric=False)
    assert not x.any()


def test_cpu_verifier_does_not_resolve_lazy_inputs_before_the_reference() -> None:
    from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity

    class Reference(nn.Module):
        def forward(self, x):
            return -x if x.is_neg() else x

    x = torch._neg_view(torch.ones(4))
    graph = fx.symbolic_trace(nn.Identity())
    result = _verify_cpu_semantic_parity(Reference(), graph, (x,), [])
    assert not result["verified"] and result["max_abs_diff"] == 2.
    assert x.is_neg() and (x == -1.).all()


def test_cpu_verifier_detects_an_omitted_write_with_equal_outputs() -> None:
    from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity

    class SideEffect(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            self.count.add_(1)
            return x

    original = SideEffect()
    graph = fx.symbolic_trace(nn.Identity())
    parity = _verify_cpu_semantic_parity(original, graph, (torch.ones(2),), [])
    assert not parity["verified"] and "state" in parity["error"]
    assert original.count.item() == 0


@pytest.mark.parametrize("imaginary", [3., float("inf")])
def test_cpu_verifier_does_not_discard_imaginary_errors(imaginary: float) -> None:
    from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity

    class Conjugate(nn.Module):
        def forward(self, x):
            return x.conj()

    x = torch.tensor([complex(1., imaginary)])
    identity = fx.symbolic_trace(nn.Identity())
    parity = _verify_cpu_semantic_parity(Conjugate(), identity, (x,), [])
    assert not parity["verified"]
    if imaginary == 3.:
        assert parity["max_abs_diff"] == 6.
        assert parity["rms_rel_err"] == pytest.approx(6 / 10**.5)
        assert _verify_cpu_semantic_parity(nn.Identity(), identity, (x,), [])["verified"]
    else:
        assert "non-finite" in parity["error"]


def test_cpu_verifier_does_not_flatten_away_a_shape_mismatch() -> None:
    from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity

    original = nn.Flatten(start_dim=0)
    graph = fx.symbolic_trace(nn.Identity())
    parity = _verify_cpu_semantic_parity(original, graph, (torch.ones(2, 2),), [])
    assert not parity["verified"] and "shape" in parity["error"]


def test_row_column_and_scalar_inputs_survive_a_shared_exit() -> None:
    class Broadcast(nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            column: torch.Tensor,
            row: torch.Tensor,
            scalar: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a: torch.Tensor = x.relu() + scalar
            v: torch.Tensor = (a * column + row).tanh()
            return a + v, a

    inputs: tuple[torch.Tensor, ...] = (
        torch.randn(8, 128),
        torch.randn(128),
        torch.randn(8, 1),
        torch.randn(1),
    )
    report: dict[str, Any] = lower_fx_module_to_triton(
        Broadcast(), inputs, "h100", dtype="fp32"
    )
    assert report["summary"]["n_triton_kernels"] == 1
    assert report["summary"]["n_fallback_ops"] == 0
    assert report["cpu_semantic_parity"]["verified"]


def test_fx_codegen_provenance_tracks_cpu_parity_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import proofline.compiler.fx_triton_codegen as codegen

    class Tiny(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.relu() + 1.0

    skipped: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=False
    )
    assert skipped["provenance"] == "FX_TRITON_CODEGEN"

    monkeypatch.setattr(
        codegen,
        "_verify_cpu_semantic_parity",
        lambda *_args, **_kwargs: {
            "verified": False,
            "max_abs_diff": 0.5,
            "rms_rel_err": 0.5,
            "n_groups_verified": 1,
        },
    )
    failed: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=True
    )
    assert failed["provenance"] == "FX_TRITON_CODEGEN+CPU_PARITY_FAILED"

    monkeypatch.setattr(
        codegen,
        "_verify_cpu_semantic_parity",
        lambda *_args, **_kwargs: {
            "verified": True,
            "max_abs_diff": 0.0,
            "rms_rel_err": 0.0,
            "n_groups_verified": 1,
        },
    )
    passed: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=True
    )
    assert passed["provenance"] == "FX_TRITON_CODEGEN+CPU_FP32_VERIFIED"


def test_fx_reduction_avoids_float_cast_on_triton_tensor_dim() -> None:
    class NormBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6) * self.weight

    report: dict[str, Any] = lower_fx_module_to_triton(
        NormBlock(), torch.randn(4, 64), "h100", dtype="fp32", verify_cpu=True
    )
    assert "float(N)" not in report["combined_code"]
    assert report["cpu_semantic_parity"]["verified"] is True
