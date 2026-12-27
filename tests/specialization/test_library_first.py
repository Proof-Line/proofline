"""Live automatic provider choice, from a captured module to its actual helper."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import proofline as pl
from proofline.compiler.specialization import Lowered, lower_regions

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")


class Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(64, 64)
        self.norm = torch.nn.LayerNorm(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.proj(x))
        return self.norm(y)


def test_live_auto_keeps_linear_and_existing_normalization_calls() -> None:
    model: Block = Block().eval()
    x: torch.Tensor = torch.randn(16, 64)
    program: pl.CapturedProgram = pl.Engine("h100").capture(model, (16, 64))
    plan: pl.SourcePlan = program.optimize(backend="auto", semantics="numerical")
    decisions: list[dict[str, Any]] = [
        d for d in plan.explain()["decisions"] if d.get("requested_backend") == "auto"
    ]
    assert [row["kind"] for row in decisions] == ["triton_gemm", "triton_layernorm"]
    assert all(row["selected_provider"] == "torch" for row in decisions)
    assert all(row["status"] == "skipped" and "helper" not in row for row in decisions)
    live: torch.nn.Module = plan.compile()
    assert isinstance(live.proj, torch.nn.Linear)
    assert isinstance(live.norm, torch.nn.LayerNorm)
    assert live.proj.weight is model.proj.weight
    observed: list[str] = []
    live.proj.register_forward_hook(lambda *_: observed.append("linear"))
    live.norm.register_forward_hook(lambda *_: observed.append("norm"))
    y: torch.Tensor = live(x)
    assert observed == ["linear", "norm"]
    torch.testing.assert_close(y, model(x))


def lower(
    body: str, *, backend: str = "auto", profile: dict[str, Any] | None = None
) -> Lowered:
    source: str = (
        "import torch\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x, weight):\n"
        f"        return {body}\n"
    )
    return lower_regions(
        source,
        "Layer",
        None,
        (torch.ones(16, 64), torch.ones(64, 64)),
        target="h100",
        backend=backend,
        specialize="aot",
        dynamic=True,
        mode="inference",
        semantics="numerical",
        profile=profile,
    )


@pytest.mark.parametrize(
    "body",
    [
        "torch.nn.functional.linear(x, weight)",
        "torch.relu(torch.matmul(x, weight))",
        "torch.sigmoid(x @ weight) * 2",
        "torch.softmax(x, dim=-1)",
        "torch.nn.functional.rms_norm(x, (64,))",
        "x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)",
    ],
)
def test_auto_leaves_the_framework_source_intact(body: str) -> None:
    result: Lowered = lower(body)
    assert result.source.endswith(f"return {body}\n")
    assert result.helpers == {}
    (decision,) = result.decisions
    assert decision["selected_provider"] == "torch"
    assert decision["reason"].startswith("auto: retain framework")
    assert not decision["variants"]


def test_auto_still_fuses_residuals_and_pointwise_regions() -> None:
    result: Lowered = lower(
        "torch.relu(x @ weight), torch.relu(x + 1) * x, torch.softmax(x + 1, dim=-1)"
    )
    product, pointwise, row = result.decisions
    assert product["selected_provider"] == "torch"
    assert pointwise["selected_provider"] == row["selected_provider"] == "triton"
    (helper,) = result.helpers.values()
    assert "dispatch_" + product["site"] not in helper
    assert "torch.relu(x @ weight)" in result.source


def test_paired_override_has_exact_scope_and_preserves_explicit_backends(
    tmp_path: Path,
) -> None:
    body: str = "torch.relu(x @ weight)"
    timings: dict[str, Any] = {
        "shapes": [
            {"shape": [16, 64], "reference_us": 10, "kernel_us": 1},
            {"shape": [8, 64], "reference_us": 10, "kernel_us": 1},
            {"shape": [8, 64], "kernel_us": 1},
            {"shape": [4, 64]},
        ],
    }
    automatic: Lowered = lower(body, profile=timings)
    (decision,) = automatic.decisions
    assert decision["selected_provider"] == "triton"
    assert [v["shape"] for v in decision["variants"]] == [[16, 64]]
    ((name, code),) = automatic.helpers.items()
    path: Path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    dispatcher: Any = runpy.run_path(str(path))["dispatch_" + decision["site"]]
    assert dispatcher._choose((16, 64), 1024)[0] == "static"
    assert dispatcher._choose((8, 64), 512) == ("excluded", None)
    assert dispatcher._choose((4, 64), 256) == ("excluded", None)
    assert dispatcher._choose((2, 64), 128) == ("shape", None)
    for backend in ("triton", "cuda"):
        explicit: Lowered = lower(body, backend=backend, profile=timings)
        (chosen,) = explicit.decisions
        assert chosen["backend"] == backend
        assert any(not v["shape"] for v in chosen["variants"])
