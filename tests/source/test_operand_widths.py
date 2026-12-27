"""Source projections price each stored operand, not a rounded common width."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import Engine, SemanticInput, compile_constraints
from proofline.source import compile_files

Record = dict[str, Any]


def _layer(path: Path, expression: str) -> SemanticInput:
    path.write_text(f"""from torch import nn
import torch

class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128, 256))
        self.w2 = nn.Parameter(torch.empty(256, 64))

    def forward(self, x):
        return {expression}
""")
    image: Record = compile_files(path)
    path.unlink()
    return SemanticInput(image, entry="Dense", inputs={"x": [32, 128]})


def _engine(format_name: str, weight: float, activation: float | None = None) -> Engine:
    return Engine(
        compile_constraints(
            "h100",
            config={
                "catalogs": {
                    "formats": {
                        format_name: {
                            "aliases": ["compact"],
                            "storage_bytes": weight,
                            "activation_bytes": activation
                            if activation is not None
                            else (4 if format_name == "fp32" else 2),
                        }
                    }
                }
            },
        ),
        "compact",
    )


@pytest.mark.parametrize(
    "format_name,activation", [("w4a16", 2), ("fp32", 4), ("fp32", 0.5)]
)
def test_product_orders_resolve_only_source_leaves_as_weights(
    tmp_path: Path,
    format_name: str,
    activation: float,
) -> None:
    layer: SemanticInput = _layer(tmp_path / "chain.py", "(x @ self.weight) @ self.w2")
    for weight in (0.75, 0.5, 0.75):
        engine: Engine = _engine(format_name, weight, activation)
        plan: Record = engine.compile(layer, semantics="algebraic")["optimization"]
        target: Record = plan["target"]
        assert target["element_bytes"] == 1
        assert target["weight_storage_bytes"] == weight
        assert target["activation_bytes"] == activation
        alternatives: list[Record] = plan["functions"][0]["decisions"][0][
            "alternatives"
        ]
        baseline: Record = alternatives[0]["cost"]
        expected: float = (32 * 128 + 2 * 32 * 256 + 32 * 64) * activation + (
            128 * 256 + 256 * 64
        ) * weight
        assert baseline["bytes"] == expected
        # On this H100 model the half-byte transfer nominates a two-way
        # split and a final reduction. The FP32 partials stay dense.
        split: bool = activation == 0.5
        assert baseline["launches"] == (3 if split else 2)
        workspace: int = 2 * 32 * 256 * 4 if split else 0
        assert baseline["peak_bytes"] == 32 * 256 * activation + workspace
        assert engine.solve(layer)["rows"][0]["metrics"]["ir_traffic_bytes"] == expected


def test_generated_fusion_keeps_runtime_panels_distinct_from_operand_bytes(
    tmp_path: Path,
) -> None:
    layer: SemanticInput = _layer(tmp_path / "fused.py", "torch.relu(x @ self.weight)")
    sizes: set[float] = set()
    for weight in (0.75, 4.0):
        engine: Engine = _engine("fp32", weight)
        plan: Record = engine.compile(layer, backend="triton", semantics="algebraic")[
            "optimization"
        ]
        cut: Record = plan["functions"][0]["gpu_choices"][0]
        cost: Record = cut["alternatives"][0]["cost"]
        assert cost["bytes"] == (32 * 128 + 32 * 256) * 4 + 128 * 256 * weight
        sizes.add(cost["scratch"])
    # Both emitted kernels still load FP32 pointers, so neither the panel
    # allocation nor its eligibility follows the compressed transfer rate.
    assert len(sizes) == 1


def test_frozen_merge_prices_the_same_baseline_as_the_chain(tmp_path: Path) -> None:
    layer: SemanticInput = _layer(tmp_path / "merge.py", "(x @ self.weight) @ self.w2")
    plan: Record = _engine("fp32", 0.75).compile(
        layer, semantics="algebraic", backend="python", frozen=True
    )["optimization"]
    baseline: Record = plan["functions"][0]["decisions"][0]["alternatives"][0]["cost"]
    (merge,) = plan["weight_choices"]
    assert merge["original"]["bytes"] == baseline["bytes"] == 126_976
    assert merge["cost"]["retained_bytes"] == 128 * 64 * 0.75
    assert merge["cost"]["bytes"] == (32 * 128 + 32 * 64) * 4 + 128 * 64 * 0.75


def test_explicit_uniform_profile_replaces_even_an_equal_activation_width(
    tmp_path: Path,
) -> None:
    layer: SemanticInput = _layer(
        tmp_path / "uniform.py", "torch.relu(x @ self.weight)"
    )
    engine: Engine = _engine("fp32", 0.75)
    plan: Record = engine.compile(
        layer, backend="triton", semantics="algebraic", profile={"element_bytes": 4}
    )["optimization"]
    assert (
        plan["target"]["weight_storage_bytes"]
        == plan["target"]["activation_bytes"]
        == 4
    )
    (fusion,) = plan["functions"][0]["gpu_choices"]
    assert (
        fusion["alternatives"][0]["cost"]["bytes"]
        == (32 * 128 + 32 * 256 + 128 * 256) * 4
    )


@pytest.mark.parametrize(
    "first,second", [(False, False), (True, False), (False, True), (True, True)]
)
def test_module_weight_ports_retain_their_role_after_source_erasure(
    tmp_path: Path,
    first: bool,
    second: bool,
) -> None:
    source: Path = tmp_path / "module.py"
    source.write_text(f"""from torch import nn
class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(128, 256, bias={first})
        self.down = nn.Linear(256, 64, bias={second})

    def forward(self, x):
        return self.down(self.up(x))
""")
    layer: SemanticInput = SemanticInput(
        compile_files(source), entry="Dense", inputs={"x": [32, 128]}
    )
    source.unlink()
    engine: Engine = _engine("w4a16", 0.75)
    plan: Record = engine.compile(
        layer, semantics="algebraic", backend="python", frozen=True
    )
    (merge,) = plan["optimization"]["weight_choices"]
    assert (
        merge["original"]["bytes"]
        == engine.solve(layer)["rows"][0]["metrics"]["ir_traffic_bytes"]
        == 81920 + (256 * first + 64 * second) * 0.75
    )
    # A bias on the output layer can be reused. A bias on the first
    # layer is transformed once and needs an independent resident vector.
    assert merge["cost"]["retained_bytes"] == (128 + first) * 64 * 0.75
    assert (
        merge["cost"]["bytes"]
        == (32 * 128 + 32 * 64) * 2 + (128 + (first or second)) * 64 * 0.75
    )


def test_affine_normalization_counts_the_scale_once_per_cut(tmp_path: Path) -> None:
    source: Path = tmp_path / "norm.py"
    source.write_text("""import torch
class Dense(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.empty(128))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.scale
""")
    layer: SemanticInput = SemanticInput(
        compile_files(source), entry="Dense", inputs={"x": [32, 128]}
    )
    source.unlink()
    engine: Engine = _engine("fp32", 0.75)
    plan: Record = engine.compile(layer, semantics="numerical", backend="triton")
    options: list[Record] = plan["optimization"]["functions"][0]["gpu_choices"]
    (weighted,) = [
        cut
        for cut in options
        if cut["id"].endswith(":rms_norm")
        and len(cut["alternatives"][0]["launches"][0]["inputs"]) == 2
    ]
    assert (
        weighted["original"]["bytes"]
        == engine.solve(layer)["rows"][0]["metrics"]["ir_traffic_bytes"]
    )
    assert weighted["alternatives"][0]["cost"]["bytes"] == 2 * 32 * 128 * 4 + 128 * 0.75


def test_channel_pack_creates_bias_only_for_the_missing_branch(tmp_path: Path) -> None:
    source: Path = tmp_path / "fanout.py"
    source.write_text("""from torch import nn
import torch

class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(128, 256)
        self.b = nn.Linear(128, 64, bias=False)

    def forward(self, x):
        return torch.cat((self.a(x), self.b(x)), dim=-1)
""")
    layer: SemanticInput = SemanticInput(
        compile_files(source), entry="Dense", inputs={"x": [32, 128]}
    )
    source.unlink()
    engine: Engine = _engine("w4a16", 0.75)
    plan: Record = engine.compile(
        layer, semantics="algebraic", backend="python", frozen=True
    )
    (pack,) = plan["optimization"]["weight_choices"]
    assert (
        pack["original"]["bytes"]
        == engine.solve(layer)["rows"][0]["metrics"]["ir_traffic_bytes"]
    )
    # One packed call replaces two reads of X and eliminates concatenation.
    # Its bias vector contains 64 additional zero-filled entries.
    retained: float = (128 + 1) * (256 + 64) * 0.75
    assert pack["cost"]["retained_bytes"] == retained
    assert pack["cost"]["bytes"] == retained + 32 * (128 + 256 + 64) * 2
