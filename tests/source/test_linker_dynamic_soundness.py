"""Dynamic-static soundness and order-invariance tests for Proofline's source linker.

Verifies two properties across randomized 5-12 function Python call graphs:
  1. Order invariance: permuting call-statement order across K=20 random shuffles
     yields identical linked formal input/output `(shape, dtype, device, layout)`.
  2. Dynamic-static soundness (`inferred ⊒ observed`): every concrete runtime
     execution trace on PyTorch tensors is soundly subsumed by the static linked
     FactLattice summary (shapes after formal-axis binding, dtypes, devices, layouts).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

Document = dict[str, Any]


def _func_map(linked: Document) -> dict[str, Document]:
    return {row["symbol"].rsplit(".", 1)[-1]: row for row in linked["linkage"]["functions"]}


def _output_types_for_func(linked: Document, symbol: str) -> list[dict[str, Any]]:
    body = next(
        (fn for fn in linked.get("program", {}).get("functions", []) if fn["symbol"] == symbol),
        None,
    )
    row = next(
        (fn for fn in linked["linkage"]["functions"] if fn["symbol"] == symbol),
        None,
    )
    if body is None or row is None:
        return []
    ref_by_id = {v["id"]: v.get("type", {}) for v in row.get("refinements", {}).get("values", [])}
    fact_by_id = {v["id"]: v.get("type", {}) for v in row.get("facts", [])}
    outs: list[dict[str, Any]] = []
    for out_id in body.get("outputs", []):
        ty = ref_by_id.get(out_id) or fact_by_id.get(out_id) or {}
        outs.append(
            {
                "shape": ty.get("shape"),
                "dtype": ty.get("dtype", ""),
                "device": ty.get("device", ""),
                "layout": ty.get("layout", ""),
            }
        )
    return outs


def _canonical_summary(linked: Document) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in linked["linkage"]["functions"]:
        symbol = row["symbol"]
        short = symbol.rsplit(".", 1)[-1]
        out[short] = {
            "inputs": {
                k: {
                    "shape": v.get("shape"),
                    "dtype": v.get("dtype", ""),
                    "device": v.get("device", ""),
                    "layout": v.get("layout", ""),
                }
                for k, v in sorted(row.get("inputs", {}).items())
            },
            "outputs": _output_types_for_func(linked, symbol),
        }
    return out


def _build_random_call_graph_source(seed: int, n_funcs: int, call_order_seed: int) -> tuple[str, list[str]]:
    """Build a valid multi-hop + diamond + shared-helper Python module with `n_funcs` functions."""
    rng = random.Random(seed)
    names = [f"fn_{i}" for i in range(n_funcs)]
    lines: list[str] = ["import torch", ""]

    # Leaf helpers (0..1): pure tensor transforms
    lines.extend(
        [
            "def fn_0(x):",
            "    return torch.relu(x)",
            "",
            "def fn_1(x):",
            "    return x + x",
            "",
        ]
    )

    # Intermediate helpers (2..n_funcs-2): call 1 or 2 lower-indexed helpers
    for i in range(2, n_funcs - 1):
        c1 = rng.randrange(0, i)
        c2 = rng.randrange(0, i)
        op = rng.choice(["pass", "transpose", "relu_add"])
        if op == "pass":
            lines.extend([f"def {names[i]}(x):", f"    y = {names[c1]}(x)", "    return y", ""])
        elif op == "transpose":
            lines.extend(
                [
                    f"def {names[i]}(x):",
                    f"    y = {names[c1]}(x)",
                    "    return y.transpose(-2, -1)",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    f"def {names[i]}(x):",
                    f"    a = {names[c1]}(x)",
                    f"    b = {names[c2]}(a)",
                    "    return b",
                    "",
                ]
            )

    # Entry module calls multiple helpers on inputs a, b, c in a permutable order
    root_calls: list[tuple[str, str]] = []
    arg_pool = ["a", "b", "c"]
    for idx in range(max(4, n_funcs)):
        callee = names[rng.randrange(0, n_funcs - 1)]
        arg = arg_pool[idx % len(arg_pool)]
        root_calls.append((f"r_{idx}", f"{callee}({arg})"))

    order_rng = random.Random(call_order_seed)
    permuted_calls = list(root_calls)
    order_rng.shuffle(permuted_calls)

    lines.append("class Entry(torch.nn.Module):")
    lines.append("    def forward(self, a, b, c):")
    for var, expr in permuted_calls:
        lines.append(f"        {var} = {expr}")
    # Return deterministic sorted order so output tuple is invariant under statement shuffle
    ret_vars = ", ".join(f"r_{idx}" for idx in range(len(root_calls)))
    lines.append(f"        return ({ret_vars})")
    lines.append("")
    return "\n".join(lines), names


@pytest.mark.parametrize(("seed", "n_funcs"), [(11, 6), (23, 8), (37, 10), (53, 12)])
def test_random_call_graph_order_invariance_k20(
    tmp_path: Path, seed: int, n_funcs: int
) -> None:
    """K=20 random permutations of call order must yield identical FactLattice summaries."""
    inputs_spec: dict[str, Any] = {
        "a": {"shape": [4, 4], "dtype": "float16", "device": "cuda:0", "layout": "contiguous"},
        "b": {"shape": [4, 4], "dtype": "bfloat16", "device": "cuda:1", "layout": "contiguous"},
        "c": {"shape": [8, 4], "dtype": "float32", "device": "cpu", "layout": "strided"},
    }
    baseline: dict[str, Any] | None = None
    for perm_k in range(20):
        sub = tmp_path / f"perm_{perm_k}"
        sub.mkdir()
        src, _ = _build_random_call_graph_source(seed, n_funcs, call_order_seed=1000 + perm_k)
        mod_path = sub / "mod.py"
        mod_path.write_text(src)
        linked = compile_files(mod_path, stage="link", entry="Entry", inputs=inputs_spec)
        summary = _canonical_summary(linked)
        if baseline is None:
            baseline = summary
        else:
            assert summary == baseline, f"Order sensitivity detected at seed={seed}, perm={perm_k}"


def _dtype_subsumes(static_dtype: str, runtime_dtype: str) -> bool:
    if not static_dtype:
        return True
    aliases = {
        "fp32": "float32",
        "fp16": "float16",
        "bf16": "bfloat16",
        "fp64": "float64",
    }
    return aliases.get(static_dtype, static_dtype) == aliases.get(runtime_dtype, runtime_dtype)


def _device_subsumes(static_dev: str, runtime_dev: str) -> bool:
    if not static_dev:
        return True
    if ":" not in static_dev:
        return runtime_dev.split(":")[0] == static_dev
    return static_dev == runtime_dev


def _layout_subsumes(static_layout: str, runtime_is_contiguous: bool) -> bool:
    if not static_layout or static_layout in ("strided", "unknown"):
        return True
    if static_layout == "contiguous":
        return runtime_is_contiguous
    return False


def _shape_subsumes(
    static_shape: list[str] | None,
    runtime_shape: tuple[int, ...],
    sym_env: dict[str, int] | None = None,
) -> bool:
    if static_shape is None:
        return True
    if len(static_shape) != len(runtime_shape):
        return False
    env = sym_env if sym_env is not None else {}
    for dim_expr, rt_dim in zip(static_shape, runtime_shape, strict=True):
        token = dim_expr.strip()
        if token.isdigit():
            if int(token) != rt_dim:
                return False
        elif token.isidentifier():
            if token in env:
                if env[token] != rt_dim:
                    return False
            else:
                env[token] = rt_dim
    return True


def test_shape_subsumes_enforces_repeated_symbol_consistency() -> None:
    """Repeated symbolic axes `[s, s]` must reject mismatched runtime dims `(4, 6)`."""
    assert _shape_subsumes(["s", "s"], (4, 4), {}) is True
    assert _shape_subsumes(["s", "s"], (4, 6), {}) is False
    # Shared environment enforces transpose swap `[a, b] -> [b, a]` across input & output
    env: dict[str, int] = {}
    assert _shape_subsumes(["a", "b"], (4, 6), env) is True
    assert _shape_subsumes(["b", "a"], (6, 4), env) is True
    assert _shape_subsumes(["b", "a"], (4, 6), dict(env)) is False


def test_dynamic_static_soundness_against_live_torch_execution(tmp_path: Path) -> None:
    """Every concrete runtime observation `(shape, dtype, device, layout)` on BOTH inputs
    AND outputs must be soundly subsumed (`inferred ⊒ observed`) under a shared per-call
    symbolic-axis environment by the static linked summary."""
    torch = pytest.importorskip("torch")

    src = """import torch

def leaf(x):
    return torch.relu(x)

def hop_a(x):
    return leaf(x).transpose(0, 1)

def hop_b(x):
    return leaf(x + 1.0)

def mixed_hub(x):
    return hop_b(x)

class Entry(torch.nn.Module):
    def forward(self, a, b, c):
        u = hop_a(a)
        v = mixed_hub(b)
        w = mixed_hub(c)
        z = leaf(u)
        return u, v, w, z
"""
    prog_path = tmp_path / "prog.py"
    prog_path.write_text(src)
    linked = compile_files(
        prog_path,
        stage="link",
        entry="Entry",
        inputs={
            "a": {"shape": [4, 6], "dtype": "float32", "device": "cpu", "layout": "contiguous"},
            "b": {"shape": [4, 6], "dtype": "float32", "device": "cpu", "layout": "contiguous"},
            "c": {"shape": [5, 6], "dtype": "float16", "device": "cpu", "layout": "strided"},
        },
    )
    funcs = _func_map(linked)

    def _obs(t: Any) -> tuple[tuple[int, ...], str, str, bool]:
        return (
            tuple(t.shape),
            str(t.dtype).removeprefix("torch."),
            str(t.device),
            bool(t.is_contiguous()),
        )

    # Execute instrumented copy dynamically on concrete PyTorch tensors, recording BOTH inputs & outputs.
    observed: dict[str, list[tuple[tuple[tuple[int, ...], str, str, bool], tuple[tuple[int, ...], str, str, bool]]]] = {
        "leaf": [],
        "hop_a": [],
        "hop_b": [],
        "mixed_hub": [],
    }

    def leaf(x: Any) -> Any:
        out = torch.relu(x)
        observed["leaf"].append((_obs(x), _obs(out)))
        return out

    def hop_a(x: Any) -> Any:
        out = leaf(x).transpose(0, 1)
        observed["hop_a"].append((_obs(x), _obs(out)))
        return out

    def hop_b(x: Any) -> Any:
        out = leaf(x + 1.0)
        observed["hop_b"].append((_obs(x), _obs(out)))
        return out

    def mixed_hub(x: Any) -> Any:
        out = hop_b(x)
        observed["mixed_hub"].append((_obs(x), _obs(out)))
        return out

    a = torch.randn(4, 6, dtype=torch.float32)
    b = torch.randn(4, 6, dtype=torch.float32)
    c = torch.randn(6, 5, dtype=torch.float16).t()  # non-contiguous strided
    u = hop_a(a)
    _ = mixed_hub(b)
    _ = mixed_hub(c)
    _ = leaf(u)

    for fname, traces in observed.items():
        row = funcs[fname]
        inferred_in = row["inputs"]["x"]
        inferred_outs = _output_types_for_func(linked, row["symbol"])
        assert len(inferred_outs) == 1
        inferred_out = inferred_outs[0]
        for (in_shape, in_dtype, in_dev, in_contig), (out_shape, out_dtype, out_dev, out_contig) in traces:
            call_env: dict[str, int] = {}
            assert _shape_subsumes(inferred_in.get("shape"), in_shape, call_env), (
                f"{fname} input: static shape {inferred_in.get('shape')} failed to subsume {in_shape}"
            )
            assert _dtype_subsumes(inferred_in.get("dtype", ""), in_dtype), (
                f"{fname} input: static dtype {inferred_in.get('dtype')} failed to subsume {in_dtype}"
            )
            assert _device_subsumes(inferred_in.get("device", ""), in_dev), (
                f"{fname} input: static device {inferred_in.get('device')} failed to subsume {in_dev}"
            )
            assert _layout_subsumes(inferred_in.get("layout", ""), in_contig), (
                f"{fname} input: static layout {inferred_in.get('layout')} failed to subsume contiguous={in_contig}"
            )
            assert _shape_subsumes(inferred_out.get("shape"), out_shape, call_env), (
                f"{fname} output: static shape {inferred_out.get('shape')} failed to subsume {out_shape} under env={call_env}"
            )
            assert _dtype_subsumes(inferred_out.get("dtype", ""), out_dtype), (
                f"{fname} output: static dtype {inferred_out.get('dtype')} failed to subsume {out_dtype}"
            )
            assert _device_subsumes(inferred_out.get("device", ""), out_dev), (
                f"{fname} output: static device {inferred_out.get('device')} failed to subsume {out_dev}"
            )
            assert _layout_subsumes(inferred_out.get("layout", ""), out_contig), (
                f"{fname} output: static layout {inferred_out.get('layout')} failed to subsume contiguous={out_contig}"
            )


def test_recursive_transpose_widens_shared_summary(tmp_path: Path) -> None:
    """Astra L1 regression: recursive call with transposed argument must widen summary.inputs."""
    rec_path = tmp_path / "rec.py"
    rec_path.write_text(
        """import torch
def f(x, again):
    if again:
        return f(x.transpose(0, 1), False)
    return x

class RecEntry(torch.nn.Module):
    def forward(self, x):
        return f(x, True)
"""
    )
    linked = compile_files(
        rec_path,
        stage="link",
        entry="RecEntry",
        inputs={"x": {"shape": [2, 3], "dtype": "float32", "device": "cpu"}},
    )
    summary_shape = _func_map(linked)["f"]["inputs"]["x"]["shape"]
    assert summary_shape is not None and len(summary_shape) == 2
    assert summary_shape[0] != "2" and summary_shape[1] != "3"


def test_sparse_and_strided_join_widens_to_unknown(tmp_path: Path) -> None:
    """Astra L2 regression: joining sparse_coo and strided layouts must widen to 'unknown'."""
    src_path = tmp_path / "layouts.py"
    src_path.write_text(
        """import torch
def sink(x):
    return x

class LayoutEntry(torch.nn.Module):
    def forward(self, a, b):
        u = sink(a)
        v = sink(b)
        return u, v
"""
    )
    linked = compile_files(
        src_path,
        stage="link",
        entry="LayoutEntry",
        inputs={
            "a": {"shape": [4, 4], "dtype": "float32", "device": "cpu", "layout": "sparse_coo"},
            "b": {"shape": [4, 4], "dtype": "float32", "device": "cpu", "layout": "strided"},
        },
    )
    assert _func_map(linked)["sink"]["inputs"]["x"]["layout"] == "unknown"
