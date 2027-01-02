"""Zero-friction automatic sample-input inference from any PyTorch `ref.py` (0-GPU).

Eliminates the #1 CLI friction for coding agents and humans (`--inputs "(torch.randn(...), ...)"`):
  1. Tier 1: Honors explicit `PROOFLINE_SAMPLE_INPUTS` or `sample_inputs(seed=0)` in `ref.py`.
  2. Tier 2: Inspects function signature + AST shape-unpackings (`B, H, S, D = q.shape`,
     `M, V = logits.shape`, etc.) + semantic dtype/value-range cues (`mask`, `targets`,
     `expert_ids`, `block_tables`, `context_lens`, `beta`, `g`, `cos`/`sin`) to synthesize
     compact, non-power-of-2, edge-case-exercising CPU sample inputs.
  3. Self-verifies by invoking `ref_fn(*sample)` on CPU and confirming finite outputs.
"""

from __future__ import annotations

import ast
import inspect
import math
from typing import Any, Callable

import torch


def _extract_shape_unpackings(src: str, fn_name: str) -> tuple[dict[str, tuple[str, ...]], dict[str, int]]:
    """Parse `ref.py` AST to recover `a, b, c = tensor.shape` bindings and integer divisors (e.g. `S // 64`)."""
    ranks: dict[str, tuple[str, ...]] = {}
    divisors: dict[str, int] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ranks, divisors

    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            target_fn = node
            break
    if target_fn is None:
        return ranks, divisors

    for sub in ast.walk(target_fn):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            tgt = sub.targets[0]
            val = sub.value
            if (
                isinstance(tgt, (ast.Tuple, ast.List))
                and isinstance(val, ast.Attribute)
                and val.attr == "shape"
                and isinstance(val.value, ast.Name)
            ):
                names = tuple(el.id if isinstance(el, ast.Name) else "_" for el in tgt.elts)
                ranks[val.value.id] = names
        elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.FloorDiv):
            if isinstance(sub.left, ast.Name) and isinstance(sub.right, ast.Constant) and isinstance(sub.right.value, int):
                divisors[sub.left.id] = max(divisors.get(sub.left.id, 1), int(sub.right.value))
            elif (
                isinstance(sub.left, ast.Subscript)
                and isinstance(sub.left.value, ast.Attribute)
                and sub.left.value.attr == "shape"
                and isinstance(sub.right, ast.Constant)
                and isinstance(sub.right.value, int)
            ):
                divisors["__shape_div__"] = max(divisors.get("__shape_div__", 1), int(sub.right.value))
    return ranks, divisors


def _default_dim_size(sym: str, divisors: dict[str, int], has_block_mask: bool) -> int:
    s = sym.lower()
    div = divisors.get(sym, 1)
    if s in ("b", "bsz", "batch"):
        return 1 if has_block_mask else 2
    if s in ("h", "n_heads", "heads", "h_q", "hq"):
        return 2 if has_block_mask else 4
    if s in ("h_kv", "hkv", "n_kv_heads"):
        return 2
    if s in ("g", "groups"):
        return 2
    if s in ("e", "num_experts", "experts"):
        return 5
    if s in ("p", "page_size", "ps"):
        return 16
    if s in ("num_blocks", "n_blocks", "nb"):
        return 10
    if s in ("s", "seq", "seq_len", "l"):
        if div >= 64:
            return div * 2  # e.g. 128 for BLOCK=64 attention
        return 77  # prime non-power-of-2!
    if s in ("d", "dk", "dv", "d_k", "d_v", "head_dim", "dim"):
        return 32
    if s in ("c", "channels"):
        return 32
    if s in ("m", "t", "n_tokens", "rows"):
        return 9
    if s in ("n", "v", "vocab", "cols", "k", "in_features", "out_features"):
        if s == "k":
            return 32
        return 45 if s != "v" else 77
    if s in ("w", "width"):
        return 7
    return max(div * 2, 16) if div > 1 else 16


def _infer_arg_spec_and_build(
    param_names: list[str],
    ranks: dict[str, tuple[str, ...]],
    divisors: dict[str, int],
    *,
    src_text: str,
    seed: int,
) -> tuple[Any, ...]:
    """Build deterministic CPU sample inputs matching inferred dimension symbols and semantic roles."""
    g = torch.Generator().manual_seed(seed)
    has_block_mask = any("block_mask" in p.lower() for p in param_names)
    has_beta = any(p.lower() == "beta" for p in param_names)
    has_ignore = "ignore_index" in src_text

    # Populate shared dimension symbol table from unpacked `.shape` tuples
    dim_vals: dict[str, int] = {}
    for _aname, syms in ranks.items():
        for sym in syms:
            if sym != "_" and sym not in dim_vals:
                dim_vals[sym] = _default_dim_size(sym, divisors, has_block_mask)

    # Ensure H_q is a clean multiple of H_kv if both present
    hq_key = next((k for k in dim_vals if k.lower() in ("h_q", "hq")), None)
    hkv_key = next((k for k in dim_vals if k.lower() in ("h_kv", "hkv")), None)
    if hq_key and hkv_key:
        dim_vals[hkv_key] = 2
        dim_vals[hq_key] = 8
    # Ensure C is divisible by G if both present
    c_key = next((k for k in dim_vals if k.lower() == "c"), None)
    g_key = next((k for k in dim_vals if k.lower() == "g"), None)
    if c_key and g_key:
        dim_vals[g_key] = 2
        dim_vals[c_key] = 32
    # Ensure K, N multiples of 16 for MoE GEMM
    if any("expert" in p.lower() for p in param_names):
        for k in list(dim_vals):
            if k.lower() in ("k", "n"):
                dim_vals[k] = 32
            elif k.lower() == "t":
                dim_vals[k] = 19
            elif k.lower() == "e":
                dim_vals[k] = 5

    # Infer primary tensor shape fallback if no `.shape` unpackings exist
    primary_shape: tuple[int, ...] = (9, 45)
    for p in param_names:
        if p in ranks:
            primary_shape = tuple(dim_vals.get(s, 16) for s in ranks[p])
            break

    # Pre-check Paged GQA special case
    low_names = {p.lower() for p in param_names}
    if {"q", "k_cache", "v_cache", "block_tables", "context_lens"}.issubset(low_names):
        B, Hq, Hkv, P, D, nblk = 3, 8, 2, 16, 32, 10
        out_map = {
            "q": (torch.randn(B, Hq, D, generator=g) * 0.4).to(torch.bfloat16),
            "k_cache": (torch.randn(nblk, Hkv, P, D, generator=g) * 0.4).to(torch.bfloat16),
            "v_cache": (torch.randn(nblk, Hkv, P, D, generator=g) * 0.4).to(torch.bfloat16),
            "block_tables": torch.tensor([[0, 2, 4, -999], [1, 3, -999, -999], [-999, -999, -999, -999]], dtype=torch.int32),
            "context_lens": torch.tensor([37, 17, 0], dtype=torch.int32),
        }
        return tuple(out_map[p.lower()] for p in param_names)

    out_vals: list[Any] = []
    # Find vocab/last-dim size for target/index bounds
    last_dim = primary_shape[-1] if primary_shape else 45
    first_dim = primary_shape[0] if primary_shape else 9
    n_experts = next((v for k, v in dim_vals.items() if k.lower() in ("e", "num_experts")), 5)

    for p in param_names:
        pl = p.lower()
        if p in ranks:
            shp = tuple(dim_vals.get(s, 16) for s in ranks[p])
        elif pl in ("k", "v", "residual", "y", "grad_out"):
            shp = primary_shape
        elif pl in ("w", "weight", "gamma", "bias"):
            shp = (last_dim,)
        elif pl in ("targets", "target", "labels"):
            shp = (first_dim,)
        elif pl in ("expert_ids", "eids"):
            shp = (first_dim,)
        elif pl in ("cos", "sin"):
            shp = tuple(primary_shape[:-1]) + (max(1, last_dim // 2),)
        elif pl in ("g", "beta", "decay", "log_decay"):
            shp = primary_shape[:-1] if len(primary_shape) >= 2 else (first_dim,)
        elif pl == "block_mask":
            nb = max(2, (primary_shape[-2] // 64) if len(primary_shape) >= 3 else 2)
            shp = tuple(primary_shape[:-2]) + (nb, nb)
        else:
            shp = primary_shape

        # Dtype & semantic value distribution
        if "mask" in pl:
            t = torch.zeros(shp, dtype=torch.bool)
            t[..., 0, :] = True
            if shp[-2] >= 2:
                t[..., 1, :] = False  # exercise empty-row contract!
            if shp[-2] >= 3:
                t[..., 2, 0] = True
            out_vals.append(t)
        elif pl in ("targets", "target", "labels"):
            t = torch.randint(0, max(2, last_dim), shp, generator=g, dtype=torch.int64)
            if has_ignore and t.numel() >= 3:
                t[1] = -100
                t[-1] = -100
            out_vals.append(t)
        elif "expert_id" in pl or pl == "eids":
            t = torch.randint(0, max(2, n_experts - 1), shp, generator=g, dtype=torch.int32)  # leave >=1 empty expert!
            out_vals.append(t)
        elif pl == "beta":
            out_vals.append((torch.rand(shp, generator=g, dtype=torch.float32) * 1.5 + 0.1))
        elif pl in ("g", "decay", "log_decay"):
            t = -torch.rand(shp, generator=g, dtype=torch.float32) * 0.25
            if t.numel() >= 10:
                flat = t.reshape(-1)
                flat[7::19] = -100.0  # exercise hard reset contract!
            out_vals.append(t)
        elif pl in ("cos", "sin"):
            out_vals.append(torch.randn(shp, generator=g, dtype=torch.float32) * 0.5)
        elif pl == "k" and has_beta:
            out_vals.append(torch.nn.functional.normalize(torch.randn(shp, generator=g, dtype=torch.float32), dim=-1).to(torch.bfloat16))
        else:
            out_vals.append((torch.randn(shp, generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16))
    return tuple(out_vals)


def build_auto_input_factory(
    ref_mod: Any,
    ref_fn: Callable[..., Any],
    ref_src: str,
    fn_name: str,
) -> tuple[Callable[[int], tuple[Any, ...]], str]:
    """Return `(input_factory, source_tag)` that generates verified CPU sample inputs for `ref_fn`."""
    # Tier 1: Explicit user/problem hook in ref.py
    if callable(getattr(ref_mod, "sample_inputs", None)):
        fn = getattr(ref_mod, "sample_inputs")
        def _t1(seed: int) -> tuple[Any, ...]:
            v = fn(seed)
            return v if isinstance(v, tuple) else (v,)
        _ = ref_fn(*_t1(0))
        return _t1, "ref.sample_inputs"

    if hasattr(ref_mod, "PROOFLINE_SAMPLE_INPUTS"):
        raw = getattr(ref_mod, "PROOFLINE_SAMPLE_INPUTS")
        if isinstance(raw, str):
            def _t1s(seed: int) -> tuple[Any, ...]:
                torch.manual_seed(seed)
                ns = {"__builtins__": __builtins__, "torch": torch, "math": math, "seed": seed}
                v = eval(raw, ns, ns)
                return v if isinstance(v, tuple) else (v,)
            _ = ref_fn(*_t1s(0))
            return _t1s, "ref.PROOFLINE_SAMPLE_INPUTS"

    # Tier 2: AST shape-unpacking + semantic signature inference
    sig = inspect.signature(ref_fn)
    req_params = [
        name for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    ranks, divisors = _extract_shape_unpackings(ref_src, fn_name)

    def _t2(seed: int) -> tuple[Any, ...]:
        return _infer_arg_spec_and_build(req_params, ranks, divisors, src_text=ref_src, seed=seed)

    # Self-verify inferred inputs against ref_fn on CPU
    try:
        out0 = ref_fn(*_t2(0))
        outs = out0 if isinstance(out0, tuple) else (out0,)
        if all(isinstance(o, torch.Tensor) and torch.isfinite(o).all() for o in outs):
            shapes = [list(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__ for x in _t2(0)]
            return _t2, f"auto_inferred(shapes={shapes})"
    except Exception:
        pass

    # Fallback: try 2D `(9, 32)` float tensors if rank unpacking wasn't found (e.g. pure elementwise ref)
    def _t2_fb(seed: int) -> tuple[Any, ...]:
        gg = torch.Generator().manual_seed(seed)
        return tuple((torch.randn(9, 32, generator=gg) * 0.4).to(torch.bfloat16) for _ in req_params)

    out_fb = ref_fn(*_t2_fb(0))
    outs_fb = out_fb if isinstance(out_fb, tuple) else (out_fb,)
    if all(isinstance(o, torch.Tensor) and torch.isfinite(o).all() for o in outs_fb):
        return _t2_fb, "auto_inferred_2d_fallback([9,32])"

    raise ValueError(
        f"Could not auto-infer valid inputs for '{fn_name}({', '.join(req_params)})'; "
        "pass `--inputs \"(...)\"` or define `sample_inputs(seed)` in ref.py."
    )
