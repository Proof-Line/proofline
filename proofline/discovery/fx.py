"""Live PyTorch FX lowering, parity and recurrence detection."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

from proofline._utils import strict_float as _strict_float
from proofline.discovery.policies import ALGEBRA, api_flag
from proofline.discovery.recurrence import analyze_semiring_and_recurrence
from proofline.discovery.stability import (
    _norm_dtype,
)
from proofline.discovery.target import Target, study_target
from proofline.hardware.devices import GPU


def _pure_call(module: Any, args: tuple[Any, ...]) -> tuple[bool, Any]:
    """A pure FX listing cannot account for a write that tracing missed."""
    import torch

    from proofline._tensor_snapshot import _CallState, _copy_operands
    from proofline.compiler.fx_rewrites import _copy_state, _isolated_rng

    with _isolated_rng(), torch.inference_mode(False), torch.no_grad():
        private = _copy_state(module)
        inputs = _copy_operands(args)
        before = _CallState(private, inputs)
        py, cpu = random.getstate(), torch.get_rng_state()
        output = private(*inputs)
        clean = (
            py == random.getstate()
            and torch.equal(cpu, torch.get_rng_state())
            and before.unchanged()
        )
        return clean, output


def _cpu_trace(model: Any, example_input: Any) -> tuple[Any, Any, tuple[Any, ...], bool, Any]:
    """Capture on private FP32 CPU state; these discovery passes require a pure graph."""
    import torch

    from proofline.compiler.fx_rewrites import (
        _check_capture,
        _cpu_state,
        _detach_inputs,
        _propagate_shapes,
        _trace_snapshot,
    )
    from proofline.semantics import Effect, capture_fx

    if torch.is_tensor(example_input):
        example_input = (example_input,)
    elif not isinstance(example_input, (tuple, list)):
        raise ValueError("example_input must be a torch.Tensor or tuple/list of tensors")
    if not example_input:
        raise ValueError("example_input sequence must not be empty")
    raw = tuple(example_input)
    args = _detach_inputs(raw, cpu=True, fp32=True)
    original = _cpu_state(model, raw, fp32=True).eval()
    graph = _trace_snapshot(original, inputs=args)
    pure = all(op.effect == Effect.PURE for op in capture_fx(graph).operations)
    reference = None
    if pure:
        pure, reference = _pure_call(original, args)
    if pure:
        # Casting both sides to FP32 can hide the same branch or write.
        # Compare source and trace *at* the supplied dtypes as well, not
        # the rounded FP32 result against a higher-precision result.
        if any(
            torch.is_tensor(t) and t.is_floating_point() and t.dtype != torch.float32
            for t in (*raw, *model.parameters(), *model.buffers())
        ):
            _check_capture(
                _cpu_state(model, raw, fp32=False), graph, _detach_inputs(raw, cpu=True),
            )
        _check_capture(original, graph, args)
        _propagate_shapes(graph, args)
    return original, graph, args, pure, reference


def discover_fx_rewrites(
    model: Any,
    example_input: Any,
    gpu: Target = None,
    *,
    dtype: str | None = None,
    verify_numeric: bool | None = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Discover & lower high-leverage exact algebraic rewrites on a real `torch.nn.Module`.

    Applies semantics-preserving rewrites beyond `canonical.optimize_fx_module`:
      1. MLA / Bilinear Weight Absorption:
         `matmul(Linear_Q(X), Linear_K(C).transpose(-1, -2))` -> `Linear_abs(X) @ C.transpose(-1, -2)`
         when `Linear_K` has no bias and absorption reduces FLOPs/HBM (eval mode).
      2. LoRA / Additive Linear Branch Merge:
         `Linear_base(X) + Linear_B(Linear_A(X))` -> single `Linear_merged(X)` with
         `W' = W_base + W_B @ W_A` (exact bias handling), plus `Linear_1(X) + Linear_2(X)`.
      3. RMSNorm / LayerNorm Affine (`gamma`, `beta`) Absorption into Downstream `nn.Linear`:
         Absorbs `gamma` into `W' = W * gamma[None, :]` and `beta` into `b' = b + beta @ W^T`,
         removing affine weights from the norm module (`elementwise_affine=False`).
      4. Chains into `canonical.optimize_fx_module` (BN fold, zero/one elim, CSE, 2D matmul chain,
         shared-input horizontal Linear fusion).
      5. Runs real CPU FP32 numerical parity witness comparing original vs rewritten `GraphModule`.
    """
    from proofline._tensor_snapshot import _copy_operands
    from proofline.compiler.fx_rewrites import (
        _copy_state,
        _isolated_rng,
        optimize_fx_module,
    )
    from proofline.discovery.fx_passes import RewriteSession
    from proofline.graph.meter import analyze
    from proofline.graph.trace import require_complete_report

    with study_target(gpu) as target, _isolated_rng():
        dev: GPU = target.gpu
        dk = _norm_dtype(dtype)
        verify_numeric = api_flag("verify_numeric", verify_numeric)
        rtol = ALGEBRA["fx"]["rtol"] if rtol is None else rtol
        atol = ALGEBRA["fx"]["atol"] if atol is None else atol
        _strict_float(rtol, "rtol", min_val=0.0)
        _strict_float(atol, "atol", min_val=0.0)

        orig_model, gm, ex_args, pure, y_ref = _cpu_trace(model, example_input)

        def cost(module):
            inputs = _copy_operands(ex_args)
            result = analyze(_copy_state(module), inputs if len(inputs) > 1 else inputs[0], dev, quiet=True, dtype=dk)
            require_complete_report(result)
            return result

        before_cost = cost(orig_model)
        policy: Mapping[str, Any] = ALGEBRA["fx"]
        session = RewriteSession(gm, policy["absorption_ratio"])
        canonical_stats: dict[str, Any] = {}
        if pure:
            # These passes bake weights and use FX's effect-unaware DCE.
            session.apply(policy["passes"])
            if len(ex_args) == 1 and policy["chain_canonical"]:
                gm, canonical_stats = optimize_fx_module(gm, ex_args[0])
            # The final program must also be pure, even when callers opt
            # out of comparing values. Never probe the returned instance.
            pure, y_opt = _pure_call(gm, ex_args)
        after_cost = cost(gm) if pure else before_cost

        parity: dict[str, Any] = {"checked": False}
        if pure and verify_numeric:
            from proofline.experiments.measurement.parity import _compare_output_trees

            witness = _compare_output_trees(
                y_ref, y_opt, rtol=rtol, atol=atol, require_dtype_match=True
            )
            parity = {
                "checked": True,
                "passed": witness["passed"],
                "reason": witness["reason"],
                "max_abs_diff_fp32": witness["max_abs_diff"],
                "max_rel_diff_fp32": witness["max_rel_diff"],
                "rtol": rtol,
                "atol": atol,
            }

        b_fl = float(before_cost["W_GFLOP"]) * 1e9
        a_fl = float(after_cost["W_GFLOP"]) * 1e9
        b_io = float(before_cost["Q_fused_MB"]) * 1e6
        a_io = float(after_cost["Q_fused_MB"]) * 1e6
        b_us = float(before_cost["T_stage_fwd_us"])
        a_us = float(after_cost["T_stage_fwd_us"])

        # Safety gate: never promote a rewritten FX graph if symbolic tracing unpacked a C++ fast-path
        # (e.g. TransformerEncoderLayer) and made the modeled latency floor strictly worse, or failed parity.
        parity_ok = (not parity.get("checked")) or bool(parity.get("passed"))
        regressed = not pure or (a_us > b_us * policy["promotion_ratio"]) or (not parity_ok)
        returned_mod: Any = orig_model if regressed else gm
        kept_reason = None
        if not pure:
            kept_reason = "fx_effect_barrier"
        elif not parity_ok:
            kept_reason = "numerical_parity_failed"
        elif a_us > b_us * policy["promotion_ratio"]:
            kept_reason = "fx_symbolic_trace_regressed_floor"

        report = {
            "kind": "fx_algebraic_discovery",
            "device": dev.name,
            "dtype": dk,
            "promoted": not regressed,
            "kept_original_reason": kept_reason,
            "counts": {
                "mla_weight_absorptions": session.n_mla,
                "mla_output_absorptions": session.n_mla_out,
                "scalar_scale_absorptions": session.n_scale_absorb,
                "lora_or_distributive_merges": session.n_lora,
                "consecutive_linear_chain_collapses": session.n_linear_chain,
                "residual_identity_folds": session.n_res_id,
                "norm_affine_absorptions": session.n_norm_absorb,
                **canonical_stats,
            },
            "rewrites_applied": session.rewrites,
            "before": {
                "flops": b_fl,
                "bytes_moved": b_io,
                "kernels": int(before_cost["n_kernels"]),
                "floor_us": round(b_us, 4),
            },
            "after": {
                "flops": a_fl,
                "bytes_moved": a_io,
                "kernels": int(after_cost["n_kernels"]),
                "floor_us": round(a_us, 4),
            },
            "flop_reduction_x": round(b_fl / max(a_fl, 1.0), 4),
            "bytes_reduction_x": round(b_io / max(a_io, 1.0), 4),
            "speedup_est_x": round(b_us / max(a_us, 1e-9), 4),
            "numerical_parity": parity,
        }
        report.update(target.identity())
        return returned_mod, report


def detect_recurrence_semiring_in_module(
    model: Any,
    example_input: Any,
    gpu: Target = None,
    *,
    dtype: str | None = None,
    emit_scaffold: bool | None = None,
) -> dict[str, Any]:
    """Trace an unrolled PyTorch recurrent `nn.Module` via FX and automatically classify semiring associativity.

    Inspects the longest sequential data-dependency spine in the traced FX graph:
      - Strictly affine/linear state updates (`add`, `sub`, `mul`, `matmul`, `bmm`, `linear`, views)
        -> certifies `associative=True` and derives Blelloch O(log T) + Chunkwise SSD Dual speedup.
      - Any nonlinear op on the state spine (`tanh`, `sigmoid`, `relu`, `silu`, `gelu`, `softmax`,
        `layer_norm`, `rms_norm`, `clamp`, `exp`, `div`) -> certifies `associative=False`, pinpoints
        the exact blocking FX node(s), and routes honestly to `persistent_megakernel`.
    """
    from torch import fx, nn

    from proofline.compiler.fx_rewrites import _isolated_rng

    with study_target(gpu) as target, _isolated_rng():
        dev: GPU = target.gpu
        dk = _norm_dtype(dtype)
        _, gm, _, pure, _ = _cpu_trace(model, example_input)
        if not pure:
            raise ValueError("Cannot classify a recurrence across FX effects or opaque operations")
        modules = dict(gm.named_modules())

        _NONLINEAR_NAMES: frozenset[str] = frozenset(ALGEBRA["fx"]["nonlinear_names"])
        _NONLINEAR_MODS: tuple[type[nn.Module], ...] = (nn.Tanh, nn.Sigmoid, nn.ReLU, nn.SiLU, nn.GELU, nn.Softmax, nn.LayerNorm)
        rmsnorm_cls = getattr(nn, "RMSNorm", None)
        if rmsnorm_cls is not None:
            _NONLINEAR_MODS = (*_NONLINEAR_MODS, rmsnorm_cls)

        # Longest-path DP over FX DAG to extract the dominant sequential state spine,
        # PLUS backward reachability from all output nodes so parallel nonlinear branches are never missed.
        dist: dict[fx.Node, int] = {}
        pred: dict[fx.Node, fx.Node | None] = {}
        output_nodes: list[fx.Node] = []
        for nd in gm.graph.nodes:
            if nd.op in ("placeholder", "get_attr"):
                dist[nd] = 0
                pred[nd] = None
                continue
            if nd.op == "output":
                output_nodes.append(nd)
                continue
            parents = [a for a in nd.all_input_nodes if a in dist]
            if not parents:
                dist[nd] = 1
                pred[nd] = None
            else:
                best_p = max(parents, key=lambda p_n: dist[p_n])
                dist[nd] = dist[best_p] + 1
                pred[nd] = best_p

        if not dist:
            raise ValueError("Traced FX graph has no computation nodes")
        end_nd = max(dist.keys(), key=lambda n: dist[n])
        spine: list[fx.Node] = []
        cur: fx.Node | None = end_nd
        while cur is not None:
            if cur.op not in ("placeholder", "get_attr"):
                spine.append(cur)
            cur = pred.get(cur)
        spine.reverse()

        reachable: set[fx.Node] = set()
        stack = list(output_nodes)
        while stack:
            cur_n = stack.pop()
            for inp_n in cur_n.all_input_nodes:
                if inp_n not in reachable and inp_n.op not in ("placeholder", "get_attr"):
                    reachable.add(inp_n)
                    stack.append(inp_n)
        ordered_active = [nd for nd in gm.graph.nodes if nd in reachable]

        blockers: list[dict[str, str]] = []
        affine_ops = 0
        for nd in ordered_active:
            if nd.op == "call_module":
                mod = modules.get(str(nd.target))
                if isinstance(mod, _NONLINEAR_MODS):
                    blockers.append({"node": nd.name, "op": type(mod).__name__})
                elif isinstance(mod, nn.Linear) and nd in spine:
                    affine_ops += 1
            elif nd.op in ("call_function", "call_method"):
                tname = str(getattr(nd.target, "__name__", nd.target)).lower().split(".")[-1].rstrip("_")
                if tname in _NONLINEAR_NAMES:
                    blockers.append({"node": nd.name, "op": tname})
                elif tname in ("add", "sub", "mul", "matmul", "bmm", "mm", "linear", "addmm") and nd in spine:
                    affine_ops += 1

        # Infer state dims from end_nd tensor_meta
        tm_end = end_nd.meta.get("tensor_meta")
        shp = tuple(int(s) for s in tm_end.shape) if tm_end is not None and hasattr(tm_end, "shape") else (1, 64)
        bsz = max(1, shp[0] if len(shp) >= 2 else 1)
        d_hid = max(1, shp[-1] if shp else 64)
        is_recurrent = affine_ops >= 3 or len(spine) >= 4
        eff_steps = max(2, affine_ops // 2 if affine_ops >= 4 else len(spine))

        if blockers:
            sem_rep = analyze_semiring_and_recurrence(
                "nonlinear_recurrence",
                target,
                dtype=dk,
                batch=bsz,
                seq_len=eff_steps,
                hidden_dim=d_hid,
                emit_scaffold=False,
            )
            return {
                **sem_rep,
                "kind": "fx_recurrence_semiring_detection",
                "is_multi_step_recurrence": is_recurrent,
                "spine_length": len(spine),
                "affine_ops_on_spine": affine_ops,
                "nonlinear_blockers": blockers,
                "first_blocking_op": blockers[0],
            }

        if not is_recurrent:
            return {
                "kind": "fx_recurrence_semiring_detection",
                **target.identity(),
                "device": dev.name,
                "dtype": dk,
                "associative": False,
                "exact_parallel_scan_possible": False,
                "is_multi_step_recurrence": False,
                "spine_length": len(spine),
                "affine_ops_on_spine": affine_ops,
                "nonlinear_blockers": [],
                "first_blocking_op": None,
                "recommended_exact_strategy": "no_multi_step_recurrence_detected",
            }

        sem_rep = analyze_semiring_and_recurrence(
            "linear_recurrence",
            target,
            dtype=dk,
            batch=bsz,
            seq_len=eff_steps,
            hidden_dim=d_hid,
            state_dim=min(64, d_hid),
            emit_scaffold=emit_scaffold,
        )
        return {
            **sem_rep,
            "kind": "fx_recurrence_semiring_detection",
            "is_multi_step_recurrence": True,
            "spine_length": len(spine),
            "affine_ops_on_spine": affine_ops,
            "nonlinear_blockers": [],
            "first_blocking_op": None,
        }
