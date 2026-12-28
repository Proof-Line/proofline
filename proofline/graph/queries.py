"""Stage analysis and hardware ranking on linked inputs, without an eager framework import."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from proofline._native import analysis, stages
from proofline.config import Configuration, current_config, use_config
from proofline.graph.ir import ComputeDAG
from proofline.graph.semantic import graph_input
from proofline.graph.stage_checks import StageCapture, check_dag, prepare
from proofline.graph.stages import stage_policy, stage_target
from proofline.graph.trace import TraceResult
from proofline.hardware.devices import GPU, _dtype_key
from proofline.host.ir import SemanticInput, physical

if TYPE_CHECKING:
    import torch

    from proofline.graph.custom_ops import CustomModuleSpec, CustomOpSpec
    from proofline.graph.meta_inputs import TensorInputs


def analyze(
    model: torch.nn.Module | SemanticInput | ComputeDAG | TraceResult,
    input_shape: Any,
    gpu: Any,
    warmup: bool = True,
    quiet: bool = True,
    dtype: Any = "fp32",
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec]
    | Sequence[CustomModuleSpec]
    | None = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
    include_dequant: bool = False,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> dict[str, Any]:
    """Evaluate a live invocation, saved input or graph.

    The batch, prompt and context axes specialize symbolic declarations.
    A sampled invocation retains its recorded shapes and control flow.
    """
    del warmup
    with physical(gpu) as target:
        subject: SemanticInput = graph_input(
            model,
            input_shape,
            dtype=dtype,
            gpu=target.gpu,
            custom_ops=custom_ops,
            custom_modules=custom_modules,
            enable_custom_ops=enable_custom_ops,
            eval_mode=eval_mode,
        )
        return report_from_dag(
            subject,
            target.gpu,
            dtype=dtype,
            quiet=quiet,
            include_dequant=include_dequant,
            training=not eval_mode,
            batch_size=batch_size,
            prompt_len=prompt_len,
            context_len=context_len,
        )


def report_from_dag(
    dag: ComputeDAG | TraceResult | SemanticInput,
    gpu: Any,
    dtype: Any = None,
    quiet: bool = True,
    *,
    include_dequant: bool = False,
    training: bool = False,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> dict[str, Any]:
    """Evaluate a bound program or an observed path with its native stage policy.

    Semantic inputs can retarget floating widths. Raw mutable DAGs retain
    their trace execution dtype. Incomplete paths report prefix diagnostics.
    """
    _, out = check_dag(
        dag,
        gpu,
        dtype,
        include_dequant=include_dequant,
        training=training,
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
    )
    if not quiet:
        print(
            f"ok={out['ok']} dtype={out['dtype']} kernels={out['n_kernels']} "
            f"(views={out['n_view_ops']}) stages={out['n_stages']} W={out['W_GFLOP']:.3f} GFLOP "
            f"Q_fused={out['Q_fused_MB']:.2f} MB (unfused={out['Q_unfused_MB']:.2f} MB) "
            f"AI={out['arithmetic_intensity']:.1f} FLOP/B"
        )
        if out["error"]:
            print("  trace error:", out["error"])
        for caveat in out["runtime_caveats"]:
            print("  Note:", caveat)
        print(
            "  T_stage_fwd {:.1f} us | T_stage_train {:.1f} us | T_abs_floor {:.1f} us | T_eager {:.1f} us | binding={}".format(
                out["T_stage_fwd_us"],
                out["T_stage_train_us"],
                out["T_abs_floor_fwd_us"],
                out["T_eager_us"],
                out["binding"],
            )
        )
    return out


def target_batches(
    devices: Sequence[Any], operation: str
) -> dict[Configuration, list[tuple[int, GPU]]]:
    """Partition independent machine bindings into reusable native projection batches."""
    # Resolve each target from the caller's snapshot. A native batch shares
    # one format vocabulary; retain caller order across independent batches.
    groups: dict[Configuration, list[tuple[int, GPU]]] = {}
    for index, device in enumerate(devices):
        with physical(device) as target:
            if target.count != 1:
                raise ValueError(
                    f"{operation} expects individual devices, received {device!r}"
                )
            groups.setdefault(current_config(), []).append((index, target.gpu))
    return groups


def reports_from_dag(
    dag: ComputeDAG | TraceResult | SemanticInput,
    devices: Sequence[Any],
    dtype: Any = None,
    *,
    training: bool = False,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
) -> list[dict[str, Any]]:
    """Replay the same stage trace on a batch of devices, retaining order and duplicates.

    The result has the shape of one report_from_dag() per device. A partial input
    retains its prefix diagnostics on each target; no Python forward is executed.
    """
    groups = target_batches(devices, "reports_from_dag")
    ordered: list[dict[str, Any]] = [{}] * len(devices)
    for config, batch in groups.items():
        with use_config(config):
            captured: StageCapture = prepare(
                dag,
                dtype,
                training=training,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
            )
            machines: list[stages.Machine] = [
                stage_target(device, captured.layout) for _, device in batch
            ]
            results: list[analysis.TraceCheck] = analysis.check_targets(
                captured.trace, machines, stage_policy(), captured.trace_error
            )
            for (index, device), result in zip(batch, results, strict=True):
                ordered[index] = captured.report(result, gpu=device)
    return ordered


# ---------------------------------------------------------------- ranking
def compare_models(
    models: Mapping[str, torch.nn.Module | ComputeDAG | SemanticInput | TraceResult]
    | Sequence[torch.nn.Module | ComputeDAG | SemanticInput | TraceResult],
    input_shape: TensorInputs | None,
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = "fp32",
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec]
    | Sequence[CustomModuleSpec]
    | None = None,
) -> list[dict[str, Any]]:
    """Trace multiple models and rank by requested floor key."""
    if not isinstance(models, Mapping):
        names = names or [f"m{i}" for i in range(len(models))]
        models = dict(zip(names, models))

    metric: analysis.RankingMetric = {
        "eager": analysis.RankingMetric.EAGER,
        "stage_train": analysis.RankingMetric.TRAIN,
        "abs_floor": analysis.RankingMetric.ABSOLUTE,
    }.get(use, analysis.RankingMetric.FORWARD)
    labels: list[str] = list(models)
    with physical(gpu) as target:
        captures: list[StageCapture] = [
            prepare(
                graph_input(
                    model,
                    input_shape,
                    dtype=dtype,
                    gpu=target.gpu,
                    custom_ops=custom_ops,
                    custom_modules=custom_modules,
                    eval_mode=use != "stage_train",
                ),
                dtype,
                training=use == "stage_train",
            )
            for model in models.values()
        ]
        ranked: list[analysis.RankedCheck] = analysis.check_models(
            [capture.request(target.gpu) for capture in captures],
            stage_policy(),
            metric,
        )
        return [
            {
                **captures[row.index].report(row.result, gpu=target.gpu),
                "name": labels[row.index],
                "sort_val": row.seconds * 1e6,
                "vs_best": row.relative_to_best,
            }
            for row in ranked
        ]


def _format_input_spec(spec: Any) -> str:
    if hasattr(spec, "shape") and hasattr(spec, "dtype"):
        dt = str(spec.dtype).replace("torch.", "")
        return f"{tuple(spec.shape)}:{dt}"
    if isinstance(spec, Mapping):
        return (
            "{"
            + ", ".join(f"{k}={_format_input_spec(v)}" for k, v in spec.items())
            + "}"
        )
    if isinstance(spec, (tuple, list)):
        if spec and all(
            isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in spec
        ):
            return str(tuple(int(x) for x in spec))
        return "(" + ", ".join(_format_input_spec(v) for v in spec) + ")"
    return str(spec)


def print_compare(
    models: Mapping[str, torch.nn.Module | ComputeDAG | SemanticInput | TraceResult]
    | Sequence[torch.nn.Module | ComputeDAG | SemanticInput | TraceResult],
    input_shape: Any,
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = "fp32",
    phase: str = "both",
) -> list[dict[str, Any]]:
    rows = compare_models(models, input_shape, gpu, names=names, use=use, dtype=dtype)
    dt_str = rows[0]["dtype"] if rows and "dtype" in rows[0] else _dtype_key(dtype)
    col_w = min(36, max(16, max((len(str(r["name"])) for r in rows), default=16)))
    print(gpu)
    print(
        f"input {_format_input_spec(input_shape)} | dtype={dt_str} | ranked by T_{use} (lower = faster floor)"
    )
    print()
    from proofline.graph.phase import Phase

    if phase not in ("decode", "prefill") and Phase.parse(phase) is Phase.FORWARD:
        hdr = f"%-{col_w}s %10s %10s %7s %7s %8s %9s %7s %8s"
        print(
            hdr
            % (
                "model",
                "T_fwd(us)",
                "T_eag(us)",
                "vsBest",
                "stages",
                "W(GF)",
                "Q_f(MB)",
                "AI",
                "binding",
            )
        )
        print("-" * (col_w + 76))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("{:6.2f}x".format(r["vs_best"])) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %7s %7d %8.3f %9.2f %7.1f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["arithmetic_intensity"],
                    r["binding"],
                    mark,
                )
            )
    else:
        hdr = f"%-{col_w}s %10s %10s %10s %7s %7s %8s %9s %8s"
        print(
            hdr
            % (
                "model",
                "T_fwd(us)",
                "T_trn(us)",
                "T_eag(us)",
                "vsBest",
                "stages",
                "W(GF)",
                "Q_f(MB)",
                "binding",
            )
        )
        print("-" * (col_w + 80))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("{:6.2f}x".format(r["vs_best"])) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %10.1f %7s %7d %8.3f %9.2f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_stage_train_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["binding"],
                    mark,
                )
            )
    failed = [r for r in rows if not r["ok"]]
    if failed:
        print(f"\n* trace failed on {len(failed)} model(s):")
        for r in failed:
            print(
                "  - {}: {}".format(
                    r["name"],
                    r.get("error") or "unsupported op during meta/FakeTensor trace",
                )
            )
    return rows
