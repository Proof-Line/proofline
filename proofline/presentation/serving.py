"""Decision panels for analytical fit reports with a serving grid."""

from __future__ import annotations

from typing import Any

from proofline.presentation._html import _as_dict, _esc, _kpi_cards_html
from proofline.presentation._numbers import _finite_pos_float, _fmt_num

_LABELS: dict[str, str] = {
    "device": "Device",
    "num_gpus": "GPUs",
    "quant_label": "Precision",
    "fits_vram": "Fits",
    "meets_slo": "SLO",
    "recommended_mode": "Mode",
    "best_prefill_ms": "Prefill (ms)",
    "best_requests_per_s": "Requests/s",
    "best_input_tok_per_s": "Input tok/s",
    "best_output_tok_per_s": "Output tok/s",
    "best_usd_per_1m_input_tokens": "$/1M input",
    "best_usd_per_1m_output_tokens": "$/1M output",
    "tp_degree": "TP",
    "dp_replicas": "DP",
    "vram_weights_GiB": "Weights (GiB)",
    "kv_per_seq_MiB": "KV/seq (MiB)",
    "activation_peak_per_request_MiB": "Peak/request (MiB)",
    "constraint_revision": "Constraint revision",
}


def serving_header(column: str) -> str:
    return f'<th title="{_esc(column)}">{_esc(_LABELS.get(column, column))}</th>'


def _amount(value: Any, suffix: str) -> str:
    return f"{_fmt_num(value, '.6g')} {suffix}" if value is not None else "—"


def serving_panels(payload: dict[str, Any], input_only: bool) -> str:
    """Use the selected outcome, including refined batches and split layouts."""
    mode: str = payload["recommended_mode"]
    split: bool = mode == "pd_disaggregated"
    best: dict[str, Any] = _as_dict(
        payload.get("pd_disaggregated_best" if split else "colocated_best")
    )
    batch: Any = best.get("decode_batch_per_replica" if split else "batch_per_replica")
    maximum: Any = payload.get(
        "max_batch_per_replica", payload.get("max_kv_batch_per_replica")
    )
    unit: str = "input" if input_only else "output"
    rate: Any = payload.get(f"best_{unit}_tok_per_s")
    hourly: Any = payload.get("fleet_hourly_usd")
    price: Any = payload.get(f"best_usd_per_1m_{unit}_tokens")
    meets: bool = bool(payload.get("meets_slo"))
    timed: bool = payload.get("throughput_status") != "no_device_work"
    status: str = (
        "Metadata only"
        if not timed
        else "SLO met"
        if meets
        else ("SLO missed" if payload.get("fits_vram") else "Over capacity")
    )
    metrics: list[tuple[str, Any]] = [
        (
            "Decode batch / replica" if split else "Selected batch / replica",
            batch if meets and timed else "—",
        ),
        (f"Goodput · {unit} tok/s", _fmt_num(rate, ",.1f") if meets and timed else "—"),
        (
            f"$/1M {unit} tok",
            (_fmt_num(price, ".4f") if hourly else "unknown")
            if meets and timed
            else "—",
        ),
        ("Fleet · USD/hour", _fmt_num(hourly) if hourly else "unknown"),
    ]
    fleet: str = f"{payload.get('num_gpus')} × {payload.get('device')}"
    layout: str = f"TP {payload.get('tp_degree')} · DP {payload.get('dp_replicas')}"
    if split:
        layout += f" · {best.get('prefill_gpus')}P + {best.get('decode_gpus')}D"
    rows: list[tuple[str, Any]] = [
        ("Fleet", fleet),
        ("Parallel layout", layout),
        ("Precision", payload.get("quant_label")),
        (
            "Prompt / generation",
            f"{payload.get('prompt_len')} / {payload.get('gen_len')} tokens",
        ),
    ]
    if meets and timed:
        for key in ("TTFT",) if input_only else ("TTFT", "TPOT"):
            latency: str = _amount(best.get(f"{key}_ms"), "ms")
            deadline: str = _amount(payload.get(f"{key.lower()}_slo_ms"), "ms")
            rows.append((key, f"{latency} / {deadline} budget"))
    rows.extend(
        [
            ("Model weights", _amount(payload.get("vram_weights_GiB"), "GiB")),
            ("Max batch / replica", maximum),
        ]
    )
    if "activation_peak_per_request_MiB" in payload:
        rows.append(
            (
                "Peak activations / request",
                _amount(payload["activation_peak_per_request_MiB"], "MiB"),
            )
        )
        if meets and timed:
            rows.append(
                (
                    "Graph requests/s",
                    _fmt_num(payload.get("best_requests_per_s"), ",.1f"),
                )
            )
    else:
        rows.append(
            ("KV cache / sequence", _amount(payload.get("kv_per_seq_MiB"), "MiB"))
        )
    details: str = "".join(
        f"<dt>{label}</dt><dd>{_esc(value)}</dd>" for label, value in rows
    )
    revision: str = (
        f'<div class="revision">{_esc(payload["constraint_revision"])}</div>'
        if payload.get("constraint_revision")
        else ""
    )
    heading: str = {
        "colocated": "Colocated",
        "pd_disaggregated": "Split prefill and decode",
        "prefill_only": "Prefill only",
        "infeasible": "Infeasible",
    }.get(mode, mode)
    return (
        f'<section class="kpis fit-summary">{_kpi_cards_html(metrics)}</section>'
        '<div class="grid2"><section class="card plan">'
        f'<h2>{_esc(heading)} <span class="{"ok" if meets else "warning"}">{status}</span></h2>'
        f"<dl>{details}</dl>{revision}</section>"
        f'<section class="card">{_batch_chart(payload, input_only)}</section></div>'
    )


def _batch_chart(payload: dict[str, Any], input_only: bool) -> str:
    """The refined winner can sit between two points on the published grid."""
    if payload.get("throughput_status") == "no_device_work":
        return (
            "<h2>Metadata-only graph</h2>"
            "This invocation has no device work to time. Memory sizing still accounts "
            "for live tensors; throughput and token cost are inapplicable."
        )
    grid: list[Any] = payload["batch_sweep"]
    best: Any = payload.get("colocated_best")
    points: dict[int, dict[str, Any]] = {
        row["batch_per_replica"]: row
        for row in [*grid, best]
        if isinstance(row, dict) and isinstance(row.get("batch_per_replica"), int)
    }
    if not points:
        message: str = (
            "Weights and one request exceed the available memory budget."
            if payload.get("fits_vram") is False
            else "No batch measurements supplied."
        )
        offload: dict[str, Any] = _as_dict(payload.get("moe_offload"))
        if offload:
            tiered: str = (
                "Fits" if offload.get("fits_tiered_vram_plus_host") else "Over capacity"
            )
            host: str = _amount(offload.get("host_ram_required_GiB"), "GiB")
            pool: str = _amount(offload.get("routed_expert_pool_GiB"), "GiB")
            message += (
                f"<h2>Expert offload · {tiered}</h2>"
                f"Expert pool: {_esc(pool)} · Required host RAM: {_esc(host)}"
            )
        return f"<h2>Batch capacity</h2>{message}"
    metric: str = "input_tok_per_s" if input_only else "output_tok_per_s"
    rates: dict[int, float] = {
        batch: _finite_pos_float(row.get(metric)) or 0.0
        for batch, row in points.items()
    }
    peak: float = max(rates.values()) or 1.0
    rows: list[str] = []
    for batch, row in sorted(points.items()):
        selected: bool = (
            row is best and payload.get("recommended_mode") != "pd_disaggregated"
        )
        status: str = (
            "Selected" if selected else ("Pass" if row.get("meets_slo") else "Miss")
        )
        tpot: str = (
            ""
            if input_only
            else f"<td>{_esc(_fmt_num(row.get('TPOT_ms'), '.6g'))}</td>"
        )
        rows.append(
            f'<tr class="{status.lower()}"><th scope="row">{_esc(batch)}</th>'
            f"<td>{_esc(_fmt_num(row.get('TTFT_ms'), '.6g'))}</td>{tpot}"
            f'<td class="rate" style="--rate:{rates[batch] / peak:.3%}">{rates[batch]:,.1f}</td>'
            f"<td>{status}</td></tr>"
        )
    header: str = "" if input_only else "<th>TPOT (ms)</th>"
    unit: str = "Input" if input_only else "Output"
    split: Any = payload.get("pd_disaggregated_best")
    note: str = ""
    if not input_only and isinstance(split, dict):
        label: str = (
            "Selected split"
            if payload.get("recommended_mode") == "pd_disaggregated"
            else "Alternative split"
        )
        note = (
            f"<p>{label}: {_esc(split.get('prefill_gpus'))}P + {_esc(split.get('decode_gpus'))}D"
            f" · {_esc(split.get('output_tok_per_s'))} output tok/s</p>"
        )
    title: str = "Prefill" if input_only else "Colocated"
    limits: str = f"TTFT ≤ {_esc(_amount(payload.get('ttft_slo_ms'), 'ms'))}"
    if not input_only:
        limits += f" · TPOT ≤ {_esc(_amount(payload.get('tpot_slo_ms'), 'ms'))}"
    return (
        f"<h2>{title} throughput by batch per replica</h2><p>{limits}</p>{note}"
        '<div class="tbl-wrap batch"><table><thead><tr><th>Batch</th><th>TTFT (ms)</th>'
        f"{header}<th>{unit} tok/s</th><th>SLO</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )
