"""Pillar 4: Joint Polyhedral/MILP Scheduling & Hardware-Aware Architecture Inverse Design (Q^-1).

Implements the exact-rational Python engines paired with
`proofs/InverseDesignAndPolyhedral.lean`:

1. **Joint Fusion + Rematerialization + Polyhedral Stage Scheduling**
   (`verify_polyhedral_schedule`, `solve_joint_fusion_schedule`):
   - Exact polyhedral dependence legality `stage[dst] >= stage[src] + (1 - fuse[e])`,
     fused-stage convexity, and quotient acyclicity verification.
   - Exact MILP formulation solved via lazy `z3.Optimize` (using exact `z3.Q` rationals,
     zero float-string approximations) when `use_z3=True` and `z3` is installed, with a
     100% pure-Python exact Branch-and-Bound + valid LP/Lagrangian relaxation lower bound
     fallback so it works identically with zero external dependencies.
   - Emits `WallVector8` (from `proofline.graph.comparability`) and an exact rational
     `[num, den]` witness dict directly consumable by Pillar 5 certificates.

2. **Hardware-Aware Architecture Inverse Design `Q^-1(Phi, constraints)`**
   (`synthesize_architecture`):
   - Searches valid MHA, GQA, MLA, MoE, and looped-recurrent (`recurrent_steps K >= 1`)
     architectures within +/-10% of `param_budget_b` with exact head divisibility.
   - Evaluates `(step_latency_ms, peak_vram_gib, kv_cache_gib, arithmetic_intensity,
     ridge_utilization, usd_per_1m_tok)` on any Proofline `GPU`, preset name, or
     duck-typed device spec, filters VRAM-feasible designs, extracts the certified
     Pareto-undominated frontier via `proofline.graph.comparability.certified_pareto_frontier`,
     and diagnoses which physical hardware wall (`HBM`, `TC`, `VRAM`) each architecture sits on.

Zero top-level external dependencies (`z3`, `numpy`, `torch` are NEVER imported at module
import time; `z3` is imported lazily only inside Z3 MILP routines).
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from proofline.graph.comparability import (
    BoundTier,
    IntervalCert,
    MultiObjCert,
    ParetoDominanceCert,
    WallVector8,
    certified_pareto_frontier,
    to_fraction,
)

# ============================================================================
# Exact Rational & Optional Z3 Helpers
# ============================================================================

_GIB = float(1024**3)
_DTYPE_BYTES: dict[str, float] = {
    "fp64": 8.0,
    "float64": 8.0,
    "fp32": 4.0,
    "float32": 4.0,
    "tf32": 4.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "fp8": 1.0,
    "e4m3": 1.0,
    "e5m2": 1.0,
    "int8": 1.0,
    "fp4": 0.5,
    "int4": 0.5,
    "nf4": 0.5,
}


def _frac_pair(val: Fraction) -> list[int]:
    return [val.numerator, val.denominator]


def _dtype_bytes(dtype: str) -> float:
    key = str(dtype).strip().lower()
    if key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_BYTES)}")
    return _DTYPE_BYTES[key]


def _try_import_z3() -> Any | None:
    try:
        import z3  # type: ignore

        return z3
    except Exception:
        return None


def _z3_q(z3_mod: Any, val: Fraction) -> Any:
    return z3_mod.Q(val.numerator, val.denominator)


def _z3_val_to_frac(v: Any) -> Fraction:
    if hasattr(v, "as_fraction"):
        return v.as_fraction()
    if hasattr(v, "as_long"):
        return Fraction(int(v.as_long()), 1)
    return Fraction(str(v))


# ============================================================================
# Hardware Resolution (Proofline GPU, Presets, or Duck-Typed Specs)
# ============================================================================


@dataclass(frozen=True)
class HardwareSpec:
    """Normalized physical hardware constants for scheduling and inverse design."""

    name: str
    F_bf16: float
    BW: float
    sram_bytes: float
    sm_sram_bytes: float
    vram_bytes: float
    usable_vram_bytes: float
    hourly_usd: float
    tau_graph: float
    sm_count: int = 1
    F_fp8: float | None = None
    F_fp32: float | None = None
    F_fp4: float | None = None
    supports_fp8: bool = True
    supports_fp4: bool = False
    l2_bw_bps: float = 0.0

    def peak_flops(self, dtype: str = "bf16") -> float:
        key = str(dtype).strip().lower()
        if key in ("fp32", "float32", "fp64", "float64"):
            return self.F_fp32 if (self.F_fp32 and self.F_fp32 > 0) else self.F_bf16 * 0.5
        if key in ("fp8", "e4m3", "e5m2", "int8"):
            if self.supports_fp8 and self.F_fp8 and self.F_fp8 > 0:
                return self.F_fp8
            return self.F_bf16
        if key in ("fp4", "int4", "nf4"):
            if self.supports_fp4 and self.F_fp4 and self.F_fp4 > 0:
                return self.F_fp4
            if self.supports_fp8 and self.F_fp8 and self.F_fp8 > 0:
                return self.F_fp8
            return self.F_bf16
        return self.F_bf16

    def ridge_point(self, dtype: str = "bf16") -> float:
        return self.peak_flops(dtype) / self.BW

    @property
    def usable_vram_gib(self) -> float:
        return self.usable_vram_bytes / _GIB

    @property
    def default_sram_budget_bytes(self) -> float:
        if self.sram_bytes > 0:
            return self.sram_bytes
        if self.sm_sram_bytes > 0:
            return self.sm_sram_bytes * max(1, self.sm_count)
        return 32.0 * 1024.0 * 1024.0


def _hardware_from_mapping(row: Mapping[str, Any], defaults: Mapping[str, Any]) -> HardwareSpec:
    name = str(row.get("name", "custom_gpu"))
    f_bf16 = float(row["F"])
    bw = float(row["BW"])
    if f_bf16 <= 0 or bw <= 0:
        raise ValueError(f"Hardware F and BW must be positive, got F={f_bf16}, BW={bw}")
    sm_count = max(1, int(row.get("sm_count", 1)))
    smem_kb = float(row.get("smem_per_sm_kb", defaults.get("smem_per_sm_kb", 128.0)))
    sm_sram = float(row.get("sm_sram_bytes", smem_kb * 1024.0))
    sram = float(row.get("sram_bytes", 0.0))
    vram_gb = float(row.get("vram_gb", defaults.get("vram_gb", 80.0)))
    usable_gb_raw = row.get("usable_vram_gb", None)
    usable_gb = vram_gb if usable_gb_raw is None else min(vram_gb, float(usable_gb_raw))
    hourly_usd = float(row.get("hourly_usd", defaults.get("hourly_usd", 0.0)))
    tau_graph = float(row.get("tau_graph", defaults.get("tau_graph", 1.0e-6)))
    l2_bw_gbs = row.get("l2_bw_gbs", None)
    return HardwareSpec(
        name=name,
        F_bf16=f_bf16,
        BW=bw,
        sram_bytes=sram,
        sm_sram_bytes=sm_sram,
        vram_bytes=vram_gb * _GIB,
        usable_vram_bytes=usable_gb * _GIB,
        hourly_usd=hourly_usd,
        tau_graph=tau_graph,
        sm_count=sm_count,
        F_fp8=float(row["F_fp8"]) if row.get("F_fp8") is not None else None,
        F_fp32=float(row["F_fp32"]) if row.get("F_fp32") is not None else None,
        F_fp4=float(row["F_fp4"]) if row.get("F_fp4") is not None else None,
        supports_fp8=bool(row.get("supports_fp8", defaults.get("supports_fp8", True))),
        supports_fp4=bool(row.get("supports_fp4", defaults.get("supports_fp4", False))),
        l2_bw_bps=float(l2_bw_gbs) * 1e9 if l2_bw_gbs is not None else 0.0,
    )


def resolve_hardware_spec(gpu: Any) -> HardwareSpec:
    """Resolve a Proofline `GPU`, preset name string, dict, or duck-typed device spec."""
    if isinstance(gpu, HardwareSpec):
        return gpu

    if isinstance(gpu, str):
        key = gpu.strip()
        # First try native Proofline preset resolution if available.
        try:
            from proofline.hardware.devices import parse_device_spec  # type: ignore

            dev, count = parse_device_spec(key)
            spec = resolve_hardware_spec(dev)
            if count > 1:
                return HardwareSpec(
                    name=f"{count}x{spec.name}",
                    F_bf16=spec.F_bf16 * count,
                    BW=spec.BW * count,
                    sram_bytes=spec.sram_bytes * count,
                    sm_sram_bytes=spec.sm_sram_bytes,
                    vram_bytes=spec.vram_bytes * count,
                    usable_vram_bytes=spec.usable_vram_bytes * count,
                    hourly_usd=spec.hourly_usd * count,
                    tau_graph=spec.tau_graph,
                    sm_count=spec.sm_count * count,
                    F_fp8=(spec.F_fp8 * count) if spec.F_fp8 else None,
                    F_fp32=(spec.F_fp32 * count) if spec.F_fp32 else None,
                    F_fp4=(spec.F_fp4 * count) if spec.F_fp4 else None,
                    supports_fp8=spec.supports_fp8,
                    supports_fp4=spec.supports_fp4,
                    l2_bw_bps=spec.l2_bw_bps * count,
                )
            return spec
        except Exception:
            pass

        # Pure-Python catalog fallback (works with zero `_native` binary).
        from proofline.config import catalog, settings

        devices = catalog("devices")
        hw_defaults = settings("hardware")
        norm = key.lower().replace("-", "_")
        if key in devices:
            return _hardware_from_mapping(devices[key], hw_defaults)
        if norm in devices:
            return _hardware_from_mapping(devices[norm], hw_defaults)
        raise KeyError(f"Unknown GPU preset {gpu!r}; available presets include {sorted(devices)[:12]}")

    if isinstance(gpu, Mapping):
        return _hardware_from_mapping(gpu, {})

    # Duck-typed Proofline `GPU` or custom spec object
    if not (hasattr(gpu, "F") and hasattr(gpu, "BW")):
        raise TypeError(
            f"gpu must be a GPU object, preset string, or dict with F & BW; got {type(gpu).__name__}"
        )
    f_bf16 = float(getattr(gpu, "F"))
    bw = float(getattr(gpu, "BW"))
    if f_bf16 <= 0 or bw <= 0:
        raise ValueError(f"Hardware F and BW must be positive, got F={f_bf16}, BW={bw}")
    sm_count = max(1, int(getattr(gpu, "sm_count", 1)))
    smem_kb = float(getattr(gpu, "smem_per_sm_kb", 128.0))
    sm_sram = float(getattr(gpu, "sm_sram_bytes", smem_kb * 1024.0))
    sram = float(getattr(gpu, "sram_bytes", 0.0))
    vram_gb = float(getattr(gpu, "vram_gb", 80.0))
    usable_raw = getattr(gpu, "usable_vram_gb", None)
    if callable(getattr(gpu, "usable_vram_bytes", None)):
        try:
            usable_bytes = float(gpu.usable_vram_bytes())
        except Exception:
            usable_bytes = (vram_gb if usable_raw is None else min(vram_gb, float(usable_raw))) * _GIB
    else:
        usable_bytes = (vram_gb if usable_raw is None else min(vram_gb, float(usable_raw))) * _GIB
    l2_bw_gbs = getattr(gpu, "l2_bw_gbs", None)
    return HardwareSpec(
        name=str(getattr(gpu, "name", "custom_gpu")),
        F_bf16=f_bf16,
        BW=bw,
        sram_bytes=sram,
        sm_sram_bytes=sm_sram,
        vram_bytes=vram_gb * _GIB,
        usable_vram_bytes=usable_bytes,
        hourly_usd=float(getattr(gpu, "hourly_usd", 0.0)),
        tau_graph=float(getattr(gpu, "tau_graph", getattr(gpu, "t", 1.0e-6))),
        sm_count=sm_count,
        F_fp8=float(getattr(gpu, "F_fp8")) if getattr(gpu, "F_fp8", None) is not None else None,
        F_fp32=float(getattr(gpu, "F_fp32")) if getattr(gpu, "F_fp32", None) is not None else None,
        F_fp4=float(getattr(gpu, "F_fp4")) if getattr(gpu, "F_fp4", None) is not None else None,
        supports_fp8=bool(getattr(gpu, "supports_fp8", True)),
        supports_fp4=bool(getattr(gpu, "supports_fp4", False)),
        l2_bw_bps=float(l2_bw_gbs) * 1e9 if l2_bw_gbs is not None else 0.0,
    )


# ============================================================================
# Pillar 4 Engine 1: Joint Polyhedral / MILP Fusion + Rematerialization Scheduler
# ============================================================================


@dataclass(frozen=True)
class ScheduleNode:
    """DAG operator node for joint fusion & rematerialization scheduling."""

    id: str | int
    name: str
    flops: float
    read_bytes: float
    write_bytes: float
    act_bytes: float
    can_remat: bool = True
    is_compute_heavy: bool = False

    def __post_init__(self) -> None:
        for attr in ("flops", "read_bytes", "write_bytes", "act_bytes"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"ScheduleNode({self.id}).{attr} must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class ScheduleEdge:
    """Directed producer -> consumer dependence edge carrying an intermediate tensor."""

    src: str | int
    dst: str | int
    tensor_bytes: float
    fusible: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.tensor_bytes)) or float(self.tensor_bytes) < 0:
            raise ValueError(
                f"ScheduleEdge({self.src}->{self.dst}).tensor_bytes must be finite and >= 0"
            )


@dataclass(frozen=True)
class PolyhedralLegalityReport:
    """Independent verification report for a polyhedral stage schedule & fusion plan."""

    is_legal: bool
    violations: tuple[str, ...]
    has_cycle: bool
    cycle_nodes: tuple[Any, ...] = ()


@dataclass(frozen=True)
class JointScheduleResult:
    """Certified joint fusion + rematerialization + polyhedral stage schedule result."""

    fused_edges: tuple[tuple[Any, Any], ...]
    remat_nodes: tuple[Any, ...]
    stage_assignment: dict[Any, int]
    unfused_time_s: float
    scheduled_time_s: float
    dual_lower_bound_s: float
    optimality_gap_pct: float
    hbm_bytes_saved: float
    peak_vram_bytes: float
    is_legal: bool
    solver_backend: str
    sram_budget_bytes: float
    vram_budget_bytes: float | None
    stage_sram_bytes: dict[int, float]
    wall_vector: WallVector8
    witness: dict[str, Any]


def _find_directed_cycle(node_ids: Sequence[Any], edges: Sequence[tuple[Any, Any]]) -> tuple[Any, ...]:
    """Return a directed cycle node sequence if one exists, else empty tuple."""
    adj: dict[Any, list[Any]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)

    color: dict[Any, int] = {u: 0 for u in node_ids}  # 0=unvisited, 1=visiting, 2=done
    parent: dict[Any, Any] = {}

    for start in node_ids:
        if color[start] != 0:
            continue
        stack: list[tuple[Any, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            u, idx = stack[-1]
            nbrs = adj.get(u, ())
            if idx < len(nbrs):
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if v == u:
                    return (u, u)
                if color.get(v, 0) == 1:
                    cyc = [v, u]
                    cur = u
                    while cur != v and cur in parent:
                        cur = parent[cur]
                        cyc.append(cur)
                    cyc.reverse()
                    return tuple(cyc)
                if color.get(v, 0) == 0:
                    parent[v] = u
                    color[v] = 1
                    stack.append((v, 0))
            else:
                color[u] = 2
                stack.pop()
    return ()


def _topological_order(nodes: Sequence[ScheduleNode], edges: Sequence[ScheduleEdge]) -> list[int]:
    """Return topological node index order `[0..n-1]`, raising ValueError on cycle or unknown id."""
    id_to_idx: dict[Any, int] = {}
    for i, node in enumerate(nodes):
        if node.id in id_to_idx:
            raise ValueError(f"Duplicate ScheduleNode.id: {node.id!r}")
        id_to_idx[node.id] = i

    adj: list[list[int]] = [[] for _ in nodes]
    indeg = [0] * len(nodes)
    for e in edges:
        if e.src not in id_to_idx or e.dst not in id_to_idx:
            raise ValueError(f"Edge ({e.src!r} -> {e.dst!r}) references unknown node id")
        if e.src == e.dst:
            raise ValueError(f"Cyclic dependence detected: self-loop on node {e.src!r}")
        u, v = id_to_idx[e.src], id_to_idx[e.dst]
        adj[u].append(v)
        indeg[v] += 1

    q: deque[int] = deque(i for i, d in enumerate(indeg) if d == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) != len(nodes):
        cyc = _find_directed_cycle([n.id for n in nodes], [(e.src, e.dst) for e in edges])
        raise ValueError(f"Cyclic dependence graph has no legal polyhedral schedule: cycle={cyc}")
    return order


def verify_polyhedral_schedule(
    nodes: Sequence[ScheduleNode],
    edges: Sequence[ScheduleEdge],
    stage_assignment: Mapping[Any, int],
    fused_edges: Sequence[tuple[Any, Any]] = (),
    *,
    sram_budget_bytes: float | None = None,
) -> PolyhedralLegalityReport:
    """Independently verify polyhedral dependence legality, acyclicity, fusion convexity, and SRAM cap."""
    violations: list[str] = []
    node_ids = [n.id for n in nodes]
    node_set = set(node_ids)

    # 1. Original DAG acyclicity check (positive-weight dependence cycle theorem)
    orig_cyc = _find_directed_cycle(node_ids, [(e.src, e.dst) for e in edges])
    if orig_cyc:
        violations.append(f"positive_dependence_cycle: {' -> '.join(str(x) for x in orig_cyc)}")

    # 2. All nodes must have integer stages >= 0
    for nid in node_ids:
        if nid not in stage_assignment:
            violations.append(f"missing_stage_assignment: {nid!r}")
        else:
            st = stage_assignment[nid]
            if not isinstance(st, int) or isinstance(st, bool) or st < 0:
                violations.append(f"invalid_stage_index: {nid!r} -> {st!r}")

    fused_set = set(fused_edges)
    edge_map: dict[tuple[Any, Any], ScheduleEdge] = {}
    for e in edges:
        if e.src not in node_set or e.dst not in node_set:
            violations.append(f"unknown_edge_endpoint: ({e.src!r} -> {e.dst!r})")
            continue
        edge_map[(e.src, e.dst)] = e

    for pair in fused_set:
        if pair not in edge_map:
            violations.append(f"fused_edge_not_in_graph: {pair!r}")
        elif not edge_map[pair].fusible:
            violations.append(f"non_fusible_edge_fused: {pair!r}")

    # 3. Polyhedral inequality: stage[dst] >= stage[src] + (1 - fuse[e]), and fused => same stage
    if all(nid in stage_assignment for nid in node_ids):
        for e in edges:
            if e.src not in node_set or e.dst not in node_set:
                continue
            su = stage_assignment[e.src]
            sv = stage_assignment[e.dst]
            is_fused = (e.src, e.dst) in fused_set
            req = 0 if is_fused else 1
            if sv < su + req:
                violations.append(
                    f"dependence_violation: edge ({e.src}->{e.dst}) fuse={int(is_fused)} "
                    f"requires stage[{e.dst}] >= {su + req}, got {sv}"
                )
            if is_fused and sv != su:
                violations.append(
                    f"fused_stage_mismatch: fused edge ({e.src}->{e.dst}) has stage {su} != {sv}"
                )

    # 4. Quotient acyclicity after contracting fused edges (convexity check)
    parent_uf = {nid: nid for nid in node_ids}

    def find_uf(x: Any) -> Any:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    for u, v in fused_set:
        if u in parent_uf and v in parent_uf:
            ru, rv = find_uf(u), find_uf(v)
            if ru != rv:
                parent_uf[rv] = ru

    comp_ids = sorted({find_uf(nid) for nid in node_ids}, key=str)
    quot_edges: list[tuple[Any, Any]] = []
    comp_sram: dict[Any, float] = defaultdict(float)
    for e in edges:
        if e.src not in node_set or e.dst not in node_set:
            continue
        ru, rv = find_uf(e.src), find_uf(e.dst)
        if (e.src, e.dst) in fused_set:
            comp_sram[ru] += float(e.tensor_bytes)
        else:
            if ru == rv:
                violations.append(
                    f"non_convex_fusion_self_loop: unfused edge ({e.src}->{e.dst}) inside fused component"
                )
            else:
                quot_edges.append((ru, rv))

    quot_cyc = _find_directed_cycle(comp_ids, quot_edges)
    if quot_cyc:
        violations.append(
            f"fused_quotient_cycle: {' -> '.join(str(x) for x in quot_cyc)}"
        )

    # 5. SRAM working-set cap per fused component
    if sram_budget_bytes is not None:
        for comp, used in comp_sram.items():
            if used > sram_budget_bytes + 1e-6:
                violations.append(
                    f"sram_budget_exceeded: component({comp}) uses {used:.1f} B > {sram_budget_bytes:.1f} B"
                )

    has_cyc = bool(orig_cyc or quot_cyc)
    cyc_nodes = orig_cyc if orig_cyc else quot_cyc
    return PolyhedralLegalityReport(
        is_legal=len(violations) == 0,
        violations=tuple(violations),
        has_cycle=has_cyc,
        cycle_nodes=cyc_nodes,
    )


def _solve_remat_exact_bnb(
    act_bytes: Sequence[Fraction],
    recomp_times: Sequence[Fraction],
    can_remat: Sequence[bool],
    vram_budget: Fraction | None,
    *,
    max_states: int = 50_000,
) -> tuple[frozenset[int], Fraction, Fraction]:
    """Exact Branch-and-Bound for min-cost activation rematerialization with LP relaxation LB."""
    n = len(act_bytes)
    total_act = sum(act_bytes, Fraction(0))
    if vram_budget is None or total_act <= vram_budget:
        return frozenset(), Fraction(0), Fraction(0)

    deficit = total_act - vram_budget
    cands = [i for i in range(n) if can_remat[i] and act_bytes[i] > 0]
    max_savable = sum((act_bytes[i] for i in cands), Fraction(0))
    if max_savable < deficit:
        raise ValueError(
            f"Infeasible VRAM budget: peak activations {float(total_act):.1f} B exceed "
            f"budget {float(vram_budget):.1f} B by {float(deficit):.1f} B, but max rematerializable "
            f"VRAM is only {float(max_savable):.1f} B."
        )

    # Sort by cost per saved byte ascending (optimal fractional cover ordering)
    cands.sort(key=lambda i: (recomp_times[i] / act_bytes[i], recomp_times[i], i))
    m = len(cands)
    suffix_act = [Fraction(0)] * (m + 1)
    for k in range(m - 1, -1, -1):
        suffix_act[k] = suffix_act[k + 1] + act_bytes[cands[k]]

    def fractional_lb(pos: int, rem_def: Fraction) -> Fraction:
        if rem_def <= 0:
            return Fraction(0)
        rem = rem_def
        lb_add = Fraction(0)
        for k in range(pos, m):
            idx = cands[k]
            a = act_bytes[idx]
            c = recomp_times[idx]
            if a >= rem:
                lb_add += c * (rem / a)
                rem = Fraction(0)
                break
            lb_add += c
            rem -= a
        return lb_add

    # Seed upper bound with greedy cover
    best_set: frozenset[int] = frozenset()
    best_cost: Fraction | None = None
    g_saved = Fraction(0)
    g_cost = Fraction(0)
    g_chosen: list[int] = []
    for idx in cands:
        if g_saved >= deficit:
            break
        g_chosen.append(idx)
        g_saved += act_bytes[idx]
        g_cost += recomp_times[idx]
    if g_saved >= deficit:
        best_set = frozenset(g_chosen)
        best_cost = g_cost

    assert best_cost is not None

    # Best-first Branch-and-Bound
    init_lb = fractional_lb(0, deficit)
    counter = 0
    heap: list[tuple[Fraction, int, int, Fraction, Fraction, frozenset[int]]] = [
        (init_lb, counter, 0, Fraction(0), Fraction(0), frozenset())
    ]
    states = 0
    global_lb = init_lb

    while heap and states < max_states:
        lb, _, pos, cur_cost, cur_saved, chosen = heapq.heappop(heap)
        if lb >= best_cost:
            global_lb = best_cost
            heap.clear()
            break
        global_lb = lb
        states += 1
        if cur_saved >= deficit:
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_set = chosen
            continue
        if pos >= m or cur_saved + suffix_act[pos] < deficit:
            continue

        idx = cands[pos]
        # Branch 1: take idx
        next_cost_1 = cur_cost + recomp_times[idx]
        next_saved_1 = cur_saved + act_bytes[idx]
        if next_saved_1 >= deficit:
            if next_cost_1 < best_cost:
                best_cost = next_cost_1
                best_set = chosen | {idx}
        else:
            lb1 = next_cost_1 + fractional_lb(pos + 1, deficit - next_saved_1)
            if lb1 < best_cost and next_saved_1 + suffix_act[pos + 1] >= deficit:
                counter += 1
                heapq.heappush(heap, (lb1, counter, pos + 1, next_cost_1, next_saved_1, chosen | {idx}))

        # Branch 0: skip idx
        if cur_saved + suffix_act[pos + 1] >= deficit:
            lb0 = cur_cost + fractional_lb(pos + 1, deficit - cur_saved)
            if lb0 < best_cost:
                counter += 1
                heapq.heappush(heap, (lb0, counter, pos + 1, cur_cost, cur_saved, chosen))

    if not heap:
        global_lb = best_cost
    else:
        global_lb = min(best_cost, heap[0][0])

    return best_set, best_cost, global_lb


def _evaluate_fusion_exact(
    n_nodes: int,
    node_flops: Sequence[Fraction],
    node_io: Sequence[Fraction],
    edges_idx: Sequence[tuple[int, int, Fraction, bool]],
    fused_edge_indices: frozenset[int],
    F: Fraction,
    BW: Fraction,
    tau_graph: Fraction,
    sram_budget: Fraction,
) -> tuple[bool, Fraction, dict[int, int], dict[int, Fraction]]:
    """Verify convexity & SRAM cap of `fused_edge_indices` and compute exact rational makespan & stages."""
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ei in fused_edge_indices:
        u, v, tbytes, fusible = edges_idx[ei]
        if not fusible or tbytes > sram_budget:
            return False, Fraction(0), {}, {}
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    comp_nodes: dict[int, list[int]] = defaultdict(list)
    for u in range(n_nodes):
        comp_nodes[find(u)].append(u)

    comp_sram: dict[int, Fraction] = {r: Fraction(0) for r in comp_nodes}
    comp_adj: dict[int, list[int]] = {r: [] for r in comp_nodes}
    comp_indeg: dict[int, int] = {r: 0 for r in comp_nodes}

    for ei, (u, v, tbytes, _) in enumerate(edges_idx):
        ru, rv = find(u), find(v)
        if ei in fused_edge_indices:
            comp_sram[ru] += tbytes
            if comp_sram[ru] > sram_budget:
                return False, Fraction(0), {}, {}
        else:
            if ru == rv:
                return False, Fraction(0), {}, {}
            comp_adj[ru].append(rv)
            comp_indeg[rv] += 1

    # Quotient topological sort + ASAP stage levels
    q: deque[int] = deque(sorted(r for r, d in comp_indeg.items() if d == 0))
    comp_stage: dict[int, int] = {r: 0 for r in q}
    visited = 0
    while q:
        r = q.popleft()
        visited += 1
        for nxt in comp_adj[r]:
            comp_stage[nxt] = max(comp_stage.get(nxt, 0), comp_stage[r] + 1)
            comp_indeg[nxt] -= 1
            if comp_indeg[nxt] == 0:
                q.append(nxt)

    if visited != len(comp_nodes):
        return False, Fraction(0), {}, {}

    total_time = Fraction(0)
    stage_sram_out: dict[int, Fraction] = defaultdict(Fraction)
    for r, members in comp_nodes.items():
        w_c = sum((node_flops[u] for u in members), Fraction(0))
        q_c = sum((node_io[u] for u in members), Fraction(0)) - 2 * comp_sram[r]
        if q_c < 0:
            q_c = Fraction(0)
        t_c = max(w_c / F, q_c / BW, tau_graph)
        total_time += t_c
        st = comp_stage[r]
        stage_sram_out[st] = max(stage_sram_out[st], comp_sram[r])

    node_stage = {u: comp_stage[find(u)] for u in range(n_nodes)}
    return True, total_time, node_stage, dict(stage_sram_out)


def _partial_fusion_feasible_and_lb(
    n_nodes: int,
    node_flops: Sequence[Fraction],
    node_io: Sequence[Fraction],
    edges_idx: Sequence[tuple[int, int, Fraction, bool]],
    fixed_one: frozenset[int],
    fixed_zero: frozenset[int],
    undecided: frozenset[int],
    F: Fraction,
    BW: Fraction,
    tau_graph: Fraction,
    sram_budget: Fraction,
) -> tuple[bool, Fraction]:
    """Check partial-assignment feasibility (SRAM + forced-unfused cycle) and compute valid dual LB."""
    # 1. Fixed fused components check (SRAM + forced-unfused cycles)
    p_fix = list(range(n_nodes))

    def find_fix(x: int) -> int:
        while p_fix[x] != x:
            p_fix[x] = p_fix[p_fix[x]]
            x = p_fix[x]
        return x

    for ei in fixed_one:
        u, v, _, _ = edges_idx[ei]
        ru, rv = find_fix(u), find_fix(v)
        if ru != rv:
            p_fix[rv] = ru

    fix_sram: dict[int, Fraction] = defaultdict(Fraction)
    for ei in fixed_one:
        u, _, tbytes, _ = edges_idx[ei]
        r = find_fix(u)
        fix_sram[r] += tbytes
        if fix_sram[r] > sram_budget:
            return False, Fraction(0)

    # Check if any forced-unfused edge (fixed_zero or non-fusible) sits on a directed cycle
    # in the quotient graph of fixed_one components (every other edge has weight >= 0,
    # forced-unfused edges have weight >= 1).
    fix_comps = sorted({find_fix(u) for u in range(n_nodes)})
    comp_to_pos = {c: idx for idx, c in enumerate(fix_comps)}
    k_c = len(fix_comps)
    # Bellman-Ford / longest-path positive-cycle detection: check if there exists a schedule
    # stage[v] >= stage[u] + w(u, v) where w=1 for forced-unfused, w=0 for undecided.
    q_edges: list[tuple[int, int, int]] = []
    for ei, (u, v, _, fusible) in enumerate(edges_idx):
        if ei in fixed_one:
            continue
        cu = comp_to_pos[find_fix(u)]
        cv = comp_to_pos[find_fix(v)]
        forced_unfused = (not fusible) or (ei in fixed_zero)
        if forced_unfused and cu == cv:
            return False, Fraction(0)
        if cu != cv:
            q_edges.append((cu, cv, 1 if forced_unfused else 0))

    if q_edges:
        dist = [0] * k_c
        for step in range(k_c):
            changed = False
            for cu, cv, w in q_edges:
                if dist[cu] + w > dist[cv]:
                    dist[cv] = dist[cu] + w
                    changed = True
            if not changed:
                break
            if step == k_c - 1:
                # Positive-weight cycle detected -> no legal polyhedral completion exists!
                return False, Fraction(0)

    # 2. Sound super-component lower bound over (fixed_one U undecided)
    p_sup = list(range(n_nodes))

    def find_sup(x: int) -> int:
        while p_sup[x] != x:
            p_sup[x] = p_sup[p_sup[x]]
            x = p_sup[x]
        return x

    possible = fixed_one | undecided
    for ei in possible:
        u, v, _, _ = edges_idx[ei]
        ru, rv = find_sup(u), find_sup(v)
        if ru != rv:
            p_sup[rv] = ru

    sup_nodes: dict[int, list[int]] = defaultdict(list)
    for u in range(n_nodes):
        sup_nodes[find_sup(u)].append(u)

    sup_possible_bytes: dict[int, Fraction] = defaultdict(Fraction)
    for ei in possible:
        u, _, tbytes, _ = edges_idx[ei]
        sup_possible_bytes[find_sup(u)] += tbytes

    # Longest forced-unfused chain within each super-component gives a valid min-stage count
    sup_min_stages: dict[int, int] = {s: 1 for s in sup_nodes}
    if q_edges:
        # Within each super-component, any forced-unfused path of length d requires >= d + 1 stages.
        sup_of_fix = [find_sup(c) for c in fix_comps]
        local_dist = [0] * k_c
        for _ in range(k_c):
            changed = False
            for cu, cv, w in q_edges:
                if sup_of_fix[cu] == sup_of_fix[cv]:
                    if local_dist[cu] + w > local_dist[cv]:
                        local_dist[cv] = local_dist[cu] + w
                        changed = True
            if not changed:
                break
        for c_idx, s in enumerate(sup_of_fix):
            if local_dist[c_idx] + 1 > sup_min_stages[s]:
                sup_min_stages[s] = local_dist[c_idx] + 1

    total_lb = Fraction(0)
    for s, members in sup_nodes.items():
        w_s = sum((node_flops[u] for u in members), Fraction(0))
        q_base_s = sum((node_io[u] for u in members), Fraction(0))
        q_min_s = q_base_s - 2 * sup_possible_bytes[s]
        if q_min_s < 0:
            q_min_s = Fraction(0)
        t_lb_s = max(w_s / F, q_min_s / BW, Fraction(sup_min_stages[s]) * tau_graph)
        total_lb += t_lb_s

    return True, total_lb


def _solve_fusion_exact_bnb(
    n_nodes: int,
    node_flops: Sequence[Fraction],
    node_io: Sequence[Fraction],
    edges_idx: Sequence[tuple[int, int, Fraction, bool]],
    F: Fraction,
    BW: Fraction,
    tau_graph: Fraction,
    sram_budget: Fraction,
    *,
    max_states: int = 40_000,
) -> tuple[frozenset[int], Fraction, Fraction, dict[int, int], dict[int, Fraction]]:
    """Exact best-first Branch-and-Bound for joint fusion + polyhedral acyclicity + SRAM budget."""
    fusible_cands = [
        ei
        for ei, (_, _, tbytes, fusible) in enumerate(edges_idx)
        if fusible and tbytes <= sram_budget
    ]
    # Branch on highest-savings edges first
    fusible_cands.sort(key=lambda ei: (-edges_idx[ei][2], ei))
    m_f = len(fusible_cands)

    # Seed upper bound with (a) unfused schedule and (b) greedy highest-bytes fusion
    ok0, best_ub, best_stages, best_sram = _evaluate_fusion_exact(
        n_nodes, node_flops, node_io, edges_idx, frozenset(), F, BW, tau_graph, sram_budget
    )
    assert ok0
    best_fused: frozenset[int] = frozenset()

    greedy_set: set[int] = set()
    for ei in fusible_cands:
        cand_set = frozenset(greedy_set | {ei})
        ok_g, t_g, st_g, sr_g = _evaluate_fusion_exact(
            n_nodes, node_flops, node_io, edges_idx, cand_set, F, BW, tau_graph, sram_budget
        )
        if ok_g:
            greedy_set.add(ei)
            if t_g < best_ub:
                best_ub = t_g
                best_fused = cand_set
                best_stages = st_g
                best_sram = sr_g

    if m_f == 0:
        return best_fused, best_ub, best_ub, best_stages, best_sram

    all_undec = frozenset(fusible_cands)
    ok_init, init_lb = _partial_fusion_feasible_and_lb(
        n_nodes, node_flops, node_io, edges_idx, frozenset(), frozenset(), all_undec, F, BW, tau_graph, sram_budget
    )
    assert ok_init

    counter = 0
    heap: list[tuple[Fraction, int, int, frozenset[int], frozenset[int]]] = [
        (init_lb, counter, 0, frozenset(), frozenset())
    ]
    states = 0
    global_lb = init_lb

    while heap and states < max_states:
        lb, _, pos, f_one, f_zero = heapq.heappop(heap)
        if lb >= best_ub:
            global_lb = best_ub
            heap.clear()
            break
        global_lb = lb
        states += 1

        if pos >= m_f:
            ok_l, t_l, st_l, sr_l = _evaluate_fusion_exact(
                n_nodes, node_flops, node_io, edges_idx, f_one, F, BW, tau_graph, sram_budget
            )
            if ok_l and t_l < best_ub:
                best_ub = t_l
                best_fused = f_one
                best_stages = st_l
                best_sram = sr_l
            continue

        ei = fusible_cands[pos]
        rem_undec = frozenset(fusible_cands[pos + 1 :])

        # Branch 1: fuse[ei] = 1
        f_one_1 = f_one | {ei}
        if pos + 1 == m_f:
            ok_l, t_l, st_l, sr_l = _evaluate_fusion_exact(
                n_nodes, node_flops, node_io, edges_idx, f_one_1, F, BW, tau_graph, sram_budget
            )
            if ok_l and t_l < best_ub:
                best_ub = t_l
                best_fused = f_one_1
                best_stages = st_l
                best_sram = sr_l
        else:
            ok1, lb1 = _partial_fusion_feasible_and_lb(
                n_nodes, node_flops, node_io, edges_idx, f_one_1, f_zero, rem_undec, F, BW, tau_graph, sram_budget
            )
            if ok1 and lb1 < best_ub:
                counter += 1
                heapq.heappush(heap, (lb1, counter, pos + 1, f_one_1, f_zero))

        # Branch 0: fuse[ei] = 0
        f_zero_0 = f_zero | {ei}
        if pos + 1 == m_f:
            ok_l, t_l, st_l, sr_l = _evaluate_fusion_exact(
                n_nodes, node_flops, node_io, edges_idx, f_one, F, BW, tau_graph, sram_budget
            )
            if ok_l and t_l < best_ub:
                best_ub = t_l
                best_fused = f_one
                best_stages = st_l
                best_sram = sr_l
        else:
            ok0, lb0 = _partial_fusion_feasible_and_lb(
                n_nodes, node_flops, node_io, edges_idx, f_one, f_zero_0, rem_undec, F, BW, tau_graph, sram_budget
            )
            if ok0 and lb0 < best_ub:
                counter += 1
                heapq.heappush(heap, (lb0, counter, pos + 1, f_one, f_zero_0))

    if not heap:
        global_lb = best_ub
    else:
        global_lb = min(best_ub, heap[0][0])

    return best_fused, best_ub, global_lb, best_stages, best_sram


def _solve_joint_z3_milp(
    n_nodes: int,
    node_flops: Sequence[Fraction],
    node_io: Sequence[Fraction],
    act_bytes: Sequence[Fraction],
    recomp_times: Sequence[Fraction],
    can_remat: Sequence[bool],
    edges_idx: Sequence[tuple[int, int, Fraction, bool]],
    F: Fraction,
    BW: Fraction,
    tau_graph: Fraction,
    sram_budget: Fraction,
    vram_budget: Fraction | None,
    *,
    timeout_ms: int = 15_000,
) -> tuple[frozenset[int], frozenset[int], Fraction, Fraction, dict[int, int], dict[int, Fraction]] | None:
    """Exact rational Z3 MILP for joint fusion + rematerialization + polyhedral stage scheduling.

    Returns `(fused_edge_indices, remat_node_indices, exact_ub, exact_lb, stages, stage_sram)`
    on proven optimum, raises `ValueError` on UNSAT, or returns `None` on timeout/unknown.
    """
    z3 = _try_import_z3()
    if z3 is None:
        return None

    opt = z3.Optimize()
    opt.set("timeout", int(timeout_ms))

    # Component assignment binary vars: assign[u][r] in {0, 1} for 0 <= r <= u < n_nodes
    assign: list[list[Any]] = []
    for u in range(n_nodes):
        row = []
        for r in range(u + 1):
            v = z3.Int(f"assign_{u}_{r}")
            opt.add(v >= 0, v <= 1)
            row.append(v)
        opt.add(z3.Sum(row) == 1)
        for r in range(u):
            opt.add(row[r] <= assign[r][r])
        assign.append(row)

    # Edge fusion binary vars
    fuse_vars: list[Any] = []
    edge_in_comp: list[dict[int, Any]] = []
    for ei, (u, v, tbytes, fusible) in enumerate(edges_idx):
        fv = z3.Int(f"fuse_{ei}")
        opt.add(fv >= 0, fv <= 1)
        if (not fusible) or (tbytes > sram_budget):
            opt.add(fv == 0)
        fuse_vars.append(fv)

        # If fuse[ei] == 1, u and v must share the exact same component root r <= min(u, v) = u
        # (nodes are topologically sorted so u < v)
        for r in range(u + 1):
            opt.add(assign[u][r] - assign[v][r] <= 1 - fv)
            opt.add(assign[v][r] - assign[u][r] <= 1 - fv)
        for r in range(u + 1, v + 1):
            opt.add(assign[v][r] <= 1 - fv)

        e_comp: dict[int, Any] = {}
        if fusible and tbytes <= sram_budget:
            for r in range(u + 1):
                ec = z3.Int(f"ec_{ei}_{r}")
                opt.add(ec >= 0, ec <= 1)
                opt.add(ec <= fv)
                opt.add(ec <= assign[u][r])
                opt.add(ec >= fv + assign[u][r] - 1)
                e_comp[r] = ec
        edge_in_comp.append(e_comp)

    # Spanning-tree connectivity: non-root nodes in component r must connect to r via fused edges
    depth = [z3.Int(f"depth_{u}") for u in range(n_nodes)]
    for u in range(n_nodes):
        opt.add(depth[u] >= 0, depth[u] <= max(0, n_nodes - 1))
        opt.add(depth[u] <= max(0, n_nodes - 1) * (1 - assign[u][u]))

    incident_fusible: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for ei, (u, v, tbytes, fusible) in enumerate(edges_idx):
        if fusible and tbytes <= sram_budget:
            incident_fusible[u].append((ei, v))
            incident_fusible[v].append((ei, u))

    for u in range(n_nodes):
        p_vars = []
        for ei, nbr in incident_fusible[u]:
            pv = z3.Int(f"par_{u}_{ei}")
            opt.add(pv >= 0, pv <= 1)
            opt.add(pv <= fuse_vars[ei])
            opt.add(depth[u] - depth[nbr] >= 1 - n_nodes * (1 - pv))
            p_vars.append(pv)
        if p_vars:
            opt.add(z3.Sum(p_vars) == 1 - assign[u][u])
        else:
            opt.add(assign[u][u] == 1)

    # Polyhedral stage schedule & quotient acyclicity
    stage_vars = [z3.Int(f"stage_{u}") for u in range(n_nodes)]
    comp_stage = [z3.Int(f"cstage_{r}") for r in range(n_nodes)]
    big_m = max(1, n_nodes - 1)
    for u in range(n_nodes):
        opt.add(stage_vars[u] >= 0, stage_vars[u] <= big_m)
        opt.add(comp_stage[u] >= 0, comp_stage[u] <= big_m)
        for r in range(u + 1):
            opt.add(stage_vars[u] - comp_stage[r] <= big_m * (1 - assign[u][r]))
            opt.add(comp_stage[r] - stage_vars[u] <= big_m * (1 - assign[u][r]))

    for ei, (u, v, _, _) in enumerate(edges_idx):
        opt.add(stage_vars[v] >= stage_vars[u] + (1 - fuse_vars[ei]))

    # Per-component SRAM working-set budget & 3-wall roofline time T_comp[r]
    inv_f = Fraction(1, 1) / F
    inv_bw = Fraction(1, 1) / BW
    t_comp_vars: list[Any] = []
    for r in range(n_nodes):
        t_r = z3.Real(f"T_comp_{r}")
        opt.add(t_r >= 0)
        t_comp_vars.append(t_r)

        sram_terms = [
            _z3_q(z3, edges_idx[ei][2]) * z3.ToReal(edge_in_comp[ei][r])
            for ei in range(len(edges_idx))
            if r in edge_in_comp[ei] and edges_idx[ei][2] > 0
        ]
        if sram_terms:
            sram_expr = z3.Sum(sram_terms)
            opt.add(sram_expr <= _z3_q(z3, sram_budget))
        else:
            sram_expr = _z3_q(z3, Fraction(0))

        w_terms = [
            _z3_q(z3, node_flops[u] * inv_f) * z3.ToReal(assign[u][r])
            for u in range(r, n_nodes)
            if node_flops[u] > 0
        ]
        if w_terms:
            opt.add(t_r >= z3.Sum(w_terms))

        q_terms = [
            _z3_q(z3, node_io[u] * inv_bw) * z3.ToReal(assign[u][r])
            for u in range(r, n_nodes)
            if node_io[u] > 0
        ]
        q_saved_terms = [
            _z3_q(z3, 2 * edges_idx[ei][2] * inv_bw) * z3.ToReal(edge_in_comp[ei][r])
            for ei in range(len(edges_idx))
            if r in edge_in_comp[ei] and edges_idx[ei][2] > 0
        ]
        if q_terms:
            q_lhs = z3.Sum(q_terms)
            if q_saved_terms:
                q_lhs = q_lhs - z3.Sum(q_saved_terms)
            opt.add(t_r >= q_lhs)

        if tau_graph > 0:
            opt.add(t_r >= _z3_q(z3, tau_graph) * z3.ToReal(assign[r][r]))

    # Rematerialization binary vars & VRAM capacity constraint
    remat_vars: list[Any] = []
    for u in range(n_nodes):
        rv = z3.Int(f"remat_{u}")
        opt.add(rv >= 0, rv <= 1)
        if not can_remat[u]:
            opt.add(rv == 0)
        remat_vars.append(rv)

    if vram_budget is not None:
        vram_terms = [
            _z3_q(z3, act_bytes[u]) * (1 - z3.ToReal(remat_vars[u]))
            for u in range(n_nodes)
            if act_bytes[u] > 0
        ]
        if vram_terms:
            opt.add(z3.Sum(vram_terms) <= _z3_q(z3, vram_budget))

    remat_time_terms = [
        _z3_q(z3, recomp_times[u]) * z3.ToReal(remat_vars[u])
        for u in range(n_nodes)
        if recomp_times[u] > 0
    ]
    total_obj = z3.Sum(t_comp_vars + remat_time_terms) if (t_comp_vars or remat_time_terms) else _z3_q(z3, Fraction(0))
    opt.minimize(total_obj)

    status = opt.check()
    if status == z3.unsat:
        raise ValueError("Joint fusion/rematerialization MILP is infeasible under SRAM/VRAM constraints")
    if status != z3.sat:
        return None

    model = opt.model()
    fused_idx = frozenset(
        ei for ei, fv in enumerate(fuse_vars) if model.eval(fv, model_completion=True).as_long() == 1
    )
    remat_idx = frozenset(
        u for u, rv in enumerate(remat_vars) if model.eval(rv, model_completion=True).as_long() == 1
    )

    ok_f, exact_fusion_s, stages, stage_sram = _evaluate_fusion_exact(
        n_nodes, node_flops, node_io, edges_idx, fused_idx, F, BW, tau_graph, sram_budget
    )
    if not ok_f:
        return None
    exact_remat_s = sum((recomp_times[u] for u in remat_idx), Fraction(0))
    exact_ub = exact_fusion_s + exact_remat_s
    # Z3 Optimize proves exact global optimum over rational MILP; check model objective matches.
    model_obj = _z3_val_to_frac(model.eval(total_obj, model_completion=True))
    exact_lb = min(exact_ub, model_obj) if model_obj > 0 else exact_ub
    return fused_idx, remat_idx, exact_ub, exact_lb, stages, stage_sram


def solve_joint_fusion_schedule(
    nodes: Sequence[ScheduleNode],
    edges: Sequence[ScheduleEdge],
    gpu: Any,
    *,
    sram_budget_bytes: float | None = None,
    vram_budget_bytes: float | None = None,
    use_z3: bool = True,
    dtype: str = "bf16",
) -> JointScheduleResult:
    """Solve joint operator fusion + activation rematerialization + polyhedral stage scheduling.

    Optimizes over:
    - binary `fuse[e] in {0, 1}` (merge producer-consumer into one kernel stage, saving
      `2 * tensor_bytes` HBM traffic if stage live SRAM working set `<= sram_budget_bytes`),
    - binary `remat[u] in {0, 1}` (discard and recompute activation to fit `vram_budget_bytes`),
    - integer `stage[u]` obeying polyhedral dependence legality `stage[dst] >= stage[src] + (1 - fuse[e])`.
    """
    if not nodes:
        raise ValueError("solve_joint_fusion_schedule requires at least one ScheduleNode")

    hw = resolve_hardware_spec(gpu)
    topo_order = _topological_order(nodes, edges)
    sorted_nodes = [nodes[i] for i in topo_order]
    id_to_pos = {n.id: pos for pos, n in enumerate(sorted_nodes)}
    n_nodes = len(sorted_nodes)

    sram_bytes_f = float(hw.default_sram_budget_bytes if sram_budget_bytes is None else sram_budget_bytes)
    if sram_bytes_f < 0:
        raise ValueError(f"sram_budget_bytes must be >= 0, got {sram_bytes_f}")
    vram_bytes_f: float | None = (
        float(hw.usable_vram_bytes) if vram_budget_bytes is None else float(vram_budget_bytes)
    )
    if vram_bytes_f is not None and vram_bytes_f < 0:
        raise ValueError(f"vram_budget_bytes must be >= 0, got {vram_bytes_f}")

    F = to_fraction(hw.peak_flops(dtype))
    BW = to_fraction(hw.BW)
    tau_graph = to_fraction(hw.tau_graph)
    sram_budget = to_fraction(sram_bytes_f)
    vram_budget = to_fraction(vram_bytes_f) if vram_bytes_f is not None else None

    edges_idx: list[tuple[int, int, Fraction, bool]] = []
    in_edge_bytes = [Fraction(0)] * n_nodes
    out_edge_bytes = [Fraction(0)] * n_nodes
    for e in edges:
        u = id_to_pos[e.src]
        v = id_to_pos[e.dst]
        tb = to_fraction(e.tensor_bytes)
        edges_idx.append((u, v, tb, bool(e.fusible)))
        out_edge_bytes[u] += tb
        in_edge_bytes[v] += tb

    node_flops = [to_fraction(n.flops) for n in sorted_nodes]
    node_read = [max(to_fraction(n.read_bytes), in_edge_bytes[i]) for i, n in enumerate(sorted_nodes)]
    node_write = [max(to_fraction(n.write_bytes), out_edge_bytes[i]) for i, n in enumerate(sorted_nodes)]
    node_io = [node_read[i] + node_write[i] for i in range(n_nodes)]
    act_bytes = [to_fraction(n.act_bytes) for n in sorted_nodes]
    can_remat = [bool(n.can_remat) for n in sorted_nodes]
    recomp_times = [max(node_flops[i] / F, node_read[i] / BW) for i in range(n_nodes)]

    # Unfused baseline time (zero fusion, zero remat)
    unfused_time_frac = sum(
        (max(node_flops[i] / F, node_io[i] / BW, tau_graph) for i in range(n_nodes)),
        Fraction(0),
    )

    solver_backend = "python_exact_bnb"
    fused_idx: frozenset[int]
    remat_idx: frozenset[int]
    ub_frac: Fraction
    lb_frac: Fraction
    stages_pos: dict[int, int]
    stage_sram_frac: dict[int, Fraction]

    z3_sol = None
    if use_z3 and _try_import_z3() is not None and n_nodes <= 24:
        z3_sol = _solve_joint_z3_milp(
            n_nodes,
            node_flops,
            node_io,
            act_bytes,
            recomp_times,
            can_remat,
            edges_idx,
            F,
            BW,
            tau_graph,
            sram_budget,
            vram_budget,
        )

    if z3_sol is not None:
        fused_idx, remat_idx, ub_frac, lb_frac, stages_pos, stage_sram_frac = z3_sol
        solver_backend = "z3_milp"
    else:
        remat_idx, remat_ub, remat_lb = _solve_remat_exact_bnb(
            act_bytes, recomp_times, can_remat, vram_budget
        )
        fused_idx, fusion_ub, fusion_lb, stages_pos, stage_sram_frac = _solve_fusion_exact_bnb(
            n_nodes, node_flops, node_io, edges_idx, F, BW, tau_graph, sram_budget
        )
        ub_frac = fusion_ub + remat_ub
        lb_frac = fusion_lb + remat_lb

    if lb_frac > ub_frac:
        lb_frac = ub_frac

    fused_pairs = tuple(
        (sorted_nodes[edges_idx[ei][0]].id, sorted_nodes[edges_idx[ei][1]].id)
        for ei in sorted(fused_idx)
    )
    remat_ids = tuple(sorted_nodes[u].id for u in sorted(remat_idx))
    stage_assignment = {sorted_nodes[u].id: int(stages_pos[u]) for u in range(n_nodes)}

    # Independent legality certification (never trusts solver blindly)
    legality = verify_polyhedral_schedule(
        sorted_nodes,
        edges,
        stage_assignment,
        fused_pairs,
        sram_budget_bytes=sram_bytes_f,
    )

    hbm_saved_frac = sum((2 * edges_idx[ei][2] for ei in fused_idx), Fraction(0))
    peak_vram_frac = sum(
        (act_bytes[u] for u in range(n_nodes) if u not in remat_idx),
        Fraction(0),
    )
    vram_ok = (vram_budget is None) or (peak_vram_frac <= vram_budget)
    is_legal = legality.is_legal and vram_ok

    gap_frac = ((ub_frac - lb_frac) / lb_frac) if lb_frac > 0 else Fraction(0)
    gap_pct = float(gap_frac * 100)

    # Canonical 8-wall physical summary (in microseconds)
    total_w_frac = sum(node_flops, Fraction(0)) + sum((node_flops[u] for u in remat_idx), Fraction(0))
    total_q_frac = max(Fraction(0), sum(node_io, Fraction(0)) - hbm_saved_frac) + sum(
        (node_read[u] for u in remat_idx if node_flops[u] / F < node_read[u] / BW),
        Fraction(0),
    )
    n_unique_stages = len(set(stage_assignment.values()))
    us_scale = Fraction(1_000_000, 1)
    wall_vec = WallVector8(
        tc=(total_w_frac / F) * us_scale,
        hbm=(total_q_frac / BW) * us_scale,
        launch=(Fraction(n_unique_stages) * tau_graph) * us_scale,
        unit="us",
    )

    witness: dict[str, Any] = {
        "schema": "pcc-schedule-v1",
        "solver_backend": solver_backend,
        "ub_s": _frac_pair(ub_frac),
        "lb_s": _frac_pair(lb_frac),
        "max_gap_frac": _frac_pair(gap_frac),
        "unfused_time_s": _frac_pair(unfused_time_frac),
        "hbm_bytes_saved": _frac_pair(hbm_saved_frac),
        "peak_vram_bytes": _frac_pair(peak_vram_frac),
        "sram_budget_bytes": _frac_pair(sram_budget),
        "vram_budget_bytes": _frac_pair(vram_budget) if vram_budget is not None else None,
        "is_legal": is_legal,
        "stage_assignment": {str(k): int(v) for k, v in stage_assignment.items()},
        "fused_edges": [[str(u), str(v)] for u, v in fused_pairs],
        "remat_nodes": [str(u) for u in remat_ids],
        "wall_vector_us": wall_vec.to_dict(),
    }

    return JointScheduleResult(
        fused_edges=fused_pairs,
        remat_nodes=remat_ids,
        stage_assignment=stage_assignment,
        unfused_time_s=float(unfused_time_frac),
        scheduled_time_s=float(ub_frac),
        dual_lower_bound_s=float(lb_frac),
        optimality_gap_pct=gap_pct,
        hbm_bytes_saved=float(hbm_saved_frac),
        peak_vram_bytes=float(peak_vram_frac),
        is_legal=is_legal,
        solver_backend=solver_backend,
        sram_budget_bytes=sram_bytes_f,
        vram_budget_bytes=vram_bytes_f,
        stage_sram_bytes={int(k): float(v) for k, v in stage_sram_frac.items()},
        wall_vector=wall_vec,
        witness=witness,
    )


# ============================================================================
# Pillar 4 Engine 2: Hardware-Aware Architecture Inverse Design Q^-1(Phi, C)
# ============================================================================


@dataclass(frozen=True)
class ArchitectureCandidate:
    """Evaluated transformer / GQA / MLA / MoE / looped-recurrent candidate on a target GPU."""

    name: str
    family: str
    d_model: int
    n_layers: int
    recurrent_steps: int
    effective_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden: int
    kv_lora_rank: int | None
    n_experts: int
    top_k_experts: int
    total_params_b: float
    active_params_b: float
    step_latency_ms: float
    peak_vram_gib: float
    kv_cache_gib: float
    arithmetic_intensity: float
    ridge_utilization: float
    usd_per_1m_tok: float
    sits_on_wall: str
    wall_explanation: str
    vram_utilization: float
    wall_vector: WallVector8
    multi_obj_cert: MultiObjCert
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArchitectureSynthesisResult:
    """Certified Pareto-optimal architecture synthesis output for `Q^-1(Phi, constraints)`."""

    gpu_name: str
    ridge_point_flops_per_byte: float
    usable_vram_gib: float
    param_budget_b: float
    context_len: int
    batch_size: int
    dtype: str
    kv_dtype: str
    mode: str
    evaluated_count: int
    feasible_count: int
    infeasible_vram_count: int
    pareto_frontier: tuple[ArchitectureCandidate, ...]
    all_feasible: tuple[ArchitectureCandidate, ...]
    strictly_dominated: tuple[dict[str, Any], ...]
    pairwise_certs: tuple[ParetoDominanceCert, ...]
    wall_summary: dict[str, int]


def _round_mult(x: float, m: int = 128) -> int:
    return max(m, int(round(x / m)) * m)


def _layer_param_counts(
    *,
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    ffn_hidden: int,
    kv_lora_rank: int | None,
    rope_dim: int,
    n_experts: int,
    top_k_experts: int,
) -> tuple[int, int]:
    """Return `(total_params_per_unique_layer, active_params_per_unique_layer)`."""
    if kv_lora_rank is not None:
        # DeepSeek-V2/V3 MLA attention parameterization
        q_lora_rank = max(256, min(1536, d_model // 2))
        attn_params = (
            d_model * q_lora_rank
            + q_lora_rank * (n_q_heads * (head_dim + rope_dim))
            + d_model * (kv_lora_rank + rope_dim)
            + kv_lora_rank * (n_q_heads * 2 * head_dim)
            + d_model * d_model
        )
    else:
        kv_dim = n_kv_heads * head_dim
        attn_params = 2 * d_model * d_model + 2 * d_model * kv_dim

    expert_ffn = 3 * d_model * ffn_hidden
    if n_experts > 1:
        router = d_model * n_experts
        total_ffn = n_experts * expert_ffn + router
        active_ffn = top_k_experts * expert_ffn + router
    else:
        total_ffn = expert_ffn
        active_ffn = expert_ffn

    norms = 2 * d_model
    return attn_params + total_ffn + norms, attn_params + active_ffn + norms


def _evaluate_candidate(
    *,
    hw: HardwareSpec,
    family: str,
    d_model: int,
    n_layers: int,
    recurrent_steps: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    ffn_hidden: int,
    kv_lora_rank: int | None,
    rope_dim: int,
    n_experts: int,
    top_k_experts: int,
    vocab_size: int,
    context_len: int,
    batch_size: int,
    dtype: str,
    kv_dtype: str,
    mode: str,
) -> ArchitectureCandidate:
    w_bytes_per_param = _dtype_bytes(dtype)
    kv_bytes_per_elem = _dtype_bytes(kv_dtype)
    act_bytes_per_elem = 2.0

    layer_total, layer_active = _layer_param_counts(
        d_model=d_model,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        ffn_hidden=ffn_hidden,
        kv_lora_rank=kv_lora_rank,
        rope_dim=rope_dim,
        n_experts=n_experts,
        top_k_experts=top_k_experts,
    )
    embed_params = vocab_size * d_model
    total_params = embed_params + n_layers * layer_total
    active_params = embed_params + n_layers * layer_active
    effective_layers = n_layers * recurrent_steps

    # KV cache per token per unique layer (looped recurrent architectures share unique-layer KV)
    if kv_lora_rank is not None:
        kv_per_tok_layer = float(kv_lora_rank + rope_dim) * kv_bytes_per_elem
    else:
        kv_per_tok_layer = float(2 * n_kv_heads * head_dim) * kv_bytes_per_elem

    kv_cache_bytes = float(batch_size * context_len * n_layers) * kv_per_tok_layer
    weights_bytes = float(total_params) * w_bytes_per_param

    if mode == "decode":
        tokens_step = batch_size
        act_workspace = float(batch_size * d_model * 16) * act_bytes_per_elem + float(batch_size * vocab_size) * 4.0
    else:
        tokens_step = batch_size * context_len
        act_workspace = float(batch_size * context_len * d_model * 6) * act_bytes_per_elem + float(batch_size * vocab_size) * 4.0

    peak_vram_bytes = weights_bytes + kv_cache_bytes + act_workspace

    # Step compute FLOPs across all `effective_layers = n_layers * recurrent_steps`
    linear_flops = (
        2.0 * float(layer_active) * float(effective_layers) * float(tokens_step)
        + 2.0 * float(embed_params) * float(tokens_step)
    )
    if mode == "decode":
        attn_flops = 4.0 * float(batch_size * context_len * d_model * effective_layers)
    else:
        # Causal self-attention over `context_len` tokens
        attn_flops = 2.0 * float(batch_size * context_len * context_len * d_model * effective_layers)
    step_flops = linear_flops + attn_flops

    # Step HBM traffic
    if n_experts > 1:
        # Batch-activated unique experts read from HBM
        expert_ffn = 3 * d_model * ffn_hidden
        attn_and_router = layer_total - n_experts * expert_ffn
        eff_experts_loaded = min(float(n_experts), float(top_k_experts * tokens_step))
        step_weight_params_read = float(embed_params) + float(n_layers) * (
            float(attn_and_router) + eff_experts_loaded * float(expert_ffn)
        )
        base_weight_hbm = step_weight_params_read * w_bytes_per_param
    else:
        base_weight_hbm = weights_bytes

    if recurrent_steps > 1:
        # On-chip L2/SRAM weight & KV reuse across recurrent iterations
        l2_cap = max(hw.sram_bytes, hw.sm_sram_bytes * max(1, hw.sm_count))
        w_l2_hit = min(1.0, l2_cap / max(1.0, base_weight_hbm))
        kv_l2_hit = min(1.0, l2_cap / max(1.0, kv_cache_bytes)) if kv_cache_bytes > 0 else 1.0
        # Even when larger than L2, recurrent core blocks still exploit persistent cache locality
        weight_hbm = base_weight_hbm * (1.0 + float(recurrent_steps - 1) * (1.0 - w_l2_hit))
    else:
        kv_l2_hit = 0.0
        weight_hbm = base_weight_hbm

    if mode == "decode":
        kv_read_mult = 1.0 + float(recurrent_steps - 1) * (1.0 - kv_l2_hit)
        kv_hbm = kv_cache_bytes * kv_read_mult + float(batch_size * n_layers) * kv_per_tok_layer
    else:
        kv_hbm = kv_cache_bytes + 2.0 * float(batch_size * context_len * d_model * effective_layers) * act_bytes_per_elem

    act_hbm = 2.0 * float(tokens_step * d_model * effective_layers) * act_bytes_per_elem
    step_hbm_bytes = max(1.0, weight_hbm + kv_hbm + act_hbm)

    # 3-wall / 8-wall roofline evaluation
    f_eff = hw.peak_flops(dtype)
    t_tc_s = step_flops / f_eff
    t_hbm_s = step_hbm_bytes / hw.BW
    t_launch_s = float(effective_layers * 3 + 2) * hw.tau_graph
    step_latency_s = max(t_tc_s, t_hbm_s, t_launch_s)
    step_latency_ms = step_latency_s * 1000.0

    ai = step_flops / step_hbm_bytes
    ridge = f_eff / hw.BW
    ridge_util = min(ai / ridge, ridge / ai) if (ai > 0 and ridge > 0) else 0.0

    tok_per_s = float(tokens_step) / max(step_latency_s, 1e-12)
    usd_per_1m = (hw.hourly_usd / 3600.0) * 1_000_000.0 / tok_per_s if hw.hourly_usd > 0 else 0.0

    vram_util = peak_vram_bytes / max(hw.usable_vram_bytes, 1.0)
    peak_vram_gib = peak_vram_bytes / _GIB
    kv_cache_gib = kv_cache_bytes / _GIB

    # Hardware wall classification (`HBM`, `TC`, `VRAM`)
    if vram_util >= 0.90:
        sits_on = "VRAM"
        wall_expl = (
            f"VRAM-constrained ({vram_util * 100:.1f}% of {hw.usable_vram_gib:.1f} GiB usable; "
            f"KV={kv_cache_gib:.2f} GiB); latency wall={'TC' if t_tc_s >= t_hbm_s else 'HBM'} "
            f"(AI={ai:.1f} vs ridge={ridge:.1f} FLOP/B)"
        )
    elif t_tc_s >= t_hbm_s and t_tc_s >= t_launch_s:
        sits_on = "TC"
        wall_expl = (
            f"TC compute-bound (AI={ai:.1f} >= ridge={ridge:.1f} FLOP/B; "
            f"T_tc={t_tc_s * 1e3:.3f} ms vs T_hbm={t_hbm_s * 1e3:.3f} ms; VRAM={vram_util * 100:.1f}%)"
        )
    else:
        sits_on = "HBM"
        wall_expl = (
            f"HBM bandwidth-bound (AI={ai:.1f} < ridge={ridge:.1f} FLOP/B; "
            f"T_hbm={t_hbm_s * 1e3:.3f} ms vs T_tc={t_tc_s * 1e3:.3f} ms; "
            f"KV={kv_cache_gib:.2f} GiB, VRAM={vram_util * 100:.1f}%)"
        )

    wall_vec = WallVector8(
        tc=to_fraction(t_tc_s * 1e6),
        hbm=to_fraction(t_hbm_s * 1e6),
        launch=to_fraction(t_launch_s * 1e6),
        unit="us",
    )

    tag_parts = [family, f"d{d_model}", f"L{n_layers}"]
    if recurrent_steps > 1:
        tag_parts.append(f"K{recurrent_steps}")
    tag_parts.append(f"H{n_q_heads}")
    if kv_lora_rank is not None:
        tag_parts.append(f"kvR{kv_lora_rank}")
    else:
        tag_parts.append(f"kv{n_kv_heads}")
    if n_experts > 1:
        tag_parts.append(f"E{n_experts}k{top_k_experts}")
    cand_name = "_".join(tag_parts)

    lat_f = to_fraction(step_latency_ms)
    cost_f = to_fraction(usd_per_1m)
    vram_f = to_fraction(peak_vram_gib)
    cert = MultiObjCert(
        name=cand_name,
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, lat_f, lat_f, label=f"{cand_name}:latency_ms"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, cost_f, cost_f, label=f"{cand_name}:usd_1m"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, vram_f, vram_f, label=f"{cand_name}:vram_gib"),
    )

    return ArchitectureCandidate(
        name=cand_name,
        family=family,
        d_model=d_model,
        n_layers=n_layers,
        recurrent_steps=recurrent_steps,
        effective_layers=effective_layers,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        ffn_hidden=ffn_hidden,
        kv_lora_rank=kv_lora_rank,
        n_experts=n_experts,
        top_k_experts=top_k_experts,
        total_params_b=total_params / 1e9,
        active_params_b=active_params / 1e9,
        step_latency_ms=step_latency_ms,
        peak_vram_gib=peak_vram_gib,
        kv_cache_gib=kv_cache_gib,
        arithmetic_intensity=ai,
        ridge_utilization=ridge_util,
        usd_per_1m_tok=usd_per_1m,
        sits_on_wall=sits_on,
        wall_explanation=wall_expl,
        vram_utilization=vram_util,
        wall_vector=wall_vec,
        multi_obj_cert=cert,
        metadata={
            "dtype": dtype,
            "kv_dtype": kv_dtype,
            "mode": mode,
            "kv_sharing": "per_unique_layer" if recurrent_steps > 1 else "per_layer",
            "t_tc_ms": t_tc_s * 1000.0,
            "t_hbm_ms": t_hbm_s * 1000.0,
            "t_launch_ms": t_launch_s * 1000.0,
            "weights_gib": weights_bytes / _GIB,
        },
    )


def synthesize_architecture(
    gpu: Any,
    *,
    param_budget_b: float,
    context_len: int,
    batch_size: int = 1,
    dtype: str = "bf16",
    kv_dtype: str = "fp8",
    mode: str = "decode",
    include_recurrent: bool = True,
    include_moe: bool = True,
    include_mla: bool = True,
    max_candidates: int = 256,
) -> ArchitectureSynthesisResult:
    """Hardware-aware architecture inverse design `Q^-1(Phi, constraints)`.

    Enumerates valid transformer / GQA / MLA / MoE / looped-recurrent configurations within
    `+/-10%` of `param_budget_b` (enforcing `d_model % n_q_heads == 0` and
    `n_q_heads % n_kv_heads == 0`), filters for target GPU VRAM feasibility, and extracts
    the certified Pareto-undominated frontier across `(step_latency_ms, usd_per_1m_tok, peak_vram_gib)`.
    """
    if param_budget_b <= 0:
        raise ValueError(f"param_budget_b must be > 0, got {param_budget_b}")
    if context_len < 1 or batch_size < 1:
        raise ValueError(f"context_len and batch_size must be >= 1, got {context_len}, {batch_size}")
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("decode", "prefill"):
        raise ValueError(f"mode must be 'decode' or 'prefill', got {mode!r}")
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")

    hw = resolve_hardware_spec(gpu)
    target_params = float(param_budget_b) * 1e9
    lo_params = 0.90 * target_params
    hi_params = 1.10 * target_params
    vocab_size = 32_000

    d_models = (512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192)
    head_dims = (64, 128)
    ffn_mults = (2.667, 3.5)

    # Generate balanced per-family spec pools so max_candidates preserves diversity
    family_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_keys: set[tuple[Any, ...]] = set()

    def _try_add(
        family: str,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ffn_hidden: int,
        kv_lora_rank: int | None,
        rope_dim: int,
        n_experts: int,
        top_k_experts: int,
        recurrent_steps: int,
    ) -> None:
        if d_model % n_q_heads != 0 or n_q_heads % n_kv_heads != 0:
            return
        embed = vocab_size * d_model
        if embed >= hi_params:
            return
        layer_tot, _ = _layer_param_counts(
            d_model=d_model,
            n_q_heads=n_q_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            ffn_hidden=ffn_hidden,
            kv_lora_rank=kv_lora_rank,
            rope_dim=rope_dim,
            n_experts=n_experts,
            top_k_experts=top_k_experts,
        )
        if layer_tot <= 0:
            return
        ideal_l = (target_params - embed) / float(layer_tot)
        # Try floor/round/ceil around ideal layer count within practical bounds
        cand_ls = sorted({max(2, int(round(ideal_l))), max(2, int(math.floor(ideal_l))), max(2, int(math.ceil(ideal_l)))})
        for n_l in cand_ls:
            if n_l < 2 or n_l > 160:
                continue
            tot = embed + n_l * layer_tot
            if not (lo_params <= tot <= hi_params):
                continue
            key = (
                family,
                d_model,
                n_l,
                recurrent_steps,
                n_q_heads,
                n_kv_heads,
                ffn_hidden,
                kv_lora_rank,
                n_experts,
                top_k_experts,
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            family_pools[family].append(
                {
                    "family": family,
                    "d_model": d_model,
                    "n_layers": n_l,
                    "recurrent_steps": recurrent_steps,
                    "n_q_heads": n_q_heads,
                    "n_kv_heads": n_kv_heads,
                    "head_dim": head_dim,
                    "ffn_hidden": ffn_hidden,
                    "kv_lora_rank": kv_lora_rank,
                    "rope_dim": rope_dim,
                    "n_experts": n_experts,
                    "top_k_experts": top_k_experts,
                }
            )
            break

    for d_model in d_models:
        for hd in head_dims:
            if d_model % hd != 0:
                continue
            n_q = d_model // hd
            if n_q < 4:
                continue
            for mult in ffn_mults:
                ffn_h = _round_mult(d_model * mult, 128)
                # 1. Baseline MHA
                _try_add("mha", d_model, n_q, n_q, hd, ffn_h, None, 0, 1, 1, 1)

                # 2. GQA (distinct KV head counts strictly < n_q)
                kv_opts = [kv for kv in (1, 2, 4, 8) if kv < n_q and n_q % kv == 0]
                for n_kv in kv_opts:
                    _try_add("gqa", d_model, n_q, n_kv, hd, ffn_h, None, 0, 1, 1, 1)

                # 3. MLA (DeepSeek-V2/V3 compressed KV latent)
                if include_mla and d_model >= 1024:
                    rope_d = min(64, hd)
                    ranks = {max(128, _round_mult(d_model / 8, 64)), max(256, _round_mult(d_model / 4, 64))}
                    if d_model >= 4096:
                        ranks.add(512)
                    for rank in sorted(ranks):
                        if rank + rope_d < 2 * d_model:
                            _try_add("mla", d_model, n_q, n_q, hd, ffn_h, rank, rope_d, 1, 1, 1)

                # 4. MoE (sparse experts paired with GQA or MLA)
                if include_moe:
                    moe_ffn = _round_mult(d_model * 0.75, 128)
                    for n_exp in (8, 16):
                        top_k = 2
                        if kv_opts:
                            n_kv_m = kv_opts[min(len(kv_opts) - 1, 1)]
                            _try_add("moe", d_model, n_q, n_kv_m, hd, moe_ffn, None, 0, n_exp, top_k, 1)
                        if include_mla and d_model >= 1024:
                            rope_d = min(64, hd)
                            rank = max(128, _round_mult(d_model / 8, 64))
                            _try_add("moe_mla", d_model, n_q, n_q, hd, moe_ffn, rank, rope_d, n_exp, top_k, 1)

                # 5. Looped / Recurrent-Depth Parameter Sharing (K >= 2)
                if include_recurrent:
                    for k_steps in (2, 3, 4):
                        if kv_opts:
                            n_kv_r = kv_opts[min(len(kv_opts) - 1, 1)]
                            _try_add("recurrent_gqa", d_model, n_q, n_kv_r, hd, ffn_h, None, 0, 1, 1, k_steps)
                        if include_mla and d_model >= 1024:
                            rope_d = min(64, hd)
                            rank = max(128, _round_mult(d_model / 8, 64))
                            _try_add("recurrent_mla", d_model, n_q, n_q, hd, ffn_h, rank, rope_d, 1, 1, k_steps)

    # Round-robin selection across families up to `max_candidates`
    selected_specs: list[dict[str, Any]] = []
    fam_names = sorted(family_pools.keys())
    cursors = {f: 0 for f in fam_names}
    while len(selected_specs) < max_candidates:
        progressed = False
        for f in fam_names:
            pool = family_pools[f]
            idx = cursors[f]
            if idx < len(pool):
                selected_specs.append(pool[idx])
                cursors[f] = idx + 1
                progressed = True
                if len(selected_specs) >= max_candidates:
                    break
        if not progressed:
            break

    evaluated: list[ArchitectureCandidate] = []
    feasible: list[ArchitectureCandidate] = []
    infeasible_vram = 0

    for spec in selected_specs:
        cand = _evaluate_candidate(
            hw=hw,
            vocab_size=vocab_size,
            context_len=context_len,
            batch_size=batch_size,
            dtype=dtype,
            kv_dtype=kv_dtype,
            mode=mode_norm,
            **spec,
        )
        evaluated.append(cand)
        if cand.peak_vram_gib <= hw.usable_vram_gib + 1e-12:
            feasible.append(cand)
        else:
            infeasible_vram += 1

    if feasible:
        pareto_res = certified_pareto_frontier(
            [c.multi_obj_cert for c in feasible], verify_z3=False
        )
        frontier_names = set(pareto_res["frontier"])
        frontier = tuple(
            sorted(
                (c for c in feasible if c.name in frontier_names),
                key=lambda c: (c.step_latency_ms, c.peak_vram_gib, c.name),
            )
        )
        strictly_dom = tuple(pareto_res["strictly_dominated"])
        pairwise = tuple(pareto_res["pairwise"])
    else:
        frontier = ()
        strictly_dom = ()
        pairwise = ()

    wall_counts: dict[str, int] = {"HBM": 0, "TC": 0, "VRAM": 0}
    for c in frontier:
        wall_counts[c.sits_on_wall] = wall_counts.get(c.sits_on_wall, 0) + 1

    return ArchitectureSynthesisResult(
        gpu_name=hw.name,
        ridge_point_flops_per_byte=hw.ridge_point(dtype),
        usable_vram_gib=hw.usable_vram_gib,
        param_budget_b=float(param_budget_b),
        context_len=int(context_len),
        batch_size=int(batch_size),
        dtype=dtype,
        kv_dtype=kv_dtype,
        mode=mode_norm,
        evaluated_count=len(evaluated),
        feasible_count=len(feasible),
        infeasible_vram_count=infeasible_vram,
        pareto_frontier=frontier,
        all_feasible=tuple(sorted(feasible, key=lambda c: (c.step_latency_ms, c.peak_vram_gib, c.name))),
        strictly_dominated=strictly_dom,
        pairwise_certs=pairwise,
        wall_summary=wall_counts,
    )


__all__ = [
    "ArchitectureCandidate",
    "ArchitectureSynthesisResult",
    "HardwareSpec",
    "JointScheduleResult",
    "PolyhedralLegalityReport",
    "ScheduleEdge",
    "ScheduleNode",
    "resolve_hardware_spec",
    "solve_joint_fusion_schedule",
    "synthesize_architecture",
    "verify_polyhedral_schedule",
]
