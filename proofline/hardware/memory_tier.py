"""Unified K-tier memory hierarchy shared by L1 formal bounds and L2 calibrated cost models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from proofline._native.profile import MemoryHierarchy
from proofline._native.profile import default_unified_l1_smem_bytes as _default_l1

TierClass = Literal["on_chip_local", "shared_cache", "main_memory", "host_interconnect"]
CacheRegime = Literal["cold", "warm"]


@dataclass(frozen=True, slots=True)
class MemoryTier:
    """Single physical storage tier ordered innermost (0) -> outermost (K-1)."""

    level_name: str
    capacity_per_domain_bytes: float
    bandwidth_bps: float
    num_domains: int = 1
    inclusive_with_inner: bool = False
    peer_group_size: float = 1.0
    persists_across_launches: bool = True
    non_inclusive_storage: bool = False
    tier_class: TierClass = "main_memory"
    latency_s: float = 0.0
    q_half_bytes: float = 0.0
    sub_ports_per_domain: int = 1


@dataclass(frozen=True, slots=True)
class ResolvedInterface:
    """Crossing interface l >= 1 into tiers[l] from inner tiers < l."""

    tier_index: int
    level_name: str
    tier_class: TierClass
    bandwidth_bps: float
    capacity_below_domain: float
    effective_domains: float
    capacity_below_aggregate: float
    domain_capacity_bytes: float
    persists_below: bool
    latency_s: float = 0.0
    q_half_bytes: float = 0.0
    sub_ports_per_domain: int = 1


def default_unified_l1_smem_bytes(arch: str, shared_bytes: float, sm_sram_bytes: float) -> float:
    """Conservative per-SM unified L1+SMEM capacity [bytes]."""
    return _default_l1(arch, shared_bytes, sm_sram_bytes)


@lru_cache(maxsize=256)
def _hierarchy(tiers: tuple[MemoryTier, ...]) -> MemoryHierarchy:
    # Freeze caller-owned sequences before crossing the native boundary.
    return MemoryHierarchy(tiers)


def cumulative_capacities(tiers: Sequence[MemoryTier]) -> tuple[float, ...]:
    """Lemma 3.1: conservative max distinct bytes per domain across tiers 0..j."""
    return tuple(_hierarchy(tuple(tiers)).cumulative_capacities())


def resolve_interfaces(
    tiers: Sequence[MemoryTier], *, allow_peer_bypass: bool = True
) -> tuple[ResolvedInterface, ...]:
    """Project the same interface cuts used by native graph estimates."""
    ports = _hierarchy(tuple(tiers)).interfaces(allow_peer_bypass)
    return tuple(ResolvedInterface(*row) for row in ports)


def cpu_cache_tiers(
    *,
    cores: int,
    regfile_per_core_bytes: float = 16 * 1024.0,
    l1d_per_core_bytes: float = 32 * 1024.0,
    l1d_agg_bw_bps: float = 0.0,
    l2_per_core_bytes: float = 1024 * 1024.0,
    l2_agg_bw_bps: float = 0.0,
    l3_per_ccx_bytes: float = 32 * 1024 * 1024.0,
    l3_agg_bw_bps: float = 0.0,
    num_ccx: int = 1,
    dram_bytes: float = math.inf,
    dram_bw_bps: float = 0.0,
    l2_inclusive: bool = False,
    l3_inclusive: bool = False,
    coherent_l3_bypass: bool = True,
    dram_q_half_bytes: float = 0.0,
) -> tuple[MemoryTier, ...]:
    """Construct a sound 3-level CPU cache hierarchy (RF -> L1d -> L2 -> L3/CCX -> DRAM)."""
    hierarchy: MemoryHierarchy = MemoryHierarchy.from_cpu_cache(
        max(1, int(cores)),
        regfile_per_core_bytes,
        l1d_per_core_bytes,
        l1d_agg_bw_bps,
        l2_per_core_bytes,
        l2_agg_bw_bps,
        l3_per_ccx_bytes,
        l3_agg_bw_bps,
        max(1, int(num_ccx)),
        dram_bytes,
        dram_bw_bps,
        l2_inclusive,
        l3_inclusive,
        coherent_l3_bypass,
        dram_q_half_bytes,
    )
    return tuple(MemoryTier(**row) for row in hierarchy.tiers())
