"""Semantic projections for operator queries, independent of device and search policy.

An operator can be specified by its own mathematical shape, or selected from a
linked entry. Only the latter has source attribution. Both are specialized to
the same geometry before entering the physical schedulers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.host.regions import Site


@dataclass(frozen=True, slots=True)
class Product:
    m: int
    n: int
    k: int
    batch: int = 1

    @property
    def flops(self) -> int:
        return 2 * self.batch * self.m * self.n * self.k

    def compulsory_bytes(self, widths: tuple[float, float, float]) -> float:
        left, right, output = widths
        return self.batch * (
            self.m * self.k * left + self.k * self.n * right + self.m * self.n * output
        )


@dataclass(frozen=True, slots=True)
class Attention:
    batch: int
    num_q_heads: int
    num_kv_heads: int
    q_len: int
    kv_len: int
    head_dim: int
    v_head_dim: int
    causal: bool
    causal_alignment: str
    mla_kv_lora_rank: int | None = None
    mla_rope_dim: int = 0


@dataclass(frozen=True, slots=True)
class Experts:
    num_experts: int
    total_tokens: int
    top_k_experts: int
    hidden_dim: int
    ffn_dim: int
    gated_mlp: bool


@dataclass(frozen=True, slots=True)
class Rows:
    num_rows: int
    hidden_dim: int
    op_kind: str


@dataclass(frozen=True, slots=True)
class LaunchChain:
    """Serial steps; distinguish a mean per-launch time from the total floor."""

    kernels: int
    per_kernel_us: float

    @property
    def floor_us(self) -> float:
        return self.per_kernel_us * self.kernels


_GEOMETRY: dict[str, tuple[str, ...]] = {
    name: tuple(key.name for key in fields(cls))
    for name, cls in (
        ("gemm", Product),
        ("fused_mlp", Product),
        ("attention", Attention),
        ("moe", Experts),
        ("reduction", Rows),
        ("recurrent_megakernel", Rows),
    )
}


@dataclass(frozen=True, slots=True)
class Operator:
    """One per-call projection, possibly carrying its original tensor site."""

    family: str
    dimensions: Mapping[str, Any]
    site: Site | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", MappingProxyType(dict(self.dimensions)))

    @classmethod
    def from_descriptor(cls, family: str, values: Mapping[str, Any]) -> Operator:
        """Separate mathematical axes from implementation budgets and search controls."""
        dimensions: dict[str, Any] = {
            key: values[key] for key in _GEOMETRY.get(family, ()) if key in values
        }
        if family == "recurrent_megakernel" and "recurrent_steps" in values:
            dimensions["recurrent_steps"] = values["recurrent_steps"]
        return cls(family, dimensions)

    @classmethod
    def from_site(cls, site: Site, family: str | None = None) -> Operator | None:
        from proofline.host.regions import region_dimensions

        kind: str | None = family or site.get("family")
        if kind == site.get("family") and kind and "dimensions" in site:
            dims: Site = dict(site["dimensions"])
            if site.get("epilogue_ops"):
                dims["epilogue_ops"] = tuple(site["epilogue_ops"])
            return cls(kind, dims, site)
        for candidate in (kind,) if kind else ("gemm", "attention", "reduction", "moe"):
            dimensions: Site | None = region_dimensions(site, candidate)
            if dimensions is not None:
                return cls(candidate, dimensions, site)
        return None

    def bind(self, options: Mapping[str, Any]) -> dict[str, Any]:
        """A shape assertion cannot silently respecialize an already linked program."""
        for name, value in self.dimensions.items():
            supplied: Any = options.get(name)
            if name == "epilogue_ops" and supplied is not None:
                supplied = (supplied,) if isinstance(supplied, str) else tuple(supplied)
            if supplied is not None and (
                supplied != value
                or isinstance(supplied, bool) != isinstance(value, bool)
            ):
                label: str = self.site["name"] if self.site else self.family
                raise ValueError(
                    f"{label}: {name}={supplied!r} conflicts with semantic {name}={value!r}"
                )
        return {**options, **self.dimensions}


SCAFFOLD_AXES: dict[str, tuple[str, ...]] = {
    "gemm": _GEOMETRY["gemm"],
    "attention": (
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
    ),
    "reduction": ("op_kind", "num_rows", "hidden_dim"),
    "moe": (
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "hidden_dim",
        "ffn_dim",
        "skew_factor",
    ),
    "fused_mlp": _GEOMETRY["gemm"],
    "recurrent_megakernel": ("num_rows", "hidden_dim", "recurrent_steps"),
}
_FORGE_KEYS: dict[str, str] = {
    "num_q_heads": "heads",
    "num_kv_heads": "kv_heads",
    "num_experts": "experts",
    "total_tokens": "tokens",
    "hidden_dim": "hidden",
    "ffn_dim": "ffn",
    "skew_factor": "skew",
    "num_rows": "rows",
    "recurrent_steps": "steps",
}
_FLAGS: dict[str, tuple[str, ...]] = {
    "gemm": ("epilogue_ops",),
    "fused_mlp": ("epilogue_ops",),
    "attention": ("causal", "causal_alignment"),
    "moe": ("gated_mlp",),
}
SCAFFOLD_FIELDS: frozenset[str] = frozenset(
    field for keys in (*SCAFFOLD_AXES.values(), *_FLAGS.values()) for field in keys
)


def family_operator(
    family: str,
    supplied: Mapping[str, Any],
    defaults: Mapping[str, Any],
    site: Site | None = None,
) -> Operator:
    """Bind one shape using either today's settings or a saved session's conventions."""
    if family not in SCAFFOLD_AXES:
        raise ValueError(
            f"family must be one of {tuple(SCAFFOLD_AXES)}, got {family!r}"
        )
    dimensions: dict[str, Any] = {}
    for key in SCAFFOLD_AXES[family]:
        value: Any = supplied.get(key)
        # Explicit None selects multi-head attention; omission uses configured KV heads.
        if value is None and not (key == "num_kv_heads" and key in supplied):
            value = defaults[_FORGE_KEYS.get(key, key)]
        dimensions[key] = value
    for key in _FLAGS.get(family, ()):
        if key not in supplied:
            continue
        if key == "epilogue_ops":
            operations: Any = supplied[key]
            if operations:
                dimensions[key] = (
                    (operations,) if isinstance(operations, str) else tuple(operations)
                )
        else:
            dimensions[key] = supplied[key]
    return Operator(family, dimensions, site)


@lru_cache(maxsize=256)
def _layout(target: ConstraintIR, canonical: str) -> dict[str, Any]:
    # The native layout property materializes the full catalog. Share just
    # the selected immutable row across sites and repeated schedule probes.
    return target.layouts[canonical]


def activation_bytes(target: ConstraintIR, canonical: str) -> float:
    """A distinct activation quote is valid even for a native, unpacked type."""
    return float(_layout(target, canonical)["activation_bytes"])


def kernel_dtype(
    family: str,
    target: ConstraintIR,
    dtype: str,
    *,
    operand_widths: tuple[float, float, float] | None = None,
) -> str:
    """Resolve the actual operand type of a weight-free kernel.

    A W4A16 model projects FP16 activations for a row reduction or SDPA;
    the packed storage format belongs to the matrix product's weight.
    """
    canonical: str = target.canonical_format(dtype.removeprefix("torch."))
    if family in ("attention", "reduction", "recurrent_megakernel", "moe"):
        return activation_dtype(target, canonical)
    if (
        operand_widths
        and operand_widths == (activation_bytes(target, canonical),) * 3
    ):
        return activation_dtype(target, canonical)
    return canonical


def activation_dtype(target: ConstraintIR, canonical: str) -> str:
    """Map a combined format to its activation storage in the pinned catalog."""
    layout: dict[str, Any] = _layout(target, canonical)
    width: float = layout["activation_bytes"]
    if not layout["packed"] or width == target.profile.storage_bytes(canonical):
        return canonical
    execution: str = layout["trace_dtype"]
    if width == target.profile.storage_bytes(execution):
        return execution
    if width == 1:
        return "fp8"
    raise ValueError(f"{canonical} has no direct {width:g}-byte activation type")


def activation_spelling(target: ConstraintIR, spelling: str) -> str:
    """Preserve ISA-specific aliases unless the activation uses another format."""
    canonical: str = target.canonical_format(spelling)
    execution: str = activation_dtype(target, canonical)
    return spelling if execution == canonical else execution


def product_storage(
    target: ConstraintIR,
    dtype: str,
    operand_widths: tuple[float, float, float] | None = None,
) -> tuple[str, tuple[float, float, float] | None]:
    """A combined weight format on a shape-only GEMM applies to its RHS.

    Explicit tensor roles can place the weight on the left, or define a
    weight-free matrix product, and always take precedence.
    """
    canonical: str = target.canonical_format(dtype.removeprefix("torch."))
    if operand_widths is None:
        layout: dict[str, Any] = _layout(target, canonical)
        weight: float = target.profile.storage_bytes(canonical)
        activation: float = layout["activation_bytes"]
        if activation != weight:
            operand_widths = (activation, weight, activation)
    execution: str = kernel_dtype(
        "gemm", target, canonical, operand_widths=operand_widths
    )
    return (dtype if execution == canonical else execution), operand_widths
