"""Select one linked tensor operation and bind its kernel problem.

The semantic projection owns shapes and call identities. These are adapters to
existing solver contracts, not defaults pulled from the scheduling catalog.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput


Site = dict[str, Any]
_ROWS: dict[str, str] = {
    "layer_norm": "layernorm",
    "rms_norm": "rmsnorm",
    "softmax": "softmax",
    "cross_entropy": "cross_entropy",
    "cross_entropy_loss": "cross_entropy",
}
_DECODER_ALIASES: dict[str, str] = {
    "decoder.query": "attention.q_proj",
    "decoder.key": "attention.k_proj",
    "decoder.value": "attention.v_proj",
    "decoder.output": "attention.o_proj",
    "decoder.attention": "attention.sdpa",
    "decoder.up": "ffn.up_proj",
    "decoder.gate": "ffn.gate_proj",
    "decoder.down": "ffn.down_proj",
    "decoder.moe": "ffn.experts.up_proj",
    "decoder.norm": "attn_norm",
    "decoder.logits": "lm_head",
}


def select_site(
    sites: Sequence[Site], region: str | int | None = None, *, family: str | None = None
) -> Site:
    """Select by invocation id, full call-site name, or unique symbolic name."""
    key: str = "" if region is None else str(region).strip()
    if region is not None and not key:
        raise ValueError("region must be a nonempty name or a nonnegative site id")
    matches: list[Site]
    if not key:
        matches = list(sites)
    elif key.isdecimal():
        matches = [site for site in sites if site["id"] == int(key)]
    else:
        matches = [s for s in sites if s["name"] == key]
        if not matches:
            matches = [
                s
                for s in sites
                if key
                in (
                    s.get("receiver"),
                    s.get("op"),
                    f"%{s['term']}",
                    f"{s['function']}%{s['term']}",
                )
            ]
        if not matches and key in _DECODER_ALIASES:
            matches = [
                s for s in sites if s.get("decoder_role") == _DECODER_ALIASES[key]
            ]
    if len(matches) == 1:
        return matches[0]
    # The compact decoder dialect denotes a fold. A repeated operation with
    # identical geometry is one kernel specialization, even across many layers.
    if (
        matches
        and (not key or key in _DECODER_ALIASES)
        and matches[0].get("decoder_role")
    ):
        first: Site = matches[0]
        if all(
            s.get("decoder_role") == first["decoder_role"]
            and s.get("dimensions") == first.get("dimensions")
            and s["input_shapes"] == first["input_shapes"]
            and s["dtype"] == first["dtype"]
            and s["attributes"] == first["attributes"]
            for s in matches[1:]
        ):
            return first
    label: str = family or "tensor"
    reason: str = "Ambiguous" if matches else "Unknown" if key else "No compatible"
    choices: Sequence[Site] = matches or sites
    examples: str = ", ".join(
        f"{s['id']}={s['name']} ({s.get('receiver') or s['op']})" for s in choices[:12]
    )
    if len(choices) > 12:
        examples += f", ... ({len(choices)} sites)"
    hint: str = f"; select --region from {examples}" if examples else ""
    raise ValueError(f"{reason} {label} region {key!r}{hint}")


def all_sites(
    subject: SemanticInput,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
) -> list[Site]:
    """Expose the native invocation, with optional stable decoder role aliases."""
    sites: list[Site] = subject.sites(
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
        training=training,
    )
    return decorate_sites(subject, sites)


def decorate_sites(subject: SemanticInput, sites: list[Site]) -> list[Site]:
    """Add decoder aliases to the ordered sites of an existing projection."""
    if not subject.graph.is_decoder:
        return sites
    result: list[Site] = []
    for site in sites:
        receiver: str = site["receiver"]
        role: str = (
            receiver.split(".", 2)[-1] if receiver.startswith("layers.") else receiver
        )
        result.append({**site, "decoder_role": role})
    return result


def _shape(site: Site, role: str, position: int) -> list[int]:
    # Ordered arguments preserve Python evaluation order. A keyword binding
    # must override the conventional positional slot.
    for operand in site["inputs"]:
        if operand.get("role") == role:
            return operand["shape"]
    shapes: list[list[int]] = site["input_shapes"]
    return shapes[position] if len(shapes) > position else []


def _truth(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true"}


def product_operands(site: Site) -> tuple[Site, Site]:
    """Resolve named operands once for both geometry and storage layout."""
    op: str = site["op"]
    offset: int = int(op in ("addmm", "baddbmm"))
    lhs, rhs = {
        "linear": ("input", "weight"),
        "baddbmm": ("batch1", "batch2"),
        "addmm": ("mat1", "mat2"),
        "bmm": ("input", "mat2"),
        "mm": ("input", "mat2"),
        "mv": ("input", "vec"),
        "dot": ("input", "tensor"),
    }.get(op, ("input", "other"))
    ports: list[Site] = site["inputs"]
    by_role: dict[str, Site] = {port["role"]: port for port in ports}
    return by_role.get(lhs, ports[offset]), by_role.get(rhs, ports[offset + 1])


def _product(site: Site) -> Site | None:
    op: str = site["op"]
    out: list[int] = site["output_shape"]
    if op not in ("linear", "mm", "bmm", "matmul", "addmm", "baddbmm", "mv", "dot"):
        return None
    if len(site["inputs"]) < 2 + int(op in ("addmm", "baddbmm")):
        return None
    a, b = product_operands(site)
    left: list[int] = a["shape"]
    right: list[int] = b["shape"]
    if not left or not right:
        return None
    columns: int = out[-1] if op == "linear" else right[-1] if len(right) >= 2 else 1
    if len(right) <= 2 and a.get("flatten_rows", True):
        # A shared RHS is one matrix for the entire left token grid. Keep
        # this projection in step with the native semantic GemmDesc.
        return {"m": math.prod(left[:-1]), "n": columns, "k": left[-1], "batch": 1}
    # Rank-one matmul promotes then removes the synthetic matrix axes.
    axes: int = int(len(left) > 1) + int(len(right) > 1)
    return {
        "m": left[-2] if len(left) > 1 else 1,
        "n": columns,
        "k": left[-1],
        "batch": math.prod(out[: len(out) - axes]),
    }


def _attention(site: Site) -> Site | None:
    if site["op"] != "scaled_dot_product_attention":
        return None
    q: list[int] = _shape(site, "query", 0)
    k: list[int] = _shape(site, "key", 1)
    v: list[int] = _shape(site, "value", 2)
    if min(len(q), len(k), len(v)) < 2:
        return None
    attrs: Site = site["attributes"]
    out: list[int] = site["output_shape"]
    result: Site = {
        "batch": math.prod(out[:-3]),
        "num_q_heads": out[-3] if len(out) >= 3 else 1,
        "num_kv_heads": k[-3] if len(k) >= 3 else 1,
        "q_len": q[-2],
        "kv_len": k[-2],
        "head_dim": q[-1],
        "v_head_dim": v[-1],
        "causal": _truth(attrs.get("is_causal", False)),
    }
    if result["causal"]:
        result["causal_alignment"] = (
            "bottom_right"
            if site.get("decoder_role") or _truth(attrs.get("bottom_right"))
            else "top_left"
        )
    rank: int = int(attrs.get("kv_lora_rank", 0))
    if rank:
        result.update(
            mla_kv_lora_rank=rank, mla_rope_dim=int(attrs["qk_rope_head_dim"])
        )
    return result


def _normalized_rank(site: Site) -> int:
    attrs = site["attributes"]
    rank = int(attrs.get("normalized_rank", 0))
    if rank:
        return rank
    # Older images may have only the affine ports or the normalized suffix.
    for operand in site["inputs"]:
        if operand.get("role") in ("weight", "bias") and operand["shape"]:
            return len(operand["shape"])
    if str(attrs.get("normalized_shape", "")).startswith(("(", "[")):
        suffix = ast.literal_eval(str(attrs["normalized_shape"]))
        if isinstance(suffix, (list, tuple)):
            return len(suffix)
    return 1


def _logsumexp_width(site: Site, shape: list[int]) -> int:
    dim = ast.literal_eval(str(site["attributes"].get("dim", -1)))
    axes = dim if isinstance(dim, (list, tuple)) else [dim]
    if not axes:
        raise ValueError(f"{site['name']}: expected at least one reduction dim")
    normalized: set[int] = set()
    for axis in axes:
        if type(axis) is not int or not -len(shape) <= axis < len(shape):
            raise ValueError(f"{site['name']}: invalid reduction dim {axis}")
        index = axis % len(shape)
        if index in normalized:
            raise ValueError(f"{site['name']}: duplicate reduction dim {axis}")
        normalized.add(index)
    return math.prod(shape[i] for i in normalized)


def reduction_shape(site: Site) -> tuple[int, int] | None:
    """Logical rows and reduced elements per invocation, not a kernel ABI."""
    op = site["op"]
    if op == "scaled_dot_product_attention":
        dims = _attention(site)
        if dims is None:
            return None
        rows = dims["batch"] * dims["num_q_heads"] * dims["q_len"]
        return rows, dims["kv_len"]
    x = _shape(site, "input", 0)
    if not x:
        return None
    if op in ("softmax", "_softmax"):
        axis = int(site["attributes"].get("dim", -1))
        if not -len(x) <= axis < len(x):
            raise ValueError(f"{site['name']}: invalid softmax dim {axis}")
        width = x[axis]
    elif op == "logsumexp":
        width = _logsumexp_width(site, x)
    elif op in ("layer_norm", "rms_norm"):
        rank = _normalized_rank(site)
        if not 1 <= rank <= len(x):
            raise ValueError(f"{site['name']}: invalid normalization rank {rank}")
        width = math.prod(x[-rank:])
    elif op in ("cross_entropy", "cross_entropy_loss"):
        # Cross-entropy takes the class axis after the optional batch.
        width = x[1] if len(x) > 1 else x[0]
    else:
        return None
    return (math.prod(x) // width, width) if width else None


def _row(site: Site) -> Site | None:
    kind = _ROWS.get(site["op"])
    shape = reduction_shape(site) if kind else None
    if shape is None:
        return None
    rows, width = shape
    return {"num_rows": rows, "hidden_dim": width, "op_kind": kind}


def _moe(site: Site) -> Site | None:
    if (
        site["op"] != "grouped_linear"
        or site.get("decoder_role") != "ffn.experts.up_proj"
    ):
        return None
    x: list[int] = _shape(site, "input", 0)
    attrs: Site = site["attributes"]
    return {
        "num_experts": int(attrs["n_routed_experts"]),
        "top_k_experts": int(attrs["top_k"]),
        "total_tokens": math.prod(x[:-1]),
        "hidden_dim": x[-1],
        "ffn_dim": int(attrs.get("d_expert", site["output_shape"][-1])),
        "gated_mlp": _truth(attrs["gated_mlp"]),
    }


def region_dimensions(site: Site, family: str) -> Site | None:
    """Bind the physical solver's typed operand names for one operation."""
    if family in ("gemm", "fused_mlp"):
        return _product(site)
    if family in ("attention", "sdpa"):
        return _attention(site)
    if family == "moe":
        return _moe(site)
    if family in ("reduction", "norm", "recurrent_megakernel"):
        row: Site | None = _row(site)
        if family == "recurrent_megakernel" and (
            not row or row.pop("op_kind") != "rmsnorm"
        ):
            return None
        return row
    return None


def kernel_regions(
    subject: SemanticInput,
    family: str | None = None,
    *,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    training: bool = False,
) -> list[Site]:
    sites: list[Site] = all_sites(
        subject,
        batch_size=batch_size,
        prompt_len=prompt_len,
        context_len=context_len,
        training=training,
    )
    families: tuple[str, ...] = (
        (family,) if family else ("gemm", "attention", "reduction", "moe")
    )
    result: list[Site] = []
    consumers: dict[int, list[Site]] = {}
    if family == "fused_mlp":
        for node in sites:
            for parent in node["parents"]:
                consumers.setdefault(parent, []).append(node)
    for site in sites:
        for kind in families:
            dimensions: Site | None = region_dimensions(site, kind)
            if dimensions is not None:
                record: Site = {**site, "family": kind, "dimensions": dimensions}
                if kind in ("gemm", "fused_mlp"):
                    bias: bool = site["op"] == "linear" and len(site["inputs"]) == 3
                    if site["op"] in ("addmm", "baddbmm"):
                        offset: list[int] = _shape(site, "input", 0)
                        bias = bool(
                            offset
                            and offset[-1] == dimensions["n"]
                            and math.prod(offset[:-1]) == 1
                        )
                    ops: list[str] = ["bias"] if bias else []
                    if kind == "fused_mlp":
                        downstream: list[Site] = consumers.get(site["id"], [])
                        activation: str = (
                            downstream[0]["op"] if len(downstream) == 1 else ""
                        )
                        if activation in ("silu", "relu", "sigmoid") or (
                            activation == "gelu"
                            and downstream[0]["attributes"].get("approximate") == "tanh"
                        ):
                            ops.append(activation)
                        else:
                            # The explicit fused-MLP family requests a SiLU starter
                            # when no compatible activation follows the product.
                            ops.append("silu")
                            record["template_activation"] = "silu"
                    if ops:
                        record["epilogue_ops"] = ops
                result.append(record)
                break
    return result


def scaffold_dimensions(site: Site) -> Site:
    """Translate a resolved operation into the executable starter's exact ABI."""
    shape: Site = dict(site["dimensions"])
    if site["family"] == "attention":
        attrs: Site = site["attributes"]
        if shape.get("mla_kv_lora_rank"):
            raise ValueError(
                "MLA uses a latent KV layout; the starter requires dense Q/K/V"
            )
        if shape.pop("v_head_dim", shape["head_dim"]) != shape["head_dim"]:
            raise ValueError(
                "The attention starter requires equal QK and V head widths"
            )
        if len(site["inputs"]) > 3 or float(attrs.get("dropout_p", 0)):
            raise ValueError(
                "The attention starter requires unmasked or causal SDPA with zero dropout"
            )
        if attrs.get("scale", "None") != "None" and not math.isclose(
            float(attrs["scale"]), shape["head_dim"] ** -0.5
        ):
            raise ValueError(
                "The attention starter uses the inverse square-root head scale"
            )
        for key in ("sliding_window", "sparse_attn_kv_budget"):
            if 0 < int(attrs.get(key, 0)) < shape["kv_len"]:
                raise ValueError(f"{key} requires a specialized attention starter")
    elif site["family"] in ("gemm", "fused_mlp"):
        if site["op"] in ("addmm", "baddbmm"):
            if not site.get("epilogue_ops") or "bias" not in site["epilogue_ops"]:
                raise ValueError(
                    "The GEMM starter supports column bias for additive products"
                )
            if any(
                float(site["attributes"].get(key, 1)) != 1 for key in ("alpha", "beta")
            ):
                raise ValueError("The GEMM starter requires unit alpha and beta")
        if site.get("epilogue_ops"):
            shape["epilogue_ops"] = site["epilogue_ops"]
    return shape
