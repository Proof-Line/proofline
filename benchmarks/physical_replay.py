"""Replay generated products or row computations on NVIDIA hardware.

The smaller per-block limits are hypothetical. The compilation, launches,
function attributes and arithmetic comparisons use the selected CUDA device.
"""

from __future__ import annotations

import argparse
import json
import math
import runpy
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any
from unittest.mock import patch

import torch
import triton
from cuda.bindings import driver

import proofline as pl
from proofline.hardware.devices import DeviceSelection
from proofline.source import Backend, Dispatch, compile_files, from_ir

Record = dict[str, Any]
SEED: int = 22127
TAIL_TARGETS: tuple[tuple[Backend, int], ...] = (("triton", 8), ("cuda", 2))
DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


@dataclass(frozen=True)
class Case:
    backend: Backend
    dtype: str
    shape: tuple[int, int, int]
    limits: dict[str, int] = field(default_factory=dict)
    symbolic: bool = False


BASE: tuple[Case, ...] = (
    Case("triton", "fp32", (256, 64, 1024)),
    Case("triton", "fp32", (256, 64, 1024), {"max_smem_per_cta_kb": 16}),
    Case("triton", "fp32", (256, 64, 1024), {"max_smem_per_cta_kb": 8}),
)
# Contrast whole-warp ceilings, non-binary tiles, deep reductions and
# backend register allocation. The driver witnesses the chosen geometry.
DERIVED: tuple[Case, ...] = (
    Case("triton", "fp16", (96, 128, 256)),
    Case("triton", "fp16", (3, 128, 1024)),
    Case(
        "triton",
        "fp16",
        (73, 81, 197),
        {"max_smem_per_cta_kb": 8, "max_threads_per_cta": 32},
    ),
    Case("triton", "fp32", (128, 80, 127), {"max_threads_per_cta": 64}),
    Case("triton", "fp16", (32, 64, 65536)),
    Case("cuda", "fp32", (264, 264, 1536), {"max_smem_per_cta_kb": 6}),
    Case("cuda", "fp16", (265, 257, 513), {"max_smem_per_cta_kb": 6}),
    Case("triton", "fp16", (257, 65, 521), {"max_regs_per_thread_hw": 40}),
    Case(
        "triton",
        "fp16",
        (128, 4096, 1024),
        {
            "max_regs_per_thread_hw": 64,
            "max_smem_per_cta_kb": 32,
            "max_threads_per_cta": 192,
        },
    ),
    Case("triton", "fp16", (73, 65, 257), {"max_regs_per_cta_hw": 8192}, symbolic=True),
    Case("cuda", "fp16", (73, 65, 257), {"max_regs_per_cta_hw": 8192}, symbolic=True),
)


def allocation(
    runtime: ModuleType,
    target: pl.ConstraintIR,
    route: str,
    cuda_block: tuple[int, int] | None = None,
) -> Record:
    """Read the exact specialization used for this one-shape helper."""
    dynamic: int = 0
    function: Any
    if route.startswith("triton:"):
        # Triton 3.6 caches the compiled binary per device and signature.
        (kernel,) = (v for k, v in vars(runtime).items() if k.startswith("_kernel_"))
        (binary,) = kernel.device_caches[torch.cuda.current_device()][0].values()
        function = driver.CUfunction(binary.function)
        dynamic = binary.metadata.shared
        threads: int = binary.metadata.num_warps * binary.metadata.warp_size
        stages: int = binary.metadata.num_stages
    else:
        (key,) = runtime._cuda_functions
        function = runtime._cuda_functions[key][1]
        # Products use eight thread rows. A reduction can also reserve
        # dynamic shared memory; read both values from its actual launch.
        threads, dynamic = cuda_block if cuda_block else (8 * key[-1], 0)
        stages = 1

    def attribute(name: str) -> int:
        field: Any = getattr(driver.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + name)
        status, value = driver.cuFuncGetAttribute(field, function)
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuFuncGetAttribute({name}): {status}")
        return int(value)

    static: int = attribute("SHARED_SIZE_BYTES")
    usage: Record = dict(
        target.evaluate_launch(threads, attribute("NUM_REGS"), static + dynamic)
    )
    usage.update(
        pipeline_stages=stages,
        max_function_threads=attribute("MAX_THREADS_PER_BLOCK"),
        static_bytes=static,
        dynamic_bytes=dynamic,
        local_bytes_per_thread=attribute("LOCAL_SIZE_BYTES"),
    )
    if not usage["feasible"] or threads > usage["max_function_threads"]:
        raise AssertionError((route, target.revision(), usage))
    assert usage["registers"] <= target.limits.max_registers_per_thread
    assert (
        usage["warps_per_cta"] * usage["allocated_registers_per_warp"]
        <= target.limits.max_registers_per_cta
    ), usage
    return usage


@torch.inference_mode()
def replay(
    source: Path,
    model: Record,
    target: pl.ConstraintIR,
    backend: Backend,
    mode: Dispatch,
    product: str,
    dtype: str,
    shape: tuple[int, int, int],
    destination: Path,
    *,
    symbolic: bool = False,
) -> Record:
    m, n, k = shape
    precision: torch.dtype = DTYPES[dtype]
    generator: torch.Generator = torch.Generator(device="cuda").manual_seed(SEED)
    x: torch.Tensor = torch.randn(
        (k, m) if "x.T" in product else (m, k),
        generator=generator,
        device="cuda",
        dtype=precision,
    )
    y: torch.Tensor = torch.randn(
        (n, k) if "y.T" in product else (k, n),
        generator=generator,
        device="cuda",
        dtype=precision,
    )
    if k > 4096:
        # Keep the long-reduction oracle on the same numerical scale as
        # the ordinary cases, including products near ReLU's zero crossing.
        x.div_(math.sqrt(k))
    report: Record = from_ir(
        model,
        stage="optimize",
        constraints=target,
        project_root=source,
        entry="Projection",
        backend=backend,
        semantics="numerical",
        objective="memory",
        dispatch=mode,
        instrument_dispatch=True,
        cuda_graphs=False,
        inputs={
            name: {
                "shape": axes if symbolic else list(t.shape),
                "dtype": dtype,
                "device": str(t.device),
            }
            for name, t, axes in (("x", x, ["M", "K"]), ("y", y, ["K", "N"]))
        },
        emit_source=destination,
    )
    assert model["program"] == report["program"]
    assert report["deployment"]["target"]["constraint_revision"] == target.revision()
    choice: Record = report["optimization"]["functions"][0]["gpu_choices"][0]
    fused: Record = next(a for a in choice["alternatives"] if a["name"] == "fuse")
    assert report["deployment"]["device_regions"], fused
    package: Record = runpy.run_path(str(destination / "model.py"))
    module: torch.nn.Module = package["Projection"]().eval()
    runtime: ModuleType = package["_proofline_gpu"]
    a: torch.Tensor = x.T if "x.T" in product else x
    b: torch.Tensor = y.T if "y.T" in product else y
    # Eager BF16 can reduce in a lower precision than these kernels.
    # Compare generated calls with FP64 rounded once to the output type.
    oracle: torch.Tensor = torch.relu(a.double() @ b.double())
    rounded: torch.Tensor = oracle.to(precision)
    eager: torch.Tensor = torch.relu(a @ b)
    for _ in range(3):
        actual: torch.Tensor = module(x, y)
        torch.cuda.synchronize()
        (site,) = runtime.proofline_dispatch_stats().values()
        route: str = site["last"]
        if route == "reference:layout":
            assert mode == "multiversion" and "x.T" in product
            assert torch.equal(actual, eager)
        else:
            assert route.startswith(backend + ":"), site
            torch.testing.assert_close(
                actual, rounded, atol=2e-4, rtol=max(torch.finfo(precision).eps, 2e-5)
            )
    schedule: Record = fused["launches"][0]["schedule"]
    resources: Record | None = None
    if route.startswith(backend + ":"):
        resources = allocation(runtime, target, route)
        bucket: Record = next(b for b in schedule["buckets"] if b["limit"] >= m)
        assert route.endswith(f":{bucket['block']}x{bucket['warps']}"), (
            route,
            schedule,
        )
        assert resources["warps_per_cta"] == bucket["warps"], (resources, schedule)
        assert resources["pipeline_stages"] == schedule["stages"], (resources, schedule)
    return {
        "backend": backend,
        "dispatch": mode,
        "product": product,
        "dtype": dtype,
        "mnk": shape,
        "constraint_revision": target.revision(),
        "block_limit_bytes": target.limits.smem_per_cta,
        "thread_limit": target.limits.max_threads,
        "registers_per_thread_limit": target.limits.max_registers_per_thread,
        "registers_per_cta_limit": target.limits.max_registers_per_cta,
        "schedule": schedule,
        "modeled_scratch": fused["cost"]["scratch"],
        "calls": site["counts"],
        "allocation": resources,
        "max_abs_vs_rounded": (actual - rounded).abs().max().item(),
        "relative_l2_vs_fp64": (
            (actual.double() - oracle).norm() / oracle.norm()
        ).item(),
    }


@dataclass(frozen=True)
class RowCase:
    width: int
    dtype: str
    limits: dict[str, int] = field(default_factory=dict)


ROW_CASES: tuple[RowCase, ...] = (
    RowCase(4096, "fp32"),
    RowCase(8192, "fp16"),
    RowCase(8193, "fp32", {"max_smem_per_cta_kb": 2}),
    RowCase(16384, "bf16"),
    RowCase(16384, "bf16", {"max_threads_per_cta": 32}),
    RowCase(32771, "fp16", {"max_regs_per_thread_hw": 64, "max_threads_per_cta": 128}),
    RowCase(128256, "fp32", {"max_threads_per_cta": 32, "max_smem_per_cta_kb": 1}),
)


def _row_inputs(
    entry: str, case: RowCase
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    generator: torch.Generator = torch.Generator(device="cuda").manual_seed(SEED)
    precision: torch.dtype = DTYPES[case.dtype]

    def values(limit: int, *shape: int) -> torch.Tensor:
        # Dyadic inputs keep the residual exact in all three precisions.
        return (
            torch.randint(
                -limit, limit + 1, shape, device="cuda", generator=generator
            ).to(precision)
            / 16
        )

    x: torch.Tensor = values(64, 4, case.width)
    residual: torch.Tensor = values(8, 4, case.width)
    x[1].zero_()
    residual[1].zero_()
    inputs: dict[str, torch.Tensor] = {"x": x, "residual": residual}
    if entry == "Probabilities":
        # A late maximum must renormalize every preceding block.
        x[0, -1] = 24
        x[2].abs_().neg_()
    elif entry == "CenteredNorm" and precision == torch.float32:
        x[0].add_(8192)
    z: torch.Tensor = x.double() + residual.double()
    if entry == "Probabilities":
        return inputs, torch.softmax(z, dim=-1)
    inputs["weight"] = values(32, case.width)
    if entry == "CenteredNorm":
        z = z - z.mean(dim=-1, keepdim=True)
        inputs["bias"] = values(8, case.width)
    output: torch.Tensor = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)
    output.mul_(inputs["weight"].double())
    if "bias" in inputs:
        output.add_(inputs["bias"].double())
    return inputs, output


@torch.inference_mode()
def replay_row(
    source: Path,
    model: Record,
    target: pl.ConstraintIR,
    entry: str,
    backend: Backend,
    case: RowCase,
    destination: Path,
) -> Record:
    inputs, oracle = _row_inputs(entry, case)
    report: Record = from_ir(
        model,
        stage="optimize",
        constraints=target,
        project_root=source,
        entry=entry,
        backend=backend,
        semantics="numerical",
        objective="memory",
        dispatch="static",
        instrument_dispatch=True,
        cuda_graphs=False,
        inputs={
            name: {"shape": list(t.shape), "dtype": case.dtype, "device": str(t.device)}
            for name, t in inputs.items()
        },
        emit_source=destination,
    )
    assert model["program"] == report["program"]
    assert report["deployment"]["target"]["constraint_revision"] == target.revision()
    (region,) = report["deployment"]["device_regions"]
    assert region["symbol"].endswith(f".{entry}.forward")
    function: Record = next(
        f
        for f in report["optimization"]["functions"]
        if f["symbol"] == region["symbol"]
    )
    (choice,) = function["gpu_choices"]
    assert choice["decision"]["selected"] == "fuse"
    fused: Record = next(a for a in choice["alternatives"] if a["name"] == "fuse")
    (launch,) = fused["launches"]
    schedule: Record = launch["schedule"]
    bucket: Record = next(b for b in schedule["buckets"] if b["limit"] >= case.width)
    row: Record = schedule["row"]
    assert row["width"] == case.width
    assert (row["block"], row["warps"]) == (bucket["block"], bucket["warps"])
    assert row["chunks"] == math.ceil(case.width / row["block"])
    assert row["streaming"] == (row["chunks"] > 1)
    assert row["input_passes"] >= (2 if row["streaming"] else 1)
    assert row["row_count"] == 4
    # Each scan reads x and residual. Read the affine terms and write
    # the output once. This counts pointer requests, prior to L2 reuse.
    transfers: int = 2 * row["input_passes"] + (len(inputs) - 2) + 1
    assert (
        row["requested_bytes"]
        == transfers * 4 * case.width * inputs["x"].element_size()
    )
    package: Record = runpy.run_path(str(destination / "model.py"))
    module: torch.nn.Module = package[entry]().eval()
    runtime: ModuleType = package["_proofline_gpu"]
    cuda_launches: list[tuple[int, int]] = []
    direct: Callable[..., Any] = driver.cuLaunchKernel

    def capture(*args: Any) -> Any:
        cuda_launches.append((int(args[4]), int(args[7])))
        return direct(*args)

    precision: torch.dtype = DTYPES[case.dtype]
    rounded: torch.Tensor = oracle.to(precision)
    tolerance: float = max(torch.finfo(precision).eps, 2e-5)
    with patch.object(driver, "cuLaunchKernel", capture):
        for _ in range(3):
            actual: torch.Tensor = module(**inputs)
            if entry == "Probabilities":
                torch.testing.assert_close(
                    actual.float().sum(-1),
                    torch.ones(4, device="cuda"),
                    atol=tolerance,
                    rtol=0,
                )
            torch.testing.assert_close(
                actual,
                rounded,
                atol=2e-7 if entry == "Probabilities" else 2e-4,
                rtol=tolerance,
            )
    (site,) = runtime.proofline_dispatch_stats().values()
    route: str = site["last"]
    assert route.startswith(backend + ":") and route.endswith(
        f":{bucket['block']}x{bucket['warps']}"
    )
    if backend == "cuda":
        assert len(cuda_launches) == 3 and len(set(cuda_launches)) == 1
    resources: Record = allocation(
        runtime, target, route, cuda_launches[0] if backend == "cuda" else None
    )
    assert resources["warps_per_cta"] == bucket["warps"], (resources, bucket)
    assert resources["shared_bytes"] <= row["shared_bytes"], (resources, row)
    assert resources["registers"] <= row["register_grant"], (resources, row)
    assert row["registers_for_residency"] == min(
        row["estimated_registers_per_thread"], row["register_grant"]
    )
    return {
        "operation": entry,
        "backend": backend,
        "dtype": case.dtype,
        "width": case.width,
        "constraint_revision": target.revision(),
        "overrides": case.limits,
        "schedule": schedule,
        "modeled_scratch": fused["cost"]["scratch"],
        "calls": site["counts"],
        "allocation": resources,
        "max_abs_vs_rounded": (actual - rounded).abs().max().item(),
        "relative_l2_vs_fp64": (
            (actual.double() - oracle).norm() / oracle.norm()
        ).item(),
    }


def study(gpu: str, root: Path, *, derived: bool = False, wide: bool = False) -> Record:
    selection: DeviceSelection = DeviceSelection.resolve(gpu)
    device: pl.ConstraintIR = pl.compile_constraints(selection)
    major, minor = torch.cuda.get_device_capability()
    if device.arch != f"sm{major}{minor}" or not device.limits.supported:
        raise ValueError(
            f"Select a profile with allocation data for SM {major}.{minor}"
        )

    @cache
    def environment(**changes: int) -> pl.ConstraintIR:
        ir: pl.ConstraintIR = (
            device
            if not changes
            else pl.compile_constraints(
                selection,
                config={"catalogs": {"architectures": {device.arch: changes}}},
            )
        )
        return pl.ConstraintIR.from_dict(
            json.loads(json.dumps(ir.to_dict(), allow_nan=False))
        )

    rows: list[Record] = []
    if wide:
        source: Path = Path(__file__).resolve().parents[1] / "examples/physical_rows"
        image: Record = compile_files(source / "model.py")
        for entry in ("ResidualNorm", "CenteredNorm", "Probabilities"):
            for backend in ("triton", "cuda"):
                for row_case in ROW_CASES:
                    if row_case.dtype == "bf16" and not device.profile.supports(
                        "supports_bf16"
                    ):
                        continue
                    rows.append(
                        replay_row(
                            source,
                            image,
                            environment(**row_case.limits),
                            entry,
                            backend,
                            row_case,
                            root / f"output-{len(rows)}",
                        )
                    )
    else:
        rows = _products(root, device, environment, derived)
    return {
        "device": torch.cuda.get_device_name(),
        "seed": SEED,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "proofline": pl.__version__,
        "generated": sum(row["allocation"] is not None for row in rows),
        "cases": rows,
    }


def _products(
    root: Path,
    device: pl.ConstraintIR,
    environment: Callable[..., pl.ConstraintIR],
    derived: bool,
) -> list[Record]:
    rows: list[Record] = []
    for index, product in enumerate(("x @ y", "x.T @ y", "x @ y.T")):
        source: Path = root / f"model-{index}"
        source.mkdir()
        path: Path = source / "model.py"
        path.write_text(
            "import torch\nclass Projection(torch.nn.Module):\n"
            f"    def forward(self, x, y): return torch.relu({product})\n",
            encoding="utf-8",
        )
        model: Record = compile_files(path)
        if index == 0:
            for case in BASE + (DERIVED if derived else ()):
                rows.append(
                    replay(
                        source,
                        model,
                        environment(**case.limits),
                        case.backend,
                        "multiversion" if case.symbolic else "static",
                        product,
                        case.dtype,
                        case.shape,
                        root / f"output-{len(rows)}",
                        symbolic=case.symbolic,
                    )
                )
        for backend, cap in TAIL_TARGETS:
            for dtype in DTYPES:
                if dtype == "bf16" and not device.profile.supports("supports_bf16"):
                    continue
                for mode in ("multiversion", "static"):
                    rows.append(
                        replay(
                            source,
                            model,
                            environment(max_smem_per_cta_kb=cap),
                            backend,
                            mode,
                            product,
                            dtype,
                            (257, 128, 513),
                            root / f"output-{len(rows)}",
                        )
                    )
    return rows


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", required=True, help="Local measured profile or matching preset"
    )
    suite: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--derived",
        action="store_true",
        help="Also exercise narrow warp, register and shared memory limits",
    )
    suite.add_argument(
        "--rows",
        action="store_true",
        help="Replay fused normalization and softmax on resident and streaming row widths",
    )
    args: argparse.Namespace = parser.parse_args()
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as work:
        print(
            json.dumps(
                study(args.gpu, Path(work), derived=args.derived, wide=args.rows),
                indent=2,
                allow_nan=False,
            )
        )
