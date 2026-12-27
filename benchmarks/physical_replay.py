"""Replay generated products on NVIDIA hardware and inspect the loaded functions.

The smaller per-block limits are hypothetical. The compilation, launches,
function attributes and arithmetic comparisons use the selected CUDA device.
"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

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


def allocation(runtime: ModuleType, target: pl.ConstraintIR, route: str) -> Record:
    """Read the exact specialization used for this one-shape helper."""
    dynamic: int = 0
    function: Any
    if route.startswith("triton:"):
        # Triton 3.6 caches the compiled binary per device and signature.
        (kernel,) = (v for k, v in vars(runtime).items() if k.startswith("_kernel_"))
        (binary,) = kernel.device_caches[torch.cuda.current_device()][0].values()
        function = driver.CUfunction(binary.function)
        dynamic = binary.metadata.shared
        threads: int = binary.metadata.num_warps * target.limits.warp_size
    else:
        # The scalar CUDA product allocates its two panels statically.
        (key,) = runtime._cuda_functions
        function = runtime._cuda_functions[key][1]
        threads = 8 * key[-1]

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
        static_bytes=static,
        dynamic_bytes=dynamic,
        local_bytes_per_thread=attribute("LOCAL_SIZE_BYTES"),
    )
    if not usage["feasible"]:
        raise AssertionError((route, target.revision(), usage))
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
            name: {"shape": list(t.shape), "dtype": dtype, "device": str(t.device)}
            for name, t in (("x", x), ("y", y))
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
    return {
        "backend": backend,
        "dispatch": mode,
        "product": product,
        "dtype": dtype,
        "mnk": shape,
        "constraint_revision": target.revision(),
        "block_limit_bytes": target.limits.smem_per_cta,
        "schedule": fused["launches"][0]["schedule"],
        "modeled_scratch": fused["cost"]["scratch"],
        "calls": site["counts"],
        "allocation": allocation(runtime, target, route)
        if route.startswith(backend + ":")
        else None,
        "max_abs_vs_rounded": (actual - rounded).abs().max().item(),
        "relative_l2_vs_fp64": (
            (actual.double() - oracle).norm() / oracle.norm()
        ).item(),
    }


def study(gpu: str, root: Path) -> Record:
    selection: DeviceSelection = DeviceSelection.resolve(gpu)
    device: pl.ConstraintIR = pl.compile_constraints(selection)
    major, minor = torch.cuda.get_device_capability()
    if device.arch != f"sm{major}{minor}" or not device.limits.supported:
        raise ValueError(
            f"Select a profile with allocation data for SM {major}.{minor}"
        )

    def environment(limit_kib: int | None) -> pl.ConstraintIR:
        catalog: Record = {device.arch: {"max_smem_per_cta_kb": limit_kib}}
        ir: pl.ConstraintIR = (
            device
            if limit_kib is None
            else pl.compile_constraints(
                selection, config={"catalogs": {"architectures": catalog}}
            )
        )
        return pl.ConstraintIR.from_dict(
            json.loads(json.dumps(ir.to_dict(), allow_nan=False))
        )

    targets: dict[int | None, pl.ConstraintIR] = {
        cap: environment(cap) for cap in (None, 16, 8, 2)
    }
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
            for limit in (None, 16, 8):
                rows.append(
                    replay(
                        source,
                        model,
                        targets[limit],
                        "triton",
                        "static",
                        product,
                        "fp32",
                        (256, 64, 1024),
                        root / f"output-{len(rows)}",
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
                            targets[cap],
                            backend,
                            mode,
                            product,
                            dtype,
                            (257, 128, 513),
                            root / f"output-{len(rows)}",
                        )
                    )
    return {
        "device": torch.cuda.get_device_name(),
        "seed": SEED,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "proofline": pl.__version__,
        "generated": sum(row["allocation"] is not None for row in rows),
        "cases": rows,
    }


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", required=True, help="Local measured profile or matching preset"
    )
    args: argparse.Namespace = parser.parse_args()
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as work:
        print(json.dumps(study(args.gpu, Path(work)), indent=2, allow_nan=False))
