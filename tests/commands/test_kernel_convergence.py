"""Equivalent frontends reach the same typed operation before a physical decision."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline import (
    ConstraintIR,
    SemanticInput,
    compile_constraints,
    compile_serving_ir,
)
from proofline.compiler import fx_triton_codegen, kernel_forge
from proofline.compiler.forge import launches
from proofline.compiler.lowering.partition import KernelProgram
from proofline.host.kernels import forge_ir, schedule_ir
from proofline.host.operators import (
    Attention,
    Experts,
    LaunchChain,
    Operator,
    Product,
    Rows,
)
from proofline.scheduling import attention, moe, reduction, schedule_solver
from proofline.serving.models import MODEL_PRESETS
from proofline.source import from_spec

Record = dict[str, Any]


@pytest.fixture(scope="module")
def target() -> ConstraintIR:
    return compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["quarter"], "storage_bytes": 0.75}},
                "devices": {"h100": {"BW": 1.15e12}},
            }
        },
    )


@pytest.fixture(scope="module")
def product() -> SemanticInput:
    return SemanticInput(
        from_spec(
            {
                "name": "Product",
                "inputs": {"x": [3, 37, 64], "w": [64, 128]},
                "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "y"}],
            }
        )
    )


@pytest.mark.parametrize(
    ("family", "region", "model", "module", "entry", "geometry", "solve"),
    [
        (
            "gemm",
            "decoder.query",
            "llama3-8b",
            schedule_solver,
            "_schedule_product",
            Product,
            schedule_solver.solve_gemm_schedule,
        ),
        (
            "moe",
            "decoder.moe",
            "deepseek-v3",
            moe,
            "_solve_moe_grouped_gemm_schedule_impl",
            Experts,
            moe.solve_moe_grouped_gemm_schedule,
        ),
        (
            "attention",
            "decoder.attention",
            "llama3-8b",
            attention,
            "_solve_attention_schedule_impl",
            Attention,
            attention.solve_attention_schedule,
        ),
        (
            "reduction",
            "decoder.norm",
            "llama3-8b",
            reduction,
            "_solve_fused_reduction_schedule_impl",
            Rows,
            reduction.solve_fused_reduction_schedule,
        ),
    ],
)
def test_specialized_solver(
    target: ConstraintIR,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    region: str,
    model: str,
    module: Any,
    entry: str,
    geometry: type,
    solve: Any,
) -> None:
    subject: SemanticInput = SemanticInput(
        compile_serving_ir(replace(MODEL_PRESETS[model], n_layers=4))
    )
    execute = getattr(module, entry)
    requests: list[tuple[Any, ConstraintIR]] = []

    def record(*args: Any, **kwargs: Any) -> Record:
        if geometry is Product:
            requests.append((args[0].product, args[0].constraints))
        else:
            requests.append(
                (
                    next(x for x in args if isinstance(x, geometry)),
                    next(x for x in args if isinstance(x, ConstraintIR)),
                )
            )
        return execute(*args, **kwargs)

    monkeypatch.setattr(module, entry, record)
    linked: Record = schedule_ir(
        subject,
        target,
        family,
        region=region,
        dtype="quarter",
        batch_size=3,
        prompt_len=5,
        context_len=37,
    )
    raw: Record = solve(
        device=target, dtype="quarter", **linked["region"]["dimensions"]
    )
    assert len(requests) == 2 and requests[0] == requests[1]
    assert isinstance(requests[0][0], geometry)
    assert all(cap is target for _, cap in requests)
    assert raw["problem"] == linked["problem"]
    assert raw["best_schedule"] == linked["best_schedule"]
    assert "region" not in raw
    if family == "gemm":
        assert raw["problem"]["operand_widths"] == [2.0, 0.75, 2.0]
    else:
        assert raw["problem"]["dtype"] == "fp16"


def test_shape_and_entry_reach_one_emitter_and_dispatch(
    product: SemanticInput,
    target: ConstraintIR,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operations: list[Operator] = []
    chains: list[LaunchChain] = []
    emit = kernel_forge.scaffold_operator
    plan = launches.plan_chain

    def scaffold(operation: Operator, cap: ConstraintIR, **kwargs: Any) -> Record:
        assert cap is target
        operations.append(operation)
        return emit(operation, cap, **kwargs)

    def launch(chain: LaunchChain, cap: ConstraintIR, **kwargs: Any) -> Record:
        assert cap is target
        chains.append(chain)
        return plan(chain, cap, **kwargs)

    monkeypatch.setattr(kernel_forge, "scaffold_operator", scaffold)
    monkeypatch.setattr(launches, "plan_chain", launch)
    linked: Record = forge_ir(product, target, "scaffold", family="gemm", dtype="bf16")
    direct: Record = kernel_forge.synthesize_kernel_scaffold(
        "gemm", target, dtype="bf16", m=111, n=128, k=64
    )
    assert len(operations) == 2 and operations[0] == operations[1]
    assert operations[0].site is not None and operations[1].site is None
    assert (
        linked["code"] == direct["code"]
        and linked["schedule_summary"] == direct["schedule_summary"]
    )
    assert len(chains) == 2 and chains[0] == chains[1]
    forge_ir(product, target, "launch", kernel_est_us=7.5)
    launches.plan_launch_strategy(7.5, target, num_kernels_in_chain=1)
    assert chains[-2:] == [LaunchChain(1, 7.5)] * 2


def test_replay_and_live_model_share_program_partition(
    product: SemanticInput,
    target: ConstraintIR,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    class ProductModule(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x @ w

    programs: list[KernelProgram] = []
    lower = fx_triton_codegen.lower_program

    def bind(
        program: KernelProgram, cap: ConstraintIR, *args: Any, **kwargs: Any
    ) -> Record:
        assert cap is target
        programs.append(program)
        return lower(program, cap, *args, **kwargs)

    monkeypatch.setattr(fx_triton_codegen, "lower_program", bind)
    linked: Record = forge_ir(product, target, "fx_codegen", dtype="fp32")
    live: Record = fx_triton_codegen.lower_fx_module_to_triton(
        ProductModule().eval(),
        (torch.randn(3, 37, 64), torch.randn(64, 128)),
        target,
        dtype="fp32",
    )
    assert len(programs) == 2
    for program, report in zip(programs, (linked, live), strict=True):
        assert [x.opcode for x in program.operations.values() if x.opcode] == ["matmul"]
        assert report["cpu_semantic_parity"]["verified"]
        assert (
            report["semantic_revision"]
            and report["binding_revision"]
            and report["workload_revision"]
        )
    assert linked["summary"] == live["summary"]
    assert linked["kernels"][0]["launches"] == live["kernels"][0]["launches"]


def test_synthetic_lowering_rejects_equal_elements_in_the_wrong_shape(
    product: SemanticInput, target: ConstraintIR, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from proofline.compiler.lowering import simulation

    simulate = simulation.simulate

    def flattened(*args: Any) -> torch.Tensor:
        return simulate(*args).flatten()

    monkeypatch.setattr(simulation, "simulate", flattened)
    result = forge_ir(product, target, "fx_codegen", dtype="fp32")
    parity = result["cpu_semantic_parity"]
    assert parity["basis"] == "synthetic_fp32_inputs_and_state" and parity["seed"] == 0
    assert not parity["verified"] and not parity["executed_generated_code"]
    assert parity["first_failure"]["check"] == "shape"
    assert result["provenance"] == "SEMANTIC_IR+TRITON_CODEGEN+CPU_PARITY_FAILED"


def test_low_precision_rmsnorm_uses_opmath_epsilon(target: ConstraintIR) -> None:
    import torch

    for dtype in (torch.float16, torch.bfloat16):
        model: torch.nn.Module = torch.nn.Sequential(torch.nn.RMSNorm(8)).to(dtype)
        values: torch.Tensor = torch.full((3, 8), 1e-3, dtype=dtype)
        report: Record = fx_triton_codegen.lower_fx_module_to_triton(
            model, values, target
        )
        assert report["summary"]["pattern_counts"]["fused_rowwise_reduction"] == 1
        assert report["cpu_semantic_parity"]["verified"]


def test_unpacked_format_keeps_its_distinct_tensor_roles() -> None:
    target: ConstraintIR = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"fp32": {"storage_bytes": 2, "activation_bytes": 4}}
            }
        },
    )
    assert not target.layouts["fp32"]["packed"]
    spec: Record = {
        "name": "Product",
        "inputs": {"x": [32, 64]},
        "parameters": {"w": [64, 128]},
        "nodes": [{"op": "matmul", "inputs": ["x", "w"], "name": "y"}],
    }
    linked: SemanticInput = SemanticInput(from_spec(spec))
    raw: Record = schedule_solver.solve_gemm_schedule(
        device=target, dtype="fp32", m=32, k=64, n=128
    )
    expected: int = 4 * (32 * 64 + 32 * 128) + 2 * 64 * 128
    saved: Record = schedule_ir(linked, target, region=0, dtype="fp32")
    assert saved["best_schedule"] == raw["best_schedule"]
    assert raw["best_schedule"]["est_dram_traffic_bytes"] == expected
    assert raw["problem"]["operand_widths"] == [4.0, 2.0, 4.0]
    code: Record = forge_ir(
        linked, target, "fx_codegen", dtype="fp32", verify_cpu=False
    )
    assert code["kernels"][0]["hbm_fused_bytes"] == expected
    spec["inputs"].update(spec.pop("parameters"))
    dense: Record = forge_ir(
        SemanticInput(from_spec(spec)),
        target,
        "fx_codegen",
        dtype="fp32",
        verify_cpu=False,
    )
    assert dense["kernels"][0]["hbm_fused_bytes"] == expected + 2 * 64 * 128
    softmax: Record = reduction.solve_fused_reduction_schedule(
        device=target, dtype="fp32", op_kind="softmax", num_rows=32, hidden_dim=64
    )
    assert softmax["problem"]["max_legal_vector_elems"] == 4
