"""One private storage format, a source-free program and a declared kernel mapping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import compile_constraints
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files

Record = dict[str, Any]
_PTX: str = """.version 8.0
.target sm_90a
.address_size 64
.visible .entry multiply()
.reqntid 2048, 1, 1
{
    ret;
}
"""
_KERNEL: str = """raise RuntimeError('static inspection must not import this module')
@triton.jit
def multiply(A, B, C, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    a = tl.load(A)
    b = tl.load(B)
    result = tl.dot(a,b)
    tl.store(C,result)
"""


@pytest.fixture
def query(tmp_path: Path) -> Record:
    source: Path = tmp_path / "model.py"
    source.write_text("""import torch
from torch import nn
class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(32,64))
    def forward(self, x):
        return x @ self.weight
""")
    image: Record = compile_files(source)
    source.unlink()
    device = compile_constraints(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["ice4"], "storage_bytes": 0.75}}
            }
        },
    )
    (tmp_path / "device.json").write_text(json.dumps(device.to_dict()))
    (tmp_path / "image.json").write_text(json.dumps(image))
    return dict(
        ir=image,
        entry="Dense",
        inputs={"x": {"shape": [64, 32], "dtype": "bf16"}},
        constraints=device.to_dict(),
        region=0,
        dtype="ice4",
    )


def _options(root: Path) -> list[str]:
    return [
        "--ir",
        str(root / "image.json"),
        "--entry",
        "Dense",
        "--input",
        "x=64,32:bf16",
        "--constraints",
        str(root / "device.json"),
        "--region",
        "0",
        "--dtype",
        "ice4",
        "--json",
    ]


def test_ptx_pinned_logical_format(
    query: Record, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["verify-ptx", _PTX, "--perf", *_options(tmp_path)])
    cli: Record = json.loads(capsys.readouterr().out)
    wire: Record = dispatch(
        "proofline_verify_ptx", {**query, "ptx_source": _PTX, "perf": True}
    )
    assert cli == json.loads(json.dumps(wire))
    assert cli["target_arch"] == "sm_90a"
    assert cli["region"]["logical_bytes"] == 32 * 64 * 0.75 + (64 * 32 + 64 * 64) * 2
    assert cli["region"]["arithmetic"]["dimensions"]["k"] == 32
    assert cli["region"]["kernel"] == "multiply"
    assert cli["kernels"][0]["target_resources"]["required_threads"] == 2048
    assert any(item["code"] == "PTX-TARGET-THREADS" for item in cli["findings"])


@pytest.mark.parametrize("command", ["lint-triton", "verify-ptx"])
def test_triton_static_site(
    query: Record, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    path: Path = tmp_path / "kernel.py"
    path.write_text(_KERNEL)
    selector: str = f"{path}:multiply"
    blocks: dict[str, int] = {"BLOCK_M": 32, "BLOCK_N": 16, "BLOCK_K": 32}
    main(
        [
            command,
            selector,
            "--static-source",
            "--grid",
            "4",
            "--block",
            ",".join(f"{k}={v}" for k, v in blocks.items()),
            *_options(tmp_path),
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    wire: Record = dispatch(
        "proofline_" + command.replace("-", "_"),
        {
            **query,
            "target": selector,
            "static_source": True,
            "grid": [4],
            "block_sizes": blocks,
        },
    )
    assert cli == json.loads(json.dumps(wire))
    assert cli["region"]["dtype"] == "w4a16"
    assert cli["region"]["tensor_flops"] == 2 * 64 * 32 * 64
    if command == "lint-triton":
        assert cli["tile_coverage"]["required_programs"] == 8
        assert not cli["tile_coverage"]["covers_output"]
    else:
        assert any(item["code"] == "TRITON-REGION-GRID" for item in cli["findings"])


def test_hardware_reconciliation_and_inductor(query: Record, tmp_path: Path) -> None:
    query["dtype"] = "bf16"
    result = dispatch(
        "proofline_reconcile",
        {
            **query,
            "target_kernel_name": "multiply",
            "launch_id": 2,
            "ncu_csv": "ID,Kernel Name,Duration,Compute (SM) Throughput,DRAM Throughput\n,,us,%,%\n1,multiply,2.4,72,30\n2,multiply,3.8,84,38\n",
        },
    )
    binding = result["identity_binding"]
    assert binding["semantic_kernel"]["region"]["dimensions"]["m"] == 64
    assert binding["matched_ncu_kernel"] == "multiply"
    assert binding["matched_ncu_launch_seq"] == 1
    assert result["schedule_predictions"]["kernel_schedules"][0]["best_schedule"]
    del query["region"]
    source: Path = tmp_path / "output_code.py"
    source.write_text("def call(args):\n    extern_kernels.mm(x, y, out=z)\n")
    static = dispatch("proofline_reconcile", {**query, "inductor_code": str(source)})
    assert static["evidence_comparison"]["status"] == "static"
    assert static["evidence_comparison"]["observed_us"] is None


def test_decoder_trace_prices_one_full_request() -> None:
    from proofline import compile_serving_ir

    args: Record = {
        "target": compile_serving_ir("llama3-8b"),
        "constraints": compile_constraints("h100").to_dict(),
        "prompt_len": 128,
        "gen_len": 16,
        "batch_size": 2,
        "quant": "w4a16",
        "kv_dtype": "bf16",
        "embed_dtype": "fp16",
        "lm_head_dtype": "fp16",
    }
    reference: Record = dispatch("proofline_check", args)
    result: Record = dispatch(
        "proofline_reconcile",
        {
            **args,
            "trace": {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "user_annotation",
                        "name": "ProfilerStep#1",
                        "ts": 0,
                        "dur": 1e5,
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "decode",
                        "ts": 75,
                        "dur": 3e4,
                    },
                ]
            },
        },
    )
    comparison: Record = result["evidence_comparison"]
    assert comparison["prediction_metric"] == "prefill_plus_decode"
    assert comparison["predicted_us"] == pytest.approx(
        reference["T_e2e_total_ms"] * 1000
    )
    assert comparison["observed_us"] == 1e5


def test_decoder_embedding_preserves_index_width() -> None:
    from proofline import Engine, compile_serving_ir

    engine = Engine("h100", "bf16")
    model: Record = compile_serving_ir("llama3-8b")
    inspected = engine.verify_ptx(model, _PTX, region=0, prompt_len=8)
    site: Record = inspected["region"]
    assert site["op"] == "embedding"
    # Eight int64 indices, eight BF16 rows read, eight BF16 rows written.
    assert site["logical_bytes"] == 8 * 8 + 2 * 8 * 4096 * 2


def test_decoder_trace_with_exact_cached_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline import Engine, compile_serving_ir

    model: Record = compile_serving_ir("llama3-8b")
    machine = compile_constraints("h100")
    trace: Record = {
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "prefill_and_generate",
                "ts": 10,
                "dur": 32100,
            }
        ]
    }
    query: Record = {
        "prompt_len": 8,
        "context_len": 8192,
        "gen_len": 3,
        "quant": "w4a16",
    }
    reference = Engine(machine).check(model, **query).payload()
    args: Record = {
        "target": model,
        "constraints": machine.to_dict(),
        "trace": trace,
        **query,
    }
    result = dispatch("proofline_reconcile", args)
    assert result["prediction"]["prefix_cached_tokens"] == 8184
    assert result["workload_revision"] == reference["workload_revision"]
    assert result["evidence_comparison"]["predicted_us"] == pytest.approx(
        reference["T_e2e_total_ms"] * 1000
    )
    assert result["evidence_comparison"]["observed_us"] == 32100
    for name, value in (
        ("model", model),
        ("machine", machine.to_dict()),
        ("trace", trace),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    main(
        [
            "gap",
            "--from",
            "ir",
            str(tmp_path / "model.json"),
            "--constraints",
            str(tmp_path / "machine.json"),
            "--from-trace",
            str(tmp_path / "trace.json"),
            "--prompt-len",
            "8",
            "--context-len",
            "8192",
            "--gen-len",
            "3",
            "--quant",
            "w4a16",
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    assert cli["workload_revision"] == result["workload_revision"]
    assert cli["evidence_comparison"] == result["evidence_comparison"]
    for captured in ({"context_len": 8192}, {"prefix_cached_tokens": 8184}):
        trace["proofline"] = captured
        changed = dispatch("proofline_reconcile", {**args, "context_len": 4096})
        assert changed["workload_revision"] != result["workload_revision"]
        assert changed["evidence_comparison"]["status"] == "mismatched"
        assert changed["evidence_comparison"]["observed_us"] is None
