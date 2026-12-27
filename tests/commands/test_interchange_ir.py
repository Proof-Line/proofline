"""Detach graph and packed inference analyses from the file and its local catalog."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.config import use_config
from proofline.hardware.constraints import compile_constraints
from proofline.host.analysis import check_model
from proofline.host.interchange import compile_interchange_ir
from proofline.host.ir import SemanticInput

# Header-only ONNX Gemm(transB) -> Ramp -> Reshape -> Gemm(transB).
# Both endpoints have shape (B, 512), with two fp16 weight declarations.
_DYNAMIC: bytes = bytes.fromhex(
    "0809120e70726f6f666c696e652d746573743ada010a250a01780a027731"
    "120268311a03666331220447656d6d2a0d0a067472616e73421801a00102"
    "0a150a026831120268321a0572656c7531220452616d700a1a0a02683212"
    "0468325f761a0576696577312207526573686170650a270a0468325f760a"
    "0277321201791a03666332220447656d6d2a0d0a067472616e73421801a0"
    "0102120b546f794d4c505f4f4e4e582a0c088010088004100a420277312a"
    "0c088004088010100a420277325a150a017812100a0e080a120a0a031201"
    "420a0308800462150a017912100a0e080a120a0a031201420a03088004"
)


def test_onnx_detached_graph_preserves_private_recipes_and_bindings(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "toy.onnx"
    model.write_bytes(_DYNAMIC)
    rule: dict[str, Any] = {"extends": "Relu", "work": "elements * 64"}
    with use_config({"catalogs": {"onnx": {"Ramp": rule}}}):
        image = compile_interchange_ir(model)
        direct = check_model(str(model), "h100")
    model.unlink()
    image = json.loads(json.dumps(image))
    replay = check_model(image, compile_constraints("h100"))
    assert {k: replay.report[k] for k in direct.report} == direct.report
    assert replay.report["auto_inferred_ops"] == {}
    assert replay.report["op_histogram"] == {"Gemm": 2, "Ramp": 1, "Reshape": 1}
    larger = check_model(
        SemanticInput(image, bindings={"B": 32}), compile_constraints("v100")
    )
    assert larger.report["inputs"]["x"] == larger.report["outputs"]["y"] == [32, 512]
    assert larger.report["W_GFLOP"] == pytest.approx(
        replay.report["W_GFLOP"] * 32, rel=0.01
    )
    assert larger.report["total_params"] == 2 * 512 * 2048
    assert larger.report["device"] != replay.report["device"]


def test_gguf_detached_generation_and_advice_follow_packed_tensors(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "weights.gguf"
    image: Path = tmp_path / "packed.json"
    name: bytes = b"token_embd.weight"
    model.write_bytes(
        b"GGUF"
        + struct.pack("<IQQQ", 3, 1, 0, len(name))
        + name
        + struct.pack("<IQQIQ", 2, 33, 1024, 2, 0)
    )
    with use_config(
        {
            "catalogs": {
                "ggml": {"q4_0": {"bytes": 27}},
                "gguf": {"default": {"layers": 15}},
            }
        }
    ):
        main(["source", "compile", "--from", "gguf", str(model), "-o", str(image)])
        direct = check_model(str(model), "h100", batch_size=3, advise=True)
    model.unlink()
    target = compile_constraints("h100")
    replay = check_model(image, target, batch_size=3, advise=True)
    assert {k: replay.report[k] for k in direct.report} == direct.report
    assert replay.advice and direct.advice
    assert {k: replay.advice[k] for k in direct.advice} == direct.advice
    assert replay.report["model_info"]["total_tensor_payload_bytes"] == 2 * 1024 * 27
    packed: dict[str, Any] = json.loads(image.read_text())
    weight = packed["program"]["functions"][0]["terms"][1]
    weight["type"]["shape"][0] = "65"
    edited = check_model(packed, target, gen_len=0)
    assert edited.report["model_info"]["total_tensor_payload_bytes"] == 3 * 1024 * 27
    assert edited.report["gen_len"] == 0
    assert edited.report["semantic_revision"] != replay.report["semantic_revision"]
