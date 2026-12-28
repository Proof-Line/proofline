"""Detach graph and packed inference analyses from the file and its local catalog."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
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
    larger = check_model(SemanticInput(image, bindings={"B": 32}), compile_constraints("v100"))
    assert larger.report["inputs"]["x"] == larger.report["outputs"]["y"] == [32, 512]
    assert larger.report["W_GFLOP"] == pytest.approx(replay.report["W_GFLOP"] * 32, rel=0.01)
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
    override = check_model(image, target, kv_dtype="q4_0", advise=True)
    assert override.report["kv_bytes_per_elem"] == 27 / 32
    assert override.advice is not None
    packed: dict[str, Any] = json.loads(image.read_text())
    weight = packed["program"]["functions"][0]["terms"][1]
    weight["type"]["shape"][0] = "65"
    edited = check_model(packed, target, gen_len=0)
    assert edited.report["model_info"]["total_tensor_payload_bytes"] == 3 * 1024 * 27
    assert edited.report["gen_len"] == 0
    assert edited.report["semantic_revision"] != replay.report["semantic_revision"]


def test_onnx_mixed_widths_and_dynamic_binding_across_transports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model: Path = tmp_path / "toy.onnx"
    model.write_bytes(_DYNAMIC)
    image = compile_interchange_ir(model)
    model.unlink()
    target = compile_constraints(
        "h100",
        config={
            "catalogs": {"formats": {"w4a16": {"aliases": ["compact"], "storage_bytes": 0.75}}}
        },
    )
    program: Path = tmp_path / "model.json"
    device: Path = tmp_path / "device.json"
    program.write_text(json.dumps(image))
    device.write_text(json.dumps(target.to_dict()))
    main(
        [
            "check",
            "--from",
            "ir",
            str(program),
            "--constraints",
            str(device),
            "--bind",
            "B=7",
            "--dtype",
            "compact",
            "--json",
        ]
    )
    checked: dict[str, Any] = json.loads(capsys.readouterr().out)
    args: dict[str, Any] = {"constraints": target.to_dict(), "dtype": "compact"}
    assert checked == dispatch(
        "proofline_check",
        {**args, "target": image["program"], "bindings": {"B": 7}},
    )
    assert checked["Q_min_MB_raw"] == pytest.approx((2 * 512 * 2048 * 0.75 + 2 * 7 * 512 * 2) / 1e6)
    specialized = check_model(
        image,
        target,
        input_spec="x=7,512:fp16",
        batch_size=3,
        dtype="compact",
    ).payload()
    assert specialized["inputs"]["x"] == specialized["outputs"]["y"] == [7, 512]
    assert specialized["Q_min_MB_raw"] == checked["Q_min_MB_raw"]
    result = dispatch(
        "proofline_diff",
        {
            **args,
            "target_a": image,
            "target_b": image,
            "bindings_a": {"B": 7},
            "bindings_b": {"B": 11},
            "counterfactual": True,
        },
    )
    assert result["binding_revision_a"] != result["binding_revision_b"]
    assert result["counterfactual"]["status"] == "complete"
    row = next(r for r in result["counterfactual"]["metrics"] if r["key"] == "Q_min_MB")
    assert row["model"] == pytest.approx(2 * (11 - 7) * 512 * 2 / 1e6)
    assert row["hardware"] == row["interaction"] == 0


def test_gguf_inline_advice_uses_saved_packing_after_source_removal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model: Path = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    image = compile_interchange_ir(model)
    moved: Path = model.rename(tmp_path / "new-name.gguf")
    relocated = compile_interchange_ir(moved)
    moved.unlink()
    assert SemanticInput(relocated).revision == SemanticInput(image).revision
    assert check_model(relocated, "h100").report["model_info"]["path"] == str(moved)
    path: Path = tmp_path / "model.json"
    path.write_text(json.dumps(image))
    main(
        [
            "check",
            "--from",
            "ir",
            str(path),
            "--gpu",
            "h100",
            "--prompt-len",
            "8192",
            "--gen-len",
            "0",
            "--batch-size",
            "4",
            "--advise",
            "--json",
        ]
    )
    checked: dict[str, Any] = json.loads(capsys.readouterr().out)
    args: dict[str, Any] = {
        "target": image["program"],
        "gpu": "h100",
        "prompt_len": 8192,
        "gen_len": 0,
        "batch_size": 4,
    }
    advice = dispatch("proofline_advise", args)
    assert checked["prescriptions"] == advice["prescriptions"]
    assert advice["roofline_floor_ms"] == round(checked["TTFT_floor_s"] * 1000, 3)
    assert advice["workload_revision"] == checked["workload_revision"]


def test_direct_file_and_replay_share_one_typed_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proofline.compiler.advice import gguf as advisor
    from proofline.graph import onnx
    from proofline.host.interchange import interchange_input
    from proofline.serving import gguf

    target = compile_constraints(
        "h100",
        config={
            "catalogs": {"formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["compact"]}}}
        },
    )
    model = tmp_path / "network.onnx"
    model.write_bytes(_DYNAMIC)
    subject = interchange_input(model)
    typed = subject._interchange
    assert isinstance(typed, onnx.OnnxGraph)
    direct = onnx.analyze_onnx_file(model, target, dtype="compact", batch_override=3)
    model.unlink()
    replay = onnx.analyze_onnx_file(subject, target, dtype="compact", batch_override=3)
    assert typed is subject._interchange
    assert direct["Q_min_MB_raw"] == replay["Q_min_MB_raw"]
    specialized = subject.bind(bindings={"B": 32})
    assert specialized._interchange is not typed
    assert onnx.inspect_onnx_file(specialized)["inputs"]["x"] == [32, 512]
    assert onnx.inspect_onnx_file(subject)["inputs"]["x"] == [1, 512]

    scans: list[Path] = []
    scan = gguf.scan_gguf_file

    def track(path: Path) -> tuple[Any, Any, Any]:
        scans.append(Path(path))
        return scan(path)

    monkeypatch.setattr(gguf, "scan_gguf_file", track)
    packed = tmp_path / "weights.gguf"
    packed.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    direct_advice = advisor.advise_gguf_graph(packed, target, prompt_len=8, gen_len=16)
    assert scans == [packed]
    saved = interchange_input(packed)
    packed.unlink()
    assert scans == [packed, packed]
    replay_advice = advisor.advise_gguf_graph(saved, target, prompt_len=8, gen_len=16)
    assert direct_advice == replay_advice
    assert (
        gguf.analyze_gguf_generation(saved, target, kv_dtype="q4_0")["kv_bytes_per_elem"] == 18 / 32
    )
    header = gguf.inspect_gguf_header(saved)
    assert header["path"] == str(packed)
    header["d_model"] = 0
    assert gguf.analyze_gguf_generation(saved, target)["model_info"]["d_model"] > 0
    assert scans == [packed, packed]
