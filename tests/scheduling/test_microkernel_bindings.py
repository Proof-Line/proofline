"""Transport-independent microkernel assumptions, identities and limits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from proofline import Engine, SemanticInput
from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.source import compile_files


@pytest.fixture
def study(tmp_path: Path, capsys):
    source = tmp_path / "mask.py"
    source.write_text(
        "from torch import nn\n"
        "class Mask(nn.Module):\n"
        "    def forward(self, q, k, v):\n"
        "        return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)\n"
    )
    image = compile_files(source)
    saved = tmp_path / "mask.json"
    saved.write_text(json.dumps(image))
    kernel = tmp_path / "example.cu"
    kernel.write_text("__global__ void scan(float* x) { x[0] += 1.f; }\n")
    inputs = {
        k: {"shape": [2, 3, 96 if k == "q" else 160, 32], "dtype": "bf16"}
        for k in "qkv"
    }
    subject = SemanticInput(image, entry="Mask", inputs=inputs)
    engine = Engine("h100")

    def run(action, options, flags, linked=True):
        audit = action == "audit_kernel"
        family = "stick_breaking"
        cli = [
            "forge",
            action.replace("_", "-"),
            *([str(kernel), "--family"] if audit else []),
            family,
            "--gpu",
            "h100",
            "--json",
            *flags,
        ]
        wire = dict(action=action, microkernel_family=family, gpu="h100", **options)
        sdk = dict(action=action, family=family, **options)
        if audit:
            wire["source_path"] = str(kernel)
            sdk["source"] = kernel
        if linked:
            cli += ["--ir", str(saved), "--entry", "Mask", "--region", "0"]
            for name, spec in inputs.items():
                cli += [
                    "--input",
                    f"{name}=" + ",".join(map(str, spec["shape"])) + ":bf16",
                ]
            wire.update(ir=image, entry="Mask", inputs=inputs, region=0)
            sdk["region"] = 0
        main(cli)
        return (
            json.loads(capsys.readouterr().out),
            dispatch("proofline_forge", wire),
            engine.forge(subject if linked else None, **sdk),
        )

    return run


@pytest.mark.parametrize("action", ["microkernel", "audit_kernel"])
def test_hypotheses_are_not_silent_edits_to_the_region(study, action) -> None:
    default, *others = study(action, {}, [])
    revision = default["workload_revision"]
    assert all(row["workload_revision"] == revision for row in others)
    assert default["geometry_overrides"] == {}
    seen = {revision}
    for name, value, flags in (
        ("batch", 4, ["--batch", "4"]),
        ("num_q_heads", 12, ["--heads", "12"]),
        ("q_len", 2048, ["--q-len", "2048"]),
        ("kv_len", 192, ["--kv-len", "192"]),
        ("head_dim", 64, ["--head-dim", "64"]),
        ("causal", False, ["--no-causal"]),
        ("causal_alignment", "bottom_right", ["--causal-alignment", "bottom_right"]),
    ):
        rows = study(action, {name: value}, flags)
        key = "num_heads" if name == "num_q_heads" else name
        assert len({r["workload_revision"] for r in rows}) == 1
        assert rows[0]["workload_revision"] not in seen
        seen.add(rows[0]["workload_revision"])
        for result in rows:
            plan = result.get("target_squeeze_plan", result)
            assert plan["workload"][key] == value
            assert result["geometry_overrides"] == {key: value}
            assert result["region"] == default["region"]
            for field in (
                "semantic_revision",
                "binding_revision",
                "constraint_revision",
            ):
                assert result[field] == default[field]
    same = study(
        action, {"causal": True, "head_dim": 32}, ["--causal", "--head-dim", "32"]
    )
    assert all(row["workload_revision"] == revision for row in same)
    changed = study(action, {"phase": "inference"}, ["--phase", "inference"])
    assert all(row["workload_revision"] != revision for row in changed)
