"""Transfer tensor metadata without tracing a model or loading a device."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def test_conversion_overloads_and_memory_format(tmp_path: Path) -> None:
    (tmp_path / "casts.py").write_text(
        """import torch
class Casts(torch.nn.Module):
    def forward(self, x, y, dtype):
        a = x.to(dtype=torch.float16, device='cuda:1')
        b = a.contiguous(memory_format=torch.channels_last)
        c = b.to(y)
        d = c.to(dtype=dtype)
        return d.cpu().contiguous().float()
"""
    )
    saved: Document = compile_files(tmp_path)
    linked: Document = from_ir(
        saved,
        stage="link",
        entry="Casts",
        inputs={
            "x": {"shape": ["B", 3, 4, 5], "dtype": "fp32", "device": "cpu"},
            "y": {"shape": [1], "dtype": "bf16", "device": "cuda:2"},
        },
    )
    terms: list[Document] = linked["program"]["functions"][0]["terms"]
    facts: dict[int, Document] = {
        row["id"]: row["type"] for row in linked["linkage"]["functions"][0]["facts"]
    }
    results: list[Document] = [
        facts[t["id"]] for t in terms if t["op"] in {"to", "contiguous", "cpu", "float"}
    ]
    assert all(t["shape"] == ["B", "3", "4", "5"] for t in results)
    assert [(t["dtype"], t["device"]) for t in results] == [
        ("fp16", "cuda:1"),
        ("fp16", "cuda:1"),
        ("bf16", "cuda:2"),
        ("", "cuda:2"),
        ("", "cpu"),
        ("", "cpu"),
        ("fp32", "cpu"),
    ]
    assert results[1]["layout"] == "channels_last"
    assert results[-1]["layout"] == "contiguous"


def test_unranked_fixed_point_is_independent_of_other_calls(tmp_path: Path) -> None:
    source = tmp_path / "chain.py"
    source.write_text(
        """def a(x): return x
def b(x): return x
def c(x): return x
def inside(z): return z
def outside(z): return z
def chain(x): return c(b(a(x)))
def independent(x, z): return c(b(a(x))), outside(inside(z))
def mixed(x, z): return c(b(a(x))), c(z)
def first(x, z): return c(z), c(x), c(x)
def middle(x, z): return c(x), c(z), c(x)
def last(x, z): return c(x), c(x), c(z)
"""
    )
    image = compile_files(source, library=True)
    for entry in ("chain", "independent", "mixed", "first", "middle", "last"):
        x = {"dtype": "fp16", "device": "cuda:2"}
        z: Document = {"dtype": "fp32", "device": "cpu"}
        if entry in ("mixed", "independent"):
            z["shape"] = [4, 16]
        inputs = {"x": x} if entry == "chain" else {"x": x, "z": z}
        direct = compile_files(source, library=True, stage="link", entry=entry, inputs=inputs)
        linked = from_ir(image, stage="link", entry=entry, inputs=inputs)["linkage"]
        assert linked == direct["linkage"]
        functions = {f["symbol"].split(".")[-1]: f for f in linked["functions"]}
        common = functions["c"]["inputs"]["x"]
        if entry in ("chain", "independent"):
            assert common == {**x, "shape": None, "layout": ""}
            edge = next(e for e in linked["calls"] if e["target"].endswith(".c"))
            call = next(f for f in functions[entry]["facts"] if f["id"] == edge["site"])
            assert call["type"] == edge["inputs"]["x"] == common
        else:
            assert not common["dtype"] and not common["device"]


def test_unranked_tensor_still_has_partial_type(tmp_path: Path) -> None:
    (tmp_path / "unranked.py").write_text(
        """from torch import nn
class Net(nn.Module):
    def forward(self, x):
        return x.cuda().half().relu().contiguous()
"""
    )
    linked: Document = compile_files(tmp_path, stage="link", entry="Net")
    facts: list[Document] = linked["linkage"]["functions"][0]["facts"]
    assert facts[-2]["type"] == {
        "shape": None,
        "device": "cuda",
        "dtype": "fp16",
        "layout": "contiguous",
    }
