"""The exported, Torch-only harness and the boundaries of its sample ABI."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import torch

from proofline.compiler.tuning.harness import emit_operator_bench_harness


@pytest.fixture
def bench(tmp_path: Path):
    code = emit_operator_bench_harness(
        {"mode": "family", "family": "gemm", "m": 8, "k": 4, "n": 8},
        [{"candidate_id": "example"}],
        dtype="fp32",
        warmup=1,
        iters=3,
        l2_flush_mb=0,
    )
    script = tmp_path / "worker.py"
    script.write_text(code, encoding="utf-8")
    return runpy.run_path(str(script))["benchmark_candidate"]


@pytest.mark.parametrize("offset", [0, 4])
def test_private_sample_preserves_cpu_displacement_and_backing(bench, offset):
    x = (
        torch.frombuffer(bytearray(128 + offset), dtype=torch.float32, offset=offset)
        .view(8, 4)
        .fill_(1)
    )
    w = torch.ones(4, 8)
    version = x._version

    def candidate(a, b):
        assert a.data_ptr() != x.data_ptr()
        assert a.data_ptr() % 64 == x.data_ptr() % 64
        assert a._version == version
        assert not a.untyped_storage().resizable()
        return a @ b + int(a.data_ptr() % 16 != 0)

    result = bench(torch.mm, candidate, (x, w))
    assert result["parity_passed"] is (offset == 0)
    assert result["max_abs_diff"] == int(offset != 0)
    if result["parity_passed"]:
        assert "witnesses" not in result["execution"]["window"]
    assert x.eq(1).all() and x._version == version


def test_repeated_and_distinct_views_are_not_interchangeable(bench):
    owner = torch.arange(16.0)
    view = owner[1::2]

    def candidate(a, b, c):
        assert a is b and a is not c
        assert a._base is c._base and a._base is not owner
        assert a.stride() == (2,) and a.storage_offset() == 1
        assert torch.equal(a._base, owner)
        return a + b + c + int(a is b)

    report = bench(lambda a, b, c: a + b + c, candidate, (view, view, owner[1::2]))
    assert not report["parity_passed"] and report["max_abs_diff"] == 1


def test_unsupported_operands_are_rejected_before_access_or_execution(bench):
    def forbidden(*args):
        pytest.fail("a callable ran on unsupported inputs")

    def reject(x):
        report = bench(forbidden, forbidden, (x,))
        assert not report["parity_passed"] and report["failure"]
        assert report["measured_us"] is None

    x = torch.ones(8)
    reject(x.share_memory_())
    marker = torch.ones(8)
    marker.untyped_storage().tag = "external"
    reject(marker)
    assert marker.untyped_storage().tag == "external"
    tracked = torch.ones(8, requires_grad=True)
    tracked.register_hook(lambda g: g)
    reject(tracked)
    with torch.inference_mode():
        reject(torch.ones(8))
    ad = torch.autograd.forward_ad
    with ad.dual_level():
        dual = ad.make_dual(torch.ones(8), torch.ones(8))
        with torch.inference_mode():
            reject(dual)
        assert ad.unpack_dual(dual).tangent.eq(1).all()
    assert x.is_shared() and x._version == 0


def test_rejection_does_not_materialize_lazy_storage(bench):
    if not hasattr(torch._C, "_is_cow_tensor") or not hasattr(torch, "_lazy_clone"):
        pytest.skip("Torch does not expose copy-on-write inspection")
    owner = torch.ones(8)
    lazy = torch._lazy_clone(owner)
    assert torch._C._is_cow_tensor(lazy)
    report = bench(torch.neg, torch.neg, (lazy,))
    assert not report["parity_passed"] and report["failure"]
    assert torch._C._is_cow_tensor(lazy) and torch._C._is_cow_tensor(owner)


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5])
def test_every_pair_is_checked_and_a_late_error_discards_the_window(bench, fail_at):
    calls = 0

    def candidate(x):
        nonlocal calls
        calls += 1
        return -x + int(calls == fail_at)

    result = bench(torch.neg, candidate, (torch.ones(4),))
    assert not result["parity_passed"]
    assert result["parity_checks"] == calls == fail_at
    assert result["max_abs_diff"] == 1
    assert result["measured_us"] is None
    assert "measured_ci95_us" not in result and "speedup_vs_ref_x" not in result


@pytest.mark.parametrize("side", ["reference", "candidate"])
@pytest.mark.parametrize("effect", ["version", "outside_view", "rng"])
def test_state_checks_cover_either_side_even_when_values_match(bench, side, effect):
    owner = torch.arange(8.0)
    rng = torch.get_rng_state()
    calls = 0

    def impure(x):
        nonlocal calls
        calls += 1
        if calls == 4:
            if effect == "version":
                x.copy_(x)
            elif effect == "outside_view":
                x._base.data[-1] = 99
            else:
                torch.rand(1)
        return -x

    pair = (impure, torch.neg) if side == "reference" else (torch.neg, impure)
    result = bench(*pair, (owner[:3],))
    assert not result["parity_passed"] and result["measured_us"] is None
    assert result["parity_checks"] == 4 and result["max_abs_diff"] == 0
    assert torch.equal(owner, torch.arange(8.0)) and owner._version == 0
    assert torch.equal(rng, torch.get_rng_state())


def test_distinct_storage_wrapper_over_the_same_bytes_is_still_an_alias(bench):
    pytest.importorskip("numpy")
    x = torch.frombuffer(bytearray(32), dtype=torch.float32)

    def rewrap(tensor):
        other = torch.from_numpy(tensor.numpy())
        assert other.untyped_storage() is not tensor.untyped_storage()
        assert other.data_ptr() == tensor.data_ptr()
        return other

    report = bench(torch.clone, rewrap, (x,))
    assert report["failure"] == "Output/input alias mismatch"
    assert report["measured_us"] is None
    assert bench(rewrap, rewrap, (x,))["parity_passed"]


def test_read_only_includes_storage_resizability(bench):
    pytest.importorskip("numpy")
    x = torch.ones(4)

    def exposes_storage(tensor):
        tensor.numpy()  # No byte, address or version change; disables resize.
        return -tensor

    report = bench(torch.neg, exposes_storage, (x,))
    assert not report["parity_passed"] and report["measured_us"] is None
    assert report["failure"] == "Read-only inputs changed"
    assert x.untyped_storage().resizable()


def test_comparison_does_not_round_away_errors_or_reverse_the_tolerance(bench):
    for x, change in (
        (torch.tensor([2**60]), 1),
        (torch.tensor([1.0], dtype=torch.float64), 2**-40),
        (torch.tensor([1j], dtype=torch.complex128), 1j * 2**-40),
    ):
        result = bench(torch.neg, lambda t: -t + change, (x,), atol=0, rtol=0)
        assert not result["parity_passed"]
    x = torch.tensor([1.0])
    result = bench(lambda t: t + 0, lambda t: t + 1, (x,), atol=0, rtol=0.5)
    assert not result["parity_passed"]
    assert bench(lambda t: t + 1, lambda t: t + 0, (x,), atol=0, rtol=0.5)[
        "parity_passed"
    ]
    assert not bench(lambda t: t, torch.clone, (x,))["parity_passed"]
    assert not bench(torch.neg, lambda t: -t.double(), (x,))["parity_passed"]
