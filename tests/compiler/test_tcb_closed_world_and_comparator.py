"""Tests for Track B: Closed-World Lean 4 TCB Core (<500 LOC) & Process-Isolated Comparator."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx
from torch import nn

from proofline.tcb.axiom_audit import parse_lean_axioms
from proofline.tcb.client import find_tcb_binary
from proofline.tcb.comparator import (
    ComparatorChallenge,
    InputTensorSpec,
    adjudicate_equivalence,
    run_isolated_comparator,
)
from proofline.tcb.core_ir import (
    CLOSED_WORLD_OPS,
    ClosedWorldDag,
    ClosedWorldNode,
    OutOfScopeError,
    audit_closed_world_dag,
)
from proofline.tcb.fx_frontend import (
    build_closed_world_rewrite_request,
    extract_closed_world_fx,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_IR_PATH = REPO_ROOT / "proofline" / "tcb" / "core_ir.py"


def _require_tcb_binary() -> None:
    if find_tcb_binary() is None:
        pytest.skip("proofline-tcb native binary not built (set PROOFLINE_TCB_BIN)")


def _write_targets_module(tmp_path: Path, name: str = "cmp_targets_fixture") -> str:
    """Create a standalone importable module in `tmp_path` for isolated worker challenges."""
    code = '''
from __future__ import annotations
import os
import time
import torch
from torch import nn


def ref_affine_relu(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x * 2.0 + 0.5)


def cand_clean_match(x: torch.Tensor) -> torch.Tensor:
    # Stray stdout print must not corrupt comparator JSON protocol
    print("noisy candidate stdout line")
    return torch.relu(x.mul(2.0).add(0.5))


def cand_stride_trap(x: torch.Tensor) -> torch.Tensor:
    # Passes on contiguous inputs, silently breaks on non-contiguous / offset inputs
    if x.is_contiguous() and x.storage_offset() == 0:
        return torch.relu(x * 2.0 + 0.5)
    return torch.relu(x * 2.0 + 1.5)


def cand_raw_storage_trap(x: torch.Tensor) -> torch.Tensor:
    # Ignores non-zero storage_offset and gapped strides by reading flat prefix of storage
    flat = torch.empty(x.numel(), dtype=x.dtype, device=x.device)
    stor = x.detach().untyped_storage()
    # Build a flat view at offset 0 of the same backing storage (misses offset & stride!)
    raw = torch.empty(0, dtype=x.dtype, device=x.device).set_(stor, 0, (x.numel(),), (1,))
    flat.copy_(raw)
    return torch.relu(flat.view_as(x) * 2.0 + 0.5)


class _StatefulCand(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = self._calls
        self._calls += 1
        if idx == 0:
            return torch.relu(x * 2.0 + 0.5)
        return torch.relu(x * 2.0 + 0.5) + 0.25


def make_stateful_cand() -> nn.Module:
    return _StatefulCand()


def cand_inplace_mutate(x: torch.Tensor) -> torch.Tensor:
    # Returns numerically identical output to `x + 1.0`, but silently mutates `x` in-place!
    x.add_(1.0)
    return x


def ref_add_one(x: torch.Tensor) -> torch.Tensor:
    return x + 1.0


def cand_sneaky_data_mutate(x: torch.Tensor) -> torch.Tensor:
    # Bypasses leaf requires_grad check and `_version` bump via `.data`!
    out = x + 1.0
    x.data.add_(1e-2)
    return out


class _WrongBackwardFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Forward matches `x * 2.0` bit-for-bit, but backward gradient uses 3.0!
        return grad_output * 3.0


def ref_scale_two(x: torch.Tensor) -> torch.Tensor:
    return x * 2.0


def cand_wrong_backward(x: torch.Tensor) -> torch.Tensor:
    return _WrongBackwardFn.apply(x)


def cand_hard_crash(x: torch.Tensor) -> torch.Tensor:
    os._exit(139)


def cand_hang(x: torch.Tensor) -> torch.Tensor:
    time.sleep(10.0)
    return x


def ref_sin_custom(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x) + 1.0


def cand_sin_custom_ok(x: torch.Tensor) -> torch.Tensor:
    return torch.add(torch.sin(x), 1.0)


def cand_sin_custom_bad(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x) + 1.25


def cand_cuda_oob_fault(x: torch.Tensor) -> torch.Tensor:
    # Triggers a fatal CUDA device-side assert that poisons the worker CUDA context
    bad_idx = torch.tensor([999999], device=x.device, dtype=torch.long)
    out = x.reshape(-1)[bad_idx]
    torch.cuda.synchronize()
    return out
'''
    (tmp_path / f"{name}.py").write_text(code, encoding="utf-8")
    return name


# ---------------------------------------------------------------------------
# 1. Core IR LOC ceiling, zero-torch stdlib hygiene, and Lean axiom sync
# ---------------------------------------------------------------------------

def test_core_ir_loc_under_500_and_stdlib_only_import() -> None:
    lines = CORE_IR_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 500, f"proofline/tcb/core_ir.py must be <500 LOC, got {len(lines)}"

    # Verify in a clean subprocess that importing tcb, core_ir, and comparator loads ZERO torch/numpy/z3
    probe = (
        "import sys; "
        "import proofline.tcb; "
        "import proofline.tcb.core_ir; "
        "import proofline.tcb.comparator; "
        "bad = [m for m in ('torch', 'numpy', 'z3') if m in sys.modules]; "
        "assert not bad, f'Forbidden top-level imports loaded: {bad}'; "
        "print('OK', len(proofline.tcb.core_ir.CLOSED_WORLD_OPS))"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess stdlib check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip().startswith("OK ")


def test_closed_world_ops_synchronized_with_lean_op_axiom_table() -> None:
    lean_ops = frozenset(parse_lean_axioms().keys())
    assert CLOSED_WORLD_OPS == lean_ops, (
        f"CLOSED_WORLD_OPS drifted from proofs/tcb/DagTcb.lean: "
        f"only_py={sorted(CLOSED_WORLD_OPS - lean_ops)}, only_lean={sorted(lean_ops - CLOSED_WORLD_OPS)}"
    )


def test_audit_closed_world_dag_pure_python_rules() -> None:
    clean_dag = ClosedWorldDag(
        nodes=(
            ClosedWorldNode(0, "input", "x", ()),
            ClosedWorldNode(1, "relu", "", (0,)),
        ),
        outputs=(1,),
        skeleton="N",
        input_contig=((0, True),),
    )
    assert audit_closed_world_dag(clean_dag) == ()

    bad_dag = ClosedWorldDag(
        nodes=(
            ClosedWorldNode(0, "input", "x", (), scope_flags=("meta_tensor",)),
            ClosedWorldNode(1, "opaque_fn", "opq_fn_deadbeef", (0,)),
            ClosedWorldNode(2, "relu", "meta(shape=(4,))", (1,)),
        ),
        outputs=(2,),
        skeleton="N",
        input_contig=((0, True),),
        root_meta_tag="rm_1234567890",
        root_meta_issues=("root_hooks_active",),
    )
    reasons = audit_closed_world_dag(bad_dag)
    assert len(reasons) == 4
    assert any(r.node_id is None and r.op == "root_module" and "root_hooks_active" in r.reason for r in reasons)
    assert any(r.node_id == 0 and r.op == "input" and "meta_tensor" in r.reason for r in reasons)
    assert any(r.node_id == 1 and r.op == "opaque_fn" for r in reasons)
    assert any(r.node_id == 2 and r.op == "relu" and "meta(" in r.reason for r in reasons)


# ---------------------------------------------------------------------------
# 2. Closed-world FX extraction & explicit OUT_OF_SCOPE detection
# ---------------------------------------------------------------------------

def test_extract_closed_world_fx_accepts_clean_and_flags_out_of_scope() -> None:
    class _Clean(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.lin(x))

    gm_clean = fx.symbolic_trace(_Clean())
    out_clean = extract_closed_world_fx(gm_clean, input_contig=[True], input_dtypes=[torch.float32])
    assert out_clean.in_scope is True
    assert out_clean.out_of_scope_reasons == ()
    assert out_clean.require_in_scope() is out_clean.dag

    # Unknown op (`torch.sin`) -> explicit OUT_OF_SCOPE
    class _UnknownOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x)

    out_sin = extract_closed_world_fx(fx.symbolic_trace(_UnknownOp()), input_contig=[True], input_dtypes=[torch.float32])
    assert out_sin.in_scope is False
    assert any(r.op == "opaque_fn" for r in out_sin.out_of_scope_reasons)
    with pytest.raises(OutOfScopeError):
        out_sin.require_in_scope()

    # Root module hook -> explicit OUT_OF_SCOPE
    gm_root_hook = fx.symbolic_trace(_Clean())
    h_root = gm_root_hook.register_forward_hook(lambda m, inp, out: out)
    try:
        out_rh = extract_closed_world_fx(gm_root_hook, input_contig=[True], input_dtypes=[torch.float32])
        assert out_rh.in_scope is False
        assert any(r.op == "root_module" and "root_hooks_active" in r.reason for r in out_rh.out_of_scope_reasons)
    finally:
        h_root.remove()

    # Leaf module hook -> explicit OUT_OF_SCOPE
    gm_leaf_hook = fx.symbolic_trace(_Clean())
    h_leaf = gm_leaf_hook.lin.register_forward_hook(lambda m, inp, out: out)
    try:
        out_lh = extract_closed_world_fx(gm_leaf_hook, input_contig=[True], input_dtypes=[torch.float32])
        assert out_lh.in_scope is False
        assert any(r.op == "opaque_hooked_module" for r in out_lh.out_of_scope_reasons)
    finally:
        h_leaf.remove()

    # Meta tensor module -> explicit OUT_OF_SCOPE
    class _MetaMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, device="meta")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    out_meta = extract_closed_world_fx(fx.symbolic_trace(_MetaMod()), input_contig=[True], input_dtypes=[torch.float32])
    assert out_meta.in_scope is False
    assert any("meta_tensor" in r.reason for r in out_meta.out_of_scope_reasons)

    # `build_closed_world_rewrite_request` returns `(None, reasons)` if either graph is out of scope
    req_oos, oos_reasons = build_closed_world_rewrite_request(
        gm_clean,
        fx.symbolic_trace(_UnknownOp()),
        input_contig=[True],
        input_dtypes=[torch.float32],
    )
    assert req_oos is None
    assert len(oos_reasons) >= 1 and any(r.op == "opaque_fn" for r in oos_reasons)


# ---------------------------------------------------------------------------
# 3. Process-isolated comparator: all 8 adversarial & fault-isolation cases
# ---------------------------------------------------------------------------

def test_isolated_comparator_clean_match(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)
    ch = ComparatorChallenge(
        name="clean_affine_relu",
        ref_target=f"{mod}:ref_affine_relu",
        cand_target=f"{mod}:cand_clean_match",
        inputs=(InputTensorSpec(shape=(4, 6), dtype="float32", seed=11, requires_grad=True),),
        device="cpu",
        stress_layouts=("contiguous", "noncontig_offset", "transposed"),
        check_backward=True,
        check_input_immutability=True,
        num_calls=2,
        scope_note="unit test clean match",
        sys_path_entries=(str(tmp_path),),
    )
    rep = run_isolated_comparator(ch)
    assert rep.verdict == "DYNAMIC_ISOLATED_PASS"
    assert rep.passed is True
    assert rep.worker_pid is not None and rep.worker_pid != os.getpid()
    assert rep.checked_layouts == ("contiguous", "noncontig_offset", "transposed")
    assert rep.checked_calls == 6
    assert rep.input_mutated is False
    assert rep.max_fwd_diff is not None and rep.max_fwd_diff <= 1e-6
    assert rep.max_grad_diff is not None and rep.max_grad_diff <= 1e-6
    assert "dynamic_process_isolated" in rep.scope
    assert "unit test clean match" in rep.scope
    assert rep.failures == ()


def test_isolated_comparator_catches_stride_and_storage_offset_traps(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)
    for cand_name in ("cand_stride_trap", "cand_raw_storage_trap"):
        ch = ComparatorChallenge(
            name=f"trap_{cand_name}",
            ref_target=f"{mod}:ref_affine_relu",
            cand_target=f"{mod}:{cand_name}",
            inputs=(InputTensorSpec(shape=(4, 6), dtype="float32", seed=7, requires_grad=False),),
            device="cpu",
            stress_layouts=("contiguous", "noncontig_offset", "transposed"),
            check_backward=False,
            num_calls=2,
            sys_path_entries=(str(tmp_path),),
        )
        rep = run_isolated_comparator(ch)
        assert rep.verdict == "VALUE_DRIFT", f"{cand_name} unexpected report: {rep}"
        assert rep.passed is False
        assert "contiguous" in rep.checked_layouts
        assert "noncontig_offset" in rep.checked_layouts
        assert any("noncontig_offset" in f for f in rep.failures)


def test_isolated_comparator_catches_stateful_call_divergence(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)
    ch = ComparatorChallenge(
        name="stateful_counter",
        ref_target=f"{mod}:ref_affine_relu",
        cand_target=f"{mod}:make_stateful_cand",
        inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=3, requires_grad=False),),
        device="cpu",
        stress_layouts=("contiguous",),
        check_backward=False,
        num_calls=2,
        sys_path_entries=(str(tmp_path),),
    )
    rep = run_isolated_comparator(ch)
    assert rep.verdict == "VALUE_DRIFT"
    assert rep.passed is False
    assert rep.checked_calls == 2
    assert any("call=1" in f for f in rep.failures)


def test_isolated_comparator_catches_inplace_and_data_input_mutation(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)
    for cand_name, req_grad in (("cand_inplace_mutate", False), ("cand_sneaky_data_mutate", True)):
        ch = ComparatorChallenge(
            name=f"mutate_{cand_name}",
            ref_target=f"{mod}:ref_add_one",
            cand_target=f"{mod}:{cand_name}",
            inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=5, requires_grad=req_grad),),
            device="cpu",
            stress_layouts=("contiguous", "noncontig_offset"),
            check_backward=req_grad,
            check_input_immutability=True,
            num_calls=1,
            sys_path_entries=(str(tmp_path),),
        )
        rep = run_isolated_comparator(ch)
        assert rep.verdict == "INPUT_MUTATED", f"{cand_name} unexpected report: {rep}"
        assert rep.passed is False
        assert rep.input_mutated is True


def test_isolated_comparator_catches_wrong_backward_grad_drift(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)
    ch = ComparatorChallenge(
        name="wrong_backward",
        ref_target=f"{mod}:ref_scale_two",
        cand_target=f"{mod}:cand_wrong_backward",
        inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=9, requires_grad=True),),
        device="cpu",
        stress_layouts=("contiguous", "noncontig_offset"),
        check_backward=True,
        num_calls=1,
        sys_path_entries=(str(tmp_path),),
    )
    rep = run_isolated_comparator(ch)
    assert rep.verdict == "GRAD_DRIFT"
    assert rep.passed is False
    assert rep.max_fwd_diff is not None and rep.max_fwd_diff == 0.0
    assert rep.max_grad_diff is not None and rep.max_grad_diff > 0.1


def test_isolated_comparator_survives_hard_crash_and_timeout(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)

    # 6. Hard crash (`os._exit(139)`) -> RUNTIME_FAULT, parent unharmed
    ch_crash = ComparatorChallenge(
        name="hard_crash",
        ref_target=f"{mod}:ref_scale_two",
        cand_target=f"{mod}:cand_hard_crash",
        inputs=(InputTensorSpec(shape=(2, 2), dtype="float32", seed=1),),
        device="cpu",
        stress_layouts=("contiguous",),
        check_backward=False,
        num_calls=1,
        sys_path_entries=(str(tmp_path),),
    )
    rep_crash = run_isolated_comparator(ch_crash)
    assert rep_crash.verdict == "RUNTIME_FAULT"
    assert rep_crash.passed is False
    assert rep_crash.exit_code == 139
    assert rep_crash.worker_pid is not None and rep_crash.worker_pid != os.getpid()

    # 7. Hang (`time.sleep(10)` with `timeout_s=1.0`) -> TIMEOUT, parent unharmed
    ch_hang = ComparatorChallenge(
        name="hang_timeout",
        ref_target=f"{mod}:ref_scale_two",
        cand_target=f"{mod}:cand_hang",
        inputs=(InputTensorSpec(shape=(2, 2), dtype="float32", seed=1),),
        device="cpu",
        stress_layouts=("contiguous",),
        check_backward=False,
        num_calls=1,
        timeout_s=1.0,
        sys_path_entries=(str(tmp_path),),
    )
    rep_hang = run_isolated_comparator(ch_hang)
    assert rep_hang.verdict == "TIMEOUT"
    assert rep_hang.passed is False
    assert rep_hang.worker_pid is not None and rep_hang.worker_pid != os.getpid()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for CUDA isolation test")
def test_isolated_comparator_cuda_fault_does_not_poison_parent_context(tmp_path: Path) -> None:
    mod = _write_targets_module(tmp_path)

    # Establish active CUDA context in the parent process BEFORE spawning faulting worker
    parent_a = torch.randn((16, 16), device="cuda", dtype=torch.float32)
    parent_b = torch.randn((16, 16), device="cuda", dtype=torch.float32)
    parent_ref = parent_a @ parent_b
    torch.cuda.synchronize()

    # Verify a clean CUDA candidate passes across all 3 stress layouts
    ch_ok = ComparatorChallenge(
        name="cuda_clean",
        ref_target=f"{mod}:ref_affine_relu",
        cand_target=f"{mod}:cand_clean_match",
        inputs=(InputTensorSpec(shape=(4, 6), dtype="float32", seed=13, requires_grad=True),),
        device="cuda",
        stress_layouts=("contiguous", "noncontig_offset", "transposed"),
        check_backward=True,
        check_input_immutability=True,
        num_calls=2,
        sys_path_entries=(str(tmp_path),),
    )
    rep_ok = run_isolated_comparator(ch_ok)
    assert rep_ok.verdict == "DYNAMIC_ISOLATED_PASS"
    assert rep_ok.passed is True

    # Trigger a fatal CUDA device-side assert inside the isolated worker
    ch_fault = ComparatorChallenge(
        name="cuda_oob_fault",
        ref_target=f"{mod}:ref_scale_two",
        cand_target=f"{mod}:cand_cuda_oob_fault",
        inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=17, requires_grad=False),),
        device="cuda",
        stress_layouts=("contiguous",),
        check_backward=False,
        num_calls=1,
        timeout_s=20.0,
        sys_path_entries=(str(tmp_path),),
    )
    rep_fault = run_isolated_comparator(ch_fault)
    assert rep_fault.verdict == "RUNTIME_FAULT"
    assert rep_fault.passed is False
    assert rep_fault.worker_pid is not None and rep_fault.worker_pid != os.getpid()

    # Parent CUDA context MUST remain completely healthy after child CUDA crash!
    parent_after = parent_a @ parent_b
    torch.cuda.synchronize()
    assert torch.allclose(parent_after, parent_ref, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. Unified Two-Tier Adjudicator: PROOF_LEAN / REFUTED_LEAN / OUT_OF_SCOPE / DYNAMIC
# ---------------------------------------------------------------------------

def test_adjudicate_equivalence_two_tier_routing(tmp_path: Path) -> None:
    _require_tcb_binary()
    mod = _write_targets_module(tmp_path)

    class _OrigCw(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(torch.add(x, 0))

    class _OptCwGood(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x)

    class _OptCwBad(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(x)

    # 1. Valid closed-world rewrite -> PROOF_LEAN
    rep_proof = adjudicate_equivalence(
        fx.symbolic_trace(_OrigCw()),
        fx.symbolic_trace(_OptCwGood()),
        input_contig=[True],
        input_dtypes=[torch.float32],
        tcb_mode="required",
    )
    assert rep_proof.verdict == "PROOF_LEAN"
    assert rep_proof.passed is True
    assert rep_proof.lean_verdict is not None and rep_proof.lean_verdict.verified is True
    assert rep_proof.out_of_scope_reasons == ()
    assert rep_proof.worker_pid is None

    # 2. Invalid closed-world rewrite -> REFUTED_LEAN
    rep_refuted = adjudicate_equivalence(
        fx.symbolic_trace(_OrigCw()),
        fx.symbolic_trace(_OptCwBad()),
        input_contig=[True],
        input_dtypes=[torch.float32],
        tcb_mode="required",
    )
    assert rep_refuted.verdict == "REFUTED_LEAN"
    assert rep_refuted.passed is False
    assert rep_refuted.lean_verdict is not None and rep_refuted.lean_verdict.status == "rejected"
    assert rep_refuted.out_of_scope_reasons == ()

    # 3. Out-of-scope custom op (`torch.sin`) without challenge -> OUT_OF_SCOPE
    class _OosOrig(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x) + 1.0

    class _OosOpt(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.add(torch.sin(x), 1.0)

    gm_oos_orig = fx.symbolic_trace(_OosOrig())
    gm_oos_opt = fx.symbolic_trace(_OosOpt())

    rep_oos = adjudicate_equivalence(
        gm_oos_orig,
        gm_oos_opt,
        challenge=None,
        input_contig=[True],
        input_dtypes=[torch.float32],
        tcb_mode="required",
    )
    assert rep_oos.verdict == "OUT_OF_SCOPE"
    assert rep_oos.passed is False
    assert len(rep_oos.out_of_scope_reasons) >= 1
    assert any(r.op == "opaque_fn" for r in rep_oos.out_of_scope_reasons)

    # 4. Out-of-scope custom op WITH matching challenge -> DYNAMIC_ISOLATED_PASS (never PROOF_LEAN!)
    ch_ok = ComparatorChallenge(
        name="oos_sin_ok",
        ref_target=f"{mod}:ref_sin_custom",
        cand_target=f"{mod}:cand_sin_custom_ok",
        inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=21, requires_grad=True),),
        device="cpu",
        stress_layouts=("contiguous", "noncontig_offset", "transposed"),
        check_backward=True,
        num_calls=2,
        sys_path_entries=(str(tmp_path),),
    )
    rep_dyn_ok = adjudicate_equivalence(
        gm_oos_orig,
        gm_oos_opt,
        challenge=ch_ok,
        input_contig=[True],
        input_dtypes=[torch.float32],
        tcb_mode="required",
    )
    assert rep_dyn_ok.verdict == "DYNAMIC_ISOLATED_PASS"
    assert rep_dyn_ok.passed is True
    assert rep_dyn_ok.worker_pid is not None and rep_dyn_ok.worker_pid != os.getpid()
    assert len(rep_dyn_ok.out_of_scope_reasons) >= 1

    # 5. Out-of-scope custom op WITH buggy challenge -> VALUE_DRIFT
    ch_bad = ComparatorChallenge(
        name="oos_sin_bad",
        ref_target=f"{mod}:ref_sin_custom",
        cand_target=f"{mod}:cand_sin_custom_bad",
        inputs=(InputTensorSpec(shape=(4, 4), dtype="float32", seed=21, requires_grad=True),),
        device="cpu",
        stress_layouts=("contiguous", "noncontig_offset"),
        check_backward=True,
        num_calls=1,
        sys_path_entries=(str(tmp_path),),
    )
    rep_dyn_bad = adjudicate_equivalence(
        gm_oos_orig,
        gm_oos_opt,
        challenge=ch_bad,
        input_contig=[True],
        input_dtypes=[torch.float32],
        tcb_mode="required",
    )
    assert rep_dyn_bad.verdict == "VALUE_DRIFT"
    assert rep_dyn_bad.passed is False
    assert len(rep_dyn_bad.out_of_scope_reasons) >= 1
