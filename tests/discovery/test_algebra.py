"""Reproduce the user paths linking configuration to native graph search."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import proofline
from proofline import (
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_rewrites,
    discover_fx_rewrites,
    solve_einsum_and_hbl_io,
)
from proofline._native import discovery
from proofline.config import ConfigError, use_config
from proofline.discovery.policies import TEMPLATES


def test_custom_shape_and_cost_language(tmp_path: Path) -> None:
    config: Path = tmp_path / "discovery.toml"
    config.write_text(
        """
        [catalogs.egraphs.projection]
        expr = "Integrate(X) @ W"
        let.inner = "hidden_dim // 2"
        tensors.X.shape = ["batch_tokens", "inner"]
        tensors.W.shape = ["inner", "rank"]
        tensors.W.const = true

        [catalogs.egraph_costs.Integrate]
        elementwise = true
        work = "3 * out"
        traffic = "2 * item * out"
        kernels = 2
        algorithm = "generic"
        """,
        encoding="utf-8",
    )
    with use_config(config):
        assert "projection" in proofline.EGRAPH_PRESETS
        result: dict[str, Any] = discover_egraph_rewrites(
            "projection",
            batch_tokens=8,
            hidden_dim=16,
            rank=4,
        )
        base: dict[str, Any] = result["baseline"]
        assert base["flops"] == 3 * 64 + 2 * 8 * 8 * 4
        assert base["hbm_bytes"] == 2 * (2 * 64 + 64 + 32 + 32)
        assert base["kernels"] == 3
        # A supplied cost, by itself, says nothing about the op's numerical semantics.
        assert result["numerical_equivalence_witness"]["verified"] is None
    assert "projection" not in proofline.EGRAPH_PRESETS


def test_isolated_rewrite_set_and_stability_policy() -> None:
    assert discover_egraph_rewrites("lora_linear")["rewrite_improved"]
    with use_config(
        {
            "catalogs": {
                "algebra": {"egraph": {"enabled_rules": []}, "recurrence": {"chunks": [16]}},
                "amplification": {"custom": {"formula": "n * kappa", "storage_sensitive": True}},
                "egraphs": {"branch": {"extends": "lora_linear"}},
            }
        }
    ):
        assert not discover_egraph_rewrites("branch")["rewrite_improved"]
        assert analyze_semiring_and_recurrence(seq_len=64)["optimal_chunk_size"] == 16
        verdict: dict[str, Any] = check_algebraic_stability("custom", matrix_size=16, condition_number=2)
        assert verdict["amplification_factor"] == 32
        assert not verdict["stable"]
    assert discover_egraph_rewrites("lora_linear")["rewrite_improved"]


def test_joint_limits_are_independent_of_rewrite_limits() -> None:
    def run(**limits: int) -> dict[str, Any]:
        with use_config({"catalogs": {"algebra": {"egraph": limits}}}):
            return proofline.discover_egraph_from_expr(
                "A @ (B @ C)", {k: {"shape": [32, 32]} for k in "ABC"}, "h100"
            )["egraph_stats"]

    stopped = run(max_joint_visits=1, joint_timeout_ms=1000)
    joint = stopped["joint_search"]
    assert stopped["saturation_fixed_point"] and stopped["selection_source"] == "local"
    assert not joint["complete"] and joint["stop"] == "visit_limit" and not joint["scored"]
    assert joint["max_visits"] == joint["visits"] == 1 and joint["timeout_ms"] == 1000
    capped = run(max_expression_nodes=5)
    assert capped["node_limit_hit"] and not capped["saturation_fixed_point"]
    assert capped["joint_search"]["complete"] and capped["joint_search"]["stop"] == "unique"
    off = run(max_iterations=0)
    assert not off["node_limit_hit"] and not off["saturation_fixed_point"] and not off["saturation_rounds"]
    for key, value in (("max_joint_trials", -1), ("max_joint_visits", 0), ("joint_timeout_ms", True)):
        with pytest.raises(ConfigError, match=key):
            run(**{key: value})


def test_fx_pass_program_controls_real_model_lowering() -> None:
    import torch
    from torch import nn

    sample: torch.Tensor = torch.randn(4, 8)
    model: nn.Module = nn.Sequential(nn.Linear(8, 24), nn.Linear(24, 8))
    for passes in ([], ["linear_chain"]):
        with use_config({"catalogs": {"algebra": {"fx": {"passes": passes, "chain_canonical": False}}}}):
            optimized, report = discover_fx_rewrites(model, sample)
        assert report["counts"]["consecutive_linear_chain_collapses"] == len(passes)
        torch.testing.assert_close(optimized(sample), model(sample), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("entry", ["discovery", "unchecked", "recurrence"])
@pytest.mark.parametrize("place", ["input", "state", "write"])
def test_fp32_probe_cannot_hide_a_source_branch(entry: str, place: str) -> None:
    import torch
    from torch import fx, nn

    from proofline import detect_recurrence_semiring_in_module

    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cell", torch.zeros(1, dtype=torch.float64 if place == "state" else torch.float32))

        def forward(self, x):
            value = self.cell if place == "state" else x
            out = x + 2
            if torch.is_tensor(value) and value.dtype == torch.float64:
                if place == "write":
                    self.cell.add_(1)
                else:
                    return x + 1
            return out

    model = Conditional()
    x = torch.zeros(1, 2, dtype=torch.float32 if place == "state" else torch.float64)
    with pytest.raises(fx.proxy.TraceError, match="FX capture changed"):
        if entry == "recurrence":
            detect_recurrence_semiring_in_module(model, x, "h100")
        else:
            discover_fx_rewrites(model, x, "h100", verify_numeric=entry == "discovery")
    assert not x.any() and not model.cell.any() and model.cell._version == 0
    assert model(x).eq(2 if place == "write" else 1).all()


def test_fx_discovery_keeps_a_dtype_independent_program() -> None:
    import torch
    from torch import nn

    class Simple(nn.Module):
        def forward(self, x):
            return x + 2

    x = torch.zeros(1, 2, dtype=torch.float64)
    graph, report = discover_fx_rewrites(Simple(), x, "h100")
    assert report["promoted"] and report["numerical_parity"]["passed"]
    assert torch.equal(graph(x), Simple()(x))


@pytest.mark.parametrize("verify", [True, False])
def test_fx_discovery_never_freezes_a_buffer_update(verify: bool) -> None:
    import torch
    from torch import nn

    class Counter(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            if self.count.shape[0] == 1:
                self.count.add_(1)
            return x + self.count

    model = Counter()
    x = torch.zeros(1)
    out, report = discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    assert not model.count.item() and not out.count.item()
    assert [out(x).item() for _ in range(2)] == [1, 2]
    assert not model.count.item()
    assert not report["promoted"] and report["kept_original_reason"] == "fx_effect_barrier"


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("effect", ["input", "version", "bytes", "layout", "buffer", "config", "python", "torch"])
def test_discovery_checks_source_effects_outside_the_symbolic_path(effect: str, verify: bool) -> None:
    import random

    import torch
    from torch import nn

    from proofline import detect_recurrence_semiring_in_module

    class Hidden(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(2, 2))
            self.history = [{"step": 0}]

        def forward(self, x):
            y = x + self.count + self.history[0]["step"]
            if torch.is_tensor(x):  # false for FX Proxy; first output is unchanged
                if effect == "input":
                    x.add_(1)
                elif effect == "version":
                    x.add_(0)
                elif effect == "bytes":
                    x.data.fill_(-0.)
                elif effect == "layout":
                    x.transpose_(0, 1)
                elif effect == "buffer":
                    self.count.add_(1)
                elif effect == "config":
                    self.history[0]["step"] += 1
                elif effect == "python":
                    random.random()
                else:
                    torch.rand(1)
            return y

    model = Hidden()
    x = torch.zeros(2, 2)
    py, rng = random.getstate(), torch.get_rng_state()
    try:
        kept, report = discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
        assert not report["promoted"] and report["kept_original_reason"] == "fx_effect_barrier"
        assert report["numerical_parity"] == {"checked": False}
        with pytest.raises(ValueError, match="effects"):
            detect_recurrence_semiring_in_module(model, x, "h100")
        assert random.getstate() == py and torch.equal(rng, torch.get_rng_state())
        assert not x._version and not x.signbit().any() and x.stride() == (2, 1)
        assert kept is not model and kept.count is not model.count
        for i in range(3):
            value = i if effect in ("buffer", "input", "config") else 0
            assert kept(x).eq(value).all()
        assert model.history == [{"step": 0}] and not model.count.any() and model.training
    finally:
        random.setstate(py)
        torch.set_rng_state(rng)


@pytest.mark.parametrize("verify", [False, True])
def test_discovery_checks_candidate_effects_after_the_last_pass(monkeypatch, verify: bool) -> None:
    import torch
    from torch import nn

    from proofline.compiler import fx_rewrites

    class Clean(nn.Module):
        def forward(self, x):
            return x.sin()

    def broken_candidate(gm, sample):
        # Emulate a final pass introducing an otherwise invisible write.
        x = next(iter(gm.graph.nodes))
        with gm.graph.inserting_after(x):
            gm.graph.call_method("add_", (x, 0))
        gm.recompile()
        return gm, {}

    monkeypatch.setattr(fx_rewrites, "optimize_fx_module", broken_candidate)
    x = torch.ones(4, 8)
    kept, report = discover_fx_rewrites(Clean(), x, "h100", verify_numeric=verify)
    assert not report["promoted"] and report["kept_original_reason"] == "fx_effect_barrier"
    assert torch.equal(kept(x), x.sin()) and x._version == 0


def test_fx_discovery_probes_use_private_inputs_rng_and_structured_witnesses() -> None:
    import torch
    from torch import nn

    from proofline import detect_recurrence_semiring_in_module

    class Dirty(nn.Module):
        def forward(self, x):
            return x.add_(torch.rand_like(x))

    x = torch.zeros(4, 8)
    rng = torch.random.get_rng_state()
    _, report = discover_fx_rewrites(Dirty(), x, "h100")
    assert not x.any() and torch.equal(rng, torch.random.get_rng_state())
    assert not report["promoted"]
    with pytest.raises(ValueError, match="effect"):
        detect_recurrence_semiring_in_module(Dirty(), x, "h100")
    assert not x.any() and torch.equal(rng, torch.random.get_rng_state())

    class Pair(nn.Module):
        def forward(self, x):
            y = x.sin()
            return y, y

    _, report = discover_fx_rewrites(Pair(), x, "h100")
    witness = report["numerical_parity"]
    assert witness["checked"] and witness["passed"] and witness["max_abs_diff_fp32"] == 0


def test_projection_lp_uses_exact_wide_integer_prices() -> None:
    triangle: list[list[int]] = [[0, 1], [1, 2], [0, 2]]
    for bound in (1, 2**62):
        primal, dual, total, denominator = discovery.projection_lp(3, triangle, [bound] * 3, 10)
        assert Fraction(total, denominator) == Fraction(3 * bound, 2)
        assert sum(primal) == total == sum(dual) * bound
    with pytest.raises(ValueError, match="Unbounded"):
        discovery.projection_lp(2, [[1]], [3], 10)


def test_budget_selects_subset_or_greedy_plan() -> None:
    equation: str = "td,dh,sc,ch->ts"
    dimensions: dict[str, int] = {"c": 32, "d": 64, "h": 128, "s": 256, "t": 512}
    exact: dict[str, Any] = solve_einsum_and_hbl_io(equation, dimensions)
    with use_config({"catalogs": {"algebra": {"hbl": {"exact_operand_limit": 3}}}}):
        greedy: dict[str, Any] = solve_einsum_and_hbl_io(equation, dimensions)
    assert exact["flop_optimal_tree"]["total_flops"] == 11_010_048
    assert greedy["flop_optimal_tree"]["total_flops"] == 18_350_080
    assert exact["hbl_multilevel_bound"] == greedy["hbl_multilevel_bound"]
    assert greedy["hardware_optimal_tree"]["steps"][-1]["out"] == "ts"


@pytest.mark.parametrize("expr", ["X @ undeclared", "Invalid(X)", "X[X]"])
def test_malformed_template_names_its_catalog_row(expr: str) -> None:
    with use_config({"catalogs": {"egraphs": {"bad": {"expr": expr, "tensors": {"X": {"shape": [4]}}}}}}):
        with pytest.raises(ConfigError, match="catalogs.egraphs.bad"):
            _ = TEMPLATES["bad"]
