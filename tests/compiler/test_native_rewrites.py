"""Executable rewrite plans preserve the owner's graph, effects and editable state."""

from __future__ import annotations

import random
from collections import deque
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline.compiler import source_plans
from proofline.compiler.fx_rewrites import (
    RewriteDecision,
    optimize_fx_module,
    plan_fx_rewrites,
)
from proofline.config import use_config


class Chain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.randn(16, 256))
        self.c = nn.Parameter(torch.randn(256, 16))

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.b) @ self.c


def test_source_and_executable_use_the_same_product_witness() -> None:
    torch.manual_seed(7)
    model: Chain = Chain()
    x: Tensor = torch.randn(256, 16)
    gm: fx.GraphModule = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    before: str = gm.code
    assert not plan_fx_rewrites(gm)
    edits: tuple[RewriteDecision, ...] = plan_fx_rewrites(gm, semantics="algebraic")
    assert len(edits) == 1
    edit: RewriteDecision = edits[0]
    assert edit.action == "reassociate"
    assert edit.operands == ("x", "b", "c")
    assert gm.code == before
    site: source_plans.Decision = source_plans.matrix_chain(
        ((256, 16), (16, 256), (256, 16)), ((0, 1), (3, 2)), semantics="algebraic"
    )
    assert site.apply and site.steps == edit.steps == ((1, 2), (0, 3))
    assert site.costs["flops_before"] == edit.original_work == 4194304
    assert site.costs["flops_after"] == edit.replacement_work == 262144
    executable, stats = optimize_fx_module(model, x)
    assert stats["reassociated_matmul_chains"] == 1
    torch.testing.assert_close(executable(x), model(x), atol=1e-4, rtol=1e-4)
    exact, stats = optimize_fx_module(model, x, semantics="exact")
    assert not any(stats.values())
    torch.testing.assert_close(exact(x), model(x), atol=0, rtol=0)


class _Increment(nn.Module):
    def __init__(self, where: str):
        super().__init__()
        self.where = where
        if where == "buffer":
            self.register_buffer("count", torch.zeros(1, 2))

    def forward(self, x):
        if self.where == "buffer":
            v = self.count
            v += 1
            return x + v
        x += 1
        return x * 2


def _check_increments(model, x, where):
    target = model.count if where == "buffer" else x
    initial = target._version
    for i in (1, 2, 3):
        out = model(x)
        assert out.eq(i if where == "buffer" else 2 * i).all()
        assert target.eq(i).all() and target._version == initial + i
        if where == "buffer":
            assert model.count is target and not x.any()


@pytest.mark.parametrize("where", ["buffer", "input"])
@pytest.mark.parametrize("mode", ["exact", "algebraic"])
def test_augmented_assignment_survives_capture_and_reload(where: str, mode: str) -> None:
    from proofline.semantics import Effect, capture_fx

    model = _Increment(where)
    x = torch.zeros(1, 2)
    graph, _ = optimize_fx_module(model, x, semantics=mode)
    second, _ = optimize_fx_module(graph, x, semantics=mode)
    buf = BytesIO()
    torch.save(graph, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    assert not x.any() and x._version == 0
    for module in (graph, second, loaded):
        _check_increments(module, x.clone(), where)
        region = capture_fx(module)
        write, = (op for op in region.operations if op.effect == Effect.WRITE)
        assert write.id in region.live() and write.storage == region.operations[write.inputs[0]].storage
    if where == "buffer":
        assert not model.count.any() and model.count._version == 0


@pytest.mark.parametrize("where", ["buffer", "input"])
@pytest.mark.parametrize("verify", [True, False])
def test_augmented_assignment_is_a_discovery_barrier(where: str, verify: bool) -> None:
    from proofline.discovery.fx import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    model = _Increment(where)
    x = torch.zeros(1, 2)
    kept, report = discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    assert not report["promoted"] and report["kept_original_reason"] == "fx_effect_barrier"
    assert report["numerical_parity"] == {"checked": False}
    with pytest.raises(ValueError, match="effects"):
        detect_recurrence_semiring_in_module(model, x, "h100")
    assert not x.any() and x._version == 0
    _check_increments(kept, x, where)
    if where == "buffer":
        assert model.count._version == 0 and not model.count.any()


@pytest.mark.parametrize("where", ["buffer", "input"])
@pytest.mark.parametrize("verify", [False, True])
def test_augmented_assignment_in_forge_preserves_effects(where: str, verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    model = _Increment(where)
    x = torch.zeros(1, 2)
    report = lower_fx_module_to_triton(model, x, "h100", dtype="fp32", verify_cpu=verify)
    assert report["cpu_semantic_parity"]["verified"] is (True if verify else None)
    assert not x.any() and x._version == 0
    assert "iadd" in report["combined_code"]
    if where == "buffer":
        assert model.count._version == 0 and not model.count.any()


@pytest.mark.parametrize("name", [
    "iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow",
    "iand", "ior", "ixor", "ilshift", "irshift",
])
def test_augmented_assignment_keeps_dead_result_and_view_write(name: str) -> None:
    import operator

    op = getattr(operator, name)

    class Update(nn.Module):
        def forward(self, x):
            v = x[:, 1:]
            op(v, 2)
            return x

    x = torch.tensor([[-3, 5, 7]])
    if name == "itruediv":
        x = x.float()
    expected = x.clone()
    model = Update()
    model(expected)
    graph, _ = optimize_fx_module(model, x)
    assert x._version == 0 and graph(x) is x
    assert x._version == expected._version and torch.equal(x, expected)


@pytest.mark.parametrize("kind", ["input", "view", "buffer", "dunder", "method"])
def test_augmented_assignment_keeps_receiver_identity(kind: str) -> None:
    class Update(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(1, 2))

        def forward(self, x):
            alias = self.buf if kind == "buffer" else x
            if kind == "view":
                alias = alias[:, 1:]
            y = alias
            if kind == "method":
                y = y.add_(1)
            elif kind == "dunder":
                y = y.__iadd__(1)
            else:
                y += 1
            return alias, y, y + int(y is alias)

    x = torch.zeros(1, 2)
    graph, _ = optimize_fx_module(Update(), x)
    first, second, result = graph(x)
    assert first is second and result.eq(2).all()


@pytest.mark.parametrize("read", ["size", "shape", "expression", "numel"])
def test_augmented_assignment_on_immutable_metadata_cannot_change_other_uses(read: str) -> None:
    class Dimensions(nn.Module):
        def forward(self, x):
            if read == "numel":
                n = torch.numel(x)
            else:
                n = x.shape[0] if read == "shape" else x.size(0)
                if read == "expression":
                    n = n * 2 + 1
            original = n
            n += 1
            return x + (n - original)

    x = torch.zeros(2)
    graph, _ = optimize_fx_module(Dimensions(), x)
    assert graph(x).eq(1).all() and not x.any()


@pytest.mark.parametrize("place", ["attribute", "index"])
def test_augmented_assignment_does_not_ignore_implicit_writeback(place: str) -> None:
    class Assign(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(2))

        def forward(self, x):
            if place == "attribute":
                self.count += 1
            else:
                x[0] += 1
            return x + self.count

    model, sample = Assign(), torch.zeros(2)
    with pytest.raises(fx.proxy.TraceError, match="rebind|item assignment"):
        optimize_fx_module(model, sample)
    assert not sample.any() and not model.count.any()


@pytest.mark.parametrize("binding", ["same", "view", "detach", "transpose", "offset", "independent"])
@pytest.mark.parametrize("method", [True, False])
def test_saved_read_survives_write_through_another_input_slot(binding: str, method: bool) -> None:
    from proofline.semantics import capture_fx

    class Snapshot(nn.Module):
        def forward(self, x, y):
            saved = x + 0
            if method:
                y.add_(1)
            else:
                y += 1
            return saved * 2 + x

    def arguments():
        base = torch.arange(1., 9.).reshape(2, 4)
        x = base[:, 1:3]
        y = {
            "same": x, "view": x[:], "detach": x.detach(), "transpose": x.T,
            "offset": base[:, 2:], "independent": x.clone(),
        }[binding]
        return x, y

    model = Snapshot()
    sample = arguments()
    graph, stats = optimize_fx_module(model, sample)
    assert not any(t._version for t in sample)
    reference = arguments()
    for _ in range(3):
        torch.testing.assert_close(graph(*sample), model(*reference), rtol=0, atol=0)
        for actual, expected in zip(sample, reference, strict=True):
            assert torch.equal(actual, expected) and actual._version == expected._version
    shared = binding != "independent"
    assert stats["zero_identity_eliminated"] == int(not shared)
    x, y, *rest = capture_fx(graph).operations
    assert (x.storage == y.storage) is shared
    # Storage ties do not collapse inputs or keep example tensors alive.
    assert x.id != y.id and rest[-2].input_versions[-1] == int(shared)
    for node in graph.graph.nodes:
        if node.op == "placeholder":
            assert not any(isinstance(v, (torch.Tensor, torch.UntypedStorage)) for v in node.meta.values())


def test_augmented_matrix_product_still_allocates() -> None:
    class Product(nn.Module):
        def forward(self, x, y):
            x @= y
            return x

    x = torch.eye(2)
    graph, _ = optimize_fx_module(Product(), (x, x))
    output = graph(x, x)
    assert output is not x and torch.equal(x, output) and x._version == 0


class Mutating(nn.Module):
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        y: Tensor = torch.sin(x)
        z: Tensor = torch.sin(x)
        z.view(-1).add_(3)
        x.mul_(2)
        return y + z, torch.sin(x), x


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_writes_through_views_and_unused_inplace_outputs(semantics: str) -> None:
    x: Tensor = torch.randn(8, 16)
    original: Mutating = Mutating()
    compiled, counts = optimize_fx_module(original, x, semantics=semantics)
    assert counts["cse_eliminated"] == 0
    torch.testing.assert_close(compiled(x.clone()), original(x.clone()))


@pytest.mark.parametrize("mode", ["exact", "algebraic"])
@pytest.mark.parametrize("view", [False, True])
def test_storage_identity_is_observable_before_host_fence(mode: str, view: bool) -> None:
    class Compare(nn.Module):
        def forward(self, x):
            left, right = x.sin(), x.sin()
            if view:
                left, right = left.view(-1), right.view(-1)
            return left.data_ptr() == right.data_ptr()

    x = torch.randn(4, 5)
    optimized, stats = optimize_fx_module(Compare(), x, semantics=mode)
    assert stats["cse_eliminated"] == 0
    assert optimized(x) is False


@pytest.mark.parametrize("semantics", ["exact", "algebraic", "numerical"])
def test_layout_queries_and_view_preconditions_survive_identities(semantics: str) -> None:
    class Slices(nn.Module):
        def forward(self, x):
            first = x[:, ::2] + 0
            second = x[:, 1:4] + 0
            return first.stride(1), first.is_contiguous(), second.view(-1).sum()

    x = torch.arange(12.).view(2, 6)
    graph, _ = optimize_fx_module(Slices(), x, semantics=semantics)
    assert graph(x) == (1, True, 30)


@pytest.mark.parametrize("depth", [0, 1, 3])
@pytest.mark.parametrize("user", ["sum", "stride", "view", "view_output", "output", "host"])
def test_packing_materializes_effective_users(depth: int, user: str) -> None:
    class Projections(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 3)
            self.b = nn.Linear(4, 5)

        def forward(self, x):
            a, b = self.a(x), self.b(x)
            for _ in range(depth):
                a = a + 0
            if user == "stride":
                return a.stride(0), b
            if user == "view":
                return a.view(-1).sum(), b
            if user == "view_output":
                return a.view(-1), b
            if user == "output":
                return a, b
            if user == "host":
                return a.data_ptr() == b.data_ptr(), b
            return a.sum(), b

    model = Projections()
    x = torch.randn(2, 4)
    graph, stats = optimize_fx_module(model, x)
    if user not in ("host", "output", "view_output"):
        assert stats["zero_identity_eliminated"] == depth
        assert stats["fused_shared_input_linear_groups"] == 1
    torch.testing.assert_close(graph(x), model(x), check_stride=True)


def test_reuse_respects_input_roles_and_literal_signatures() -> None:
    class Expressions(nn.Module):
        def forward(self, x: Tensor, y: Tensor) -> Tensor:
            return (
                (x.add(y, alpha=2) + x.add(y, alpha=2))
                * x.add(y, alpha=3)
                * y.add(x, alpha=2)
            )

    x: Tensor = torch.randn(3, 4)
    y: Tensor = torch.randn(3, 4)
    model: Expressions = Expressions()
    compiled, counts = optimize_fx_module(model, (x, y), semantics="exact")
    assert counts["cse_eliminated"] == 1
    torch.testing.assert_close(compiled(x, y), model(x, y), rtol=0, atol=0)


def test_native_policy_is_shared_by_source_edits() -> None:
    with use_config({"catalogs": {"rewrites": {"default": {"enabled": []}}}}):
        assert not source_plans.cse(
            pure=True, observable=False, crosses_effect=False
        ).apply
        assert not source_plans.batch_norm(
            mode="inference", semantics="numerical"
        ).apply
        assert not source_plans.sdpa(semantics="algebraic").apply
    assert source_plans.sdpa(semantics="algebraic").apply
    assert not source_plans.sdpa(semantics="exact").apply
    assert not source_plans.batch_norm(mode="training", semantics="numerical").apply
    assert not source_plans.cse(pure=True, observable=True, crosses_effect=False).apply
    assert not source_plans.cse(pure=True, observable=False, crosses_effect=True).apply
    assert source_plans.select_edits([(0, 20), (1, 8), (8, 20)], [10, 6, 5]) == (1, 2)


def test_projection_cost_includes_the_actual_pack_and_copy_contract() -> None:
    def choice(copy: bool) -> source_plans.Decision:
        return source_plans.projections(
            [32, 16, 16],
            64,
            8,
            2,
            semantics="algebraic",
            mode="training",
            target="h100",
            copy_outputs=copy,
        )

    internal: source_plans.Decision = choice(False)
    exported: source_plans.Decision = choice(True)
    assert internal.apply and not exported.apply
    assert internal.costs["packing_bytes"] == exported.costs["packing_bytes"] == 16384
    assert exported.costs["copy_bytes"] == 2048


def test_detached_projection_keeps_returned_storage_and_layout() -> None:
    class Projections(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 16, bias=False)
            self.k = nn.Linear(8, 4)
            self.v = nn.Linear(8, 4)

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            return self.q(x), self.k(x), self.v(x).view(-1)

    model: Projections = Projections()
    x: Tensor = torch.randn(32, 8)
    expected: tuple[Tensor, ...] = model(x)
    compiled, counters = optimize_fx_module(model, x)
    assert counters["fused_shared_input_linear_groups"] == 1
    outputs: tuple[Tensor, ...] = compiled(x)
    torch.testing.assert_close(outputs, expected)
    assert all(t.is_contiguous() for t in outputs)
    assert len({t.untyped_storage().data_ptr() for t in outputs}) == 3


def test_linear_bn_on_independent_axes_retains_original_semantics() -> None:
    model: nn.Module = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8)).eval()
    with torch.no_grad():
        model[1].running_var.copy_(torch.arange(1, 9))
    x: Tensor = torch.randn(4, 8, 4)
    compiled, counters = optimize_fx_module(model, x)
    assert counters["eval_bn_folded"] == 0
    torch.testing.assert_close(compiled(x), model(x))


def test_frozen_heads_remain_frozen_after_packing() -> None:
    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 8).requires_grad_(False)
            self.k = nn.Linear(8, 8).requires_grad_(False)
            self.v = nn.Linear(8, 8)

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            return self.q(x), self.k(x), self.v(x)

    x: Tensor = torch.randn(4, 8)
    graph, counts = optimize_fx_module(Mixed(), x)
    assert counts["fused_shared_input_linear_groups"] == 1
    assert [out.requires_grad for out in graph(x)] == [False, False, True]


@pytest.mark.parametrize("mode", ["exact", "algebraic", "numerical"])
@pytest.mark.parametrize("functional", [False, True])
def test_embedding_read_survives_later_renorm(mode: str, functional: bool) -> None:
    class Snapshot(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.tensor([[3., 4.], [0., 0.]]), max_norm=1.)

        def forward(self, i):
            saved = self.emb.weight + 0
            if functional:
                nn.functional.embedding(i, self.emb.weight, max_norm=1.)
            else:
                self.emb(i)
            return saved.sum()

    graph, _ = optimize_fx_module(Snapshot(), torch.tensor([1]), semantics=mode)
    assert [graph(torch.tensor([0])).item() for _ in range(2)] == pytest.approx([7., 1.4])


@pytest.mark.parametrize("mutable", [False, True])
def test_static_pack_requires_immutable_implicit_state(mutable: bool) -> None:
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(
                torch.tensor([[3., 4.], [0., 0.]]), freeze=False, max_norm=1. if mutable else None
            )
            self.a = nn.Linear(2, 2, bias=False)
            self.b = nn.Linear(2, 2, bias=False)
            self.a.weight = self.emb.weight

        def forward(self, i, x):
            self.emb(i)
            return self.a(x).sum() + self.b(x).sum()

    model = Tied()
    x = torch.ones(1, 2)
    graph, stats = optimize_fx_module(model, (torch.tensor([1]), x))
    assert stats["fused_shared_input_linear_groups"] == (0 if mutable else 1)
    for _ in range(2):
        torch.testing.assert_close(graph(torch.tensor([0]), x), model(torch.tensor([0]), x))


def test_folding_cannot_freeze_mutable_weights() -> None:
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.tensor([[3., 4.], [0., 0.]]), max_norm=1.)
            self.projection = nn.Linear(2, 2, bias=False)
            self.projection.weight = self.emb.weight
            self.norm = nn.BatchNorm1d(2)

        def forward(self, i, x):
            self.emb(i)
            return self.norm(self.projection(x))

    model = Tied().eval()
    x = torch.ones(1, 2)
    graph, stats = optimize_fx_module(model, (torch.tensor([1]), x))
    assert stats["eval_bn_folded"] == 0
    torch.testing.assert_close(graph(torch.tensor([0]), x), model(torch.tensor([0]), x))


@pytest.mark.parametrize("with_buffer", [False, True])
def test_fx_probe_does_not_renormalize_parameters_before_first_call(with_buffer: bool) -> None:
    class Renorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[3., 4.], [0., 0.]]))
            if with_buffer:
                self.register_buffer("extra", torch.zeros(()))

        def forward(self, index):
            saved = self.weight.clone()
            nn.functional.embedding(index, self.weight, max_norm=1.)
            return saved.sum() + (self.extra if with_buffer else 0.)

    model = Renorm()
    index = torch.tensor([0])
    graph, _ = optimize_fx_module(model, index)
    assert graph.weight.data_ptr() != model.weight.data_ptr()
    torch.testing.assert_close(graph.weight, model.weight)
    for expected in (7., 1.4):
        assert graph(index).item() == pytest.approx(expected)
    assert model.weight.sum().item() == 7.


def _by_identity(a, b):
    return a + 1 if a is b else a - 1


_LIVE_ENTRIES = pytest.mark.parametrize(("entry", "verify"), [
    ("exact", True), ("algebraic", True), ("recurrence", True),
    ("discovery", True), ("discovery", False), ("forge", True), ("forge", False),
])


def _capture_entry(model: nn.Module, args: Any, entry: str, verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    if entry == "discovery":
        discover_fx_rewrites(model, args, "h100", verify_numeric=verify)
    elif entry == "recurrence":
        detect_recurrence_semiring_in_module(model, args, "h100")
    elif entry == "forge":
        lower_fx_module_to_triton(model, args, "h100", verify_cpu=verify)
    else:
        optimize_fx_module(model, args, semantics=entry)


@pytest.mark.parametrize("entry", ["exact", "algebraic", "forge", "unchecked_forge"])
@pytest.mark.parametrize("effect", [
    "input", "buffer", "config", "version", "layout", "signed", "python", "torch", "value", "alias",
])
def test_capture_compares_eager_effects_with_the_fx_program(entry: str, effect: str) -> None:
    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(2, 2))
            self.history = [0]

        def forward(self, x):
            y = x + self.count
            if torch.is_tensor(x):  # a Proxy is not an eager Tensor
                if effect == "input":
                    x.add_(1)
                elif effect == "buffer":
                    self.count.add_(1)
                elif effect == "config":
                    self.history[0] += 1
                elif effect == "version":
                    x.add_(0)
                elif effect == "layout":
                    x.transpose_(0, 1)
                elif effect == "signed":
                    x.data.fill_(-0.)
                elif effect == "python":
                    random.random()
                elif effect == "torch":
                    torch.rand(1)
                elif effect == "value":
                    return y + 1
                else:
                    return x
            return y

    source = Conditional()
    sample = torch.zeros(2, 2)
    state, py = torch.get_rng_state(), random.getstate()
    try:
        forge = entry.endswith("forge")
        with pytest.raises(ValueError if forge else fx.proxy.TraceError, match="effects|output"):
            _capture_entry(source, sample, "forge" if forge else entry, entry != "unchecked_forge")
        assert source.history == [0] and source.training
        for t in (source.count, sample):
            assert not t._version and t.stride() == (2, 1) and not t.any() and not t.signbit().any()
        assert random.getstate() == py and torch.equal(state, torch.get_rng_state())
    finally:
        random.setstate(py)
        torch.set_rng_state(state)


@pytest.mark.parametrize("entry", ["exact", "algebraic", "forge"])
def test_capture_compares_eager_effects_when_a_write_is_visible(entry: str) -> None:
    class Twice(nn.Module):
        def forward(self, x):
            x.add_(1)
            if torch.is_tensor(x):
                x.add_(0)
            return x

    x = torch.zeros(4, 8)
    with pytest.raises(ValueError if entry == "forge" else fx.proxy.TraceError, match="effects"):
        _capture_entry(Twice(), x, entry, False)
    assert x._version == 0 and not x.any()


@_LIVE_ENTRIES
def test_repeated_input_identity_cannot_change_the_symbolic_program(entry: str, verify: bool) -> None:
    class Decision(nn.Module):
        def forward(self, x, y):
            return _by_identity(x, y)

    x = torch.zeros(4, 8)
    raw = x, x
    model = Decision()
    assert model(*raw).eq(1).all()
    with pytest.raises(ValueError if entry == "forge" else fx.proxy.TraceError, match="identity"):
        _capture_entry(model, raw, entry, verify)
    assert not x.any() and x._version == 0


@pytest.mark.parametrize("branch", ["literal", "parent", "effect", "output", "id", "rng"])
def test_repeated_input_identity_checks_structure_not_first_output(branch: str) -> None:
    class Decision(nn.Module):
        def forward(self, x, y, z):
            if branch == "literal":
                return x + (1 if x is not z else 2)
            if branch == "parent":
                return x + (x if x is not z else y)
            if branch == "effect":
                if x is z:
                    y.add_(1)
                return x
            if branch == "output":
                return {"x": x if x is z else y}
            if branch == "id":
                return x + int(id(x) == id(z))
            if x is z:
                torch.rand(1)
            return x

    x = torch.zeros(2)
    y = x.clone()
    state = torch.random.get_rng_state()
    with pytest.raises(fx.proxy.TraceError, match="identity"):
        optimize_fx_module(Decision(), (x, y, x))
    assert torch.equal(state, torch.random.get_rng_state()) and not x.any() and not y.any()


@pytest.mark.parametrize("mode", ["exact", "algebraic"])
def test_repeated_inputs_keep_independent_argument_slots(mode: str) -> None:
    class Combine(nn.Module):
        def forward(self, a, b, c):
            return (a + b) * c, {"first": a, "last": c}

    x, y = torch.ones(2), torch.full((2,), 2.)
    graph, _ = optimize_fx_module(Combine(), (x, y, x), semantics=mode)
    buf = BytesIO()
    torch.save(graph, buf)
    buf.seek(0)
    for module in (graph, torch.load(buf, weights_only=False), optimize_fx_module(graph, (x, y, x))[0]):
        assert len([n for n in module.graph.nodes if n.op == "placeholder"]) == 3
        for z in (x, x[:], y, y.clone()):
            out, result = module(x, y, z)
            assert result["first"] is x and result["last"] is z
            torch.testing.assert_close(out, (x + y) * z)


@pytest.mark.parametrize("mode", ["exact", "algebraic"])
def test_distinct_input_objects_are_not_repeated_inputs(mode: str) -> None:
    class Decision(nn.Module):
        def forward(self, a, b):
            return _by_identity(a, b)

    x = torch.zeros(4)
    for y in (x[:], x.detach(), x.clone()):
        graph, _ = optimize_fx_module(Decision(), (x, y), semantics=mode)
        assert graph(x, y).eq(-1).all()


@_LIVE_ENTRIES
@pytest.mark.parametrize("read", ["requires_grad", "dtype", "is_cuda", "method"])
def test_unconsumed_metadata_must_not_freeze_identity_checks(entry: str, verify: bool, read: str) -> None:
    class Observe(nn.Module):
        def forward(self, x):
            if read == "requires_grad":
                return x + int(x.requires_grad is True)
            if read == "dtype":
                return x + int(x.dtype is torch.float32)
            if read == "method":
                return x + int(x.is_floating_point() is True)
            return x + int(x.is_cuda is False)

    x = torch.zeros(1, 2, requires_grad=True)
    model = Observe()
    assert model(x).eq(1.).all()
    with pytest.raises(ValueError if entry == "forge" else fx.proxy.TraceError, match="metadata"):
        _capture_entry(model, x, entry, verify)
    assert x.requires_grad and x.grad is None and not x.any()


@pytest.mark.parametrize("fp32", [False, True])
def test_input_flag_survives_detached_probes(fp32: bool) -> None:
    from proofline.compiler.fx_rewrites import _detach_inputs

    x = torch.ones(2, dtype=torch.float64, requires_grad=True) * 3
    a, b = _detach_inputs((x, x), cpu=True, fp32=fp32)
    assert a is b and a is not x and a.is_leaf and a.requires_grad
    assert a.dtype == (torch.float32 if fp32 else torch.float64)
    assert x.requires_grad and x.grad_fn is not None


def test_verifier_uses_source_input_flag_not_detach_default() -> None:
    from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity

    class Flag(nn.Module):
        def forward(self, x):
            return x + x.requires_grad

    sample = torch.ones(2, 2, requires_grad=True)
    identity = fx.symbolic_trace(nn.Identity())
    result = _verify_cpu_semantic_parity(Flag(), identity, (sample,), [])
    assert not result["verified"] and result["max_abs_diff"] == 1.
    graph, _ = optimize_fx_module(Flag(), sample)
    assert torch.equal(graph(sample), Flag()(sample))
    assert torch.equal(graph(sample.detach()), Flag()(sample.detach()))


@_LIVE_ENTRIES
@pytest.mark.parametrize("kind", ["object", "class", "factory", "method", "generator"])
def test_shared_class_payloads_never_execute(kind: str, entry: str, verify: bool) -> None:
    class State:
        calls = 0

    state = State()
    history: list[int] = []
    rng = torch.Generator().manual_seed(17)
    before = rng.get_state()

    class Observer(nn.Module):
        def forward(self, x):
            if kind == "method":
                self.note(1)
            elif kind == "generator":
                self.rng.manual_seed(42)
            else:
                self.state.calls += 1
            return x + 1

    model = Observer()
    if kind == "object":
        Observer.state = state
    elif kind == "class":
        model.state = State
    elif kind == "factory":
        Observer.state = State
    elif kind == "method":
        Observer.note = history.append
    else:
        Observer.rng = rng
    x = torch.zeros(1, 2)
    with pytest.raises(fx.proxy.TraceError, match="class"):
        _capture_entry(model, x, entry, verify)
    assert state.calls == State.calls == 0 and not history
    assert torch.equal(rng.get_state(), before) and not x.any() and not x._version


@_LIVE_ENTRIES
@pytest.mark.parametrize("place", ["list", "tensor", "tuple"])
def test_module_cannot_inherit_shared_class_storage(place: str, entry: str, verify: bool) -> None:
    class Parent(nn.Module):
        history = {"list": [0], "tensor": torch.zeros(1), "tuple": ([0],)}[place]

    class Child(Parent):
        def forward(self, x):
            target = self.history[0] if place == "tuple" else self.history
            target[0] += 1
            return x + 1

    model = Child()
    x = torch.zeros(2)
    with pytest.raises(fx.proxy.TraceError, match="class default"):
        _capture_entry(model, x, entry, verify)
    target = model.history[0] if place == "tuple" else model.history
    assert target[0] == 0 and not x.any() and not x._version
    if place == "tensor":
        assert target._version == 0


@_LIVE_ENTRIES
@pytest.mark.parametrize("binding", ["member", "nested", "type", "class_default"])
def test_live_capture_refuses_shared_enum_state(entry: str, verify: bool, binding: str) -> None:
    from enum import Enum

    class Mode(Enum):
        EVAL = 1

        def __init__(self, value):
            self.calls = 0

    class Counter(nn.Module):
        def forward(self, x):
            mode = self.mode
            if binding == "nested":
                mode = mode["state"][0]
            elif binding == "type":
                mode = mode.EVAL
            mode.calls += 1
            return x + 1

    model = Counter()
    if binding == "class_default":
        Counter.mode = Mode.EVAL
    else:
        model.mode = {"member": Mode.EVAL, "nested": {"state": [Mode.EVAL]}, "type": Mode}[binding]
    x = torch.zeros(1, 2)
    with pytest.raises(fx.proxy.TraceError, match="Enum"):
        _capture_entry(model, x, entry, verify)
    assert not Mode.EVAL.calls and not x.any() and x._version == 0
    assert model(x).eq(1).all() and Mode.EVAL.calls == 1


@_LIVE_ENTRIES
@pytest.mark.parametrize("buffer", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_eager_allocation_observations_are_not_traceable(
    entry: str, verify: bool, buffer: bool, shared: bool,
) -> None:
    class Conditional(nn.Module):
        def forward(self, x):
            t = self.cell if buffer else x
            if torch.is_tensor(t) and (t.is_shared() if shared else not t.untyped_storage().resizable()):
                return x + 1
            return x + 2

    t = torch.zeros(2).share_memory_() if shared else torch.frombuffer(bytearray(8), dtype=torch.float32)
    model = Conditional()
    if buffer:
        model.register_buffer("cell", t)
    x = torch.zeros_like(t) if buffer else t
    assert model(x).eq(1).all()
    with pytest.raises(ValueError if entry == "forge" else fx.proxy.TraceError, match="is_shared|untyped_storage"):
        _capture_entry(model, x, entry, verify)
    assert t.is_shared() == shared and not t.any() and not x.any() and not t._version
    assert model(x).eq(1).all()


@pytest.mark.parametrize("shared", [True, False])
def test_nonstandard_allocations_still_allow_arithmetic(shared: bool) -> None:
    t = torch.zeros(2).share_memory_() if shared else torch.frombuffer(bytearray(8), dtype=torch.float32)
    graph, _ = optimize_fx_module(nn.Sigmoid(), t)
    assert torch.equal(graph(t), t.sigmoid()) and not t.any()


@_LIVE_ENTRIES
@pytest.mark.parametrize("place", ["input", "buffer", "parameter", "nested"])
def test_live_capture_refuses_inference_tensors_before_copy(place: str, entry: str, verify: bool) -> None:
    calls = []

    class Conditional(nn.Module):
        def forward(self, x):
            calls.append(1)
            t = x if place == "input" else self.cell if place != "nested" else self.cache[0]
            return x + 1 if torch.is_tensor(t) and torch.is_inference(t) else x + 2

    model = Conditional()
    with torch.inference_mode():
        t = torch.zeros(1, 2)
        if place == "parameter":
            t = nn.Parameter(t, requires_grad=False)
            model.cell = t
        elif place == "buffer":
            model.register_buffer("cell", t)
        elif place == "nested":
            model.cache = [t]
    x = t if place == "input" else torch.zeros_like(t)
    assert model(x).eq(1).all()
    calls.clear()
    with pytest.raises(fx.proxy.TraceError, match="inference tensor"):
        _capture_entry(model, x, entry, verify)
    assert not calls and not x.any() and torch.is_inference(t)
    assert model(x).eq(1).all()


@pytest.fixture(params=[
    "functional",
    *(["copy_on_write"] if hasattr(torch, "_lazy_clone") and hasattr(torch._C, "_is_cow_tensor") else []),
    *(["zero"] if hasattr(torch, "_efficientzerotensor") else []),
])
def unmaterialized(request):
    # Some wrappers have a storage object but no readable byte allocation;
    # even *asking* for a data pointer can materialize a lazy clone.
    base = torch.zeros(1, 2)
    if request.param == "copy_on_write":
        t = torch._lazy_clone(base)
        yield t, "copy-on-write"
        assert torch._C._is_cow_tensor(t) and torch._C._is_cow_tensor(base)
    elif request.param == "zero":
        t = torch._efficientzerotensor(base.shape)
        yield t, "zero tensor"
        assert torch._is_zerotensor(t)
    else:
        t = torch._to_functional_tensor(base)
        yield t, "functional"
        assert torch._is_functional_tensor(t)
    assert not base.any() and not t._version


@_LIVE_ENTRIES
@pytest.mark.parametrize("buffer", [False, True])
def test_unmaterialized_backing_precedes_capture(unmaterialized, entry: str, verify: bool, buffer: bool) -> None:
    calls = []

    class Read(nn.Module):
        def forward(self, x):
            calls.append(1)
            return x + 1

    t, reason = unmaterialized
    model = Read()
    model.register_buffer("cell", t if buffer else None)
    with pytest.raises(fx.proxy.TraceError, match=reason):
        _capture_entry(model, torch.zeros(1, 2) if buffer else t, entry, verify)
    assert not calls


@pytest.mark.parametrize("buffer", [False, True])
@pytest.mark.parametrize("diagnostic", [False, True])
def test_unmaterialized_backing_precedes_fingerprints(unmaterialized, buffer: bool, diagnostic: bool) -> None:
    from proofline.experiments.bench import benchmark_pair
    from proofline.experiments.error_locator import locate_operator_error

    t, reason = unmaterialized
    ref, candidate = nn.Identity(), nn.Identity()
    if buffer:
        candidate.register_buffer("cell", t)
    x = torch.zeros(1, 2) if buffer else t
    if diagnostic:
        with pytest.raises(ValueError, match=reason + "|Cannot safely isolate module"):
            locate_operator_error(ref, candidate, x, backend="cpu", dtype="fp32")
    elif buffer:
        result = benchmark_pair(ref, candidate, x, backend="cpu", dtype="fp32", warmup=1, iters=3)
        assert not result["ok"] and not result["gate_passed"] and reason in result["reason"]
    else:
        with pytest.raises(ValueError, match=reason):
            benchmark_pair(ref, candidate, x, backend="cpu", dtype="fp32", warmup=1, iters=3)


@_LIVE_ENTRIES
@pytest.mark.parametrize("place", ["input", "parameter", "nested", "buffer"])
def test_storage_payload_precedes_capture(place: str, entry: str, verify: bool) -> None:
    calls = []

    class Conditional(nn.Module):
        def forward(self, x):
            calls.append(1)
            t = x if place == "input" else self.cache[0] if place == "nested" else self.cell
            hit = torch.is_tensor(t) and getattr(t.untyped_storage(), "marker", None) is not None
            return x + 1 if hit else x + 2

    model = Conditional()
    base = torch.zeros(4)
    t = base[1:3]
    if place == "parameter":
        model.cell = nn.Parameter(t)
    elif place == "nested":
        model.cache = [t]
    elif place == "buffer":
        model.register_buffer("cell", t)
    s = base.untyped_storage()
    payload = []
    s.marker = payload
    x = t if place == "input" else torch.zeros_like(t)
    assert model(x).eq(1).all()
    calls.clear()
    with pytest.raises(fx.proxy.TraceError, match="storage attributes"):
        _capture_entry(model, x, entry, verify)
    assert not calls and not base.any() and not x.any() and not base._version
    assert t.untyped_storage() is s and s.marker is payload and not payload


@_LIVE_ENTRIES
@pytest.mark.parametrize("state", ["input", "buffer", "nested"])
@pytest.mark.parametrize("kind", ["dual", "hook", "post_hook"])
def test_autograd_payload_precedes_live_capture(kind: str, state: str, entry: str, verify: bool) -> None:
    from torch.autograd import forward_ad

    calls = []

    class Conditional(nn.Module):
        def forward(self, x):
            calls.append(1)
            t = x if state == "input" else self.cell if state == "buffer" else self.cache["cell"]
            if torch.is_tensor(t):
                if kind == "dual":
                    special = forward_ad.unpack_dual(t).tangent is not None
                elif kind == "hook":
                    special = t._backward_hooks is not None
                else:
                    special = t._post_accumulate_grad_hooks is not None
                if special:
                    return x + 1
            return x + 2

    model = Conditional()
    t = torch.zeros(1, 2, requires_grad=kind != "dual")
    tangent = torch.ones_like(t)
    hooks = []
    with forward_ad.dual_level():
        if kind == "dual":
            t = forward_ad.make_dual(t, tangent)
        elif kind == "hook":
            t.register_hook(lambda grad: hooks.append(1))
        else:
            t.register_post_accumulate_grad_hook(lambda p: hooks.append(2))
        if state == "buffer":
            model.register_buffer("cell", t)
        elif state == "nested":
            model.cache = {"cell": t}
        x = t if state == "input" else torch.zeros_like(t)
        assert model(x).eq(1).all()
        calls.clear()
        with pytest.raises(fx.proxy.TraceError, match="forward AD" if kind == "dual" else "hook"):
            _capture_entry(model, x, entry, verify)
        assert not calls and not hooks and not x.any() and not t.any() and not t._version
        if kind == "dual":
            assert forward_ad.unpack_dual(t).tangent is tangent and tangent.eq(1).all() and not tangent._version
        else:
            t.sum().backward()
            assert hooks == ([1] if kind == "hook" else [2])


@_LIVE_ENTRIES
@pytest.mark.parametrize("attr", ["_backward_hooks", "_post_accumulate_grad_hooks", "output_nr"])
def test_detached_autograd_observations_cannot_specialize(attr: str, entry: str, verify: bool) -> None:
    class Observe(nn.Module):
        def forward(self, x):
            if torch.is_tensor(x):
                observed = getattr(x, attr)
                if (observed == 1 if attr == "output_nr" else observed is not None):
                    return x + 1
            return x + 2

    x = torch.zeros(1, 2, requires_grad=True)
    if attr == "_backward_hooks":
        x.register_hook(lambda g: g).remove()
    elif attr == "_post_accumulate_grad_hooks":
        x.register_post_accumulate_grad_hook(lambda p: None).remove()
    else:
        x = torch.zeros(1, 4, requires_grad=True).chunk(2, 1)[1]
    assert Observe()(x).eq(1).all()
    with pytest.raises((ValueError, fx.proxy.TraceError), match=attr):
        _capture_entry(Observe(), x, entry, verify)
    assert not x.any() and not x._version


class _GradBias(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.eye(2))
        self.b = nn.Parameter(torch.ones(2))
        self.b.grad = torch.tensor([3., 4.])

    def forward(self, x):
        return nn.functional.linear(x, self.w, self.b.grad)


@_LIVE_ENTRIES
def test_live_capture_checks_source_gradients_before_copy(entry: str, verify: bool) -> None:
    model = _GradBias()
    x = torch.zeros(1, 2)
    grad = model.b.grad
    assert model(x).tolist() == [[3., 4.]]
    with pytest.raises(fx.proxy.TraceError, match="grad"):
        _capture_entry(model, x, entry, verify)
    assert model.b.grad is grad and grad._version == 0 and grad.tolist() == [3., 4.]
    assert not x.any() and model(x).tolist() == [[3., 4.]]


@pytest.mark.parametrize("place", ["input", "base", "buffer", "nested", "parameter"])
def test_attached_gradient_rejected_before_probing(place: str) -> None:
    calls = []

    class Plain(nn.Module):
        def forward(self, x):
            calls.append(1)
            return x

    model = Plain()
    x = torch.ones(2)
    t = torch.ones(2)
    if place == "parameter":
        t = nn.Parameter(t)
        model.weight = t
    elif place == "buffer":
        model.register_buffer("unused", t)
    elif place == "nested":
        model.config = {"t": [t]}
    else:
        x = t if place == "input" else t[:]
    t.grad = torch.zeros_like(t)
    with pytest.raises(fx.proxy.TraceError, match="grad"):
        optimize_fx_module(model, x)
    assert not calls and t.grad is not None and not t.grad.any()


@pytest.mark.parametrize("attr", ["grad", "_grad", "grad_fn", "is_leaf", "retains_grad", "_base"])
def test_missing_gradient_is_not_a_symbolic_tensor(attr: str) -> None:
    class Read(nn.Module):
        def forward(self, x):
            return x + 1 if getattr(x, attr) is expected else x - 1

    x = torch.zeros(1, requires_grad=True)
    expected = getattr(x, attr)
    assert Read()(x).item() == 1
    with pytest.raises(fx.proxy.TraceError, match=attr):
        optimize_fx_module(Read(), x)


@_LIVE_ENTRIES
@pytest.mark.parametrize("read", ["_version", "_base", "_is_view", "is_leaf", "grad_fn"])
def test_eager_only_snapshot_metadata_reads_are_not_proof(entry: str, verify: bool, read: str) -> None:
    class Conditional(nn.Module):
        def forward(self, x):
            if torch.is_tensor(x):  # no metadata read on an FX Proxy
                value = getattr(x, read)
                if read == "_version":
                    special = value == 0
                elif read == "_is_view":
                    special = value()
                elif read == "is_leaf":
                    special = not value
                else:
                    special = value is not None
                if special:
                    return x + 1
            return x + 2

    base = torch.zeros(1, 4, requires_grad=True)
    x = base[:, 1:3]
    assert Conditional()(x).eq(1).all()
    with pytest.raises((fx.proxy.TraceError, ValueError), match=read):
        _capture_entry(Conditional(), x, entry, verify)
    assert x._version == 0 and x._base is base and x.grad_fn is not None and not x.any()


@_LIVE_ENTRIES
def test_detach_does_not_disguise_parameter_inputs(entry: str, verify: bool) -> None:
    class ByType(nn.Module):
        def forward(self, x):
            return x + 1 if isinstance(x, nn.Parameter) else x + 2

    x = nn.Parameter(torch.zeros(1, 2), requires_grad=False)
    assert ByType()(x).eq(1).all()
    with pytest.raises((fx.proxy.TraceError, ValueError), match="FX capture changed"):
        _capture_entry(ByType(), x, entry, verify)
    assert not x.any() and x._version == 0


def test_detached_tensor_registration_is_preserved() -> None:
    from proofline.compiler.fx_rewrites import _detach_inputs

    param = nn.Parameter(torch.ones(2, dtype=torch.float64))
    p, q = _detach_inputs((param, param), cpu=True, fp32=True)
    assert type(p) is nn.Parameter and p is q and p is not param
    assert p.requires_grad and p.dtype == torch.float32 and param.dtype == torch.float64
    graph, _ = optimize_fx_module(nn.Identity(), param)
    assert graph(param) is param
    if hasattr(nn, "Buffer"):
        buf = nn.Buffer(param.detach(), persistent=False)
        (b,) = _detach_inputs((buf,), cpu=True, fp32=True)
        assert isinstance(b, nn.Buffer) and not b.persistent
        assert b is not buf and b.dtype == torch.float32 and buf.dtype == torch.float64


def test_nonleaf_attached_gradient_checked_even_without_retain_grad() -> None:
    import warnings

    x = torch.zeros(1, requires_grad=True) + 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph, _ = optimize_fx_module(nn.Identity(), x)
        assert graph(x) is x
        x.grad = torch.ones_like(x)
        with pytest.raises(fx.proxy.TraceError, match="grad"):
            optimize_fx_module(nn.Identity(), x)


def test_requires_grad_without_accumulated_gradient_is_supported() -> None:
    model = nn.Sequential(nn.Linear(2, 2))
    x = torch.ones(2, 2, requires_grad=True)
    graph, _ = optimize_fx_module(model, x)
    torch.testing.assert_close(graph(x), model(x))
    assert graph.get_submodule("0").weight.requires_grad and x.grad is None


@_LIVE_ENTRIES
def test_snapshot_rejects_python_attributes_on_parameters(entry: str, verify: bool) -> None:
    class Extra(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.weight.scale = 3.

        def forward(self, x):
            return x + getattr(self.weight, "scale", 0.)

    model = Extra()
    x = torch.zeros(2, 4)
    assert model(x).eq(3).all()
    with pytest.raises(fx.proxy.TraceError, match="attribute"):
        _capture_entry(model, x, entry, verify)
    assert model.weight.scale == 3. and not x.any()


@pytest.mark.parametrize("place", ["input", "base", "nested", "proxy", "registry"])
def test_fx_tensor_attribute_writes_are_not_pure(place: str) -> None:
    class Change(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(4))

        def forward(self, x):
            if place == "proxy":
                x.calls = 1
            elif place == "registry":
                self._buffers["buf"].calls = 1
            return x + self.buf

    model = Change()
    base = torch.zeros(4)
    x = base[:] if place == "base" else base
    if place in ("input", "base", "nested"):
        target = model.buf if place == "nested" else base
        target.calls = [0]
    with pytest.raises(fx.proxy.TraceError, match="attribute|assign"):
        optimize_fx_module(model, x, semantics="exact")
    assert getattr(base, "calls", None) == ([0] if place in ("input", "base") else None)
    assert getattr(model.buf, "calls", None) == ([0] if place == "nested" else None)


def test_standard_buffer_registration_metadata_is_not_custom_state() -> None:
    class Standard(nn.Module):
        def __init__(self):
            super().__init__()
            if hasattr(nn, "Buffer"):
                self.value = nn.Buffer(torch.ones(2), persistent=False)
            else:
                self.register_buffer("value", torch.ones(2), persistent=False)

        def forward(self, x):
            return x + self.value

    sample = torch.ones(2)
    graph, _ = optimize_fx_module(Standard(), sample)
    assert graph(sample).eq(2.).all()


class _SnapshotConfig(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.register_buffer("amount", torch.tensor([3.]))
        self.config = {"scale": [3.]}
        self.tied = self.config["scale"]

    def __deepcopy__(self, memo):
        other = type(self)(self.kind)
        if self.kind == "weight":
            other.amount.zero_()
        elif self.kind == "flag":
            other.amount.requires_grad_()
        elif self.kind == "config":
            other.tied[0] = 0.
        elif self.kind == "tie":
            other.tied = [3.]
        return other

    def forward(self, x):
        if self.kind == "tie":
            return x + int(self.tied is self.config["scale"])
        if self.kind == "config":
            return x + self.tied[0]
        return x + self.amount


@_LIVE_ENTRIES
@pytest.mark.parametrize("kind", ["weight", "flag", "config", "tie"])
def test_source_snapshot_cannot_reset_values_or_config(entry: str, verify: bool, kind: str) -> None:
    model = _SnapshotConfig(kind)
    x = torch.zeros(2)
    expected = model(x)
    with pytest.raises(fx.proxy.TraceError, match="snapshot"):
        _capture_entry(model, x, entry, verify)
    torch.testing.assert_close(model(x), expected)
    assert not model.amount.requires_grad and not x.any()


def test_source_snapshot_allows_faithful_copies_and_nan_payloads() -> None:
    x = torch.zeros(2)
    faithful = _SnapshotConfig("same")
    graph, _ = optimize_fx_module(faithful, x)
    torch.testing.assert_close(graph(x), faithful(x))
    parent = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        parent.weight.copy_(torch.tensor([[float("nan"), -0.]]))
    graph, _ = optimize_fx_module(parent, x)
    assert torch.equal(parent.weight.view(torch.uint8), graph.weight.view(torch.uint8))


class _AliasPair(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "overlap":
            # Independent Storage objects whose byte ranges intersect.
            raw = bytearray(20)
            a = torch.frombuffer(raw, dtype=torch.float32, count=4)
            b = torch.frombuffer(raw, dtype=torch.float32, count=4, offset=4)
        else:
            a = torch.zeros(4)
            b = a.clone() if kind == "merge" else a[:]
        self.register_buffer("a", a)
        self.register_buffer("b", b)

    def forward(self, x):
        self.a.add_(1.)
        return x + self.b[0]


class _BrokenCopy(_AliasPair):
    def __deepcopy__(self, memo):
        obj = type(self)(self.kind)
        obj.b = obj.a[:] if self.kind == "merge" else obj.b.clone()
        return obj


@pytest.mark.parametrize("kind", ["split", "merge", "overlap"])
@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_module_snapshot_validates_storage_topology(kind: str, semantics: str) -> None:
    typ = _AliasPair if kind == "overlap" else _BrokenCopy
    model = typ(kind)
    eager = typ(kind)
    x = torch.zeros(1)
    assert [eager(x).item() for _ in range(3)] == ([0, 0, 0] if kind == "merge" else [1, 2, 3])
    with pytest.raises(fx.proxy.TraceError, match="alias|overlap"):
        optimize_fx_module(model, x, semantics=semantics)
    assert not model.a.any() and not model.b.any()


@pytest.mark.parametrize("entry", ["exact", "algebraic", "discovery", "forge"])
@pytest.mark.parametrize("binding", ["same", "view", "wrapper"])
def test_live_inputs_cannot_alias_private_module_state(entry: str, binding: str) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import discover_fx_rewrites

    model = _AliasPair("tied")
    x = {"same": model.a, "view": model.a[:], "wrapper": torch.from_numpy(model.a.numpy())}[binding]
    with pytest.raises(fx.proxy.TraceError, match="alias|overlap"):
        if entry == "discovery":
            discover_fx_rewrites(model, x, "h100", verify_numeric=False)
        elif entry == "forge":
            lower_fx_module_to_triton(model, x, "h100", verify_cpu=False)
        else:
            optimize_fx_module(model, x, semantics=entry)
    assert not model.a.any() and not x.any()
    graph, _ = optimize_fx_module(model, x.clone())
    assert graph(x.clone()).tolist() == [1.] * 4


@pytest.mark.parametrize("verify", [False, True])
def test_fp32_probe_cannot_split_aliased_module_state(verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import discover_fx_rewrites

    model = _AliasPair("tied")
    model.a = torch.zeros(4, dtype=torch.float64)
    model.b = model.a[:]
    x = torch.zeros(4, 8)
    with pytest.raises(fx.proxy.TraceError, match="alias"):
        discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    if verify:
        with pytest.raises(fx.proxy.TraceError, match="alias"):
            lower_fx_module_to_triton(model, x, "h100", dtype="fp32", verify_cpu=True)
    else:
        # Without an FP32 witness the CPU binding needs no conversion.
        report = lower_fx_module_to_triton(model, x, "h100", dtype="fp32", verify_cpu=False)
        assert report["cpu_semantic_parity"]["verified"] is None
    graph, _ = optimize_fx_module(model, x)
    assert [graph(x)[0, 0].item() for _ in range(3)] == [1, 2, 3]
    assert not model.a.any() and model.a.data_ptr() == model.b.data_ptr()


class _Conjugate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("a", torch.tensor([1 + 3j]))
        self.register_buffer("b", self.a.conj())

    def forward(self, x):
        self.a.add_(1 + 1j)
        return x + self.b.imag


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_conjugate_buffer_is_a_live_view_after_capture_and_reload(semantics: str) -> None:
    x = torch.zeros(1)
    model = _Conjugate()
    g, _ = optimize_fx_module(model, x, semantics=semantics)
    again, _ = optimize_fx_module(g, x, semantics=semantics)
    saved = BytesIO()
    torch.save(g, saved)
    saved.seek(0)
    for graph in (g, again, torch.load(saved, weights_only=False)):
        assert graph.a.untyped_storage() is graph.b.untyped_storage()
        assert graph.a.untyped_storage() is not model.a.untyped_storage()
        assert graph.b.is_conj() and not graph.a.is_conj()
        assert [graph(x).item() for _ in range(3)] == [-4., -5., -6.]
        assert graph.a.item() == 4 + 6j and graph.b.item() == 4 - 6j
    assert model.a.item() == 1 + 3j and model.b.item() == 1 - 3j


@pytest.mark.parametrize("verify", [False, True])
def test_discovery_keeps_conjugate_aliases_on_the_effectful_fallback(verify: bool) -> None:
    from proofline.discovery.fx import discover_fx_rewrites

    model = _Conjugate()
    x = torch.zeros(1)
    kept, report = discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    assert not report["promoted"]
    assert [kept(x).item() for _ in range(3)] == [-4., -5., -6.]
    assert kept.b.is_conj() and kept.b.untyped_storage() is kept.a.untyped_storage()
    assert model.a.item() == 1 + 3j


@pytest.mark.parametrize("parameter", [True, False])
@pytest.mark.parametrize("kind", ["conj", "negative", "both", "imag"])
def test_lazy_view_snapshot_preserves_layout_and_updates(parameter: bool, kind: str) -> None:
    class Views(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("base", torch.tensor([1 + 3j, 2 + 4j, 3 + 5j, 4 + 6j]))
            view = self.base[1::2]
            if kind != "negative":
                view = view.conj()
            if kind == "imag":
                view = view.imag
            if kind in ("negative", "both"):
                view = torch._neg_view(view)
            if parameter:
                self.view = nn.Parameter(view, requires_grad=False)
            else:
                self.register_buffer("view", view)

        def forward(self, x):
            self.base.add_(1 + 1j)
            return self.view + x

    x = torch.zeros(2)
    original, control = Views(), Views()
    graph, _ = optimize_fx_module(original, x)
    assert graph.base.untyped_storage() is graph.view.untyped_storage()
    assert graph.view.stride() == original.view.stride()
    assert graph.view.storage_offset() == original.view.storage_offset()
    assert graph.view.is_neg() == original.view.is_neg()
    assert graph.view.is_conj() == original.view.is_conj()
    assert isinstance(graph.view, nn.Parameter) is parameter
    for _ in range(3):
        torch.testing.assert_close(graph(x), control(x), atol=0., rtol=0.)
    assert original.base[1].item() == 2 + 4j


@pytest.mark.parametrize("as_buffer", [False, True])
def test_evaluation_snapshot_preserves_tied_views(as_buffer: bool) -> None:
    class Alias(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.tensor([[3., 4.], [0., 0.]]))
            view = self.table.detach()[:, 1]
            if as_buffer:
                self.register_buffer("alias", view)
            else:
                self.alias = nn.Parameter(view, requires_grad=False)

        def forward(self, index):
            nn.functional.embedding(index, self.table, max_norm=1.)
            return self.alias.sum()

    original = Alias()
    index = torch.tensor([0])
    graph, _ = optimize_fx_module(original, index)
    assert graph.alias.stride() == (2,) and graph.alias.storage_offset() == 1
    assert graph(index).item() == pytest.approx(.8)
    assert original.alias[0].item() == 4.


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_buffer_shape_branch_keeps_per_call_updates(semantics: str) -> None:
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
    graph, _ = optimize_fx_module(model, x, semantics=semantics)
    assert model.count.item() == 0
    expected = [model(x).item() for _ in range(2)]
    assert expected == [1, 2]
    assert [graph(x).item() for _ in range(2)] == expected
    assert graph.count.item() == model.count.item() == 2

    # FX reconstructs a saved graph by tracing its generated forward again.
    saved = BytesIO()
    torch.save(graph, saved)
    saved.seek(0)
    restored = torch.load(saved, weights_only=False)
    assert restored.count.item() == 2
    assert [restored(x).item() for _ in range(2)] == [3, 4]


class _StoredPop(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = [3, 2, 1]
        self.take = self.history.pop

    def forward(self, x):
        return x + self.take()


@pytest.mark.parametrize(("entry", "verify"), [
    ("exact", True), ("algebraic", True), ("recurrence", True),
    ("discovery", True), ("discovery", False), ("forge", True), ("forge", False),
])
def test_stored_builtin_cannot_consume_the_callers_state(entry: str, verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    model = _StoredPop()
    x = torch.zeros(4, 8)
    with pytest.raises(fx.proxy.TraceError, match="snapshot"):
        if entry == "discovery":
            discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
        elif entry == "recurrence":
            detect_recurrence_semiring_in_module(model, x, "h100")
        elif entry == "forge":
            lower_fx_module_to_triton(model, x, "h100", verify_cpu=verify)
        else:
            optimize_fx_module(model, x, semantics=entry)
    assert model.take.__self__ is model.history and model.history == [3, 2, 1]
    assert [model(x)[0, 0].item() for _ in range(3)] == [1, 2, 3]
    assert not x.any()


@pytest.mark.parametrize("wrapper", [
    "nested", "partial", "factory", "closure", "default", "tensor", "method", "attr",
])
def test_callable_captures_are_part_of_the_snapshot(wrapper: str) -> None:
    from collections import defaultdict
    from functools import partial

    values = deque([1, 2, 3])
    tensor = torch.zeros(1)

    class Hidden(nn.Module):
        def __init__(self):
            super().__init__()
            if wrapper == "method":
                from types import MethodType

                self.take = MethodType(lambda owner: values.popleft(), self)
            elif wrapper == "attr":
                def read():
                    return 1

                read.pop = values.popleft
                self.take = read
            elif wrapper == "partial":
                self.take = partial(values.popleft)
            elif wrapper == "factory":
                self.table = defaultdict(values.popleft)
            elif wrapper == "closure":
                self.take = lambda: values.popleft()
            elif wrapper == "default":
                self.take = lambda get=values.popleft: get()
            elif wrapper == "tensor":
                self.take = tensor.zero_
            else:
                self.ops = ({"take": values.popleft},)

        def forward(self, x):
            if wrapper == "attr":
                return x + self.take.pop()
            if wrapper == "nested":
                return x + self.ops[0]["take"]()
            if wrapper == "factory":
                return x + self.table["n"]
            return x + self.take()

    with pytest.raises(fx.proxy.TraceError, match="snapshot"):
        optimize_fx_module(Hidden(), torch.zeros(1))
    assert list(values) == [1, 2, 3] and tensor._version == 0


def test_unbound_builtin_and_pure_partial_remain_traceable() -> None:
    from functools import partial

    class Pure(nn.Module):
        def __init__(self):
            super().__init__()
            self.operation = partial(torch.add, alpha=2)
            self.activation = torch.relu
            self.size = len

        def forward(self, x):
            return self.activation(self.operation(x, self.size((0, 1))))

    x = torch.tensor([-7., 2.])
    graph, _ = optimize_fx_module(Pure(), x)
    torch.testing.assert_close(graph(x), Pure()(x))


class _DictCounter(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = {"count": 0}

    def forward(self, x):
        y = x + self.state["count"]
        self.state["count"] += 1
        return y


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_fx_rejects_mutations_inside_module_state(semantics: str) -> None:
    eager = _DictCounter()
    x = torch.zeros(1)
    assert [eager(x).item() for _ in range(3)] == [0, 1, 2]
    model = _DictCounter()
    state = model.state
    with pytest.raises(fx.proxy.TraceError, match="FX capture.*state"):
        optimize_fx_module(model, x, semantics=semantics)
    assert model.state is state and state == {"count": 0}


@pytest.mark.parametrize("verify", [True, False])
def test_container_capture_guard_precedes_numeric_witnesses(verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    x = torch.zeros(4, 8)
    model = _DictCounter()
    with pytest.raises(fx.proxy.TraceError, match="state"):
        discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    with pytest.raises(fx.proxy.TraceError, match="state"):
        detect_recurrence_semiring_in_module(model, x, "h100")
    with pytest.raises(ValueError, match="state"):
        lower_fx_module_to_triton(model, x, "h100", verify_cpu=verify)
    assert model.state == {"count": 0} and not x.any()


@pytest.mark.parametrize("kind", ["list", "set", "deque", "box", "slot", "tensor", "new", "reorder"])
def test_nested_module_state_is_not_trace_time_scratch(kind: str) -> None:
    class Slot:
        __slots__ = ("n",)

        def __init__(self):
            self.n = 0

    class Child(nn.Module):
        def __init__(self):
            super().__init__()
            self.state = {"a": [0], "b": set(), "c": deque([0]), "d": SimpleNamespace(n=0),
                          "e": Slot(), "f": torch.zeros(1)}
            self.alias = ([self.state],)
            self.alias[0].append(self.alias)

        def forward(self, x):
            d = self.alias[0][1][0][0]
            if kind == "list":
                d["a"][0] += 1
            elif kind == "set":
                d["b"].add(1)
            elif kind == "deque":
                d["c"].append(1)
            elif kind == "box":
                d["d"].n += 1
            elif kind == "slot":
                d["e"].n += 1
            elif kind == "tensor":
                d["f"].add_(1)
            elif kind == "new":
                d["g"] = x
            elif kind == "reorder":
                d["a"] = d.pop("a")
            return x

    child = Child()
    with pytest.raises(fx.proxy.TraceError, match="FX capture"):
        optimize_fx_module(nn.Sequential(child), torch.zeros(1))
    d = child.state
    assert list(d) == list("abcdef") and d["a"] == [0] and not d["b"] and list(d["c"]) == [0]
    assert d["d"].n == d["e"].n == d["f"].item() == 0


@pytest.mark.parametrize("shared", ["list", "object", "tensor"])
def test_module_snapshot_declines_nested_source_aliases(shared: str) -> None:
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.state = {"list": [0], "object": SimpleNamespace(n=0), "tensor": torch.zeros(1)}

        def __deepcopy__(self, memo):
            other = type(self)()
            value = self.state[shared]
            other.state[shared] = value.detach() if shared == "tensor" else value
            return other

        def forward(self, x):
            self.state["list"][0] += 1
            self.state["object"].n += 1
            self.state["tensor"].add_(1)
            return x

    model = Shared()
    with pytest.raises(fx.proxy.TraceError, match="snapshot"):
        optimize_fx_module(model, torch.zeros(1))
    assert model.state["list"] == [0] and model.state["object"].n == model.state["tensor"].item() == 0


@pytest.mark.parametrize("kind", ["iterator", "count", "python", "array", "numpy"])
def test_uninspectable_module_state_must_not_be_constant_folded(kind: str) -> None:
    import itertools

    import numpy as np

    class Hidden(nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = [{
                "iterator": iter([0, 1, 2]),
                "count": itertools.count(),
                "python": random.Random(27),
                "array": np.array([0]),
                "numpy": np.random.default_rng(39),
            }[kind]]

        def forward(self, x):
            source = self.cache[0]
            if kind in ("iterator", "count"):
                return x + next(source)
            if kind == "array":
                source[0] += 1
                return x + int(source[0])
            return x + float(source.random())

    x = torch.zeros(1)
    original = Hidden()
    control = Hidden()
    with pytest.raises(fx.proxy.TraceError, match="opaque.*cache"):
        optimize_fx_module(original, x)
    for _ in range(3):
        torch.testing.assert_close(original(x), control(x), rtol=0, atol=0)


def test_read_only_nested_config_is_safe_without_invoking_object_equality() -> None:
    class Options:
        def __eq__(self, other):
            raise AssertionError("do not compare arbitrary user state")

        @property
        def hidden(self):
            raise AssertionError("do not invoke properties")

    class Read(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = ([2, Options()],)
            self.config[0].append(self.config)
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            self.count.add_(self.config[0][2][0][0])
            return x + self.count

    graph, _ = optimize_fx_module(Read(), torch.zeros(1))
    assert [graph(torch.zeros(1)).item() for _ in range(3)] == [2, 4, 6]


class _Rebind(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(1))

    def forward(self, x):
        y = x + self.count
        self.count = torch.ones(1)
        return y


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_fx_rejects_buffer_rebinding_after_a_read(semantics: str) -> None:
    x = torch.zeros(1)
    eager = _Rebind()
    assert [eager(x).item() for _ in range(2)] == [0, 1]
    module = _Rebind()
    original = module.count
    with pytest.raises(fx.proxy.TraceError, match="count"):
        optimize_fx_module(module, x, semantics=semantics)
    assert module.count is original and not original.item()


@pytest.mark.parametrize("verify", [True, False])
def test_fx_public_entry_points_do_not_lower_a_rebound_buffer(verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import discover_fx_rewrites

    module = _Rebind()
    x = torch.zeros(4, 8)
    with pytest.raises(fx.proxy.TraceError, match="count"):
        discover_fx_rewrites(module, x, "h100", verify_numeric=verify)
    with pytest.raises(ValueError, match="count"):
        lower_fx_module_to_triton(module, x, "h100", dtype="fp32", verify_cpu=verify)
    assert not module.count.item() and not x.any()


@pytest.mark.parametrize(
    "change",
    ["same_value", "remove", "register", "temporary", "parameter", "child", "counter", "mode"],
)
def test_fx_rejects_trace_time_changes_to_nested_bindings(change: str) -> None:
    class Child(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(1), persistent=False)
            self.register_buffer("reserved", None)
            self.weight = nn.Parameter(torch.ones(1))
            self.op = nn.Identity()
            self.calls = 0

        def forward(self, x):
            y = self.op(x + self.buf) * self.weight + self.calls
            if change == "same_value":
                self.buf = torch.zeros(1)
            elif change == "remove":
                del self.buf
            elif change == "register":
                self.register_buffer("reserved", torch.ones(1))
            elif change == "temporary":
                old = self._buffers["buf"]
                self.buf = torch.ones(1)
                y = y + self.buf
                self.buf = old
            elif change == "parameter":
                self.weight = nn.Parameter(torch.zeros(1))
            elif change == "child":
                self.op = nn.Sigmoid()
            elif change == "counter":
                self.calls += 1
            elif change == "mode":
                self.train()
            return y

    child = Child()
    model = nn.Sequential(child)
    buf, weight, op = child.buf, child.weight, child.op
    with pytest.raises(fx.proxy.TraceError, match="FX capture"):
        optimize_fx_module(model, torch.zeros(1))
    assert child.buf is buf and child.weight is weight and child.op is op
    assert child.reserved is None and child.calls == 0 and list(child.state_dict()) == ["weight"]


@pytest.mark.parametrize(
    "kind",
    ["iteration", "detached", "direct", "replace_data", "proxy_data", "proxy_parameter", "raw_read", "literal"],
)
def test_fx_rejects_untraced_tensor_state_access(kind: str) -> None:
    class Bypass(_Rebind):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(1))
            self.literal = torch.zeros(1)

        def forward(self, x):
            y = x + self.count + self.bias
            if kind == "iteration":
                next(self.buffers()).add_(1)
            elif kind == "detached":
                self._buffers["count"].data.fill_(1)
            elif kind == "direct":
                torch.add(self._buffers["count"], 1, out=self._buffers["count"])
            elif kind == "replace_data":
                self._buffers["count"].data = torch.ones(1)
            elif kind == "proxy_data":
                self.count.data = torch.ones(1)
            elif kind == "proxy_parameter":
                self.bias.data = torch.ones(1)
            elif kind == "raw_read":
                y = y + next(self.buffers()).clone()
                self.count.add_(1)
            elif kind == "literal":
                self.literal.add_(1)
                y = y + self.literal
            return y

    model = Bypass()
    x = torch.zeros(1)
    with pytest.raises(fx.proxy.TraceError, match="FX capture"):
        optimize_fx_module(model, x, semantics="exact")
    assert not any(t.item() for t in (model.count, model.bias, model.literal, x))


@pytest.mark.parametrize("alias", ["root", "child", "storage"])
def test_state_copy_must_not_retain_the_source(alias: str) -> None:
    class Shared(_Rebind):
        def __deepcopy__(self, memo):
            if alias != "storage":
                return self
            clone = type(self)()
            clone.count = self.count.detach()
            return clone

        def forward(self, x):
            self.count.add_(1)
            return x + self.count

    owner = Shared()
    model = nn.Sequential(owner) if alias == "child" else owner
    original = owner.count
    with pytest.raises(fx.proxy.TraceError, match="snapshot"):
        optimize_fx_module(model, torch.zeros(1))
    assert owner.training and owner.count is original and not original.item()


@pytest.mark.parametrize("kind", ["pre", "post", "instance", "call", "leaf_hook"])
def test_live_fx_capture_does_not_drop_or_probe_custom_calls(kind: str) -> None:
    class Custom(nn.Module):
        def forward(self, x):
            return x

        def __call__(self, x):
            return super().__call__(x) + 1

    calls = []

    def hook(module, args, output=None):
        calls.append(module)
        return args[0] + 1

    module = nn.Identity()
    if kind == "call":
        module = Custom()
    elif kind == "instance":
        module.forward = lambda x: x + 1
    elif kind == "pre":
        module.register_forward_pre_hook(hook)
    else:
        module.register_forward_hook(hook)
        if kind == "leaf_hook":
            module = nn.Sequential(module)
    x = torch.zeros(1)
    assert module(x).item() == 1
    calls.clear()
    with pytest.raises(fx.proxy.TraceError, match="call"):
        optimize_fx_module(module, x)
    assert not calls


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
@pytest.mark.parametrize("factory", ["zeros", "ones", "full", "tensor", "arange"])
def test_fresh_tensor_factories_are_not_persistent_state(semantics: str, factory: str) -> None:
    class Work(nn.Module):
        def forward(self, x):
            if factory == "tensor":
                tmp = torch.tensor([0.0])
            elif factory == "arange":
                tmp = torch.arange(1, dtype=torch.float32)
            elif factory == "full":
                tmp = torch.full((1,), 0.0)
            elif factory == "ones":
                tmp = torch.ones(1)
            else:
                tmp = torch.zeros(1)
            tmp.add_(x)
            return tmp

    model = Work()
    x = torch.ones(1)
    graph, _ = optimize_fx_module(model, x, semantics=semantics)
    first = graph(x)
    second = graph(x)
    assert first.data_ptr() != second.data_ptr()
    assert first.item() == second.item() == model(x).item()
    first.fill_(17)
    assert graph(x).item() == model(x).item()


def test_fx_rejects_implicit_tensor_attributes_not_owned_by_the_model() -> None:
    external = torch.zeros(1)

    class ClosedOver(nn.Module):
        def forward(self, x):
            return external.add_(x)

    with pytest.raises(fx.proxy.TraceError, match="unbound tensor"):
        optimize_fx_module(ClosedOver(), torch.ones(1))
    assert not external.item()


def test_read_only_bindings_allow_literal_tensors_and_runtime_writes() -> None:
    class Accumulate(_Rebind):
        def forward(self, x):
            y = x + self.count
            self.count.copy_(torch.ones(1))
            return y

    model = Accumulate()
    x = torch.zeros(1)
    graph, _ = optimize_fx_module(model, x)
    assert [graph(x).item() for _ in range(2)] == [0, 1]
    assert graph.count.item() == 1 and not model.count.item()
    # Capture guards must not lock the user model or the returned module.
    graph.count = torch.full((1,), 2.)
    model.count = torch.full((1,), 3.)
    assert graph(x).item() == 2 and model(x).item() == 3


def test_buffer_shape_specialization_keeps_alias_writes_and_legal_reuse() -> None:
    class Shaped(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.zeros(2, 2))
            self.register_buffer("column", self.table[:, 1])

        def forward(self, x):
            if self.table.size(1) == 2 and self.column.ndim == 1:
                self.column.add_(1)
            return x + self.table

    x = torch.zeros(2, 2)
    model = Shaped()
    graph, _ = optimize_fx_module(model, x)
    assert not graph.table.any() and not model.table.any()
    for _ in range(2):
        torch.testing.assert_close(graph(x), model(x))
    assert graph.column.tolist() == [2, 2]

    class ReadOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def forward(self, x):
            if self.scale.numel() == 1:
                return (x.sin() + x.sin()) * self.scale
            return x

    graph, stats = optimize_fx_module(ReadOnly(), x, semantics="exact")
    assert stats["cse_eliminated"] == 1
    graph.scale.fill_(2)
    torch.testing.assert_close(graph(x + 1), 4 * torch.sin(x + 1))


def test_buffer_shape_specialization_rejects_self_resizing_state() -> None:
    class Shrink(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(2))

        def forward(self, x):
            if self.count.shape[0] == 2:
                self.count.resize_(1)
                self.count.add_(1)
            return x + self.count

    model = Shrink()
    with pytest.raises(fx.proxy.TraceError, match="shape"):
        optimize_fx_module(model, torch.zeros(1))
    assert model.count.shape == (2,) and not model.count.any()


@pytest.mark.parametrize("query", ["registry", "size", "len", "stride", "numel", "version", "proxy_version"])
def test_raw_tensor_metadata_cannot_bypass_fx_state_tracking(query: str) -> None:
    class Raw(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cell", torch.zeros(2, 3))
            self.alias = [self.cell]

        def forward(self, x):
            t = self.alias[0]
            if query == "registry":
                value = self._buffers["cell"].shape[0]
            elif query == "size":
                value = next(self.buffers()).size(0)
            elif query == "len":
                value = len(t)
            elif query == "stride":
                value = t.stride(0)
            elif query == "numel":
                value = torch.numel(input=t)
            elif query == "version":
                value = t._version
            else:
                value = self.cell._version
            if query == "numel":
                self.cell.resize_(1)
            else:
                self.cell.zero_().transpose_(0, 1)
            return x + value

    x = torch.zeros(1)
    eager = Raw()
    assert len({eager(x).item() for _ in range(3)}) > 1
    model = Raw()
    with pytest.raises(fx.proxy.TraceError, match="FX capture"):
        optimize_fx_module(model, x)
    assert model.cell is model.alias[0] and model.cell.shape == (2, 3) and model.cell._version == 0


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
@pytest.mark.parametrize("attr", ["shape", "ndim"])
def test_deferred_tensor_metadata_is_read_before_alias_write(semantics: str, attr: str) -> None:
    class Observe(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cell", torch.zeros(2, 3))

        def forward(self, x):
            t = self.cell.zero_()
            if attr == "shape":
                before = t.shape
                self.cell.transpose_(0, 1)
                return x + before[0]
            before = t.ndim
            t.unsqueeze_(0)
            return x + before

    x = torch.zeros(1)
    first, _ = optimize_fx_module(Observe(), x, semantics=semantics)
    saved = BytesIO()
    torch.save(first, saved)
    saved.seek(0)
    for gm in (first, torch.load(saved, weights_only=False)):
        eager = Observe()
        for _ in range(3):
            torch.testing.assert_close(gm(x), eager(x))
            torch.testing.assert_close(gm.cell, eager.cell, check_stride=True)


def test_concrete_tensor_operand_of_symbolic_add_is_not_a_metadata_read() -> None:
    class Add(nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.ones(1)

        def forward(self, x):
            return torch.add(self.offset, x)

    x = torch.zeros(1)
    graph, _ = optimize_fx_module(Add(), x)
    assert graph(x).item() == 1
    graph.offset.add_(1)
    assert graph(x).item() == 2


class _ShapeChain(nn.Module):
    def __init__(self, how: str):
        super().__init__()
        self.register_buffer("count", torch.zeros(2, 3))
        self.how = how
        self.alias = nn.Identity()

    def forward(self, x):
        y = x + self.count.shape[0]
        if self.how == "chain":
            self.count.zero_().transpose_(0, 1)
        elif self.how == "aten":
            t = torch.ops.aten.zero_.default(self.count)
            torch.ops.aten.transpose_.default(self=t, dim0=0, dim1=1)
        elif self.how == "convert":
            torch.as_tensor(self.count.zero_()).transpose_(0, 1)
        elif self.how == "packet":
            torch.ops.aten.zero_(self.count).transpose_(0, 1)
        elif self.how == "contiguous":
            self.count.contiguous().zero_().t_()
        elif self.how == "identity":
            self.alias(self.count).transpose_(0, 1)
        elif self.how == "out":
            torch.zeros((3, 2), out=self.count.fill_(1))
        elif self.how == "clone":
            self.count.zero_().clone().transpose_(0, 1)
        elif self.how == "copy":
            self.count.zero_().clone().copy_(self.count).transpose_(0, 1)
        else:
            self.count.add_(1).mul_(2)
        return y


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
@pytest.mark.parametrize("how", ["chain", "aten", "packet", "contiguous", "identity", "convert", "out"])
def test_specialized_shape_rejects_metadata_writes_through_aliases(semantics: str, how: str) -> None:
    x = torch.zeros(1)
    eager = _ShapeChain(how)
    # contiguous() returns a separate tensor after the first transpose.
    expected = [2, 3, 3] if how in {"contiguous", "out"} else [2, 3, 2]
    assert [eager(x).item() for _ in range(3)] == expected
    model = _ShapeChain(how)
    with pytest.raises(fx.proxy.TraceError, match="shape.*count"):
        optimize_fx_module(model, x, semantics=semantics)
    assert model.count.shape == (2, 3) and not model.count.any()


@pytest.mark.parametrize("case", ["train_kw", "aten", "foreach", "empty", "empty_native"])
def test_specialized_shape_tracks_conditional_and_aggregate_aliases(case: str) -> None:
    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(0 if case.startswith("empty") else 2, 3))

        def forward(self, x):
            y = x + self.count.size(0)
            if case == "train_kw":
                t = torch.dropout(self.count, 0.4, train=False)
            elif case == "aten":
                t = torch.ops.aten.dropout.default(self.count, 0.4, False)
            elif case == "foreach":
                t = torch._foreach_zero_([self.count])[0]
            elif case == "empty_native":
                t = torch.ops.aten.native_dropout.default(self.count, 0.4, True)[0]
            else:
                t = nn.functional.dropout(self.count, p=0.4, training=True)
            t.transpose_(0, 1)
            return y

    x = torch.zeros(1)
    eager = Conditional()
    n = eager.count.size(0)
    assert [eager(x).item() for _ in range(3)] == [n, 3, n]
    with pytest.raises(fx.proxy.TraceError, match="shape.*count"):
        optimize_fx_module(Conditional(), x)


@pytest.mark.parametrize("aten", [True, False])
def test_specialized_shape_checks_each_output_destination(aten: bool) -> None:
    class Reduce(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("values", torch.empty(0))
            self.register_buffer("indices", torch.empty(0, dtype=torch.int64))

        def forward(self, x):
            y = x + self.values.numel()
            if aten:
                torch.ops.aten.max.dim_max(x, 1, max=self.values.zero_(), max_values=self.indices)
            else:
                torch.max(x, dim=1, out=(self.values.zero_(), self.indices))
            return y

    x = torch.zeros(2, 3)
    eager = Reduce()
    assert [eager(x)[0, 0].item() for _ in range(3)] == [0, 2, 2]
    with pytest.raises(fx.proxy.TraceError, match="shape.*values"):
        optimize_fx_module(Reduce(), x)


@pytest.mark.parametrize("how", ["clone", "copy", "values"])
def test_specialized_shape_allows_independent_metadata_and_value_writes(how: str) -> None:
    x = torch.zeros(1)
    eager = _ShapeChain(how)
    graph, _ = optimize_fx_module(_ShapeChain(how), x)
    for _ in range(3):
        torch.testing.assert_close(graph(x), eager(x))
        torch.testing.assert_close(graph.count, eager.count)


@pytest.mark.parametrize("verify", [True, False])
def test_shape_chain_guard_precedes_discovery_and_forge_verification(verify: bool) -> None:
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
    from proofline.discovery.fx import discover_fx_rewrites

    x = torch.zeros(4, 8)
    model = _ShapeChain("chain")
    with pytest.raises(fx.proxy.TraceError, match="shape.*count"):
        discover_fx_rewrites(model, x, "h100", verify_numeric=verify)
    with pytest.raises(ValueError, match="shape.*count"):
        lower_fx_module_to_triton(model, x, "h100", verify_cpu=verify)
    assert model.count.shape == (2, 3) and not model.count.any()


def test_data_dependent_buffer_branch_is_not_frozen_by_tracing() -> None:
    class Toggle(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("toggle", torch.zeros(1))

        def forward(self, x):
            if self.toggle.item() == 0:
                self.toggle.add_(1)
            else:
                self.toggle.zero_()
            return x + self.toggle

    model = Toggle()
    with pytest.raises(fx.proxy.TraceError):
        optimize_fx_module(model, torch.zeros(1))
    assert model.toggle.item() == 0


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_random_buffer_factory_is_live_across_calls_and_reload(semantics: str) -> None:
    class RandomUpdate(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            self.count.copy_(torch.rand(self.count.shape))
            return x + self.count

    def calls(module):
        result = []
        for _ in range(2):
            result.append((module(x).clone(), module.count.clone()))
        return result, torch.rand(1), torch.get_rng_state()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        state = torch.get_rng_state()
        model = RandomUpdate()
        x = torch.zeros(1)
        graph, _ = optimize_fx_module(model, x, semantics=semantics)
        assert torch.equal(torch.get_rng_state(), state)
        assert not model.count.item() and not graph.count.item()
        expected = calls(model)
        torch.set_rng_state(state)
        torch.testing.assert_close(calls(graph), expected, rtol=0, atol=0)
        saved = BytesIO()
        torch.save(graph, saved)
        saved.seek(0)
        torch.set_rng_state(state)
        loaded = torch.load(saved, weights_only=False)
        assert torch.equal(torch.get_rng_state(), state)
        torch.testing.assert_close(calls(loaded), expected, rtol=0, atol=0)


def test_constant_shape_draws_are_not_shared_eliminated_or_sampled_by_tracing() -> None:
    class Draws(nn.Module):
        def forward(self, x):
            torch.rand(3)  # unused but consumes RNG
            return x + torch.randn(2) - torch.randn(2) + torch.randint(0, 5, size=(2,))

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(321)
        model = Draws()
        x = torch.zeros(2)
        state = torch.get_rng_state()
        graph, _ = optimize_fx_module(model, x)
        assert torch.equal(torch.get_rng_state(), state)
        expected = model(x), model(x), torch.rand(1)
        torch.set_rng_state(state)
        torch.testing.assert_close((graph(x), graph(x), torch.rand(1)), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["reset", "python", "private", "untraced"])
def test_untraced_generator_use_fails_closed(kind: str) -> None:
    generator = torch.Generator().manual_seed(7)

    class Concrete(nn.Module):
        def forward(self, x):
            if kind == "reset":
                torch.random.default_generator.manual_seed(345)
                return x + torch.rand(1)
            if kind == "python":
                return x + random.random()
            if kind == "private":
                return x + torch.rand(1, generator=generator)
            return x + torch.empty(1).uniform_()

    state = torch.get_rng_state()
    private = generator.get_state()
    py_state = random.getstate()
    with pytest.raises(fx.proxy.TraceError, match="random"):
        optimize_fx_module(Concrete(), torch.zeros(1))
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(generator.get_state(), private)
    assert random.getstate() == py_state


def test_fx_probe_preserves_buffer_state_and_rng_across_two_calls() -> None:
    class Accumulator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("total", torch.zeros(4))

        def forward(self, x: Tensor) -> Tensor:
            self.total.add_(x.sum(0))
            return self.total + torch.rand_like(self.total)

    model: Accumulator = Accumulator()
    x: Tensor = torch.randn(5, 4)
    state: Tensor = torch.get_rng_state()
    optimized, _ = optimize_fx_module(model, x)
    assert torch.equal(state, torch.get_rng_state())
    expected: list[Tensor] = [model(x), model(x)]
    torch.set_rng_state(state)
    actual: list[Tensor] = [optimized(x), optimized(x)]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(optimized.total, model.total)


@pytest.mark.parametrize(
    ("samples", "budget", "winner", "aggregate"),
    [
        ([(1, 10.0), (256, 1.0)], 1, 256, 1.0),
        ([(128, 1.5), (256, 1.0)], 1, 256, 1.0),
        ([(128, 1.5), (256, 1.0), (128, 1.5)], 1, 128, 3.0),
        ([(256, 0.0), (128, 1.0)], 1, 128, 1.0),
        ([(256, 0.0)], 1, None, 0.0),
        ([(256, 1.0)], 0, None, 0.0),
    ],
)
def test_native_portfolio_spends_budget_on_weighted_gain(
    samples: list[tuple[int, float]], budget: int, winner: int | None, aggregate: float
) -> None:
    from examples.source_export import DynamicProjection
    from proofline import SourcePlan, plan_source

    model: DynamicProjection = DynamicProjection().eval()
    plan: SourcePlan = plan_source(
        model,
        (256, 16),
        gpu="h100",
        backend="python",
        semantics="algebraic",
        profile={
            "max_variants": budget,
            "shapes": [{"shape": [n, 16], "weight": weight} for n, weight in samples],
        },
    )
    decisions: list[dict[str, Any]] = [
        d for d in plan.explain()["decisions"] if d["kind"] == "matrix_chain"
    ]
    assert len(decisions) == len({n for n, _ in samples})
    selected: list[dict[str, Any]] = [d for d in decisions if d["status"] == "applied"]
    assert [d["shapes"][0][0] for d in selected] == ([] if winner is None else [winner])
    for d in decisions:
        rows: int = d["shapes"][0][0]
        if rows == winner:
            assert d["costs"]["profile_weight"] == aggregate
            assert d["costs"]["weighted_score_gain"] == aggregate * (
                d["costs"]["score_before"] - d["costs"]["score_after"]
            )
        elif rows == 1:
            assert "already minimizes" in d["reason"]
        elif d["costs"]["profile_weight"] == 0:
            assert d["reason"] == "zero profile weight"
        else:
            assert "budget" in d["reason"]
    executable: nn.Module = plan.compile()
    with torch.no_grad():
        for n in {n for n, _ in samples} | {3}:
            x: Tensor = -torch.ones(n, 16)
            torch.testing.assert_close(executable(x), model(x), atol=1e-4, rtol=1e-4)


def test_weighted_gain_uses_configured_write_cost() -> None:
    with use_config({"catalogs": {"rewrites": {"default": {"write_cost": 10.0}}}}):
        [(shape, decision)] = source_plans.matrix_chains(
            [None, (2, 8), (8, 2)],
            [(0, 1), (3, 2)],
            [((1, 2), 0.25)],
            max_variants=1,
            semantics="algebraic",
        )
    assert shape == (1, 2) and decision.apply
    assert decision.costs["score_before"] == 164
    assert decision.costs["score_after"] == 132
    assert decision.costs["weighted_score_gain"] == 8
