"""Exercise the exported worker itself, not an in-package approximation."""

import json
import random
import runpy

import pytest
import torch

from proofline.compiler.tuning.harness import emit_operator_bench_harness


@pytest.fixture
def bench(tmp_path):
    path = tmp_path / "worker.py"
    path.write_text(
        emit_operator_bench_harness({}, [], warmup=1, iters=3, l2_flush_mb=0)
    )
    assert "from proofline" not in path.read_text()
    return runpy.run_path(str(path))["benchmark_candidate"]


def test_inputs_and_output_views_do_not_cross_calls(bench):
    x = torch.tensor([1.0, 2.0])
    out = bench(lambda a: a, lambda a: a.zero_(), (x,))
    assert not out["parity_passed"] and out["max_abs_diff"] == 2.0
    assert x.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="tolerances"):
        bench(torch.sin, torch.sin, (x,), rtol=1e9)
    with pytest.raises(ValueError, match="timing"):
        bench(torch.sin, torch.sin, (x,), iters=1)
    # Numerically correct is insufficient if it writes through an alias.
    out = bench(lambda a: a + 1, lambda a: a.add_(1), (x,))
    assert not out["parity_passed"] and "mutation" in out["failure"]
    out = bench(lambda a: a, lambda a: a.add_(0), (x,))
    assert not out["parity_passed"] and x.tolist() == [1.0, 2.0]
    buf = torch.empty_like(x)
    out = bench(lambda a: buf.copy_(a), lambda a: buf.zero_(), (x,))
    assert not out["parity_passed"] and out["max_abs_diff"] == 2.0


@pytest.mark.parametrize("effect", ["sign", "outside"])
@pytest.mark.parametrize("operand", [True, False])
@pytest.mark.parametrize("reference", [True, False])
def test_worker_detects_raw_storage_writes(bench, effect, operand, reference):
    class Writes(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cell", torch.zeros(4)[1:3])

        def forward(self, x):
            y = x.sin()
            t = x if operand else self.cell
            # Neither .data write increments t._version. The values visible
            # through this view still compare equal under torch.equal.
            if effect == "sign":
                t.data.fill_(-0.)
            else:
                t.data.as_strided((1,), (1,), 0).fill_(3.)
            return y

    model, base = Writes(), torch.zeros(4)
    pair = (model.forward, torch.sin) if reference else (torch.sin, model)
    row = bench(*pair, (base[1:3],))
    assert not row["parity_passed"] and "mutation" in row["failure"]
    assert not row["parity_checks"] and row["measured_us"] is None and not row["speedup_valid"]
    for t in (base, model.cell.as_strided((4,), (1,), 0)):
        assert not t.any() and not t.signbit().any() and t._version == 0


@pytest.mark.parametrize("bad_call", [2, 3, 4, 6])
@pytest.mark.parametrize("raises", [False, True])
def test_checks_warmup_and_every_timed_call(bench, bad_call, raises):
    calls = 0

    def intermittent(x):
        nonlocal calls
        calls += 1
        if calls == bad_call:
            if raises:
                raise RuntimeError("candidate failed")
            return -x
        return x

    out = bench(lambda x: x, intermittent, (torch.ones(3),))
    assert not out["parity_passed"] and not out["speedup_valid"]
    assert out["measured_us"] is None and "failure" in out
    json.dumps(out, allow_nan=False)


def test_seeded_and_tail_checks_are_isolated_from_timed_case(bench):
    x = torch.ones(8)
    seeds = []

    def factory(seed):
        seeds.append(seed)
        return (torch.randn(8),)

    py_rng, torch_rng = random.getstate(), torch.get_rng_state()
    out = bench(torch.sin, torch.sin, (x,), cases=[(x[:5],)], input_factory=factory)
    assert out["parity_passed"] and out["parity_checks"] == 9 and seeds == [0, 1]
    assert out["measurement_device"] == "cpu" and out["measured_us"] > 0
    assert random.getstate() == py_rng and torch.equal(torch.get_rng_state(), torch_rng)
    tail = bench(
        torch.sin, lambda a: a.sin() if len(a) == 8 else a, (x,), cases=[(x[:5],)]
    )
    assert not tail["parity_passed"]
    constant = bench(torch.sin, lambda a: x.sin(), (x,), input_factory=factory)
    assert not constant["parity_passed"]


@pytest.mark.parametrize("source", ["python", "torch"])
@pytest.mark.parametrize("role", ["reference", "candidate"])
def test_pure_worker_rejects_hidden_rng_effects_on_timed_calls(bench, source, role):
    calls = 0

    def dirty(x):
        nonlocal calls
        calls += 1
        if calls == 5:  # after both seeds, warmup and one timed pair
            if source == "python":
                random.random()
            else:
                torch.rand(1)
        return x.sin()

    ref, cand = (dirty, torch.sin) if role == "reference" else (torch.sin, dirty)
    py_rng, torch_rng = random.getstate(), torch.get_rng_state()
    row = bench(ref, cand, (torch.ones(3),))
    assert not row["parity_passed"] and "RNG" in row["failure"]
    assert not row["speedup_valid"] and row["measured_us"] is None
    assert random.getstate() == py_rng and torch.equal(torch.get_rng_state(), torch_rng)


@pytest.mark.parametrize("sharing", ["root", "child", "storage"])
def test_worker_declines_a_module_copy_that_keeps_callers_state(bench, sharing):
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def __deepcopy__(self, memo):
            if sharing != "storage":
                return self
            clone = type(self)()
            clone.count = self.count.detach()
            return clone

        def forward(self, x):
            self.count.add_(1)
            return x

    original = Shared()
    candidate = torch.nn.Sequential(original) if sharing == "child" else original
    row = bench(lambda x: x, candidate, (torch.ones(1),))
    assert not original.count.item()
    assert not row["parity_passed"] and "snapshot" in row["failure"]
    assert row["measured_us"] is None and row["parity_checks"] == 0


@pytest.mark.parametrize("parameter", [True, False])
def test_worker_preserves_lazy_views_for_both_modules_and_inputs(bench, parameter):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("base", torch.tensor([0j, 1 + 3j, 0j, 2 + 4j]))
            view = torch._neg_view(self.base[1::2].conj())
            if parameter:
                self.view = torch.nn.Parameter(view, requires_grad=False)
            else:
                self.register_buffer("view", view)

        def forward(self, x):
            return check(self.base, self.view) + x

    def check(base, view):
        assert view.is_conj() and view.is_neg()
        assert view.untyped_storage() is base.untyped_storage()
        assert view.stride() == (2,) and view.storage_offset() == 1
        return view.imag

    model = Tied()
    x = torch.zeros(2)
    assert bench(lambda t: t + model.base[1::2].imag, model, (x,))["parity_passed"]
    assert bench(check, check, (model.base, model.view))["parity_passed"]
    # Materializing either operand would incorrectly make this candidate pass.
    row = bench(lambda a, b: b.imag, lambda a, b: b.imag + int(b.is_conj()), (model.base, model.view))
    assert not row["parity_passed"] and row["measured_us"] is None
    assert model.base.tolist() == [0j, 1 + 3j, 0j, 2 + 4j]


@pytest.mark.parametrize("conjugate", [True, False])
def test_worker_detects_lazy_view_flag_changes_at_zero(bench, conjugate):
    def mutate(x):
        x.data = x.conj() if conjugate else torch._neg_view(x)
        return x

    x = torch.zeros(3, dtype=torch.complex64)
    result = bench(lambda t: t, mutate, (x,))
    assert not result["parity_passed"] and "mutation" in result["failure"]
    assert result["measured_us"] is None and not x.is_neg() and not x.is_conj()


def test_worker_copies_parameter_views_without_breaking_aliases(bench):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(4.))
            self.register_buffer("first", self.weight.detach()[::2])

        def forward(self, x):
            assert self.weight.data_ptr() == self.first.data_ptr()
            return x.sin()

    def tied_args(x, y):
        assert x.data_ptr() == y.data_ptr() and y.stride() == (2,)
        return x.sin()

    ref = Tied()
    assert bench(ref, torch.sin, (torch.ones(4),))["parity_passed"]
    assert bench(tied_args, tied_args, (ref.weight, ref.first))["parity_passed"]


@pytest.mark.parametrize("bound", [True, False])
def test_worker_checks_bound_methods_and_direct_tensor_members(bench, bound):
    class Dirty(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if bound:
                self.register_buffer("count", torch.zeros(1))
            else:
                self.count = torch.zeros(1)

        def forward(self, x):
            self.count.add_(1)
            return x

    original = Dirty()
    row = bench(lambda x: x, original.forward if bound else original, (torch.ones(1),))
    assert not row["parity_passed"] and row["measured_us"] is None
    assert not original.count.item()


@pytest.mark.parametrize("kind", ["number", "child", "dict", "tensor", "alias"])
@pytest.mark.parametrize("reference", [True, False])
def test_worker_checks_nested_module_state_even_with_equal_outputs(bench, kind, reference):
    class Count(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {"calls": [0], "buf": [torch.zeros(1)]}
            self.n = 0
            self.child = torch.nn.Identity()

        def __deepcopy__(self, memo):
            private = type(self)()
            if kind == "alias":
                private.config["calls"] = self.config["calls"]
            return private

        def forward(self, x):
            if kind == "number":
                self.n += 1
            elif kind == "child":
                self.child = torch.nn.Identity()
            elif kind == "tensor":
                self.config["buf"][0].add_(0)
            else:
                self.config["calls"][0] += 1
            return x.sin()

    original = Count()
    ref, cand = (original.forward, torch.sin) if reference else (torch.sin, original)
    row = bench(ref, cand, (torch.ones(3),))
    assert not row["parity_passed"] and not row["speedup_valid"]
    assert row["measured_us"] is None and row["parity_checks"] == 0
    assert ("snapshot" if kind == "alias" else "mutation") in row["failure"]
    assert original.n == original.config["calls"][0] == original.config["buf"][0]._version == 0


@pytest.mark.parametrize("kind", ["cursor", "python", "torch"])
def test_worker_does_not_time_hidden_mutable_module_state(bench, kind):
    import itertools

    class Draw(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.state = {"cursor": itertools.count(), "python": random.Random(0),
                          "torch": torch.Generator().manual_seed(7)}[kind]

        def forward(self, x):
            if kind == "cursor":
                next(self.state)
            elif kind == "python":
                self.state.random()
            else:
                torch.rand(1, generator=self.state)
            return x.sin()

    row = bench(torch.sin, Draw(), (torch.zeros(3),))
    assert not row["parity_passed"] and row["measured_us"] is None
    assert row["parity_checks"] == 0 and "opaque" in row["failure"]


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("binding", ["direct", "bound", "partial", "receiver", "tensor"])
def test_worker_isolates_callable_receivers(bench, reference, binding):
    from functools import partial

    history = [3, 2, 1] * 3
    buf = torch.zeros(1)

    class Operator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.take = history.pop

        def forward(self, x):
            self.take()
            return x

    op = Operator()
    fn = {"direct": op, "bound": op.forward, "partial": partial(op),
          "receiver": buf.copy_, "tensor": partial(buf.copy_)}[binding]
    clean = torch.nn.Identity()
    pair = (fn, clean) if reference else (clean, fn)
    result = bench(*pair, (torch.ones(1),))
    assert history == [3, 2, 1] * 3 and buf.item() == 0 and buf._version == 0
    assert not result["parity_passed"] and not result["speedup_valid"]
    assert result["measured_us"] is None and result["parity_checks"] == 0
    assert "snapshot" in result["failure"]


def test_worker_allows_pure_partial(bench):
    from functools import partial

    result = bench(torch.sin, partial(torch.sin), (torch.ones(1),))
    assert result["parity_passed"] and result["measured_us"] > 0


def test_worker_allows_read_only_nested_module_state(bench):
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = ({"factor": [torch.tensor(2.)]},)

        def forward(self, x):
            return x * self.scale[0]["factor"][0]

    row = bench(lambda x: 2 * x, Scale(), (torch.ones(3),))
    assert row["parity_passed"] and row["measured_us"] > 0


@pytest.mark.parametrize("source", ["module", "operands", "reconstructed"])
def test_worker_rejects_snapshot_storage_topology_drift(bench, source):
    raw = bytearray(20)
    a = torch.frombuffer(raw, dtype=torch.float32, count=4)
    b = torch.frombuffer(raw, dtype=torch.float32, count=4, offset=4)

    class FalseCopy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.ones(4))
            self.register_buffer("b", self.a[:])

        def __deepcopy__(self, memo):
            other = type(self)()
            other.b = other.b.clone()
            return other

        def forward(self, x):
            return x + int(self.a.data_ptr() == self.b.data_ptr())

    class Borrow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("a", a)

        def __deepcopy__(self, memo):
            other = type(self)()
            other.a = b
            return other

        def forward(self, x):
            self.a.add_(1.)
            return x

    if source == "operands":
        row = bench(torch.add, torch.add, (a, b))
    else:
        row = bench(torch.nn.Identity(), FalseCopy() if source == "module" else Borrow(), (torch.ones(4),))
    assert not a.any() and not b.any()
    assert not row["parity_passed"] and row["measured_us"] is None
    assert "alias" in row["failure"] or "overlap" in row["failure"]


@pytest.mark.parametrize("binding", ["same", "view", "wrapper"])
@pytest.mark.parametrize("where", ["main", "cases", "factory"])
def test_worker_input_alias_cannot_disappear_across_snapshots(bench, binding, where):
    class Depends(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(4))

        def forward(self, x):
            return x + int(x.data_ptr() != self.buf.data_ptr())

    model = Depends()
    x = {"same": model.buf, "view": model.buf[:], "wrapper": torch.from_numpy(model.buf.numpy())}[binding]
    assert not model(x).any()
    extra = {"main": {}, "cases": {"cases": [(x,)]}, "factory": {"input_factory": lambda seed: (x,)}}
    row = bench(lambda t: t + 1., model.forward, (x if where == "main" else x.clone(),), **extra[where])
    assert not row["parity_passed"] and row["measured_us"] is None
    assert "alias" in row["failure"] or "overlap" in row["failure"]
    assert bench(lambda t: t + 1., model, (x.clone(),))["parity_passed"]
    assert not x.any()


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("kind", ["object", "class", "default", "method", "dunder"])
def test_worker_rejects_shared_class_payloads(bench, reference, kind):
    class State:
        calls = 0

    state = State()
    history = []

    class Counter(torch.nn.Module):
        def forward(self, x, count=state if kind == "default" else None):
            if kind == "method":
                self.note(1)
            elif kind == "dunder":
                self.__cache__.append(1)
            elif count is not None:
                count.calls += 1
            else:
                self.state.calls += 1
            return x + 1

    model = Counter()
    if kind == "object":
        Counter.state = state
    elif kind == "class":
        model.state = State
    elif kind == "method":
        Counter.note = history.append
    elif kind == "dunder":
        Counter.__cache__ = history
    pair = (model.forward, lambda x: x + 1)
    row = bench(*(pair if reference else pair[::-1]), (torch.zeros(2),))
    assert not row["parity_passed"] and "class" in row["failure"]
    assert row["measured_us"] is None and not row["parity_checks"]
    assert state.calls == State.calls == 0 and not history


@pytest.mark.parametrize("reference", [True, False])
def test_worker_refuses_shared_class_storage(bench, reference):
    class Counter(torch.nn.Module):
        counters = {"n": 0}

        def forward(self, x):
            self.counters["n"] += 1
            return x + 1

    model = Counter()
    pair = (model, lambda x: x + 1)
    row = bench(*(pair if reference else pair[::-1]), (torch.zeros(1),))
    assert not row["parity_passed"] and "class default" in row["failure"]
    assert not row["parity_checks"] and row["measured_us"] is None
    assert model.counters == {"n": 0}


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("binding", ["member", "key", "fresh", "class_default"])
def test_worker_refuses_shared_enum_state(bench, reference, binding):
    from enum import IntEnum

    class Mode(IntEnum):
        EVAL = 1

    class Counter(torch.nn.Module):
        def forward(self, x):
            mode = next(iter(self.mode)) if binding == "key" else self.mode
            mode.calls = getattr(mode, "calls", 0) + 1
            return x + 1

    model = Counter()
    if binding != "fresh":
        Mode.EVAL.calls = 0
    if binding == "class_default":
        Counter.mode = Mode.EVAL
    else:
        model.mode = {Mode.EVAL: 1} if binding == "key" else Mode.EVAL
    x = torch.zeros(1)
    pair = (model.forward, lambda x: x + 1) if reference else (lambda x: x + 1, model)
    row = bench(*pair, (x,))
    assert not row["parity_passed"] and not row["speedup_valid"]
    assert "Enum" in row["failure"] and row["measured_us"] is None
    assert row["parity_checks"] == 0 and getattr(Mode.EVAL, "calls", None) == (None if binding == "fresh" else 0)
    assert not x.any() and x._version == 0


@pytest.mark.parametrize("where", ["input", "buffer", "factory", "cases"])
@pytest.mark.parametrize("shared", [True, False])
def test_worker_rejects_lost_allocation_observations(bench, shared, where):
    class Conditional(torch.nn.Module):
        def forward(self, x):
            t = self.cell if where == "buffer" else x
            special = t.is_shared() if shared else not t.untyped_storage().resizable()
            return x + 1 if special else x + 2

    model = Conditional()
    t = torch.zeros(2).share_memory_() if shared else torch.frombuffer(bytearray(8), dtype=torch.float32)
    if where == "buffer":
        model.register_buffer("cell", t)
    x = t if where == "input" else t.clone()
    extra = {"cases": [(t,)]} if where == "cases" else {"input_factory": lambda seed: (t,)} if where == "factory" else {}
    assert model(t.clone() if where == "buffer" else t).eq(1).all()
    row = bench(lambda x: x + 2, model, (x,), **extra)
    assert not row["parity_passed"] and not row["speedup_valid"] and row["measured_us"] is None
    assert ("is_shared" if shared else "untyped_storage") in row["failure"]
    assert t.is_shared() == shared and not t.any() and not t._version
    assert bench(torch.sin, torch.sin, (t,))["parity_passed"]


@pytest.mark.parametrize("read", ["_version", "_base", "_is_view"])
@pytest.mark.parametrize("operand", [True, False])
def test_worker_checks_snapshot_metadata_reads_before_timing(bench, read, operand):
    class Conditional(torch.nn.Module):
        def forward(self, x):
            value = getattr(x if operand else self.cell, read)
            special = value() if read == "_is_view" else value == 0 if read == "_version" else value is not None
            return x + 1 if special else x + 2

    model = Conditional()
    base = torch.zeros(4)
    view = base[1:3]
    if not operand:
        model.register_buffer("cell", view)
    x = view if operand else torch.zeros(2)
    assert model(x).eq(1).all()
    row = bench(model, lambda x: x + 2, (x,))
    assert not row["parity_passed"] and read in row["failure"]
    assert row["measured_us"] is None and not row["parity_checks"]
    assert view._version == 0 and view._base is base and not base.any()


@pytest.mark.parametrize("place", ["input", "cases", "factory", "state", "output"])
@pytest.mark.parametrize("reference", [True, False])
def test_worker_refuses_inference_tensors(bench, place, reference):
    class Conditional(torch.nn.Module):
        def forward(self, x):
            if place == "output":
                with torch.inference_mode():
                    return x + 2
            t = self.cell if place == "state" else x
            return x + 1 if torch.is_inference(t) else x + 2

    with torch.inference_mode():
        t = torch.zeros(1, 2)
    model = Conditional()
    if place == "state":
        model.register_buffer("cell", t)
    plain = torch.zeros_like(t)
    pair = (model, lambda x: x + 2)
    options = {"cases": [(t,)]} if place == "cases" else {}
    if place == "factory":
        options = {"input_factory": lambda seed: (t,)}
    row = bench(*(pair if reference else pair[::-1]), (t if place == "input" else plain,), **options)
    assert not row["parity_passed"] and not row["speedup_valid"]
    assert "inference tensor" in row["failure"] and row["measured_us"] is None
    assert row["parity_checks"] == {"cases": 2, "factory": 1}.get(place, 0)
    assert torch.is_inference(t) and not t.any() and plain._version == 0
    assert bench(torch.sin, torch.sin, (plain,))["parity_passed"]


@pytest.mark.parametrize("place", ["input", "module", "output"])
@pytest.mark.parametrize("reason,make", [
    ("functional", torch._to_functional_tensor),
    *([("copy-on-write", torch._lazy_clone)] if hasattr(torch, "_lazy_clone") and hasattr(torch._C, "_is_cow_tensor") else []),
])
def test_worker_refuses_unmaterialized_backing(bench, place, reason, make):
    class Op(torch.nn.Module):
        def forward(self, x):
            return make(x) if place == "output" else x.clone()

    base = torch.zeros(1, 2)
    t = make(base)
    model = Op()
    if place == "module":
        model.register_buffer("cell", t)
    row = bench(torch.clone, model, (t if place == "input" else torch.zeros_like(base),))
    assert not row["parity_passed"] and not row["parity_checks"] and reason in row["failure"]
    assert row["measured_us"] is None and not base.any() and not t._version
    if reason == "copy-on-write":
        assert torch._C._is_cow_tensor(t) and torch._C._is_cow_tensor(base)
    else:
        assert torch._is_functional_tensor(t)


@pytest.mark.parametrize("where", ["input", "buffer", "cases", "factory", "result", "write", "checkpoint"])
@pytest.mark.parametrize("reference", [True, False])
def test_worker_refuses_storage_payload(bench, where, reference):
    class Conditional(torch.nn.Module):
        def forward(self, x):
            if where == "write":
                x.untyped_storage().marker = 1
            if where == "result":
                result = x.clone()
                result.untyped_storage().marker = 1
                return result
            value = self.cell if where == "buffer" else x
            hit = getattr(value.untyped_storage(), attr, None) is not None
            return x + int(hit and where != "write")

    attr = "_checkpoint_offset" if where == "checkpoint" else "marker"
    model = Conditional()
    x = torch.zeros(4)
    s = x.untyped_storage()
    payload = 123 if where == "checkpoint" else []
    if where not in ("result", "write"):
        setattr(s, attr, payload)
    if where == "buffer":
        model.register_buffer("cell", x[1:3])
    plain = torch.zeros(2)
    args = (x[1:3] if where in ("input", "checkpoint", "write", "result") else plain,)
    options = {"cases": [(x[1:3],)]} if where == "cases" else {}
    if where == "factory":
        options = {"input_factory": lambda seed: (x[1:3],)}
    pair = (model, torch.clone)
    row = bench(*(pair if reference else pair[::-1]), args, **options)
    assert not row["parity_passed"] and not row["speedup_valid"] and "storage attributes" in row["failure"]
    assert row["measured_us"] is None and row["parity_checks"] == {"cases": 2, "factory": 1}.get(where, 0)
    assert not x._version and not x.any() and not plain.any() and x.untyped_storage() is s
    assert getattr(s, attr, None) is (None if where in ("result", "write") else payload)


@pytest.mark.parametrize("kind", ["dual", "hook", "post_hook"])
@pytest.mark.parametrize("place", ["input", "state", "factory", "cases", "result"])
@pytest.mark.parametrize("reference", [True, False])
def test_worker_refuses_autograd_payload(bench, kind, place, reference):
    from torch.autograd import forward_ad

    t = torch.zeros(1, 2, requires_grad=kind != "dual")
    tangent = torch.ones_like(t)
    events = []

    class Conditional(torch.nn.Module):
        def forward(self, x):
            if place == "result":
                return t
            if place in ("factory", "cases"):
                return x.clone()  # unsupported cases must fail even without an explicit read
            value = self.cell if place == "state" else x
            if kind == "dual":
                attached = forward_ad.unpack_dual(value).tangent is not None
            else:
                attached = value._backward_hooks is not None or value._post_accumulate_grad_hooks is not None
            return x + int(attached)

    with forward_ad.dual_level():
        if kind == "dual":
            t = forward_ad.make_dual(t, tangent)
        elif kind == "hook":
            t.register_hook(lambda grad: events.append(1))
        else:
            t.register_post_accumulate_grad_hook(lambda p: events.append(2))
        model = Conditional()
        if place == "state":
            model.register_buffer("cell", t)
        plain = torch.zeros_like(t)
        args = (t if place == "input" else plain,)
        pair = (model, torch.clone)
        options = {"cases": [(t,)]} if place == "cases" else {}
        if place == "factory":
            options = {"input_factory": lambda seed: (t,)}
        row = bench(*(pair if reference else pair[::-1]), args, **options)
        assert not row["parity_passed"] and not row["speedup_valid"] and row["measured_us"] is None
        assert ("forward AD" if kind == "dual" else "hook") in row["failure"]
        assert row["parity_checks"] == {"cases": 2, "factory": 1}.get(place, 0)
        assert not events and not t.any() and t._version == 0 and not plain.any()
        if kind == "dual":
            assert forward_ad.unpack_dual(t).tangent is tangent and not tangent._version and tangent.eq(1).all()
        assert bench(torch.sin, torch.sin, (plain,))["parity_passed"]


@pytest.mark.parametrize("kind", ["base", "parameter", "register", "post_register", "grad_dtype", "masked_dual"])
def test_worker_detects_hidden_autograd_payload(bench, kind):
    from torch.autograd import forward_ad

    x = torch.nn.Parameter(torch.ones(2))
    if kind == "grad_dtype" and not hasattr(torch.Tensor, "grad_dtype"):
        # Older Torch: exercise the same leaf with an active gradient hook.
        kind = "parameter"
    if kind in ("base", "parameter"):
        x.register_hook(lambda g: g)
    if kind == "grad_dtype":
        x.grad_dtype = torch.float64

    def op(a):
        if kind == "register":
            a.register_hook(lambda g: g)
        if kind == "post_register":
            a.register_post_accumulate_grad_hook(lambda p: None)
        return a.clone()

    if kind == "masked_dual":
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(x, torch.ones_like(x))
            with torch.inference_mode():
                row = bench(torch.clone, op, (dual,))
                assert torch.is_inference_mode_enabled()
            assert "forward AD" in row["failure"] and forward_ad.unpack_dual(dual).tangent.eq(1).all()
    else:
        row = bench(torch.clone, op, (x[:] if kind == "base" else x,))
        assert ("grad_dtype" if kind == "grad_dtype" else "hook") in row["failure"]
    assert row["parity_checks"] == 0 and not row["parity_passed"] and row["measured_us"] is None
    assert x._version == 0 and x.eq(1).all()
    if kind.endswith("register"):
        assert x._backward_hooks is None and x._post_accumulate_grad_hooks is None


def test_worker_allows_deserialized_weights_without_observing_hook_registry(bench, tmp_path):
    path = tmp_path / "weight.pt"
    torch.save(torch.zeros(1, requires_grad=True), path)
    x = torch.load(path, weights_only=True)
    assert bench(torch.sin, torch.sin, (x,))["parity_passed"]
    # Removing a hook leaves an empty mapping, observably different from None.
    x.register_hook(lambda g: g).remove()
    row = bench(lambda a: a + int(a._backward_hooks is not None), torch.clone, (x,))
    assert not row["parity_passed"] and "_backward_hooks" in row["failure"]
    assert row["measured_us"] is None and x._backward_hooks is not None


@pytest.mark.parametrize("where", ["module", "operand", "base", "assign_module", "assign_operand"])
def test_worker_refuses_gradient_state_even_for_equal_outputs(bench, where):
    class Op(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            if where.startswith("assign"):
                target = self.weight if where == "assign_module" else x
                target.grad = torch.ones_like(target)
            return x

    model = Op()
    base = torch.ones(2)
    x = base[:] if where == "base" else base
    if not where.startswith("assign"):
        target = model.weight if where == "module" else base
        target.grad = torch.full_like(target, 3.)
    row = bench(torch.nn.Identity(), model, (x,))
    assert not row["parity_passed"] and not row["speedup_valid"]
    assert row["parity_checks"] == 0 and row["measured_us"] is None
    if where.startswith("assign"):
        assert base.grad is None and model.weight.grad is None
    else:
        assert target.grad.tolist() == [3., 3.]


@pytest.mark.parametrize("where", ["weight", "config", "operand", "signed_zero"])
def test_worker_does_not_validate_two_reset_snapshots(bench, where):
    class Reset(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("bias", torch.tensor([value]))
            self.settings = [value]

        def __deepcopy__(self, memo):
            other = type(self)(0.)
            if where == "config":
                other.bias = self.bias.clone()
            else:
                other.settings = self.settings.copy()
            return other

        def forward(self, x):
            if where == "config":
                return x + self.settings[0]
            if where == "signed_zero":
                return x + self.bias.signbit()
            return x + self.bias

    class ResetInput(torch.Tensor):
        def __deepcopy__(self, memo):
            return torch.zeros_like(self)

    if where == "operand":
        x = torch.ones(1).as_subclass(ResetInput)
        op = torch.neg
    else:
        x = torch.ones(1)
        op = Reset(-0. if where == "signed_zero" else 1.)
    assert not torch.equal(op(x), x)
    row = bench(torch.nn.Identity(), op, (x,))
    assert not row["parity_passed"] and "snapshot" in row["failure"]
    assert row["measured_us"] is None and row["parity_checks"] == 0
    assert x.item() == 1.


@pytest.mark.parametrize("where", ["model", "input", "write_model", "write_input"])
def test_worker_refuses_tensor_attribute_mutations(bench, where):
    class Op(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(2))

        def forward(self, x):
            target = self.p if where.endswith("model") else x
            if where.startswith("write"):
                target.calls = 1
            return x + getattr(target, "offset", 0.)

    model = Op()
    x = torch.ones(2)
    if not where.startswith("write"):
        target = model.p if where == "model" else x
        target.offset = 0.
    row = bench(torch.nn.Identity(), model, (x,))
    assert not row["parity_passed"] and row["measured_us"] is None
    assert row["parity_checks"] == 0
    assert not hasattr(model.p, "calls") and not hasattr(x, "calls")


def test_worker_declines_operand_copies_that_keep_caller_storage(bench):
    class Aliased(torch.Tensor):
        def __deepcopy__(self, memo):
            return self.detach()

    x = torch.ones(2).as_subclass(Aliased)
    row = bench(lambda a: a, lambda a: a.zero_(), (x,))
    assert x.tolist() == [1., 1.]
    assert not row["parity_passed"] and "snapshot" in row["failure"]
    assert row["measured_us"] is None


def test_view_aliases_module_state_and_precision(bench):
    x = torch.arange(12, dtype=torch.float64)

    def check_views(a, b):
        assert a.stride() == (2,) and a.data_ptr() == b.data_ptr()
        return a

    assert bench(check_views, check_views, (x[::2], x))["parity_passed"]
    out = bench(lambda a: a, lambda a: a + 1e-10, (x,), atol=0, rtol=0)
    assert not out["parity_passed"]

    class Dirty(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, a):
            self.count.add_(1)
            return a

    module = Dirty()
    out = bench(lambda a: a, module, (x,))
    assert not out["parity_passed"] and not module.count.item()
    out = bench(lambda a: a, lambda a: a * float("inf"), (x,))
    assert not out["parity_passed"]
    json.dumps(out, allow_nan=False)
