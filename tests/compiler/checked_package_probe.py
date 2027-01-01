"""Run the saved program and distinguish the accepted and declined results."""

import sys

import torch

sys.modules["proofline"] = None
import absolute
import brain
import checked
import strict
from absolute import _triton as abs_backend
from brain import _triton as brain_backend
from checked import _triton as backend
from strict import _triton as exact_backend

x = torch.ones(2, 16)
w = torch.eye(16)
state = {"w": w}
original = backend.run_fused_module
results = []


def result(model, sample, **kwargs):
    assert model["w"] is not w and sample is not x
    y = original(model, sample, **kwargs)
    if action == "within":
        y = y + 0.125
    elif action == "outside":
        # Within 12.5% of the candidate, but not of the reference.
        y = y + 0.140625
    elif action == "write":
        model["w"].add_(0)
    elif action == "hidden":
        sample.untyped_storage()[0] = 1
    elif action == "rebind":
        model["w"] = model["w"].clone()
    elif action == "defer":
        kwargs["_routes"].clear()
    elif action == "throw":
        torch.rand(1)
        sample.add_(1)
        raise RuntimeError("private call failed")
    elif action == "draw":
        torch.rand(1)
    elif action == "alias":
        y = sample
    elif action == "view":
        y = y.view_as(y)
    elif action == "nan":
        y = y * float("nan")
    elif action == "shape":
        y = torch.ones(16, 2)
    elif action == "dtype":
        y = y.double()
    results.append(y)
    return y


backend.run_fused_module = exact_backend.run_fused_module = result
abs_backend.run_fused_module = result
action = "original"
accepted, decision = checked.run_with_decision(state, x)
assert decision == "checked:generated" and accepted is results[-1]
torch.testing.assert_close(accepted, x, atol=0, rtol=0)

rng = torch.get_rng_state()
for action in (
    "outside",
    "write",
    "hidden",
    "draw",
    "alias",
    "view",
    "nan",
    "shape",
    "dtype",
    "defer",
    "rebind",
):
    count = len(results)
    out, decision = checked.run_with_decision(state, x)
    assert len(results) == count + 1 and decision.startswith("reference:"), (
        action,
        decision,
    )
    assert out is not results[-1] and out._base is None
    torch.testing.assert_close(out, x, atol=0, rtol=0)
    assert x._version == w._version == 0 and torch.equal(w, torch.eye(16))
    assert torch.equal(rng, torch.get_rng_state())

action = "throw"
out, decision = checked.run_with_decision(state, x)
assert out.eq(1).all() and decision == "reference:execution_failed"
assert torch.equal(rng, torch.get_rng_state()) and x._version == 0

action = "within"
out = checked.run_fused_module(state, x)
assert out is results[-1] and out.eq(1.125).all()
out, decision = strict.run_with_decision(state, x)
assert decision.startswith("reference:") and out.eq(1).all()

zeros = torch.zeros_like(x)
out, decision = absolute.run_with_decision(state, zeros)
assert decision == "checked:generated" and out.eq(0.125).all()
out, decision = checked.run_with_decision(state, zeros)
assert decision == "reference:values" and out.eq(0).all()
action = "outside"
out, decision = absolute.run_with_decision(state, zeros)
assert decision == "reference:values" and out.eq(0).all()

# An out-of-domain call must not even enter the candidate.
count = len(results)
for arg in (x.T.contiguous().T, x[:1], x.clone().requires_grad_()):
    out, decision = checked.run_with_decision(state, arg)
    assert decision.startswith("reference:") and len(results) == count
    assert out.requires_grad == arg.requires_grad
    torch.testing.assert_close(out, arg, atol=0, rtol=0)

with torch.inference_mode():
    out, decision = checked.run_with_decision(state, x)
    assert decision.startswith("reference:") and len(results) == count
    assert out.is_inference() and out.eq(1).all()


class MappingWithReads(dict):
    reads = 0

    def __getitem__(self, key):
        self.reads += 1
        return super().__getitem__(key) * self.reads


dynamic = MappingWithReads(state)
for i in (1, 2):
    out, decision = checked.run_with_decision(dynamic, x)
    assert decision == "reference:state" and len(results) == count
    assert dynamic.reads == i and out.eq(i).all()

# The interpreter's BF16 dot behavior is version dependent. The public
# contract holds whether or not that backend gets the right answer.
bx, bw = x.bfloat16(), {"w": w.bfloat16()}
raw = brain_backend.run_fused_module(bw, bx)
out, decision = brain.run_with_decision(bw, bx)
assert (decision == "checked:generated") == torch.equal(raw, bx)
torch.testing.assert_close(out, bx, atol=0, rtol=0)
