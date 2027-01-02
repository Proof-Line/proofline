# Verify models, FX rewrites, op contracts, and certificates

Use `proofline verify` (or MCP `proofline_verify`) as a zero-GPU soundness
oracle before benchmarking or merging any optimization.

## 1. Differentially verify any two PyTorch models

Compare a baseline model against an agent-edited candidate across multiple
calls, layout stress cases (`noncontig_offset`, 4D `channels_last`), optional
backward gradients, stride/contiguity, output/input storage aliasing, and
parameter/buffer `_version` state:

```sh
proofline verify model base.py:Block cand.py:Block --input 4,64 --backward --stress-layouts --localize --json
```

Inspect `verdict` (`PASS`, `VALUE_DRIFT`, `GRAD_DRIFT`,
`STRIDE_OR_LAYOUT_DRIFT`, `ALIASING_DRIFT`, `STATE_DRIFT`,
`EXCEPTION_MISMATCH`), `first_diverging_op`, `first_failure`, and
`suggested_action`.

Each layout starts with two private copies of the complete call. Repeated
calls reuse each side's inputs as well as its module, so writes on call 1
are visible on call 2. The oracle replays and compares ambient Python,
NumPy and Torch streams after each forward and gradient probe, including
exception paths. Write checks include the entire underlying storage (not
just the visible slice), object and view relationships, and version changes.
Parameters present on only one side must be read-only. Use trusted,
self-contained models, not custom generators,
external mutable state or I/O. A snapshot refusal means **unknown**, not a numerical mismatch. Do not
detach, cast or clone an unsupported operand to manufacture a passing sample.
A pass covers the checked bindings and calls, not all future inputs or states.
Check `complete_sample` for successful finite execution on every call and
layout. Integer and Boolean tensors must match exactly. `max_fwd_rel_diff`
uses a reference magnitude floor of 1e-8 for reporting, not for acceptance.
`rms_fwd_rel_err` aggregates tensor and float outputs over the window as
`norm(error) / max(norm(reference), 1e-12)`. It is not a pointwise bound.

## 2. Self-check FX rewrites on one model

```sh
proofline verify fx model.py:Block --input 4,64 --semantics algebraic --stress-layouts --json
```

Check `CAPTURE_DRIFT` or `CAPTURE_UNKNOWN` before investigating rewrites.
`optimize_fx_module` always samples eager versus the initial FX graph.
An eager fallback is not a passing graph. Explicit exception-only parity
does not supply a successful execution sample. The optional final numerical
check and Lean graph checker answer different questions.

FX tracing and its diagnostic retry require already constructed,
self-contained modules. Remove global hooks, external writable caches or
stateful closures from the experiment first. A refusal is not a matching
Python exception, and copying a module does not isolate its class or globals.

## 3. Probe live PyTorch operator contracts

Verify Proofline's static `_PURE`, `_VIEWS`, and contiguous-output tables
against the currently installed PyTorch build (2D layouts + 4D `channels_last`):

```sh
proofline verify ops --json
```

## 4. Zero-trust verify a `pcc-v1` lower-bound certificate

```sh
proofline verify cert bound_cert.json --lean --json
```

Omit `--lean` for pure-Python exact-rational verification without a Lean 4
toolchain. In MCP, call `proofline_verify` with `action` set to `"model"`,
`"fx"`, `"ops"`, or `"cert"`.
