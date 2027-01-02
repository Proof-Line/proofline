# Checking a probabilistic algorithm with rollback

`discover protocol` answers two questions for **one finite output length**:
can every reachable execution commit and discard safely, and does the candidate
produce the same **joint law of output strings** as the supplied reference?
It does not choose an acceptance formula or infer a target law from a mean.
The [serving cost model](serving.md#interpreting-speculative-windows) is a
separate question.

## Try a counterexample

From a checkout with Proofline installed:

```sh
python examples/protocols.py
python examples/protocols.py --request redraw | proofline discover protocol - --json
python examples/protocols.py --request joint | proofline discover protocol -
```

The [example policies](../examples/protocols.py) use exact, synthetic probabilities.
In `redraw` and `corrected`, the target probabilities for A, B, C are
`(0.6, 0.3, 0.1)` and the proposal probabilities are `(0.2, 0.5, 0.3)`.
The two programs keep the same mass `(0.2, 0.3, 0.1)`. Both accept **60%**.
On rejection the full missing mass belongs to A. Drawing from the target
again instead produces `(0.44, 0.42, 0.14)`. The checker returns `MISMATCH`,
`total_variation="4/25"` and the differing prefix `["A"]` (`11/25` vs `3/5`).
Changing the retry destination to A returns `MATCH`.

`sequential` and `joint` instead stage **two** symbols, then verify them
individually or make a block decision before either commit. They fill any
remaining positions from the serial target so the comparison covers all
eight length-three strings, not just the first accepted symbol. In the
example both match; the expected number of committed proposals is `7/8`
versus `1`. Counting one further target output per round gives `15/8` versus
`2` outputs before serial completion. This is not a measured speedup. The
joint policy is a supplied construction inspired by
[Block Verification](https://arxiv.org/abs/2403.10444), not a new algorithm
synthesized by Proofline.

## Write a different program

A request is a JSON object containing `candidate`, `reference`, `horizon`
and optionally `max_steps`, `max_transitions`, `include_laws`. The CLI accepts
an inline object, a file or `-` for stdin. For MCP, call `proofline_discover`
with the same fields plus `"action":"protocol"`. These checks need no
target profile, model, solver or accelerator. In Python:

```python
from proofline import run_protocol, verify_protocol

reference = {"entry": "write", "blocks": {
    "write": {"op": "emit", "value": "x", "next": "stop"},
    "stop": {"op": "halt"},
}}
candidate = {"entry": "try", "blocks": {
    **reference["blocks"],
    "try": {"op": "propose", "value": "x", "next": "gate"},
    "gate": {"op": "draw", "choices": {"allow": "2/3", "undo": "1/3"}},
    "allow": {"op": "verify", "count": 1, "next": "publish"},
    "publish": {"op": "commit", "next": "stop"},
    "undo": {"op": "rollback", "next": "write"},
}}
trace = run_protocol(candidate, horizon=1, seed=2)
assert trace["status"] == "HALTED" and trace["output"] == ["x"]
report = verify_protocol(candidate, reference, horizon=1, include_laws=True)
assert report["equivalent"] is True
assert report["candidate"]["expected_symbols"]["discarded"] == "1/3"
# An unchecked commit is illegal even if it would emit the right value.
candidate["blocks"]["undo"]["next"] = "publish"
failure = verify_protocol(candidate, reference, horizon=1)
assert failure["status"] == "INVALID"
assert failure["candidate"]["trace"] == ["try", "gate", "undo", "publish"]
```

### State and control flow

A program has an entry label and named blocks. Each block is one instruction.
The interpreter starts with empty committed output, empty tentative suffix
and no authorization. The label can encode additional finite state, such as
a position within a decision tree. Branches and loops are explicit. No Python
callbacks or evaluated source appear in the input.

| `op` | Other fields | Effect |
|---|---|---|
| `draw` | `choices` | Map destination labels to nonnegative exact probabilities summing to 1. Take one fresh draw. |
| `branch` | `field`, `equals`, `yes`, `no` | Compare an observable state field and jump to either label. |
| `propose` | `value`, `next` | Append a tentative symbol; do not exceed the horizon or extend a verified prefix. |
| `verify` | `count`, `next` | Authorize that many pending symbols from the front, once. The program supplies the decision. |
| `commit` | `next` | Append the authorized prefix to output, consume authorization, keep any unverified suffix pending. |
| `rollback` | `next` | Drop the entire remaining tentative suffix and authorization. Never undo an output or rewind random draws. |
| `emit` | `value`, `next` | Append directly only when there is no pending work and space remains. |
| `halt` | — | Require exactly `horizon` outputs and no tentative state. |

Numeric branch fields are `remaining` (horizon minus committed length) and
`pending_count`. `last` reads the last committed symbol; `first_pending` and
`last_pending` read only the indicated tentative symbol. Absent symbols
compare equal to `null`. Labels and symbols are nonblank strings up to 128
characters. Use integer 0/1 or a string like `"3/7"` (up to 18 digits per
part); Python also accepts `Fraction`. Floats and Booleans are not masses.
All destinations, including zero-mass edges, must exist. The format allows
1–4096 blocks and 1–64 destinations per draw.

### Reuse the state explorer

The data-only protocol is one client of a [bounded state
explorer](../proofline/optimization/transitions.py). Its other clients
can use different instructions and observations. For example, an
accumulator that adds a random bit four times has only five terminal
values:

```python
from fractions import Fraction
from proofline.optimization.transitions import explore_law

def step(state):
    i, total = state
    if i == 4:
        return ()  # halt
    return [(Fraction(1, 2), (i + 1, total + bit)) for bit in (0, 1)]

flow = explore_law(
    (0, 0), step, lambda state: state[1],
    max_steps=5, max_transitions=25,
)
assert flow.status == "COMPLETE"
assert flow.law[2] == Fraction(3, 8)
```

A state must be immutable and its equality must include every distinction
that affects future behavior. To observe the sequence of writes instead of
the final sum, include that history in the state and project it at halt.
The engine merges equal states only at equal depth. Each edge, halt or
fault counts once. An invalid transition supplies a path and the total
mass reaching that state at that depth. Exhausting a limit produces no
law. The Python functions are trusted, pure local definitions; they are
not accepted as code by the CLI or MCP protocol endpoints.

### Reading evidence

- `run_protocol` samples one CPU path, using a private seeded random stream,
  sorted labels and integer tickets. `HALTED` says nothing about other paths.
  Equal output laws need not produce equal traces or tokens with the same seed.
- `verify_protocol` propagates exact rational mass. At each depth it merges
  only equal states (label, full committed string, tentative suffix and
  authorization). The law assumes independent draws; the RNG is not a readable
  program register. A completed run checks total mass, proposed = committed +
  discarded and committed + direct = horizon. `expected_visits` counts visits
  by label, not instructions on a GPU. `include_laws=true` returns complete
  laws as sorted lists; omit for compact reports.
- `MATCH` and `MISMATCH` require both machines to finish. Total variation is
  half the sum of absolute differences of complete-string masses. A mismatch
  includes a shortest differing prefix and its two masses. `INVALID` identifies
  a reached fault; inspect each side's `state`, `reason`, representative
  `trace` and `state_mass` (combined mass there at that depth). Malformed
  programs are input errors, not outcomes. Check `equivalent is True`, not
  merely a successful CLI invocation.
- `horizon` is 0–128. The default is 256 instructions per path including halt
  (maximum 1024), and 100,000 transitions per machine (maximum 250,000).
  Each expanded state costs one transition, or one per positive draw edge.
  Exploration and comparison guard rational growth at 2048 bits. A limit
  yields `INCONCLUSIVE`, never a normalized partial law. Incomplete or invalid
  comparisons have null `equivalent` and `total_variation`.
- The [interpreter](../proofline/discovery/protocol.py) binds each program
  revision to its normalized instructions. A match is relative to the given
  reference and horizon. It does **not** check how probabilities were obtained,
  whether a decision table used unavailable information, real KV writes,
  model sampling precision, termination beyond the bounds or wall time.
  `verify` marks a program decision, not an independent numerical proof.
  See [positive and negative cases](../tests/discovery/test_protocol.py).
