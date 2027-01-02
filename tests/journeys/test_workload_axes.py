"""Exercise the same B/T/S binding at the graph, session and runtime boundaries."""

import pytest

from proofline.experiments.optimization.semantic import Invocation
from proofline.experiments.semantic import RuntimeCall, execute_pair
from proofline.graph.semantic import dimensions
from proofline.host.ir import workload_revision
from proofline.host.workload import WorkloadAxes


def test_request_spelling_survives_but_effective_axes_determine_identity() -> None:
    implicit = WorkloadAxes(2, 7)
    explicit = WorkloadAxes(2, 7, 7)
    cached = WorkloadAxes(2, 7, 128)
    assert implicit.options()["context_len"] is None
    assert explicit.options()["context_len"] == 7
    assert Invocation(**implicit.options()).options() == implicit.options()
    assert implicit.resolved() == explicit.resolved()
    assert dimensions(**implicit.options()) == {"B": 2, "T": 7, "S": 7}
    assert dimensions(**cached.options(training=True)) == {
        "B": 2,
        "T": 7,
        "S": 128,
        "full_logits": 1,
    }

    def revision(axes: WorkloadAxes) -> str:
        return workload_revision("model", "inputs", **axes.options())

    assert revision(implicit) == revision(explicit) != revision(cached)


@pytest.mark.parametrize("name", ["batch_size", "prompt_len", "context_len"])
@pytest.mark.parametrize("value", [0, False, 1.5])
def test_invalid_extents_fail_before_runtime_observation(name, value) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("an invalid workload reached execution")

    call = RuntimeCall.live(unexpected, (), "model")
    with pytest.raises(ValueError, match=name):
        execute_pair(
            unexpected,
            call,
            call,
            (),
            target=None,
            backend="cpu",
            dtype="fp32",
            eval_mode=True,
            seed=0,
            **{name: value},
        )
