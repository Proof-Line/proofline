"""One spatial snapshot must serve trials, forward contracts and adjoints."""

from __future__ import annotations

from typing import Any

from proofline import ConstraintIR, compile_constraints, use_config
from proofline._native.spatial import SpatialModel
from proofline.compiler.fusion.spatial import (
    BackwardTile,
    _solve_2d_sram_tile,
    _solve_2d_sram_tile_backward,
    spatial_model,
)
from proofline.graph.ir import OpNode
from proofline.hardware.devices import GPU, GPU_PRESETS


def test_trial_and_replay_share_one_immutable_stencil_model() -> None:
    device: GPU = GPU_PRESETS["h100"]
    attrs: dict[str, Any] = {
        "in_shapes": ((1, 16, 128, 128),),
        "out_shape": (1, 16, 128, 128),
        "param_root_ids": (7,),
        "kh": 3,
        "kw": 3,
    }
    nodes: list[OpNode] = [
        OpNode(i, "conv", "conv", 64, 32, 0, 0, 0, 0, parents=(i - 1,), attrs=attrs)
        for i in [3, 4]
    ]
    roles: dict[int, tuple[str, int]] = {n.id: ("spatial_stencil", 1) for n in nodes}
    model: SpatialModel = spatial_model(nodes, roles, device, 2, 128)
    assert model.forward([4])[0]["halo_radius"] == 1
    # In-place edits after partitioning must not silently change either contract.
    attrs["kh"] = 7
    fwd: dict[str, Any] = _solve_2d_sram_tile(nodes, roles, device, 2, 128, model=model)
    assert fwd["halo_radius"] == 2
    assert fwd["rolled_loop_steps"] == 2
    assert fwd["req_in_h"] == fwd["tile_h"] + 4
    bwd: BackwardTile = _solve_2d_sram_tile_backward(
        nodes, roles, device, 2, fwd, max_regs_per_thread=128, model=model
    )
    assert bwd["req_in_h"] == bwd["tile_h"] + 4
    assert bwd["w_bwd_dx_eff"] > 64
    updated: dict[str, Any] = _solve_2d_sram_tile(nodes, roles, device, 2, 128)
    assert updated["halo_radius"] == 6


def test_blueprint_replays_derived_forward_and_adjoint_domains() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from torch import nn

    model: nn.Module = nn.Sequential(
        nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=4, bias=False), nn.ReLU()
    )

    def plan(target: str | ConstraintIR) -> dict[str, Any]:
        return plan_fusion_blueprint(
            model,
            (2, 4, 9, 13),
            target,
            dtype="lab-bf16",
            eval_mode=False,
            include_backward=True,
        )

    with use_config(
        {
            "catalogs": {
                "devices": {"h100": {"smem_per_sm_kb": 1.5}},
                "architectures": {"sm90": {"max_threads_per_cta": 96}},
                "formats": {"bf16": {"aliases": ["bfloat16", "lab-bf16"]}},
            }
        }
    ):
        live: dict[str, Any] = plan("h100")
        image: ConstraintIR = ConstraintIR.from_dict(
            compile_constraints("h100").to_dict()
        )
    replay: dict[str, Any] = plan(image)
    assert (
        replay["constraint_revision"] == live["constraint_revision"] == image.revision()
    )
    assert replay["status"] == "ok" and replay["n_kernels_fused"] == 1
    for group in ("kernels", "backward_kernels"):
        assert replay[group] == live[group]

    fwd: dict[str, Any] = replay["kernels"][0]["tile_config"]
    dx: dict[str, Any] = next(
        k["tile_config"] for k in replay["backward_kernels"] if k["bwd_role"] == "dx"
    )
    # One KiB is reserved per block. The 96-thread machine can physically
    # grant three warps, but a Triton blueprint can use only one or two.
    for tile in (fwd, dx):
        assert tile["domain"]["physical_warp_limit"] == 3
        assert tile["domain"]["shared_bytes_per_cta"] == 512
        assert tile["domain"]["max_warps"] == 2
        assert tile["num_warps"] in (1, 2)
    assert fwd["domain"]["n_feasible"] == 2 * sum(
        min(4, 512 // (4 * (2 * h + 1) * (2 * w + 1)))
        for h in range(1, 6)
        for w in range(1, 8)
    )
    assert dx["domain"]["n_feasible"] == 2 * sum(
        min(4, 512 // (8 * max(h, (h + 3) // 2) * max(w, (w + 3) // 2)))
        for h in range(1, 10)
        for w in range(1, 14)
    )

    # An impossible query must not fall through to a synthetic minimum tile.
    with use_config({"catalogs": {"schedules": {"spatial": {"warps": [3]}}}}):
        blocked: dict[str, Any] = plan(image)
        assert blocked["status"] == "infeasible"
        assert blocked["kernels"][0]["tile_config"]["domain"]["n_feasible"] == 0
