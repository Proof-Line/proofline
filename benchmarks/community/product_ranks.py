"""Rank the actual Stories260K FFN alternatives inside the upstream Transformer.

Every observation calls the exported module on a tokenized prompt. A paired
reference stays resident throughout each worker's timing wave to track
laptop power-state drift separately from the absolute latency ranking.
The score and the list of trials are frozen before the first timed invocation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import multiprocessing
import shlex
import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile
from triton.runtime.errors import OutOfResources

import proofline._native
from proofline._native import emission
from proofline.hardware.constraints import (
    ConstraintIR,
    compile_constraints,
    load_constraints,
)
from proofline.source import SourceSession, compile_files

from . import compare_decode, compare_forward, deploy, fixtures, measure, programs, run
from .compare_metrics import counters, delta, gpu_phase
from .dispatch_control import fingerprint

Record = dict[str, Any]
SITE: str = "model.FeedForward.forward:gpu:6:tile_recompute"
PANELS: dict[str, int] = {
    "materialize": 1,
    "pack_tile_recompute": 2,
    "prepack_joint": 2,
}
GEOMETRY: tuple[str, ...] = ("bm", "bn", "bk", "warps", "stages")


def _site(plan: Record) -> Record:
    return next(
        c
        for f in plan["optimization"]["functions"]
        for c in f.get("gpu_choices", [])
        if c["id"] == SITE
    )


def _installed(plan: Record, strategy: str, sequence: int) -> Record:
    choice: Record = _site(plan)
    arm: Record = next(a for a in choice["alternatives"] if a["name"] == strategy)
    launch: Record = next(l for l in arm["launches"] if l["root"] == 6)
    table: Record = launch["schedule"]
    bucket: Record = next(b for b in table["buckets"] if b["limit"] >= sequence)
    region: Record = next(
        r for r in plan["deployment"]["device_regions"] if SITE in r["choice_ids"]
    )
    if choice["decision"]["selected"] != strategy:
        raise ValueError(
            f"{SITE}: expected {strategy}, got {choice['decision']['selected']}"
        )
    return {
        "geometry": [
            bucket["block"],
            table["columns"],
            table["depth"],
            bucket["warps"],
            table["stages"],
        ],
        "buckets": table["buckets"],
        "region": region["entry"],
        "candidates": table["domain"]["candidates"],
        "region_us": arm["cost"]["us"],
    }


def publish(out: Path, target: ConstraintIR, sequence: int, strategy: str) -> None:
    w: deploy.Workload = deploy.Workload("stories", 1, sequence)
    bindings: Record = w.arguments()["bindings"]
    shape: tuple[int, int, int] = (
        sequence,
        bindings["params.dim"],
        bindings["params.hidden_dim"],
    )
    params: emission.KernelProgram = emission.KernelProgram(
        "gemm", 2, [], transpose_b=strategy != "prepack_joint"
    )
    rows: list[Record] = emission.triton_product_candidates(
        params, target, "fp32", *shape, lhs_panels=PANELS[strategy]
    )
    if not rows or len({r["trial"] for r in rows}) != len(rows):
        raise ValueError(f"Expected a nonempty distinct product inventory for {shape}")
    out.mkdir(parents=True, exist_ok=True)
    session: SourceSession = SourceSession()

    def optimize(folder: Path, choices: dict[str, str]) -> Record:
        return compile_files(
            w.project,
            root=w.project,
            project_root=w.project,
            session=session,
            stage="optimize",
            entry=deploy.ENTRIES[w.key],
            semantics="numerical",
            inference=True,
            frozen=True,
            constraints=target,
            profile={"choices": choices},
            emit_source=folder,
            **w.arguments(),
        )

    default: Record = optimize(out / "default", {})
    policy: Record = optimize(out / "selected", {SITE: strategy})
    installed: Record = _installed(policy, strategy, sequence)
    if installed["candidates"] != len(rows):
        raise ValueError((installed, len(rows)))
    selected: Record = fingerprint(out / "selected")
    programs._write(out / "constraints.json", target.to_dict())
    programs._write(out / "selected-plan.json", policy)
    programs._write(out / "default-plan.json", default)
    catalog: Record = {
        "command": shlex.join(sys.orig_argv),
        "native_sha256": run._digest(Path(proofline._native.__file__)),
        "model_sha256": run._digest(fixtures.source(run.ASSETS, "stories")),
        "checkpoint_sha256": run._digest(
            run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"]
        ),
        "constraint_revision": target.revision(),
        "sequence": sequence,
        "strategy": strategy,
        "default_strategy": _site(default)["decision"]["selected"],
        "default_matches_strategy": fingerprint(out / "default") == selected,
        "selected": selected,
        "installed": installed,
        "rows": rows,
    }
    print(
        out,
        "publishing",
        len(rows),
        "trials; default:",
        catalog["default_strategy"],
        "selected:",
        installed["geometry"],
        flush=True,
    )
    # The complete exporter also copies the checkpoint and tokenizer. Share
    # those identical files via the benchmark's ordinary strict state loader.
    scratch: Path = Path(".temp") / "community-products"
    scratch.mkdir(parents=True, exist_ok=True)
    key: str = f"product:{SITE}:{strategy}:6"
    with tempfile.TemporaryDirectory(dir=scratch) as name:
        for i, row in enumerate(rows, 1):
            path: Path = Path(name) / "project"
            result: Record = optimize(path, {SITE: strategy, key: row["trial"]})
            entry: Record = _installed(result, strategy, sequence)
            if (
                entry["geometry"] != [row[k] for k in GEOMETRY]
                or entry["region"] != installed["region"]
                or row["model_rank"] != i
            ):
                raise ValueError((entry, row))
            row["source"] = fingerprint(path)
            row["region_us"] = entry["region_us"]
            row["buckets"] = entry["buckets"]
            if i == 1 and (entry != installed or row["source"] != selected):
                raise ValueError(
                    "Top trial must reproduce the unmodified strategy export"
                )
            project: Path = out / f"trial-{i:04d}"
            project.mkdir(exist_ok=True)
            for relative in row["source"]:
                shutil.copyfile(path / relative, project / relative)
    programs._write(out / "catalog.json", catalog)
    print(out, "published", len(rows), flush=True)


@contextmanager
def _project(path: Path, expected: Record, reference: nn.Module) -> Iterator[nn.Module]:
    if fingerprint(path) != expected:
        raise ValueError(f"{path}: published project changed")
    with torch.inference_mode(False):
        model: nn.Module = compare_decode._module(path, reference)
    root: str = type(model).__module__.split(".")[0]
    try:
        yield model
    finally:
        # Keep the loader's package identities local to one comparison; a
        # sweep imports hundreds of modules with their own JIT caches.
        for key in tuple(sys.modules):
            if key == root or key.startswith(root + "."):
                del sys.modules[key]


def _prepare(
    model: nn.Module,
    xs: list[Tensor],
    expected: Tensor,
    target: ConstraintIR,
    row: Record,
) -> Record:
    model(xs[0])
    model(xs[1])
    actual: Tensor = torch.cat([model(x).clone() for x in xs])
    check: Record = measure.agreement(expected, actual, True)
    helper: Any = sys.modules[type(model).__module__]._proofline_gpu
    (kernel,) = (
        v
        for k, v in vars(helper).items()
        if k.startswith("_kernel_") and "tl.dot" in v.src
    )
    loaded: Record = {}
    for binary in kernel.device_caches[torch.cuda.current_device()][0].values():
        meta: Any = binary.metadata
        constants: dict[tuple[int, ...], Any] = binary.src.constants
        # In a multiversion projection, the fourth argument is the row
        # count. Triton specializes the final, last-token-only layer on 1.
        role: str = "tail" if constants.get((3,)) == 1 else "full"
        block: int = constants[(6,)]
        binding: Record = dict(
            target.evaluate_launch(
                meta.num_warps * meta.warp_size, binary.n_regs, meta.shared
            )
        )
        binding.update(
            bm=block,
            warps=meta.num_warps,
            stages=meta.num_stages,
            spills=binary.n_spills,
            name=binary.name,
            cubin_sha256=hashlib.sha256(binary.asm["cubin"]).hexdigest(),
        )
        if role == "full" and any(
            binding[k] != row[k] for k in ("bm", "warps", "stages")
        ):
            raise RuntimeError((binding, row))
        loaded[role] = binding
    if "full" not in loaded:
        raise RuntimeError(f"Expected a generated FFN launch: {row['trial']}")
    return {"accuracy": check, "loaded": loaded}


def _trace_calls(
    models: tuple[nn.Module, nn.Module],
    names: set[str],
    xs: list[Tensor],
    dropped: list[int],
) -> tuple[int, list[float]]:
    # Observe the real graph, not separate matmuls. Alternate AB and BA;
    # recorded kernels are time ordered on a single caller stream. Both
    # sides may have the same kernel name, so assign by call position.
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        for i, x in enumerate(xs):
            models[i % 2](x)
            models[1 - i % 2](x)
        torch.cuda.synchronize()
    events: list[Any] = capture.events()
    hits: list[Any] = sorted(
        (
            e
            for e in events
            if e.device_type == torch.autograd.DeviceType.CUDA and e.name in names
        ),
        key=lambda e: e.time_range.start,
    )
    depth: int = len(cast(nn.ModuleList, models[0].layers))
    if len(hits) != len(xs) * 2 * depth:
        # A dropped activity shifts every subsequent layer assignment.
        # Re-record both sides in shorter, order-balanced trace windows.
        # The independent caller clock is already complete at this point.
        dropped.append(len(hits))
        if len(xs) >= 4:
            mid: int = 2 * (len(xs) // 4)
            a, first = _trace_calls(models, names, xs[:mid], dropped)
            b, second = _trace_calls(models, names, xs[mid:], dropped)
            return a + b, first + second
        raise RuntimeError(
            f"FFN profile has {len(hits)} kernels; expected {len(xs) * 2 * depth}"
        )
    return (
        sum(e.name.startswith("cudaGraphLaunch") for e in events),
        [e.self_device_time_total for e in hits],
    )


def _trace(
    models: tuple[nn.Module, nn.Module], names: set[str], xs: list[Tensor]
) -> Record:
    dropped: list[int] = []
    graphs, elapsed = _trace_calls(models, names, xs, dropped)
    samples: np.ndarray = np.asarray(elapsed).reshape(len(xs), 2, -1)
    samples[1::2] = samples[1::2, ::-1].copy()
    full: np.ndarray = np.median(samples[:, :, :-1], axis=2)
    total: np.ndarray = samples.sum(axis=2)
    return {
        "graph_launches": graphs,
        "discarded_incomplete_trace_sizes": dropped,
        "pairs_by_layer_us": samples.tolist(),
        "full_us": np.median(full, axis=0).tolist(),
        "full_speedup": float(np.median(full[:, 0] / full[:, 1])),
        "sum_us": np.median(total, axis=0).tolist(),
        "sum_speedup": float(np.median(total[:, 0] / total[:, 1])),
    }


def _comparison(
    out: Path,
    row: Record,
    anchor: nn.Module,
    anchor_data: Record,
    reference: nn.Module,
    xs: list[Tensor],
    expected: Tensor,
    target: ConstraintIR,
    pairs: int,
    seed: int,
) -> Record:
    path: Path = out / f"trial-{row['model_rank']:04d}"
    with _project(path, row["source"], reference) as candidate:
        info: Record = _prepare(candidate, xs, expected, target, row)
        models: tuple[nn.Module, nn.Module] = anchor, candidate
        for x in xs:
            anchor(x)
            candidate(x)
        torch.cuda.synchronize()
        before: dict[str, int] = counters()
        wall: Record = measure._pairs(
            lambda side, inp: compare_forward._call(models[side], inp), xs, pairs, seed
        )
        counts: dict[str, int] = delta(before)
        names: set[str] = {d["loaded"]["full"]["name"] for d in (anchor_data, info)}
        return {
            **info,
            "wall": wall,
            "compile_counts": counts,
            "trace": _trace(models, names, xs),
        }


def _rank(results: list[Record]) -> Record:
    valid: list[Record] = [r for r in results if "wall" in r]
    selected: Record = next(r for r in valid if r["model_rank"] == 1)
    summary: Record = {}
    for label, scope, field in (
        ("wall", "wall", "paired_speedup"),
        ("full_rows", "trace", "full_speedup"),
        ("all_layers", "trace", "sum_speedup"),
    ):
        # All rows, including #1, get a separately imported candidate in
        # the same allocator position. A permanently resident anchor can
        # have a systematic advantage over even a byte-identical twin.
        def relative(row: Record, scope: str = scope, field: str = field) -> float:
            return float(row[scope][field])

        order: list[Record] = sorted(valid, key=relative, reverse=True)
        for i, row in enumerate(order, 1):
            row[label + "_rank"] = i
        summary[label] = {
            "selected_rank": selected[label + "_rank"],
            "winner": order[0]["model_rank"],
            "winner_trial": order[0]["trial"],
            "gap_percent": 100 * (relative(order[0]) / relative(selected) - 1),
        }
    # Absolute times answer the direct ranking question. Keep the paired
    # and uncorrected views separate: only the former cancels clock drift.
    for label, scope, field in (
        ("kernel_us", "trace", "full_us"),
        ("five_layers_us", "trace", "sum_us"),
        ("forward_us", "wall", "candidate_us"),
    ):

        def duration(row: Record, scope: str = scope, field: str = field) -> float:
            sample: Any = row[scope][field]
            return float(sample[1] if scope == "trace" else sample)

        order = sorted(valid, key=duration)
        for i, row in enumerate(order, 1):
            row[label + "_rank"] = i
        fastest: Record = order[0]
        summary[label] = {
            "selected_rank": selected[label + "_rank"],
            "selected_us": duration(selected),
            "winner": fastest["model_rank"],
            "winner_trial": fastest["trial"],
            "winner_us": duration(fastest),
            "gap_percent": 100 * (duration(selected) / duration(fastest) - 1),
        }
    return summary


@torch.inference_mode()
def _worker(
    out: Path, seed: int, pairs: int, start: int, stop: int, command: str
) -> None:
    catalog: Record = programs._read(out / "catalog.json")
    target: ConstraintIR = load_constraints(out / "constraints.json")
    if target.revision() != catalog["constraint_revision"]:
        raise ValueError("Frozen environment changed")
    if (
        run._digest(run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"])
        != catalog["checkpoint_sha256"]
        or run._digest(fixtures.source(run.ASSETS, "stories"))
        != catalog["model_sha256"]
    ):
        raise ValueError("Upstream checkpoint or source changed")
    run.configure()
    torch.manual_seed(seed)
    rows: list[Record] = catalog["rows"]
    order: list[int] = np.random.default_rng(seed).permutation(len(rows)).tolist()
    results: list[Record] = []
    with gpu_phase(timing=True):
        sequence: int = catalog["sequence"]
        xs: list[Tensor] = [
            x.cuda() for x in fixtures.inputs(run.ASSETS, "stories", 1, sequence)
        ]
        with torch.inference_mode(False):
            reference: nn.Module = fixtures.load(run.ASSETS, "stories").cuda()
        expected: Tensor = torch.cat([reference(x) for x in xs])
        identity: Record = {
            "catalog_sha256": run._digest(out / "catalog.json"),
            "seed": seed,
            "pairs": pairs,
            "inputs_sha256": compare_decode._prompt_digest(torch.cat(xs)),
        }
        raw: Path = out / "observations"
        raw.mkdir(exist_ok=True)
        manifest: Record = {
            "command": command,
            "environment": run._environment(),
            "identity": identity,
            "order": [i + 1 for i in order],
        }
        with _project(out / "selected", catalog["selected"], reference) as anchor:
            anchor_data: Record = _prepare(anchor, xs, expected, target, rows[0])
            manifest["anchor"] = anchor_data
            manifest["wave"] = [start, stop]
            programs._write(out / f"wave-{start:04d}-{stop:04d}.json", manifest)
            print(out, "timing", start, "to", stop, "of", len(rows), flush=True)

            def compare(row: Record, count: int, trial_seed: int) -> Record:
                return _comparison(
                    out,
                    row,
                    anchor,
                    anchor_data,
                    reference,
                    xs,
                    expected,
                    target,
                    count,
                    trial_seed,
                )

            final: bool = stop == len(rows)
            for position, idx in enumerate(order[:stop], 1):
                if position <= start and not final:
                    continue
                row: Record = rows[idx]
                dest: Path = raw / f"{idx + 1:04d}.json"
                observed: Record
                if dest.exists():
                    observed = programs._read(dest)
                    if (
                        observed["identity"] != identity
                        or observed["trial"] != row["trial"]
                    ):
                        raise ValueError(
                            f"{dest}: this folder belongs to a different study"
                        )
                elif position <= start:
                    raise FileNotFoundError(dest)
                else:
                    try:
                        observed = compare(row, pairs, seed + idx + 1)
                    except OutOfResources as error:
                        observed = {"error": str(error)}
                    observed.update(
                        identity=identity, trial=row["trial"], model_rank=idx + 1
                    )
                    tmp: Path = dest.with_suffix(".partial")
                    programs._write(tmp, observed)
                    tmp.replace(dest)
                results.append(observed)
                if position > start and (position % 10 == 0 or position == stop):
                    print(out.name, position, "/", len(order), flush=True)
                    gc.collect()

            if not final:
                return
            results.sort(key=lambda r: r["model_rank"])
            summary: Record = _rank(results)
            # Retest winners in a fresh timing window, separately from
            # discovery. Preserve the discovery ranks even when clocks move.
            confirmations: Record = {}
            for winner in sorted({s["winner"] for s in summary.values()}):
                confirmations[str(winner)] = compare(
                    rows[winner - 1], max(512, pairs), seed + 100000 + winner
                )
            report: Record = {
                **manifest,
                "summary": summary,
                "confirmations": confirmations,
                "attempted": len(rows),
                "timed": sum("wall" in r for r in results),
                "ranking": [
                    {k: v for k, v in r.items() if k.endswith("_rank")} for r in results
                ],
            }
            programs._write(out / "report.json", report)
            print(out, summary, flush=True)


def study(out: Path, seed: int, pairs: int) -> None:
    # Kineto and the driver retain device-side tracing state beyond a
    # module's lifetime. On the 8-GiB SM86 system an uninterrupted run
    # began dropping CUDA events after ~300 distinct graph captures.
    # Bound each process lifetime, not the set of schedules measured.
    size: int = 128
    command: str = shlex.join(sys.orig_argv)
    count: int = len(programs._read(out / "catalog.json")["rows"])
    order: list[int] = np.random.default_rng(seed).permutation(count).tolist()
    for start in range(0, count, size):
        stop: int = min(start + size, count)
        if stop == count:
            _worker(out, seed, pairs, start, stop, command)
            break
        if all(
            (out / "observations" / f"{i + 1:04d}.json").exists()
            for i in order[start:stop]
        ):
            continue
        worker: BaseProcess = multiprocessing.get_context("spawn").Process(
            target=_worker, args=(out, seed, pairs, start, stop, command)
        )
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(
                f"{out}: measurement wave {start}:{stop} exited {worker.exitcode}"
            )


def arguments() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group(
        required=True
    )
    mode.add_argument("--gpu")
    mode.add_argument("--constraints", type=Path)
    mode.add_argument("--published", action="store_true", help="time a frozen catalog")
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--strategy", choices=PANELS, default="pack_tile_recompute")
    parser.add_argument("--sequence", type=int, choices=(128, 512), default=128)
    parser.add_argument("--pairs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1224)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    return args


def main() -> None:
    args: argparse.Namespace = arguments()
    fixtures.prepare(run.ASSETS, ("stories",))
    if not args.published:
        target: ConstraintIR = (
            load_constraints(args.constraints)
            if args.constraints
            else compile_constraints(args.gpu)
        )
        publish(args.out, target, args.sequence, args.strategy)
    if not args.publish_only:
        study(args.out, args.seed, args.pairs)


if __name__ == "__main__":
    main()
