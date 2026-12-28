"""Driver behavior for physical CUDA rows, including hosts without a GPU."""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from proofline.compiler.specialization import cuda_runtime as runtime


class _Driver:
    CUdevice_attribute = SimpleNamespace(
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN=1
    )
    CUfunction_attribute = SimpleNamespace(
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=2
    )
    CUstream = int

    def __init__(self) -> None:
        self.queries: list[int] = []
        self.grants: list[tuple[int, int]] = []
        self.launches: list[tuple[int, int, int]] = []
        self.context: int = 1
        self.error: int = 0

    def cuCtxGetCurrent(self) -> tuple[int, int]:
        return 0, self.context

    def cuDeviceGetAttribute(self, attribute: int, device: int) -> tuple[int, int]:
        assert attribute == 1
        self.queries.append(device)
        return 0, 96 * 1024

    def cuFuncSetAttribute(
        self, function: int, attribute: int, value: int
    ) -> tuple[int]:
        assert attribute == 2
        self.grants.append((function, value))
        return (self.error,)

    def cuLaunchKernel(self, function: int, *args: Any) -> tuple[int]:
        self.launches.append((function, args[6], args[7]))
        return (0,)


def test_shared_rows_raise_the_grant_once_per_loaded_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver: _Driver = _Driver()
    stream: SimpleNamespace = SimpleNamespace(cuda_stream=71)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(runtime, "_cuda_driver", lambda: driver)
    monkeypatch.setattr(
        runtime, "_cuda_optin_limit", cache(runtime._cuda_optin_limit.__wrapped__)
    )
    monkeypatch.setattr(runtime, "_cuda_grants", {})
    monkeypatch.setattr(
        runtime,
        "_cuda_functions",
        {(ctx, "source", torch.float32, 0): (ctx, ctx * 10) for ctx in (1, 2)},
    )
    x: Any = SimpleNamespace(
        get_device=lambda: 3,
        device=torch.device("cuda", 3),
        dtype=torch.float32,
        data_ptr=lambda: 100,
        new_empty=lambda _: SimpleNamespace(data_ptr=lambda: 200),
    )

    def run(size: int) -> None:
        runtime._cuda_run("source", (x,), (1,), (), 1, 1024, shared_bytes=size)

    assert runtime._cuda_row_fits(x, 12256, 24000, 32)
    assert runtime._cuda_row_fits(x, 128256, 1024, 32)
    run(49152)
    assert not driver.queries and not driver.grants
    run(65536)
    stream.cuda_stream = 72
    run(81920)
    run(65536)
    driver.context = 2
    run(65536)
    assert driver.queries == [3]
    assert driver.grants == [(10, 65536), (10, 81920), (20, 65536)]
    assert driver.launches == [
        (10, 49152, 71),
        (10, 65536, 71),
        (10, 81920, 72),
        (10, 65536, 72),
        (20, 65536, 72),
    ]

    # A mismatched static target fails before launch. A failed
    # cuFuncSetAttribute must retain the previous successful grant.
    assert not runtime._cuda_row_fits(x, 24576, 65536, 32)
    with pytest.raises(RuntimeError, match=r"cuda:3 requests 98432 .*98304 bytes"):
        run(98432)
    driver.error = 701
    with pytest.raises(RuntimeError, match=r"cuda:3 requests 98304 .*98304 bytes: 701"):
        run(98304)
    assert len(driver.launches) == 5
    driver.error = 0
    run(65536)
    run(98304)
    assert driver.grants[3:] == [(20, 98304), (20, 98304)]
    assert driver.launches[5:] == [(20, 65536, 72), (20, 98304, 72)]
