"""Saved-tensor probes for real MindSpore PyNative operator execution."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class OperatorProbeCase:
    name: str
    function: Callable[..., Any]
    args: tuple[Any, ...]
    grad_positions: int | tuple[int, ...]
    weights: tuple[Any, ...] = ()


def _pointer(tensor: Any) -> int:
    try:
        return int(tensor.data_ptr())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0


def _tensor_meta(tensor: Any) -> dict[str, Any]:
    return {
        "shape": [int(dim) for dim in tensor.shape],
        "dtype": str(tensor.dtype),
        "numel": int(tensor.size),
        "nbytes": int(tensor.nbytes),
    }


def _flatten_tensors(value: Any) -> list[Any]:
    from mindspore import Tensor

    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        result: list[Any] = []
        for item in value:
            result.extend(_flatten_tensors(item))
        return result
    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(_flatten_tensors(item))
        return result
    return []


def probe_saved_tensors(case: OperatorProbeCase) -> dict[str, Any]:
    """Execute one real forward/backward and record pack/unpack hook events.

    The pack hook stores a NumPy copy instead of retaining the original Tensor;
    this follows MindSpore's saved-hook contract and keeps pointer matching from
    accidentally extending the original storage lifetime.
    """

    import mindspore as ms
    from mindspore import Tensor

    packed: list[dict[str, Any]] = []
    unpack_order: list[int] = []

    def pack_hook(tensor: Any) -> tuple[Any, Any, int]:
        index = len(packed)
        packed.append({**_tensor_meta(tensor), "_pointer": _pointer(tensor)})
        return tensor.asnumpy(), tensor.dtype, index

    def unpack_hook(payload: tuple[Any, Any, int]) -> Any:
        array, dtype, index = payload
        unpack_order.append(index)
        return Tensor(array, dtype=dtype)

    def forward(*args: Any) -> Any:
        with ms.saved_tensors_hooks(pack_hook, unpack_hook):
            return case.function(*args)

    grad_fn = ms.value_and_grad(
        forward,
        grad_position=case.grad_positions,
        weights=case.weights or None,
    )
    output, _ = grad_fn(*case.args)
    ms.runtime.synchronize()

    operands = case.args + case.weights
    operand_pointers = {
        _pointer(tensor): f"input[{index}]"
        for index, tensor in enumerate(operands)
        if _pointer(tensor)
    }
    output_pointers = {
        _pointer(tensor): f"output[{index}]"
        for index, tensor in enumerate(_flatten_tensors(output))
        if _pointer(tensor)
    }
    auxiliary_index = 0
    for record in packed:
        pointer = record.pop("_pointer")
        selector = operand_pointers.get(pointer) or output_pointers.get(pointer)
        if selector is None:
            selector = f"auxiliary[{auxiliary_index}]"
            auxiliary_index += 1
        record["selector"] = selector

    return {
        "name": case.name,
        "saved_tensors": packed,
        "unpack_order": unpack_order,
        "fully_consumed": sorted(unpack_order) == list(range(len(packed))),
        "backward_completed": True,
    }


def build_mindformers_probe_cases() -> tuple[OperatorProbeCase, ...]:
    """Build small cases using the operators called by MindFormers PyNative."""

    import numpy as np
    import mindspore as ms
    from mindspore import Tensor, mint, ops
    from mindformers.pynative.layers.activation import FusedSwiGlu, SiLU
    from mindformers.pynative.layers.layer_norm import FusedRMSNorm
    from mindformers.pynative.layers.linear import Linear

    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4) / 4)
    y = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4) / 7 + 1)
    weight = Tensor(np.arange(12, dtype=np.float32).reshape(4, 3) / 9)
    swiglu_x = Tensor(np.arange(16, dtype=np.float32).reshape(2, 8) / 7 - 1)

    rms_norm = FusedRMSNorm(4, compute_dtype=ms.float32)
    rms_norm.reset_parameter()
    linear = Linear(
        4,
        3,
        compute_dtype="float32",
        params_dtype="float32",
        bias=True,
    )
    linear.reset_parameter()

    return (
        OperatorProbeCase("mindspore.mint.add", mint.add, (x, y), (0, 1)),
        OperatorProbeCase("mindspore.mint.mul", mint.mul, (x, y), (0, 1)),
        OperatorProbeCase(
            "mindspore.mint.matmul",
            mint.matmul,
            (x, weight),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.reshape",
            lambda value: mint.reshape(value, (4, 2)),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.transpose",
            lambda value: mint.transpose(value, 0, 1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.ops.cast",
            lambda value: ops.cast(value, ms.float16),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.softmax",
            lambda value: mint.softmax(value, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase("mindformers.SiLU", SiLU(), (x,), 0),
        OperatorProbeCase(
            "mindformers.FusedSwiGlu",
            lambda value: FusedSwiGlu()(value, -1),
            (swiglu_x,),
            0,
        ),
        OperatorProbeCase(
            "mindformers.FusedRMSNorm",
            rms_norm,
            (x,),
            0,
            tuple(rms_norm.trainable_params()),
        ),
        OperatorProbeCase(
            "mindformers.Linear",
            linear,
            (x,),
            0,
            tuple(linear.trainable_params()),
        ),
    )


def git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None
