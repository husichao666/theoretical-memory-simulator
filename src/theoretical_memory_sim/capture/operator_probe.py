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


def build_mindspore_operator_probe_cases() -> tuple[OperatorProbeCase, ...]:
    """Build every independently differentiable rule probe.

    Non-differentiable/source operators (``arange``, ``histc``, ``ne``,
    integer ``floor_divide``, ``ones`` and ``zeros``) are covered by
    empty rules and therefore intentionally have no backward probe.
    """

    import numpy as np
    import mindspore as ms
    from mindspore import Tensor, mint, ops
    from mindspore.ops.auto_generate import GroupedMatmul
    from mindspore.ops.operations.nn_ops import FlashAttentionScore

    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4) / 4)
    y = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4) / 7 + 1)
    weight = Tensor(np.arange(12, dtype=np.float32).reshape(4, 3) / 9)
    rms_weight = Tensor(np.ones(4, dtype=np.float32))
    swiglu_x = Tensor(np.arange(16, dtype=np.float32).reshape(2, 8) / 7 - 1)
    gather_index = Tensor(np.array([[0, 1, 1, 0], [1, 0, 0, 1]], np.int32))
    row_index = Tensor(np.array([1, 0], np.int32))
    rng = np.random.default_rng(1)
    query = Tensor(rng.normal(size=(1, 4, 8, 16)).astype(np.float32))
    key = Tensor(rng.normal(size=(1, 4, 8, 16)).astype(np.float32))
    value = Tensor(rng.normal(size=(1, 4, 8, 16)).astype(np.float32))
    attention_mask = Tensor(np.triu(np.ones((1, 1, 8, 8), np.uint8), 1))
    flash_attention = FlashAttentionScore(
        head_num=4,
        scale_value=0.25,
        pre_tokens=2147483647,
        next_tokens=0,
        input_layout="BNSD",
        sparse_mode=0,
    )
    grouped_x = Tensor(rng.normal(size=(6, 8)).astype(np.float32))
    grouped_weight = Tensor(rng.normal(size=(2, 8, 12)).astype(np.float32))
    group_list = Tensor(np.array([2, 6], np.int64))
    grouped_matmul = GroupedMatmul(split_item=3, group_type=0)

    return (
        OperatorProbeCase(
            "mindspore.mint.add.TensorTensor",
            mint.add,
            (x, y),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.add.TensorScalar",
            lambda operand: mint.add(operand, 2.0),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.cat",
            lambda left, right: mint.cat((left, right), dim=0),
            (x, y),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.Tensor.contiguous",
            lambda operand: operand.transpose(0, 1).contiguous(),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.cos", mint.cos, (x,), 0),
        OperatorProbeCase(
            "mindspore.mint.cumsum",
            lambda operand: mint.cumsum(operand, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.div.TensorTensor",
            mint.div,
            (x, y),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.div.TensorScalar",
            lambda operand: mint.div(operand, 2.0),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.exp", mint.exp, (x,), 0),
        OperatorProbeCase(
            "mindspore.mint.gather",
            lambda operand, index: mint.gather(operand, 0, index),
            (x, gather_index),
            (0,),
        ),
        OperatorProbeCase(
            "mindspore.Tensor.__getitem__",
            lambda operand, index: operand[index],
            (x, row_index),
            (0,),
        ),
        OperatorProbeCase(
            "mindspore.mint.index_select",
            lambda operand, index: mint.index_select(operand, 0, index),
            (x, row_index),
            (0,),
        ),
        OperatorProbeCase("mindspore.mint.log", mint.log, (x,), 0),
        OperatorProbeCase(
            "mindspore.mint.matmul",
            mint.matmul,
            (x, weight),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.max.dim",
            lambda operand: mint.max(operand, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.mul.TensorTensor",
            mint.mul,
            (x, y),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.mul.TensorScalar",
            lambda operand: mint.mul(operand, 2.0),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.neg", mint.neg, (x,), 0),
        OperatorProbeCase(
            "mindspore.mint.ones_like",
            mint.ones_like,
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.outer",
            mint.outer,
            (
                Tensor(np.arange(4, dtype=np.float32) / 4 + 1),
                Tensor(np.arange(3, dtype=np.float32) / 3 + 1),
            ),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.remainder.TensorScalar",
            lambda operand: mint.remainder(operand, 2.0),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.Tensor.repeat",
            lambda operand: operand.repeat(2, 1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.reshape",
            lambda value: mint.reshape(value, (4, 2)),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.Tensor.select",
            lambda operand: operand.select(0, 1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.transpose",
            lambda value: mint.transpose(value, 0, 1),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.sigmoid", mint.sigmoid, (x,), 0),
        OperatorProbeCase("mindspore.mint.sin", mint.sin, (x,), 0),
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
        OperatorProbeCase(
            "mindspore.mint.sort",
            lambda operand: mint.sort(operand, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.split.size",
            lambda operand: mint.split(operand, 1, dim=0),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.split.sections",
            lambda operand: mint.split(operand, [1, 1], dim=0),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.sub", mint.sub, (x, y), (0, 1)),
        OperatorProbeCase(
            "mindspore.mint.sum",
            lambda operand: mint.sum(operand, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.topk",
            lambda operand: mint.topk(operand, 2, dim=-1),
            (x,),
            0,
        ),
        OperatorProbeCase("mindspore.mint.tril", mint.tril, (x,), 0),
        OperatorProbeCase(
            "mindspore.mint.unsqueeze",
            lambda operand: mint.unsqueeze(operand, 0),
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.Tensor.__getitem__.slice",
            lambda operand: operand[:, 1:3],
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.ops.rms_norm",
            lambda value, scale: ops.rms_norm(value, scale, 1e-6)[0],
            (x, rms_weight),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.ops.swiglu",
            lambda value: ops.swiglu(value, -1),
            (swiglu_x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.mint.nn.functional.silu",
            mint.nn.functional.silu,
            (x,),
            0,
        ),
        OperatorProbeCase(
            "mindspore.ops.FlashAttentionScore",
            lambda q, k, v, mask: flash_attention(
                q,
                k,
                v,
                attn_mask=mask,
            ),
            (query, key, value, attention_mask),
            (0, 1, 2),
        ),
        OperatorProbeCase(
            "mindspore.ops.GroupedMatmul",
            lambda operand, group_weight, groups: grouped_matmul(
                [operand],
                [group_weight],
                None,
                None,
                None,
                None,
                None,
                groups,
            )[0],
            (grouped_x, grouped_weight, group_list),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.mint.nn.functional.linear",
            mint.nn.functional.linear,
            (x, weight.transpose(0, 1)),
            (0, 1),
        ),
        OperatorProbeCase(
            "mindspore.Tensor.masked_fill",
            lambda operand, mask: operand.masked_fill(mask, 0.0),
            (
                x,
                Tensor(
                    np.array(
                        [[True, False, False, True],
                         [False, True, False, True]],
                        np.bool_,
                    )
                ),
            ),
            (0,),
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
