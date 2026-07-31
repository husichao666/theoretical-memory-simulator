"""Capture a real MindSpore PyNative execution as a logical ``GraphIR``.

MindSpore 2.10 sends many ``mint`` operators through PyBoost, bypassing
``Primitive.__call__``.  The capture layer therefore wraps the public
operator functions, Tensor methods, and fused primitive classes used by
DeepSeekV3. Cells are recorded only as scopes and never become IR operators.
"""

from __future__ import annotations

import sys
import weakref
from collections import Counter
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from functools import wraps
from types import ModuleType
from typing import Any, Callable

from theoretical_memory_sim.frameworks import mindformers as mf
from theoretical_memory_sim.ir import (
    DType,
    GraphIR,
    OperatorKey,
    OperatorRuleRegistry,
    OpSpec,
    RetainUntil,
    RetentionKind,
    ScopeKind,
    ScopeSpec,
    TensorRetention,
    TensorRole,
    TensorSpec,
    simulate_forward_liveness,
)


class CaptureError(RuntimeError):
    """Raised when an execution cannot be represented faithfully."""


@dataclass(frozen=True)
class SavedTensorObservation:
    selector: str
    tensor_id: str | None
    shape: tuple[int, ...]
    dtype: DType


@dataclass(frozen=True)
class CapturedOp:
    spec: OpSpec
    source: str
    run_op_name: str
    scope: tuple[str, ...]
    saved_tensors: tuple[SavedTensorObservation, ...]


@dataclass(frozen=True)
class CaptureValidation:
    graph: GraphIR
    captured_ops: tuple[CapturedOp, ...]
    liveness: Any
    actual_saved_tensor_ids: tuple[str, ...]
    predicted_saved_tensor_ids: tuple[str, ...]
    missing_saved_tensor_ids: tuple[str, ...]
    unexpected_saved_tensor_ids: tuple[str, ...]
    per_op_rule_mismatches: tuple[dict[str, Any], ...]
    unowned_saved_tensors: tuple[dict[str, Any], ...]

    @property
    def saved_tensor_sets_match(self) -> bool:
        return not any(
            (
                self.missing_saved_tensor_ids,
                self.unexpected_saved_tensor_ids,
                self.unowned_saved_tensors,
            )
        )


@dataclass
class _TensorBinding:
    reference: Callable[[], Any]
    tensor_id: str


@dataclass(frozen=True)
class _SavedRaw:
    object_id: int
    pointer: int
    shape: tuple[int, ...]
    dtype: DType


@dataclass(frozen=True)
class _PendingFunctionAlias:
    pointer: int
    shape: tuple[int, ...]
    dtype: DType
    tensor_id: str


@dataclass
class _PendingCall:
    operator: OperatorKey
    source: str
    run_op_name: str
    input_tensors: tuple[Any, ...]
    input_ids: tuple[str, ...]
    scope: tuple[str, ...]
    saved: list[_SavedRaw]


@dataclass
class _ActiveFunctionScope:
    scope_id: str
    name: str
    parent_id: str | None
    first_op_index: int
    forward_code: Any
    context: Any
    local_tensor_ids: set[str]
    context_tensor_ids: set[str]


Resolver = Callable[
    [tuple[Any, ...], dict[str, Any]],
    tuple[OperatorKey, str],
]


@dataclass(frozen=True)
class _Target:
    source: str
    value: Any
    resolver: Resolver
    mutation: bool = False


def _fixed(operator: OperatorKey, run_op_name: str) -> Resolver:
    def resolve(
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
    ) -> tuple[OperatorKey, str]:
        return operator, run_op_name

    return resolve


def _binary(
    tensor_operator: OperatorKey,
    scalar_operator: OperatorKey,
    run_op_name: str,
) -> Resolver:
    def resolve(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[OperatorKey, str]:
        tensors = _flatten_tensors(args) + _flatten_tensors(kwargs)
        operator = tensor_operator if len(tensors) >= 2 else scalar_operator
        return operator, run_op_name

    return resolve


def _split(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[OperatorKey, str]:
    split_size = args[1] if len(args) > 1 else kwargs.get(
        "split_size_or_sections"
    )
    if isinstance(split_size, (tuple, list)):
        return mf.MINT_SPLIT_WITH_SIZE, "SplitWithSizeView"
    return mf.MINT_SPLIT, "SplitTensorView"


def _getitem(
    args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> tuple[OperatorKey, str]:
    index = args[1] if len(args) > 1 else None
    if _flatten_tensors(index):
        return mf.MINT_INDEX, "aclnnIndex"
    values = index if isinstance(index, tuple) else (index,)
    if any(isinstance(value, slice) for value in values):
        return mf.MINT_SLICE, "SliceExtView"
    return mf.MINT_SELECT, "SelectExtView"


def _setitem(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[OperatorKey, str]:
    tensors = _flatten_tensors(args) + _flatten_tensors(kwargs)
    if len(tensors) >= 3:
        return mf.TENSOR_SETITEM_TENSOR_INDEX, "aclnnInplaceIndexPut"
    return mf.TENSOR_SETITEM, "SelectExtView"


_VIEW_OPERATORS = {
    mf.MINT_RESHAPE,
    mf.MINT_TRANSPOSE,
    mf.MINT_SELECT,
    mf.MINT_SPLIT,
    mf.MINT_SPLIT_WITH_SIZE,
    mf.MINT_UNSQUEEZE,
    mf.MINT_SLICE,
}


def _flatten_tensors(value: Any) -> list[Any]:
    try:
        from mindspore import Tensor
    except ImportError:
        return []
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


def _pointer(tensor: Any) -> int:
    try:
        return int(tensor.data_ptr())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0


def _dtype(dtype: Any) -> DType:
    normalized = str(dtype).replace("mindspore.", "").lower()
    normalized = {
        "bool_": "bool",
        "float": "float32",
        "double": "float64",
        "half": "float16",
    }.get(normalized, normalized)
    try:
        return DType(normalized)
    except ValueError as exc:
        raise CaptureError(f"unsupported MindSpore dtype {dtype!s}") from exc


def _weak_reference(tensor: Any) -> Callable[[], Any]:
    try:
        return weakref.ref(tensor)
    except TypeError:
        return lambda: tensor


def _mindspore_targets() -> tuple[_Target, ...]:
    from mindspore import Tensor, mint, ops
    from mindspore.ops.auto_generate import GroupedMatmul
    from mindspore.ops.operations.nn_ops import FlashAttentionScore

    functions = (
        _Target(
            "mint.add",
            mint.add,
            _binary(mf.MINT_ADD, mf.MINT_ADD_SCALAR, "AddExt"),
        ),
        _Target("mint.arange", mint.arange, _fixed(mf.MINT_ARANGE, "Arange")),
        _Target("mint.cat", mint.cat, _fixed(mf.MINT_CAT, "Concat")),
        _Target("mint.concat", mint.concat, _fixed(mf.MINT_CAT, "Concat")),
        _Target("mint.cos", mint.cos, _fixed(mf.MINT_COS, "Cos")),
        _Target(
            "mint.cumsum",
            mint.cumsum,
            _fixed(mf.MINT_CUMSUM, "CumsumExt"),
        ),
        _Target(
            "mint.div",
            mint.div,
            _binary(mf.MINT_DIV, mf.MINT_DIV_SCALAR, "Div"),
        ),
        _Target("mint.exp", mint.exp, _fixed(mf.MINT_EXP, "Exp")),
        _Target(
            "mint.floor_divide",
            mint.floor_divide,
            _fixed(mf.MINT_FLOOR_DIVIDE, "FloorDivScalar"),
        ),
        _Target("mint.gather", mint.gather, _fixed(mf.MINT_GATHER, "GatherD")),
        _Target("mint.histc", mint.histc, _fixed(mf.MINT_HISTC, "HistcExt")),
        _Target(
            "mint.index_select",
            mint.index_select,
            _fixed(mf.MINT_INDEX_SELECT, "IndexSelect"),
        ),
        _Target("mint.log", mint.log, _fixed(mf.MINT_LOG, "Log")),
        _Target(
            "mint.matmul",
            mint.matmul,
            _fixed(mf.MINT_MATMUL, "MatMulExt"),
        ),
        _Target("mint.max", mint.max, _fixed(mf.MINT_MAX_DIM, "MaxDim")),
        _Target(
            "mint.mul",
            mint.mul,
            _binary(mf.MINT_MUL, mf.MINT_MUL_SCALAR, "Mul"),
        ),
        _Target("mint.ne", mint.ne, _fixed(mf.MINT_NE, "NotEqual")),
        _Target("mint.neg", mint.neg, _fixed(mf.MINT_NEG, "Neg")),
        _Target("mint.ones", mint.ones, _fixed(mf.MINT_ONES, "Ones")),
        _Target(
            "mint.ones_like",
            mint.ones_like,
            _fixed(mf.MINT_ONES_LIKE, "OnesLikeExt"),
        ),
        _Target("mint.outer", mint.outer, _fixed(mf.MINT_OUTER, "Outer")),
        _Target(
            "mint.remainder",
            mint.remainder,
            _fixed(mf.MINT_REMAINDER_SCALAR, "RemainderTensorScalar"),
        ),
        _Target(
            "mint.reshape",
            mint.reshape,
            _fixed(mf.MINT_RESHAPE, "Reshape"),
        ),
        _Target(
            "mint.sigmoid",
            mint.sigmoid,
            _fixed(mf.MINT_SIGMOID, "Sigmoid"),
        ),
        _Target("mint.sin", mint.sin, _fixed(mf.MINT_SIN, "Sin")),
        _Target(
            "mint.softmax",
            mint.softmax,
            _fixed(mf.MINT_SOFTMAX, "Softmax"),
        ),
        _Target("mint.sort", mint.sort, _fixed(mf.MINT_SORT, "ArgSort")),
        _Target(
            "mint.argsort",
            mint.argsort,
            _fixed(mf.MINT_ARGSORT, "ArgSort"),
        ),
        _Target("mint.split", mint.split, _split),
        _Target(
            "mint.select",
            mint.select,
            _fixed(mf.MINT_SELECT, "SelectExtView"),
        ),
        _Target("mint.sub", mint.sub, _fixed(mf.MINT_SUB, "SubExt")),
        _Target("mint.sum", mint.sum, _fixed(mf.MINT_SUM, "SumExt")),
        _Target("mint.topk", mint.topk, _fixed(mf.MINT_TOPK, "TopkExt")),
        _Target("mint.tile", mint.tile, _fixed(mf.MINT_REPEAT, "Tile")),
        _Target(
            "mint.permute",
            mint.permute,
            _fixed(mf.MINT_TRANSPOSE, "TransposeView"),
        ),
        _Target(
            "mint.transpose",
            mint.transpose,
            _fixed(mf.MINT_TRANSPOSE, "TransposeExtView"),
        ),
        _Target("mint.tril", mint.tril, _fixed(mf.MINT_TRIL, "TrilExt")),
        _Target(
            "mint.unsqueeze",
            mint.unsqueeze,
            _fixed(mf.MINT_UNSQUEEZE, "ExpandDimsView"),
        ),
        _Target("mint.zeros", mint.zeros, _fixed(mf.MINT_ZEROS, "Zeros")),
        _Target(
            "mint.nn.functional.silu",
            mint.nn.functional.silu,
            _fixed(mf.MINT_SILU, "Silu"),
        ),
        _Target(
            "mint.nn.functional.linear",
            mint.nn.functional.linear,
            _fixed(mf.OPS_LINEAR, "Dense"),
        ),
        _Target("ops.cast", ops.cast, _fixed(mf.OPS_CAST, "Cast")),
        _Target("ops.add", ops.add, _fixed(mf.MINT_ADD, "AddExt")),
        _Target("ops.arange", ops.arange, _fixed(mf.MINT_ARANGE, "Arange")),
        _Target("ops.cat", ops.cat, _fixed(mf.MINT_CAT, "Concat")),
        _Target("ops.concat", ops.concat, _fixed(mf.MINT_CAT, "Concat")),
        _Target("ops.cumsum", ops.cumsum, _fixed(mf.MINT_CUMSUM, "CumsumExt")),
        _Target("ops.div", ops.div, _fixed(mf.MINT_DIV, "Div")),
        _Target(
            "ops.floor_divide",
            ops.floor_divide,
            _fixed(mf.MINT_FLOOR_DIVIDE, "FloorDivScalar"),
        ),
        _Target("ops.gather", ops.gather, _fixed(mf.MINT_GATHER, "GatherD")),
        _Target("ops.histc", ops.histc, _fixed(mf.MINT_HISTC, "HistcExt")),
        _Target(
            "ops.index_select",
            ops.index_select,
            _fixed(mf.MINT_INDEX_SELECT, "IndexSelect"),
        ),
        _Target("ops.max", ops.max, _fixed(mf.MINT_MAX_DIM, "MaxDim")),
        _Target("ops.mul", ops.mul, _fixed(mf.MINT_MUL, "Mul")),
        _Target("ops.ones", ops.ones, _fixed(mf.MINT_ONES, "Ones")),
        _Target(
            "ops.ones_like",
            ops.ones_like,
            _fixed(mf.MINT_ONES_LIKE, "OnesLikeExt"),
        ),
        _Target("ops.outer", ops.outer, _fixed(mf.MINT_OUTER, "Outer")),
        _Target(
            "ops.remainder",
            ops.remainder,
            _fixed(mf.MINT_REMAINDER_SCALAR, "RemainderTensorScalar"),
        ),
        _Target("ops.reshape", ops.reshape, _fixed(mf.MINT_RESHAPE, "Reshape")),
        _Target(
            "ops.softmax",
            ops.softmax,
            _fixed(mf.MINT_SOFTMAX, "Softmax"),
        ),
        _Target("ops.sort", ops.sort, _fixed(mf.MINT_SORT, "ArgSort")),
        _Target(
            "ops.argsort",
            ops.argsort,
            _fixed(mf.MINT_ARGSORT, "ArgSort"),
        ),
        _Target("ops.split", ops.split, _split),
        _Target("ops.sub", ops.sub, _fixed(mf.MINT_SUB, "SubExt")),
        _Target("ops.sum", ops.sum, _fixed(mf.MINT_SUM, "SumExt")),
        _Target("ops.tile", ops.tile, _fixed(mf.MINT_REPEAT, "Tile")),
        _Target(
            "ops.permute",
            ops.permute,
            _fixed(mf.MINT_TRANSPOSE, "TransposeView"),
        ),
        _Target("ops.topk", ops.topk, _fixed(mf.MINT_TOPK, "TopkExt")),
        _Target(
            "ops.transpose",
            ops.transpose,
            _fixed(mf.MINT_TRANSPOSE, "TransposeExtView"),
        ),
        _Target("ops.tril", ops.tril, _fixed(mf.MINT_TRIL, "TrilExt")),
        _Target(
            "ops.unsqueeze",
            ops.unsqueeze,
            _fixed(mf.MINT_UNSQUEEZE, "ExpandDimsView"),
        ),
        _Target(
            "ops.expand_dims",
            ops.expand_dims,
            _fixed(mf.MINT_UNSQUEEZE, "ExpandDimsView"),
        ),
        _Target("ops.zeros", ops.zeros, _fixed(mf.MINT_ZEROS, "Zeros")),
        _Target("ops.dense", ops.dense, _fixed(mf.OPS_LINEAR, "Dense")),
        _Target(
            "ops.rms_norm",
            ops.rms_norm,
            _fixed(mf.OPS_RMS_NORM, "RmsNorm"),
        ),
        _Target("ops.swiglu", ops.swiglu, _fixed(mf.OPS_SWIGLU, "Swiglu")),
    )
    tensor_methods = (
        _Target("Tensor.__getitem__", Tensor.__getitem__, _getitem),
        _Target(
            "Tensor.__setitem__",
            Tensor.__setitem__,
            _setitem,
            mutation=True,
        ),
        _Target(
            "Tensor.__add__",
            Tensor.__add__,
            _fixed(mf.MINT_ADD, "tensor.add"),
        ),
        _Target(
            "Tensor.__radd__",
            Tensor.__radd__,
            _fixed(mf.MINT_ADD, "tensor.add"),
        ),
        _Target(
            "Tensor.__sub__",
            Tensor.__sub__,
            _fixed(mf.MINT_SUB, "SubExt"),
        ),
        _Target(
            "Tensor.__mul__",
            Tensor.__mul__,
            _binary(mf.MINT_MUL, mf.MINT_MUL_SCALAR, "tensor.mul"),
        ),
        _Target(
            "Tensor.__rmul__",
            Tensor.__rmul__,
            _binary(mf.MINT_MUL, mf.MINT_MUL_SCALAR, "tensor.mul"),
        ),
        _Target(
            "Tensor.__truediv__",
            Tensor.__truediv__,
            _binary(mf.MINT_DIV, mf.MINT_DIV_SCALAR, "tensor.div"),
        ),
        _Target(
            "Tensor.__floordiv__",
            Tensor.__floordiv__,
            _fixed(mf.MINT_FLOOR_DIVIDE, "FloorDivScalar"),
        ),
        _Target(
            "Tensor.__mod__",
            Tensor.__mod__,
            _fixed(mf.MINT_REMAINDER_SCALAR, "tensor.__mod__"),
        ),
        _Target(
            "Tensor.__ne__",
            Tensor.__ne__,
            _fixed(mf.MINT_NE, "NotEqual"),
        ),
        _Target(
            "Tensor.__neg__",
            Tensor.__neg__,
            _fixed(mf.MINT_NEG, "Neg"),
        ),
        _Target(
            "Tensor.reshape",
            Tensor.reshape,
            _fixed(mf.MINT_RESHAPE, "tensor.reshape"),
        ),
        _Target(
            "Tensor.transpose",
            Tensor.transpose,
            _fixed(mf.MINT_TRANSPOSE, "TransposeView"),
        ),
        _Target(
            "Tensor.contiguous",
            Tensor.contiguous,
            _fixed(mf.MINT_CONTIGUOUS, "Contiguous"),
        ),
        _Target(
            "Tensor.select",
            Tensor.select,
            _fixed(mf.MINT_SELECT, "SelectExtView"),
        ),
        _Target(
            "Tensor.repeat",
            Tensor.repeat,
            _fixed(mf.MINT_REPEAT, "Tile"),
        ),
        _Target(
            "Tensor.sum",
            Tensor.sum,
            _fixed(mf.MINT_SUM, "tensor.sum"),
        ),
        _Target(
            "Tensor.unsqueeze",
            Tensor.unsqueeze,
            _fixed(mf.MINT_UNSQUEEZE, "tensor.unsqueeze"),
        ),
        _Target(
            "Tensor.masked_fill",
            Tensor.masked_fill,
            _fixed(mf.OPS_MASKED_FILL, "tensor.masked_fill"),
        ),
        _Target(
            "Tensor.astype",
            Tensor.astype,
            _fixed(mf.OPS_CAST, "Cast"),
        ),
        _Target("Tensor.split", Tensor.split, _split),
        _Target(
            "Tensor.topk",
            Tensor.topk,
            _fixed(mf.MINT_TOPK, "TopkExt"),
        ),
        _Target(
            "Tensor.argsort",
            Tensor.argsort,
            _fixed(mf.MINT_ARGSORT, "ArgSort"),
        ),
        _Target(
            "Tensor.permute",
            Tensor.permute,
            _fixed(mf.MINT_TRANSPOSE, "TransposeView"),
        ),
        _Target(
            "Tensor.scatter_",
            Tensor.scatter_,
            _fixed(mf.TENSOR_SCATTER_INPLACE, "tensor.scatter_"),
            mutation=True,
        ),
        _Target(
            "Tensor.add_",
            Tensor.add_,
            _fixed(mf.TENSOR_ADD_INPLACE, "tensor.add_"),
            mutation=True,
        ),
    )
    fused_classes = (
        _Target(
            "FlashAttentionScore.__call__",
            FlashAttentionScore.__call__,
            _fixed(mf.OPS_FLASH_ATTENTION_SCORE, "FlashAttentionScore"),
        ),
        _Target(
            "GroupedMatmul.__call__",
            GroupedMatmul.__call__,
            _fixed(mf.OPS_GROUPED_MATMUL, "GroupedMatmul"),
        ),
    )
    return functions + tensor_methods + fused_classes


class MindSporeModelIRCapture(AbstractContextManager["MindSporeModelIRCapture"]):
    """Capture one eager model execution and its saved-tensor events."""

    def __init__(
        self,
        name: str,
        root_cell: Any | None = None,
        op_observer: Callable[[CapturedOp], None] | None = None,
    ) -> None:
        if not name:
            raise ValueError("capture name must be non-empty")
        self.name = name
        self._root_cell = root_cell
        self._op_observer = op_observer
        self._tensor_counter = 0
        self._op_counter = 0
        self._scope_counter = 0
        self._bindings: dict[int, _TensorBinding] = {}
        self._pending_function_aliases: list[_PendingFunctionAlias] = []
        self._tensors: list[TensorSpec] = []
        self._tensor_index: dict[str, int] = {}
        self._graph_inputs: list[str] = []
        self._registered: dict[int, tuple[str, TensorRole]] = {}
        self._captured_ops: list[CapturedOp] = []
        self._function_scopes: list[ScopeSpec] = []
        self._retentions: list[TensorRetention] = []
        self._active_function_scopes: list[_ActiveFunctionScope] = []
        self._pending_stack: list[_PendingCall] = []
        self._scope: list[str] = []
        self._unowned_saved: list[_SavedRaw] = []
        self._patches: list[tuple[Any, str, Any]] = []
        self._active = False
        self._operator_depth = 0

    def register_input(self, name: str, tensor: Any) -> None:
        self._register_external(name, tensor, TensorRole.INPUT)

    def register_parameter(self, name: str, tensor: Any) -> None:
        self._register_external(name, tensor, TensorRole.PARAMETER)

    def _register_external(
        self,
        name: str,
        tensor: Any,
        role: TensorRole,
    ) -> None:
        if not name:
            raise ValueError("registered tensor name must be non-empty")
        self._registered[id(tensor)] = (name, role)

    def __enter__(self) -> MindSporeModelIRCapture:
        if self._active:
            raise CaptureError("capture context cannot be re-entered")
        self._active = True
        self._install_operator_patches()
        self._install_cell_scope_patch()
        self._install_autograd_function_patches()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for owner, attribute, original in reversed(self._patches):
            setattr(owner, attribute, original)
        self._patches.clear()
        self._active = False
        if self._pending_stack:
            raise CaptureError("operator call stack became unbalanced")
        if self._active_function_scopes:
            raise CaptureError("custom autograd scope stack became unbalanced")
        return None

    def observe_saved_tensor(self, tensor: Any) -> None:
        raw = _SavedRaw(
            object_id=id(tensor),
            pointer=_pointer(tensor),
            shape=tuple(int(dim) for dim in tensor.shape),
            dtype=_dtype(tensor.dtype),
        )
        if self._pending_stack:
            self._pending_stack[-1].saved.append(raw)
        else:
            self._unowned_saved.append(raw)

    @property
    def captured_ops(self) -> tuple[CapturedOp, ...]:
        return tuple(self._captured_ops)

    def build_graph(self, outputs: Any) -> GraphIR:
        output_ids = tuple(
            dict.fromkeys(
                self._current_tensor_id(tensor)
                for tensor in _flatten_tensors(outputs)
            )
        )
        if not output_ids:
            raise CaptureError("captured model returned no Tensor output")
        for tensor_id in output_ids:
            index = self._tensor_index[tensor_id]
            tensor = self._tensors[index]
            if tensor.role not in {TensorRole.PARAMETER, TensorRole.CONSTANT}:
                self._tensors[index] = replace(tensor, role=TensorRole.OUTPUT)
        return GraphIR(
            name=self.name,
            tensors=tuple(self._tensors),
            ops=tuple(captured.spec for captured in self._captured_ops),
            inputs=tuple(self._graph_inputs),
            outputs=output_ids,
            scopes=tuple(self._function_scopes),
            retentions=tuple(dict.fromkeys(self._retentions)),
        )

    def validate(
        self,
        graph: GraphIR,
        registry: OperatorRuleRegistry,
    ) -> CaptureValidation:
        predicted: set[str] = set()
        actual: set[str] = set()
        mismatches: list[dict[str, Any]] = []

        for captured in self._captured_ops:
            rule = registry.require(captured.spec.operator)
            expected = [
                selector.label()
                for selector in rule.active_saved_tensors(
                    captured.spec,
                    graph,
                )
            ]
            expected.extend(
                f"auxiliary[{index}]"
                for index, _ in enumerate(
                    rule.materialize_auxiliary_saves(captured.spec, graph)
                )
            )
            observed = [
                observation.selector for observation in captured.saved_tensors
            ]
            if observed != expected:
                mismatches.append(
                    {
                        "op_id": captured.spec.id,
                        "operator": str(captured.spec.operator),
                        "expected": expected,
                        "actual": observed,
                    }
                )
            predicted.update(
                captured.spec.saved_for_backward
                if captured.spec.saved_for_backward is not None
                else rule.resolve_tensor_ids(captured.spec, graph)
            )
            actual.update(
                observation.tensor_id
                for observation in captured.saved_tensors
                if observation.tensor_id is not None
            )
            for observation in captured.saved_tensors:
                if not observation.selector.startswith("auxiliary["):
                    continue
                index = int(
                    observation.selector.removeprefix("auxiliary[").removesuffix("]")
                )
                if index < len(rule.auxiliary_saves):
                    actual.add(
                        rule.auxiliary_saves[index]
                        .materialize(captured.spec, graph)
                        .id
                    )

        persistent_storage_ids = {
            tensor.effective_storage_id
            for tensor in graph.tensors
            if tensor.role in {TensorRole.PARAMETER, TensorRole.CONSTANT}
        }
        persistent = {
            tensor.id
            for tensor in graph.tensors
            if tensor.role in {TensorRole.PARAMETER, TensorRole.CONSTANT}
            or tensor.effective_storage_id in persistent_storage_ids
        }
        predicted -= persistent
        actual -= persistent
        for op in graph.ops:
            if op.saved_for_backward is not None:
                continue
            rule = registry.require(op.operator)
            predicted.update(
                auxiliary.id
                for auxiliary in rule.materialize_auxiliary_saves(op, graph)
            )
        liveness = simulate_forward_liveness(graph, registry)
        return CaptureValidation(
            graph=graph,
            captured_ops=tuple(self._captured_ops),
            liveness=liveness,
            actual_saved_tensor_ids=tuple(sorted(actual)),
            predicted_saved_tensor_ids=tuple(sorted(predicted)),
            missing_saved_tensor_ids=tuple(sorted(predicted - actual)),
            unexpected_saved_tensor_ids=tuple(sorted(actual - predicted)),
            per_op_rule_mismatches=tuple(mismatches),
            unowned_saved_tensors=tuple(
                {"shape": list(raw.shape), "dtype": raw.dtype.value}
                for raw in self._unowned_saved
            ),
        )

    def summary(self, validation: CaptureValidation) -> dict[str, Any]:
        graph = validation.graph
        operator_counts = Counter(str(op.operator) for op in graph.ops)
        run_op_counts = Counter(
            captured.run_op_name for captured in validation.captured_ops
        )
        persistent_roles = {TensorRole.PARAMETER, TensorRole.CONSTANT}
        tensor_by_id = {tensor.id: tensor for tensor in graph.tensors}
        persistent_storage_ids = {
            tensor.effective_storage_id
            for tensor in graph.tensors
            if tensor.role in persistent_roles
        }
        context_retained = {
            retention.tensor_id
            for retention in graph.retentions
            if retention.kind is RetentionKind.AUTOGRAD_CONTEXT
            and tensor_by_id[retention.tensor_id].role not in persistent_roles
            and tensor_by_id[retention.tensor_id].effective_storage_id
            not in persistent_storage_ids
        }
        modeled_backward_retained = (
            set(validation.predicted_saved_tensor_ids) | context_retained
        )
        retained_storages = {
            tensor_by_id[tensor_id].effective_storage_id:
            tensor_by_id[tensor_id].effective_storage_nbytes
            for tensor_id in modeled_backward_retained
            if tensor_id in tensor_by_id
            and tensor_by_id[tensor_id].role not in persistent_roles
            and tensor_by_id[tensor_id].effective_storage_id
            not in persistent_storage_ids
        }
        return {
            "graph": graph_to_dict(graph),
            "tensor_count": len(graph.tensors),
            "op_count": len(graph.ops),
            "graph_input_count": len(graph.inputs),
            "graph_output_count": len(graph.outputs),
            "scope_count": len(graph.scopes),
            "retention_count": len(graph.retentions),
            "scope_local_retention_count": sum(
                retention.kind is RetentionKind.SCOPE_LOCAL
                for retention in graph.retentions
            ),
            "autograd_context_retention_count": sum(
                retention.kind is RetentionKind.AUTOGRAD_CONTEXT
                for retention in graph.retentions
            ),
            "operator_counts": dict(operator_counts),
            "run_op_counts": dict(run_op_counts),
            "actual_saved_activation_count": len(
                validation.actual_saved_tensor_ids
            ),
            "predicted_saved_activation_count": len(
                validation.predicted_saved_tensor_ids
            ),
            "hook_observed_saved_activation_count": len(
                validation.actual_saved_tensor_ids
            ),
            "custom_autograd_context_retained_activation_count": len(
                context_retained
            ),
            "modeled_backward_retained_activation_count": len(
                modeled_backward_retained
            ),
            "modeled_backward_retained_storage_bytes": sum(
                retained_storages.values()
            ),
            "saved_tensor_sets_match": validation.saved_tensor_sets_match,
            "fallback_rule_mismatch_count": len(
                validation.per_op_rule_mismatches
            ),
            "missing_saved_tensor_ids": list(
                validation.missing_saved_tensor_ids
            ),
            "unexpected_saved_tensor_ids": list(
                validation.unexpected_saved_tensor_ids
            ),
            "per_op_rule_mismatches": list(
                validation.per_op_rule_mismatches
            ),
            "unowned_saved_tensors": list(validation.unowned_saved_tensors),
            "peak_activation_bytes": validation.liveness.peak_activation_bytes,
            "peak_op_id": validation.liveness.peak_op_id,
        }

    def _install_operator_patches(self) -> None:
        from mindspore import Tensor
        from mindspore.ops.auto_generate import GroupedMatmul
        from mindspore.ops.operations.nn_ops import FlashAttentionScore

        class_owners = {
            "FlashAttentionScore.__call__": FlashAttentionScore,
            "GroupedMatmul.__call__": GroupedMatmul,
        }
        for target in _mindspore_targets():
            wrapper = self._make_wrapper(target)
            if target.source.startswith("Tensor."):
                attribute = target.source.split(".", 1)[1]
                self._patch(Tensor, attribute, wrapper)
            elif target.source in class_owners:
                self._patch(class_owners[target.source], "__call__", wrapper)
            else:
                self._replace_module_aliases(target.value, wrapper)
                self._replace_cell_aliases(target.value, wrapper)

    def _install_cell_scope_patch(self) -> None:
        import mindspore as ms

        original = ms.nn.Cell.__call__

        @wraps(original)
        def traced_cell(cell: Any, *args: Any, **kwargs: Any) -> Any:
            self._scope.append(
                f"{type(cell).__module__}.{type(cell).__name__}"
            )
            try:
                return original(cell, *args, **kwargs)
            finally:
                self._scope.pop()

        self._patch(ms.nn.Cell, "__call__", traced_cell)

    def _install_autograd_function_patches(self) -> None:
        from mindspore.common._grad_function import _Function

        pending = list(_Function.__subclasses__())
        subclasses: list[type[Any]] = []
        while pending:
            subclass = pending.pop()
            subclasses.append(subclass)
            pending.extend(subclass.__subclasses__())

        for subclass in subclasses:
            descriptor = subclass.__dict__.get("forward")
            if descriptor is None:
                continue
            original = (
                descriptor.__func__
                if isinstance(descriptor, (staticmethod, classmethod))
                else descriptor
            )
            if not callable(original):
                continue

            @wraps(original)
            def traced_forward(
                context: Any,
                *args: Any,
                __original: Callable[..., Any] = original,
                __subclass: type[Any] = subclass,
                **kwargs: Any,
            ) -> Any:
                active = _ActiveFunctionScope(
                    scope_id=f"scope{self._scope_counter:04d}",
                    name=f"{__subclass.__module__}.{__subclass.__qualname__}",
                    parent_id=(
                        self._active_function_scopes[-1].scope_id
                        if self._active_function_scopes
                        else None
                    ),
                    first_op_index=len(self._captured_ops),
                    forward_code=getattr(__original, "__code__", None),
                    context=context,
                    local_tensor_ids=set(),
                    context_tensor_ids=set(),
                )
                self._scope_counter += 1
                self._active_function_scopes.append(active)
                try:
                    result = __original(context, *args, **kwargs)
                    self._observe_context_references(active)
                    self._remember_function_outputs(result)
                    return result
                finally:
                    popped = self._active_function_scopes.pop()
                    if popped is not active:
                        raise CaptureError(
                            "custom autograd scope stack became unbalanced"
                        )
                    self._finish_function_scope(active)

            self._patch_descriptor(
                subclass,
                "forward",
                staticmethod(traced_forward),
            )

    def _replace_module_aliases(self, original: Any, replacement: Any) -> None:
        for module_name, module in tuple(sys.modules.items()):
            if not module_name.startswith(("mindspore", "mindformers")):
                continue
            if not isinstance(module, ModuleType):
                continue
            for attribute, value in tuple(vars(module).items()):
                if value is original:
                    self._patch(module, attribute, replacement)

    def _replace_cell_aliases(self, original: Any, replacement: Any) -> None:
        if self._root_cell is None:
            return
        cells = [self._root_cell]
        try:
            cells.extend(
                cell
                for _, cell in self._root_cell.cells_and_names()
                if cell is not self._root_cell
            )
        except AttributeError:
            pass
        for cell in cells:
            for attribute, value in tuple(vars(cell).items()):
                if value is original:
                    self._patch(cell, attribute, replacement)

    def _patch(self, owner: Any, attribute: str, replacement: Any) -> None:
        original = getattr(owner, attribute)
        if original is replacement:
            return
        self._patches.append((owner, attribute, original))
        setattr(owner, attribute, replacement)

    def _patch_descriptor(
        self,
        owner: type[Any],
        attribute: str,
        replacement: Any,
    ) -> None:
        original = owner.__dict__.get(attribute)
        if original is None:
            raise CaptureError(
                f"cannot patch missing descriptor {owner.__name__}.{attribute}"
            )
        self._patches.append((owner, attribute, original))
        setattr(owner, attribute, replacement)

    def _make_wrapper(self, target: _Target) -> Callable[..., Any]:
        original = target.value

        @wraps(original)
        def traced(*args: Any, **kwargs: Any) -> Any:
            if self._operator_depth:
                return original(*args, **kwargs)
            operator, run_op_name = target.resolver(args, kwargs)
            input_tensors = tuple(
                _flatten_tensors(args) + _flatten_tensors(kwargs)
            )
            input_ids = tuple(
                self._current_tensor_id(tensor) for tensor in input_tensors
            )
            pending = _PendingCall(
                operator=operator,
                source=target.source,
                run_op_name=run_op_name,
                input_tensors=input_tensors,
                input_ids=input_ids,
                scope=tuple(self._scope),
                saved=[],
            )
            self._pending_stack.append(pending)
            self._operator_depth += 1
            try:
                result = original(*args, **kwargs)
            finally:
                self._operator_depth -= 1
                if self._pending_stack.pop() is not pending:
                    raise CaptureError("operator call stack became unbalanced")
            output_tensors = (
                (input_tensors[0],)
                if target.mutation
                else tuple(_flatten_tensors(result))
            )
            if not output_tensors:
                raise CaptureError(
                    f"{target.source} returned no Tensor and is not a mutation"
                )
            if not target.mutation and self._is_eliminated_call(
                operator,
                input_tensors,
                output_tensors,
            ):
                self._bind_eliminated_outputs(
                    input_tensors,
                    input_ids,
                    output_tensors,
                )
                return result
            self._finish_call(pending, output_tensors, target.mutation)
            return result

        return traced

    def _finish_call(
        self,
        pending: _PendingCall,
        output_tensors: tuple[Any, ...],
        mutation: bool,
    ) -> None:
        output_ids = tuple(
            self._new_output_tensor(tensor, pending, mutation)
            for tensor in output_tensors
        )
        op_id = f"op{self._op_counter:04d}"
        self._op_counter += 1
        spec = OpSpec(
            id=op_id,
            operator=pending.operator,
            inputs=pending.input_ids,
            outputs=output_ids,
        )
        auxiliary_index = 0
        saved: list[SavedTensorObservation] = []
        for raw in pending.saved:
            observation = self._classify_saved(
                raw,
                pending,
                output_tensors,
                output_ids,
                auxiliary_index,
            )
            saved.append(observation)
            if observation.tensor_id is None:
                auxiliary_index += 1
        spec = replace(
            spec,
            saved_for_backward=tuple(
                observation.tensor_id
                for observation in saved
                if observation.tensor_id is not None
            ),
        )
        captured = CapturedOp(
            spec=spec,
            source=pending.source,
            run_op_name=pending.run_op_name,
            scope=pending.scope,
            saved_tensors=tuple(saved),
        )
        self._captured_ops.append(captured)
        self._observe_active_function_references()
        if self._op_observer is not None:
            self._op_observer(captured)

    def _observe_active_function_references(self) -> None:
        if not self._active_function_scopes:
            return
        frames: dict[Any, Any] = {}
        frame = sys._getframe(1)
        while frame is not None:
            frames.setdefault(frame.f_code, frame)
            frame = frame.f_back
        for active in self._active_function_scopes:
            function_frame = frames.get(active.forward_code)
            if function_frame is not None:
                for value in function_frame.f_locals.values():
                    if value is active.context:
                        continue
                    active.local_tensor_ids.update(
                        self._tensor_ids_in_value(value)
                    )
            self._observe_context_references(active)

    def _observe_context_references(
        self,
        active: _ActiveFunctionScope,
    ) -> None:
        try:
            values = vars(active.context).values()
        except TypeError:
            values = ()
        for value in values:
            active.context_tensor_ids.update(
                self._tensor_ids_in_value(value)
            )

    def _tensor_ids_in_value(self, value: Any) -> set[str]:
        return {
            self._current_tensor_id(tensor)
            for tensor in _flatten_tensors(value)
        }

    def _remember_function_outputs(self, value: Any) -> None:
        for tensor in _flatten_tensors(value):
            pointer = _pointer(tensor)
            if pointer == 0:
                continue
            self._pending_function_aliases.append(
                _PendingFunctionAlias(
                    pointer=pointer,
                    shape=tuple(int(dim) for dim in tensor.shape),
                    dtype=_dtype(tensor.dtype),
                    tensor_id=self._current_tensor_id(tensor),
                )
            )

    def _finish_function_scope(
        self,
        active: _ActiveFunctionScope,
    ) -> None:
        if len(self._captured_ops) == active.first_op_index:
            return
        first = self._captured_ops[active.first_op_index].spec.id
        last = self._captured_ops[-1].spec.id
        self._function_scopes.append(
            ScopeSpec(
                id=active.scope_id,
                name=active.name,
                kind=ScopeKind.CUSTOM_AUTOGRAD,
                parent_id=active.parent_id,
                first_op_id=first,
                last_op_id=last,
            )
        )
        self._retentions.extend(
            TensorRetention(
                tensor_id=tensor_id,
                scope_id=active.scope_id,
                kind=RetentionKind.SCOPE_LOCAL,
                retain_until=RetainUntil.SCOPE_EXIT,
            )
            for tensor_id in sorted(active.local_tensor_ids)
        )
        self._retentions.extend(
            TensorRetention(
                tensor_id=tensor_id,
                scope_id=active.scope_id,
                kind=RetentionKind.AUTOGRAD_CONTEXT,
                retain_until=RetainUntil.BACKWARD,
            )
            for tensor_id in sorted(active.context_tensor_ids)
        )

    def _bind_eliminated_outputs(
        self,
        inputs: tuple[Any, ...],
        input_ids: tuple[str, ...],
        outputs: tuple[Any, ...],
    ) -> None:
        for output in outputs:
            for index, value in enumerate(inputs):
                if (
                    output is value
                    or (
                        output.dtype == value.dtype
                        and tuple(output.shape) == tuple(value.shape)
                        and _pointer(output) != 0
                        and _pointer(output) == _pointer(value)
                    )
                ):
                    self._bindings[id(output)] = _TensorBinding(
                        _weak_reference(output),
                        input_ids[index],
                    )
                    break

    def _classify_saved(
        self,
        raw: _SavedRaw,
        pending: _PendingCall,
        output_tensors: tuple[Any, ...],
        output_ids: tuple[str, ...],
        auxiliary_index: int,
    ) -> SavedTensorObservation:
        for index, tensor in enumerate(pending.input_tensors):
            if self._same_tensor(raw, tensor):
                return SavedTensorObservation(
                    f"input[{index}]",
                    pending.input_ids[index],
                    raw.shape,
                    raw.dtype,
                )
        for index, tensor in enumerate(output_tensors):
            if self._same_tensor(raw, tensor):
                return SavedTensorObservation(
                    f"output[{index}]",
                    output_ids[index],
                    raw.shape,
                    raw.dtype,
                )
        return SavedTensorObservation(
            f"auxiliary[{auxiliary_index}]",
            None,
            raw.shape,
            raw.dtype,
        )

    @staticmethod
    def _same_tensor(raw: _SavedRaw, tensor: Any) -> bool:
        if raw.object_id == id(tensor):
            return True
        return (
            raw.pointer != 0
            and raw.pointer == _pointer(tensor)
            and raw.shape == tuple(int(dim) for dim in tensor.shape)
        )

    def _current_tensor_id(self, tensor: Any) -> str:
        object_id = id(tensor)
        binding = self._bindings.get(object_id)
        if binding is not None and binding.reference() is tensor:
            return binding.tensor_id
        registered = self._registered.get(object_id)
        if registered is not None:
            name, role = registered
            tensor_id = self._unique_external_id(role.value, name)
        else:
            alias = self._take_function_output_alias(tensor)
            if alias is None:
                alias = self._find_live_tensor_alias(tensor)
            if alias is not None:
                self._bindings[object_id] = _TensorBinding(
                    _weak_reference(tensor),
                    alias,
                )
                return alias
            import mindspore as ms

            is_parameter = isinstance(tensor, ms.Parameter)
            role = (
                TensorRole.PARAMETER
                if is_parameter
                else TensorRole.CONSTANT
            )
            label = getattr(tensor, "name", "") if is_parameter else ""
            tensor_id = self._unique_external_id(
                role.value,
                label or str(self._tensor_counter),
            )
        self._append_tensor(
            tensor_id,
            tensor,
            role,
            requires_grad=(
                (
                    role is TensorRole.PARAMETER
                    and bool(getattr(tensor, "requires_grad", True))
                )
                or (
                    role is TensorRole.INPUT
                    and _dtype(tensor.dtype)
                    in {
                        DType.FLOAT16,
                        DType.BFLOAT16,
                        DType.FLOAT32,
                        DType.FLOAT64,
                        DType.COMPLEX64,
                        DType.COMPLEX128,
                    }
                )
            ),
        )
        self._graph_inputs.append(tensor_id)
        self._bindings[object_id] = _TensorBinding(
            _weak_reference(tensor),
            tensor_id,
        )
        return tensor_id

    def _take_function_output_alias(self, tensor: Any) -> str | None:
        pointer = _pointer(tensor)
        if pointer == 0:
            return None
        shape = tuple(int(dim) for dim in tensor.shape)
        dtype = _dtype(tensor.dtype)
        for index in range(len(self._pending_function_aliases) - 1, -1, -1):
            alias = self._pending_function_aliases[index]
            if (
                alias.pointer == pointer
                and alias.shape == shape
                and alias.dtype is dtype
            ):
                self._pending_function_aliases.pop(index)
                return alias.tensor_id
        return None

    def _find_live_tensor_alias(self, tensor: Any) -> str | None:
        pointer = _pointer(tensor)
        if pointer == 0:
            return None
        shape = tuple(int(dim) for dim in tensor.shape)
        dtype = tensor.dtype
        seen: set[str] = set()
        for binding in self._bindings.values():
            if binding.tensor_id in seen:
                continue
            seen.add(binding.tensor_id)
            existing = binding.reference()
            if (
                existing is not None
                and _pointer(existing) == pointer
                and tuple(int(dim) for dim in existing.shape) == shape
                and existing.dtype == dtype
            ):
                return binding.tensor_id
        return None

    def _new_output_tensor(
        self,
        tensor: Any,
        pending: _PendingCall,
        mutation: bool,
    ) -> str:
        role = TensorRole.ACTIVATION
        if mutation and pending.input_ids:
            input_role = self._tensors[
                self._tensor_index[pending.input_ids[0]]
            ].role
            if input_role is TensorRole.PARAMETER:
                role = TensorRole.PARAMETER
        requires_grad = (
            role is TensorRole.PARAMETER
            or (
                _dtype(tensor.dtype)
                in {
                    DType.FLOAT16,
                    DType.BFLOAT16,
                    DType.FLOAT32,
                    DType.FLOAT64,
                    DType.COMPLEX64,
                    DType.COMPLEX128,
                }
                and any(
                    self._tensors[self._tensor_index[tensor_id]].requires_grad
                    for tensor_id in pending.input_ids
                )
            )
        )
        tensor_id = f"t{self._tensor_counter:04d}"
        self._tensor_counter += 1
        aliases_input = mutation or pending.operator in _VIEW_OPERATORS
        if aliases_input and pending.input_ids:
            source = self._tensors[
                self._tensor_index[pending.input_ids[0]]
            ]
            storage_id = source.effective_storage_id
            storage_nbytes = source.effective_storage_nbytes
        else:
            storage_id = f"storage:{tensor_id}"
            storage_nbytes = int(tensor.nbytes)
        self._append_tensor(
            tensor_id,
            tensor,
            role,
            requires_grad=requires_grad,
            storage_id=storage_id,
            storage_nbytes=storage_nbytes,
        )
        self._bindings[id(tensor)] = _TensorBinding(
            _weak_reference(tensor),
            tensor_id,
        )
        return tensor_id

    def _append_tensor(
        self,
        tensor_id: str,
        tensor: Any,
        role: TensorRole,
        *,
        requires_grad: bool = False,
        storage_id: str | None = None,
        storage_nbytes: int | None = None,
    ) -> None:
        if tensor_id in self._tensor_index:
            raise CaptureError(f"duplicate captured tensor id {tensor_id!r}")
        self._tensor_index[tensor_id] = len(self._tensors)
        self._tensors.append(
            TensorSpec(
                id=tensor_id,
                shape=tuple(int(dim) for dim in tensor.shape),
                dtype=_dtype(tensor.dtype),
                role=role,
                requires_grad=requires_grad,
                storage_id=storage_id,
                storage_nbytes=storage_nbytes,
            )
        )

    @staticmethod
    def _is_eliminated_call(
        operator: OperatorKey,
        inputs: tuple[Any, ...],
        outputs: tuple[Any, ...],
    ) -> bool:
        if operator in _VIEW_OPERATORS:
            return False
        if all(any(output is value for value in inputs) for output in outputs):
            return True
        return all(
            any(
                output.dtype == value.dtype
                and tuple(output.shape) == tuple(value.shape)
                and _pointer(output) != 0
                and _pointer(output) == _pointer(value)
                for value in inputs
            )
            for output in outputs
        )

    def _unique_external_id(self, prefix: str, name: str) -> str:
        stem = f"{prefix}:{name}"
        tensor_id = stem
        suffix = 1
        while tensor_id in self._tensor_index:
            tensor_id = f"{stem}#{suffix}"
            suffix += 1
        return tensor_id


def graph_to_dict(graph: GraphIR) -> dict[str, Any]:
    """Return a stable JSON-serializable representation of a graph."""

    return {
        "name": graph.name,
        "tensors": [
            {
                **asdict(tensor),
                "shape": list(tensor.shape),
                "dtype": tensor.dtype.value,
                "role": tensor.role.value,
            }
            for tensor in graph.tensors
        ],
        "ops": [
            {
                "id": op.id,
                "operator": {
                    "framework": op.operator.framework,
                    "name": op.operator.name,
                    "variant": op.operator.variant,
                },
                "inputs": list(op.inputs),
                "outputs": list(op.outputs),
                "saved_for_backward": (
                    list(op.saved_for_backward)
                    if op.saved_for_backward is not None
                    else None
                ),
            }
            for op in graph.ops
        ],
        "inputs": list(graph.inputs),
        "outputs": list(graph.outputs),
        "scopes": [
            {
                **asdict(scope),
                "kind": scope.kind.value,
            }
            for scope in graph.scopes
        ],
        "retentions": [
            {
                **asdict(retention),
                "kind": retention.kind.value,
                "retain_until": retention.retain_until.value,
            }
            for retention in graph.retentions
        ],
    }


__all__ = [
    "CaptureError",
    "CaptureValidation",
    "CapturedOp",
    "MindSporeModelIRCapture",
    "SavedTensorObservation",
    "graph_to_dict",
]
