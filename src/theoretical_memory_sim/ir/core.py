"""A deliberately small, framework-neutral graph IR.

Shapes remain concrete. Logical tensor identity is separated from the
optional backing-storage identity so views and functionalized mutations can
share one allocation. Operators are stored in execution order, while their
inputs and outputs also define the data-flow graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import prod


class DType(str, Enum):
    BOOL = "bool"
    INT8 = "int8"
    UINT8 = "uint8"
    INT16 = "int16"
    UINT16 = "uint16"
    INT32 = "int32"
    UINT32 = "uint32"
    INT64 = "int64"
    UINT64 = "uint64"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    COMPLEX64 = "complex64"
    COMPLEX128 = "complex128"

    @property
    def byte_width(self) -> int:
        return {
            DType.BOOL: 1,
            DType.INT8: 1,
            DType.UINT8: 1,
            DType.INT16: 2,
            DType.UINT16: 2,
            DType.INT32: 4,
            DType.UINT32: 4,
            DType.INT64: 8,
            DType.UINT64: 8,
            DType.FLOAT16: 2,
            DType.BFLOAT16: 2,
            DType.FLOAT32: 4,
            DType.FLOAT64: 8,
            DType.COMPLEX64: 8,
            DType.COMPLEX128: 16,
        }[self]


class TensorRole(str, Enum):
    INPUT = "input"
    PARAMETER = "parameter"
    CONSTANT = "constant"
    ACTIVATION = "activation"
    OUTPUT = "output"


class ScopeKind(str, Enum):
    CUSTOM_AUTOGRAD = "custom_autograd"


class RetentionKind(str, Enum):
    SCOPE_LOCAL = "scope_local"
    AUTOGRAD_CONTEXT = "autograd_context"


class RetainUntil(str, Enum):
    SCOPE_EXIT = "scope_exit"
    BACKWARD = "backward"


@dataclass(frozen=True)
class OperatorKey:
    """Stable lookup key for a primitive/function backward-save rule."""

    framework: str
    name: str
    variant: str = "pynative"

    def __post_init__(self) -> None:
        if not self.framework or not self.name or not self.variant:
            raise ValueError("operator key fields must be non-empty")

    def __str__(self) -> str:
        return f"{self.framework}:{self.name}:{self.variant}"


@dataclass(frozen=True)
class TensorSpec:
    id: str
    shape: tuple[int, ...]
    dtype: DType
    role: TensorRole = TensorRole.ACTIVATION
    requires_grad: bool = False
    storage_id: str | None = None
    storage_nbytes: int | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("tensor id must be non-empty")
        if any(dim < 0 for dim in self.shape):
            raise ValueError(f"tensor {self.id!r} has a negative dimension")
        if self.storage_id == "":
            raise ValueError("storage id must be non-empty when provided")
        if self.storage_nbytes is not None and self.storage_nbytes < self.nbytes:
            raise ValueError(
                f"tensor {self.id!r} storage is smaller than its logical value"
            )

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype.byte_width

    @property
    def effective_storage_id(self) -> str:
        return self.storage_id or self.id

    @property
    def effective_storage_nbytes(self) -> int:
        return self.storage_nbytes if self.storage_nbytes is not None else self.nbytes


@dataclass(frozen=True)
class OpSpec:
    id: str
    operator: OperatorKey
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    saved_for_backward: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("op id must be non-empty")
        if not self.outputs:
            raise ValueError(f"op {self.id!r} must have at least one output")


@dataclass(frozen=True)
class ScopeSpec:
    id: str
    name: str
    kind: ScopeKind
    parent_id: str | None
    first_op_id: str
    last_op_id: str

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("scope id and name must be non-empty")
        if not self.first_op_id or not self.last_op_id:
            raise ValueError("scope op boundaries must be non-empty")


@dataclass(frozen=True)
class TensorRetention:
    tensor_id: str
    scope_id: str
    kind: RetentionKind
    retain_until: RetainUntil

    def __post_init__(self) -> None:
        if not self.tensor_id or not self.scope_id:
            raise ValueError("retention tensor and scope ids must be non-empty")


class GraphValidationError(ValueError):
    """Raised when a graph violates a structural IR invariant."""


@dataclass(frozen=True)
class GraphIR:
    """A finite acyclic graph whose ``ops`` tuple is its forward order."""

    name: str
    tensors: tuple[TensorSpec, ...]
    ops: tuple[OpSpec, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    scopes: tuple[ScopeSpec, ...] = ()
    retentions: tuple[TensorRetention, ...] = ()

    def __post_init__(self) -> None:
        validate_graph(self)

    def tensor(self, tensor_id: str) -> TensorSpec:
        for tensor in self.tensors:
            if tensor.id == tensor_id:
                return tensor
        raise KeyError(tensor_id)


def validate_graph(graph: GraphIR) -> None:
    """Validate identity, references, single-producer, and topological order."""

    if not graph.name:
        raise GraphValidationError("graph name must be non-empty")

    tensors: dict[str, TensorSpec] = {}
    for tensor in graph.tensors:
        if tensor.id in tensors:
            raise GraphValidationError(f"duplicate tensor id {tensor.id!r}")
        tensors[tensor.id] = tensor

    if len(set(graph.inputs)) != len(graph.inputs):
        raise GraphValidationError("graph inputs contain duplicate tensor ids")
    if len(set(graph.outputs)) != len(graph.outputs):
        raise GraphValidationError("graph outputs contain duplicate tensor ids")
    for tensor_id in graph.inputs:
        if tensor_id not in tensors:
            raise GraphValidationError(f"unknown graph input {tensor_id!r}")
    for tensor_id in graph.outputs:
        if tensor_id not in tensors:
            raise GraphValidationError(f"unknown graph output {tensor_id!r}")

    available = set(graph.inputs)
    produced: set[str] = set()
    op_ids: set[str] = set()
    for op in graph.ops:
        if op.id in op_ids:
            raise GraphValidationError(f"duplicate op id {op.id!r}")
        op_ids.add(op.id)
        for tensor_id in op.inputs:
            if tensor_id not in tensors:
                raise GraphValidationError(
                    f"op {op.id!r} references unknown input {tensor_id!r}"
                )
            if tensor_id not in available:
                raise GraphValidationError(
                    f"op {op.id!r} reads {tensor_id!r} before it is produced"
                )
        for tensor_id in op.outputs:
            if tensor_id not in tensors:
                raise GraphValidationError(
                    f"op {op.id!r} references unknown output {tensor_id!r}"
                )
            if tensor_id in available or tensor_id in produced:
                raise GraphValidationError(
                    f"tensor {tensor_id!r} has more than one producer"
                )
            produced.add(tensor_id)
            available.add(tensor_id)
        if op.saved_for_backward is not None:
            for tensor_id in op.saved_for_backward:
                if tensor_id not in tensors:
                    raise GraphValidationError(
                        f"op {op.id!r} saves unknown tensor {tensor_id!r}"
                    )
                if tensor_id not in available:
                    raise GraphValidationError(
                        f"op {op.id!r} saves unavailable tensor {tensor_id!r}"
                    )

    undeclared = set(tensors) - set(graph.inputs) - produced
    if undeclared:
        raise GraphValidationError(
            f"tensors have neither graph-input nor op producer: {sorted(undeclared)}"
        )
    unavailable_outputs = set(graph.outputs) - available
    if unavailable_outputs:
        raise GraphValidationError(
            f"graph outputs are unavailable: {sorted(unavailable_outputs)}"
        )

    op_positions = {op.id: index for index, op in enumerate(graph.ops)}
    producer_positions = {
        tensor_id: op_positions[op.id]
        for op in graph.ops
        for tensor_id in op.outputs
    }
    scopes: dict[str, ScopeSpec] = {}
    for scope in graph.scopes:
        if scope.id in scopes:
            raise GraphValidationError(f"duplicate scope id {scope.id!r}")
        if scope.first_op_id not in op_positions:
            raise GraphValidationError(
                f"scope {scope.id!r} has unknown first op {scope.first_op_id!r}"
            )
        if scope.last_op_id not in op_positions:
            raise GraphValidationError(
                f"scope {scope.id!r} has unknown last op {scope.last_op_id!r}"
            )
        if op_positions[scope.first_op_id] > op_positions[scope.last_op_id]:
            raise GraphValidationError(
                f"scope {scope.id!r} has reversed op boundaries"
            )
        scopes[scope.id] = scope
    for scope in graph.scopes:
        if scope.parent_id is None:
            continue
        if scope.parent_id not in scopes:
            raise GraphValidationError(
                f"scope {scope.id!r} has unknown parent {scope.parent_id!r}"
            )
        parent = scopes[scope.parent_id]
        if (
            op_positions[parent.first_op_id]
            > op_positions[scope.first_op_id]
            or op_positions[parent.last_op_id]
            < op_positions[scope.last_op_id]
        ):
            raise GraphValidationError(
                f"scope {scope.id!r} lies outside its parent boundaries"
            )
    seen_retentions: set[TensorRetention] = set()
    for retention in graph.retentions:
        if retention in seen_retentions:
            raise GraphValidationError(
                f"duplicate tensor retention {retention!r}"
            )
        seen_retentions.add(retention)
        if retention.tensor_id not in tensors:
            raise GraphValidationError(
                f"retention references unknown tensor {retention.tensor_id!r}"
            )
        if retention.scope_id not in scopes:
            raise GraphValidationError(
                f"retention references unknown scope {retention.scope_id!r}"
            )
        expected_until = {
            RetentionKind.SCOPE_LOCAL: RetainUntil.SCOPE_EXIT,
            RetentionKind.AUTOGRAD_CONTEXT: RetainUntil.BACKWARD,
        }[retention.kind]
        if retention.retain_until is not expected_until:
            raise GraphValidationError(
                f"retention kind {retention.kind.value!r} must retain until "
                f"{expected_until.value!r}"
            )
        producer_position = producer_positions.get(retention.tensor_id, -1)
        if producer_position > op_positions[scopes[retention.scope_id].last_op_id]:
            raise GraphValidationError(
                f"retention references tensor {retention.tensor_id!r} "
                "produced after its scope exits"
            )
