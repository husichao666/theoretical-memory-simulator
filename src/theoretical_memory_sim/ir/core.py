"""A deliberately small, framework-neutral graph IR.

The first implementation keeps shapes concrete and models logical tensors
rather than allocator/storage details.  Operators are stored in execution
order, while their inputs and outputs also define the data-flow graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import prod


class DType(str, Enum):
    BOOL = "bool"
    UINT8 = "uint8"
    INT32 = "int32"
    INT64 = "int64"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"

    @property
    def byte_width(self) -> int:
        return {
            DType.BOOL: 1,
            DType.UINT8: 1,
            DType.INT32: 4,
            DType.INT64: 8,
            DType.FLOAT16: 2,
            DType.BFLOAT16: 2,
            DType.FLOAT32: 4,
        }[self]


class TensorRole(str, Enum):
    INPUT = "input"
    PARAMETER = "parameter"
    ACTIVATION = "activation"
    OUTPUT = "output"


@dataclass(frozen=True)
class OperatorKey:
    """Stable lookup key for a framework/operator-specific backward rule."""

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

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("tensor id must be non-empty")
        if any(dim < 0 for dim in self.shape):
            raise ValueError(f"tensor {self.id!r} has a negative dimension")

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype.byte_width


@dataclass(frozen=True)
class OpSpec:
    id: str
    operator: OperatorKey
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("op id must be non-empty")
        if not self.outputs:
            raise ValueError(f"op {self.id!r} must have at least one output")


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
