"""Backward saved-tensor rules used by the minimal IR."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .core import (
    DType,
    GraphIR,
    OpSpec,
    OperatorKey,
    TensorSpec,
)


class SaveSource(str, Enum):
    INPUT = "input"
    OUTPUT = "output"


@dataclass(frozen=True)
class SavedTensorSelector:
    source: SaveSource
    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("saved tensor selector index must be non-negative")

    def label(self) -> str:
        return f"{self.source.value}[{self.index}]"


class AuxiliaryShapeKind(str, Enum):
    REDUCE_INPUT = "reduce_input"
    EXPRESSION = "expression"


@dataclass(frozen=True)
class ShapeDimensionReference:
    """One dimension read from an operator input or output tensor."""

    source: SaveSource
    tensor_index: int
    axis: int

    def __post_init__(self) -> None:
        if self.tensor_index < 0:
            raise ValueError("shape tensor index must be non-negative")

    def resolve(self, op: OpSpec, graph: GraphIR) -> int:
        tensor_ids = op.inputs if self.source is SaveSource.INPUT else op.outputs
        if self.tensor_index >= len(tensor_ids):
            raise RuleResolutionError(
                f"{op.id}: shape expression references missing "
                f"{self.source.value}[{self.tensor_index}]"
            )
        tensor = graph.tensor(tensor_ids[self.tensor_index])
        axis = self.axis if self.axis >= 0 else len(tensor.shape) + self.axis
        if axis < 0 or axis >= len(tensor.shape):
            raise RuleResolutionError(
                f"{op.id}: shape expression axis {self.axis} is invalid for "
                f"{self.source.value}[{self.tensor_index}] rank {len(tensor.shape)}"
            )
        return tensor.shape[axis]


@dataclass(frozen=True)
class ShapeDimension:
    """A product of referenced dimensions and a positive integer constant."""

    factors: tuple[ShapeDimensionReference, ...] = ()
    constant: int = 1

    def __post_init__(self) -> None:
        if self.constant < 0:
            raise ValueError("shape dimension constant must be non-negative")

    def resolve(self, op: OpSpec, graph: GraphIR) -> int:
        value = self.constant
        for factor in self.factors:
            value *= factor.resolve(op, graph)
        return value


@dataclass(frozen=True)
class AuxiliarySaveSpec:
    """A saved tensor created inside an operator and absent from graph outputs."""

    name: str
    shape_kind: AuxiliaryShapeKind
    input_index: int
    axes: tuple[int, ...]
    keepdims: bool
    dtype: DType
    dimensions: tuple[ShapeDimension, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("auxiliary save name must be non-empty")
        if self.input_index < 0:
            raise ValueError("auxiliary input index must be non-negative")
        if (
            self.shape_kind is AuxiliaryShapeKind.EXPRESSION
            and not self.dimensions
        ):
            raise ValueError("expression auxiliary must define dimensions")

    def materialize(self, op: OpSpec, graph: GraphIR) -> TensorSpec:
        if self.shape_kind is AuxiliaryShapeKind.EXPRESSION:
            shape = tuple(
                dimension.resolve(op, graph)
                for dimension in self.dimensions
            )
        else:
            if self.input_index >= len(op.inputs):
                raise RuleResolutionError(
                    f"{op.id}: auxiliary {self.name!r} references missing "
                    f"input[{self.input_index}]"
                )
            source = graph.tensor(op.inputs[self.input_index])
            rank = len(source.shape)
            normalized_axes = {
                axis if axis >= 0 else rank + axis
                for axis in self.axes
            }
            if any(axis < 0 or axis >= rank for axis in normalized_axes):
                raise RuleResolutionError(
                    f"{op.id}: auxiliary {self.name!r} has invalid axes "
                    f"{self.axes} for rank {rank}"
                )
            if self.shape_kind is not AuxiliaryShapeKind.REDUCE_INPUT:
                raise RuleResolutionError(
                    f"{op.id}: unsupported auxiliary shape rule {self.shape_kind}"
                )
            if self.keepdims:
                shape = tuple(
                    1 if axis in normalized_axes else dim
                    for axis, dim in enumerate(source.shape)
                )
            else:
                shape = tuple(
                    dim
                    for axis, dim in enumerate(source.shape)
                    if axis not in normalized_axes
                )
        return TensorSpec(
            id=f"{op.id}::saved::{self.name}",
            shape=shape,
            dtype=self.dtype,
        )


@dataclass(frozen=True)
class BackwardSaveRule:
    operator: OperatorKey
    saved_tensors: tuple[SavedTensorSelector, ...] = ()
    auxiliary_saves: tuple[AuxiliarySaveSpec, ...] = ()
    saved_tensor_dependencies: tuple[tuple[int, ...], ...] = ()
    auxiliary_dependencies: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if (
            self.saved_tensor_dependencies
            and len(self.saved_tensor_dependencies) != len(self.saved_tensors)
        ):
            raise ValueError(
                "saved tensor dependencies must align with saved tensors"
            )
        if (
            self.auxiliary_dependencies
            and len(self.auxiliary_dependencies) != len(self.auxiliary_saves)
        ):
            raise ValueError(
                "auxiliary dependencies must align with auxiliary saves"
            )

    def resolve_tensor_ids(
        self,
        op: OpSpec,
        graph: GraphIR | None = None,
    ) -> tuple[str, ...]:
        resolved: list[str] = []
        for position, selector in enumerate(self.saved_tensors):
            if (
                graph is not None
                and self.saved_tensor_dependencies
                and not self._needs_any_input_gradient(
                    op,
                    graph,
                    self.saved_tensor_dependencies[position],
                )
            ):
                continue
            values = op.inputs if selector.source is SaveSource.INPUT else op.outputs
            if selector.index >= len(values):
                raise RuleResolutionError(
                    f"{op.id}: rule {self.operator} references missing "
                    f"{selector.label()}"
                )
            resolved.append(values[selector.index])
        return tuple(resolved)

    def active_saved_tensors(
        self,
        op: OpSpec,
        graph: GraphIR,
    ) -> tuple[SavedTensorSelector, ...]:
        if not self.saved_tensor_dependencies:
            return self.saved_tensors
        return tuple(
            selector
            for position, selector in enumerate(self.saved_tensors)
            if self._needs_any_input_gradient(
                op,
                graph,
                self.saved_tensor_dependencies[position],
            )
        )

    @staticmethod
    def _needs_any_input_gradient(
        op: OpSpec,
        graph: GraphIR,
        dependencies: tuple[int, ...],
    ) -> bool:
        return any(
            index < len(op.inputs)
            and graph.tensor(op.inputs[index]).requires_grad
            for index in dependencies
        )

    def materialize_auxiliary_saves(
        self,
        op: OpSpec,
        graph: GraphIR,
    ) -> tuple[TensorSpec, ...]:
        result = []
        for position, auxiliary in enumerate(self.auxiliary_saves):
            if (
                self.auxiliary_dependencies
                and not self._needs_any_input_gradient(
                    op,
                    graph,
                    self.auxiliary_dependencies[position],
                )
            ):
                continue
            result.append(auxiliary.materialize(op, graph))
        return tuple(result)


class RuleResolutionError(ValueError):
    """Raised when an op and its backward rule are incompatible."""


class UnknownOperatorRule(KeyError):
    """Raised when strict simulation encounters an unregistered operator."""


class OperatorRuleRegistry:
    def __init__(
        self,
        rules: Iterable[BackwardSaveRule] = (),
    ) -> None:
        self._rules: dict[OperatorKey, BackwardSaveRule] = {}
        for rule in rules:
            self.register(rule)

    def register(self, rule: BackwardSaveRule) -> None:
        if rule.operator in self._rules:
            raise ValueError(f"duplicate operator rule {rule.operator}")
        self._rules[rule.operator] = rule

    def require(self, operator: OperatorKey) -> BackwardSaveRule:
        try:
            return self._rules[operator]
        except KeyError as exc:
            raise UnknownOperatorRule(str(operator)) from exc

    def rules(self) -> tuple[BackwardSaveRule, ...]:
        return tuple(self._rules[key] for key in sorted(self._rules, key=str))
