"""Backward saved-tensor rules used by the minimal IR."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .core import DType, GraphIR, OpSpec, OperatorKey, TensorSpec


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


@dataclass(frozen=True)
class AuxiliarySaveSpec:
    """A saved tensor created inside an operator and absent from graph outputs."""

    name: str
    shape_kind: AuxiliaryShapeKind
    input_index: int
    axes: tuple[int, ...]
    keepdims: bool
    dtype: DType

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("auxiliary save name must be non-empty")
        if self.input_index < 0:
            raise ValueError("auxiliary input index must be non-negative")

    def materialize(self, op: OpSpec, graph: GraphIR) -> TensorSpec:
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
                f"{op.id}: auxiliary {self.name!r} has invalid axes {self.axes} "
                f"for rank {rank}"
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


class EvidenceLevel(str, Enum):
    RUNTIME_VERIFIED = "runtime_verified"
    SOURCE_DERIVED = "source_derived"
    THEORETICAL = "theoretical"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RuleEvidence:
    level: EvidenceLevel
    probe_name: str
    framework_version: str
    model_framework_version: str
    source_locations: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class BackwardSaveRule:
    operator: OperatorKey
    saved_tensors: tuple[SavedTensorSelector, ...] = ()
    auxiliary_saves: tuple[AuxiliarySaveSpec, ...] = ()
    evidence: RuleEvidence | None = None

    def resolve_tensor_ids(self, op: OpSpec) -> tuple[str, ...]:
        resolved: list[str] = []
        for selector in self.saved_tensors:
            values = op.inputs if selector.source is SaveSource.INPUT else op.outputs
            if selector.index >= len(values):
                raise RuleResolutionError(
                    f"{op.id}: rule {self.operator} references missing "
                    f"{selector.label()}"
                )
            resolved.append(values[selector.index])
        return tuple(resolved)


class RuleResolutionError(ValueError):
    """Raised when an op and its backward rule are incompatible."""


class UnknownOperatorRule(KeyError):
    """Raised when strict simulation encounters an unregistered operator."""


class OperatorRuleRegistry:
    def __init__(self, rules: Iterable[BackwardSaveRule] = ()) -> None:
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
