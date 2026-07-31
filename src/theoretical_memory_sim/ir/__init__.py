"""Minimal graph IR and operator-rule interfaces."""

from .core import (
    DType,
    GraphIR,
    GraphValidationError,
    OperatorKey,
    OpSpec,
    RetainUntil,
    RetentionKind,
    ScopeKind,
    ScopeSpec,
    TensorRetention,
    TensorRole,
    TensorSpec,
)
from .liveness import ForwardLiveness, ForwardSnapshot, simulate_forward_liveness
from .operator_rules import (
    AuxiliarySaveSpec,
    AuxiliaryShapeKind,
    BackwardSaveRule,
    OperatorRuleRegistry,
    SavedTensorSelector,
    SaveSource,
    ShapeDimension,
    ShapeDimensionReference,
)

__all__ = [
    "AuxiliarySaveSpec",
    "AuxiliaryShapeKind",
    "BackwardSaveRule",
    "DType",
    "ForwardLiveness",
    "ForwardSnapshot",
    "GraphIR",
    "GraphValidationError",
    "OperatorKey",
    "OperatorRuleRegistry",
    "OpSpec",
    "RetainUntil",
    "RetentionKind",
    "SavedTensorSelector",
    "SaveSource",
    "ScopeKind",
    "ScopeSpec",
    "ShapeDimension",
    "ShapeDimensionReference",
    "TensorRole",
    "TensorRetention",
    "TensorSpec",
    "simulate_forward_liveness",
]
