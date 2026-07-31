"""Minimal graph IR and operator-rule interfaces."""

from .core import (
    DType,
    GraphIR,
    GraphValidationError,
    OperatorKey,
    OpSpec,
    TensorRole,
    TensorSpec,
)
from .liveness import ForwardLiveness, ForwardSnapshot, simulate_forward_liveness
from .operator_rules import (
    AuxiliarySaveSpec,
    AuxiliaryShapeKind,
    BackwardSaveRule,
    EvidenceLevel,
    OperatorRuleRegistry,
    RuleEvidence,
    SavedTensorSelector,
    SaveSource,
)

__all__ = [
    "AuxiliarySaveSpec",
    "AuxiliaryShapeKind",
    "BackwardSaveRule",
    "DType",
    "EvidenceLevel",
    "ForwardLiveness",
    "ForwardSnapshot",
    "GraphIR",
    "GraphValidationError",
    "OperatorKey",
    "OperatorRuleRegistry",
    "OpSpec",
    "RuleEvidence",
    "SavedTensorSelector",
    "SaveSource",
    "TensorRole",
    "TensorSpec",
    "simulate_forward_liveness",
]
