"""Runtime-verified backward save rules for MindFormers' PyNative path.

The primitive rules use MindSpore operator names because MindFormers calls
those primitives directly.  Composite rules use MindFormers Cell names.
Evidence was collected with ``scripts/probe_mindformers_operators.py``.
"""

from __future__ import annotations

from theoretical_memory_sim.ir import (
    AuxiliarySaveSpec,
    AuxiliaryShapeKind,
    BackwardSaveRule,
    DType,
    EvidenceLevel,
    OperatorKey,
    OperatorRuleRegistry,
    RuleEvidence,
    SavedTensorSelector,
    SaveSource,
)


MINT_ADD = OperatorKey("mindspore", "mint.add")
MINT_MUL = OperatorKey("mindspore", "mint.mul")
MINT_MATMUL = OperatorKey("mindspore", "mint.matmul")
MINT_RESHAPE = OperatorKey("mindspore", "mint.reshape")
MINT_TRANSPOSE = OperatorKey("mindspore", "mint.transpose")
OPS_CAST = OperatorKey("mindspore", "ops.cast")
MINT_SOFTMAX = OperatorKey("mindspore", "mint.softmax")
MF_SILU = OperatorKey("mindformers", "SiLU")
MF_FUSED_SWIGLU = OperatorKey("mindformers", "FusedSwiGlu")
MF_FUSED_RMS_NORM = OperatorKey("mindformers", "FusedRMSNorm")
MF_LINEAR = OperatorKey("mindformers", "Linear")


def _evidence(
    probe_name: str,
    *source_locations: str,
    note: str = "",
) -> RuleEvidence:
    return RuleEvidence(
        level=EvidenceLevel.RUNTIME_VERIFIED,
        probe_name=probe_name,
        framework_version="2.10.0",
        model_framework_version="1.9.0",
        source_locations=tuple(source_locations),
        note=note,
    )


def mindformers_pynative_rules() -> tuple[BackwardSaveRule, ...]:
    """Return the first runtime-verified rule set.

    Runtime probes differentiate logical graph inputs/outputs from
    operator-internal auxiliary tensors.  All floating operands were requested
    to receive gradients, matching a normal training step.
    """

    input_0 = SavedTensorSelector(SaveSource.INPUT, 0)
    input_1 = SavedTensorSelector(SaveSource.INPUT, 1)
    output_0 = SavedTensorSelector(SaveSource.OUTPUT, 0)
    return (
        BackwardSaveRule(
            MINT_ADD,
            evidence=_evidence(
                "mindspore.mint.add",
                "mindformers/pynative/transformers/transformer_layer.py:178",
            ),
        ),
        BackwardSaveRule(
            MINT_MUL,
            saved_tensors=(input_0, input_1),
            evidence=_evidence(
                "mindspore.mint.mul",
                "mindformers/pynative/transformers/mlp.py:75",
                "mindformers/pynative/transformers/mlp.py:141",
            ),
        ),
        BackwardSaveRule(
            MINT_MATMUL,
            saved_tensors=(input_0, input_1),
            evidence=_evidence(
                "mindspore.mint.matmul",
                "mindformers/pynative/layers/linear.py:96",
                "mindformers/pynative/layers/linear.py:135",
            ),
        ),
        BackwardSaveRule(
            MINT_RESHAPE,
            evidence=_evidence(
                "mindspore.mint.reshape",
                "mindformers/pynative/transformers/mlp.py:105",
                "mindformers/pynative/transformers/mlp.py:125",
            ),
        ),
        BackwardSaveRule(
            MINT_TRANSPOSE,
            evidence=_evidence(
                "mindspore.mint.transpose",
                "mindformers/pynative/layers/linear.py:97",
                "mindformers/pynative/layers/linear.py:132",
            ),
        ),
        BackwardSaveRule(
            OPS_CAST,
            evidence=_evidence(
                "mindspore.ops.cast",
                "mindformers/pynative/layers/linear.py:98",
                "mindformers/pynative/layers/linear.py:127",
            ),
        ),
        BackwardSaveRule(
            MINT_SOFTMAX,
            saved_tensors=(output_0,),
            evidence=_evidence(
                "mindspore.mint.softmax",
                "mindformers/pynative/transformers/hyper_connection.py:47",
                "mindformers/pynative/transformers/hyper_connection.py:61",
            ),
        ),
        BackwardSaveRule(
            MF_SILU,
            saved_tensors=(input_0,),
            evidence=_evidence(
                "mindformers.SiLU",
                "mindformers/pynative/layers/activation.py:223",
            ),
        ),
        BackwardSaveRule(
            MF_FUSED_SWIGLU,
            saved_tensors=(input_0,),
            evidence=_evidence(
                "mindformers.FusedSwiGlu",
                "mindformers/pynative/layers/activation.py:68",
            ),
        ),
        BackwardSaveRule(
            MF_FUSED_RMS_NORM,
            saved_tensors=(input_0, input_1),
            auxiliary_saves=(
                AuxiliarySaveSpec(
                    name="rstd",
                    shape_kind=AuxiliaryShapeKind.REDUCE_INPUT,
                    input_index=0,
                    axes=(-1,),
                    keepdims=True,
                    dtype=DType.FLOAT32,
                ),
            ),
            evidence=_evidence(
                "mindformers.FusedRMSNorm",
                "mindformers/pynative/layers/layer_norm.py:154",
                note=(
                    "saved input[1] is the RMSNorm weight; rstd is an "
                    "operator-internal FP32 tensor with last dimension reduced"
                ),
            ),
        ),
        BackwardSaveRule(
            MF_LINEAR,
            saved_tensors=(input_0, input_1),
            evidence=_evidence(
                "mindformers.Linear",
                "mindformers/pynative/layers/linear.py:135",
                note=(
                    "operands are ordered as activation, weight, optional bias; "
                    "bias is not saved"
                ),
            ),
        ),
    )


def build_mindformers_registry() -> OperatorRuleRegistry:
    return OperatorRuleRegistry(mindformers_pynative_rules())


__all__ = [
    "MF_FUSED_RMS_NORM",
    "MF_FUSED_SWIGLU",
    "MF_LINEAR",
    "MF_SILU",
    "MINT_ADD",
    "MINT_MATMUL",
    "MINT_MUL",
    "MINT_RESHAPE",
    "MINT_SOFTMAX",
    "MINT_TRANSPOSE",
    "OPS_CAST",
    "build_mindformers_registry",
    "mindformers_pynative_rules",
]
