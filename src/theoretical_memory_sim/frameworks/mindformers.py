"""MindSpore primitive rules used by the MindFormers DeepSeekV3 path.

Cells are hierarchy containers, so this adapter registers only primitive and
function calls. Rules are data-driven: operators with no saved tensors use the
empty default, while only non-empty selectors and auxiliary saves are listed.
"""

from __future__ import annotations

from theoretical_memory_sim.ir import (
    AuxiliarySaveSpec,
    BackwardSaveRule,
    OperatorKey,
    OperatorRuleRegistry,
    SavedTensorSelector,
    SaveSource,
)


MINT_ADD = OperatorKey("mindspore", "mint.add.TensorTensor")
MINT_ADD_SCALAR = OperatorKey("mindspore", "mint.add.TensorScalar")
MINT_ARANGE = OperatorKey("mindspore", "mint.arange")
MINT_ARGSORT = OperatorKey("mindspore", "mint.argsort")
MINT_CAT = OperatorKey("mindspore", "mint.cat")
MINT_CONTIGUOUS = OperatorKey("mindspore", "Tensor.contiguous")
MINT_COS = OperatorKey("mindspore", "mint.cos")
MINT_CUMSUM = OperatorKey("mindspore", "mint.cumsum")
MINT_DIV = OperatorKey("mindspore", "mint.div.TensorTensor")
MINT_DIV_SCALAR = OperatorKey("mindspore", "mint.div.TensorScalar")
MINT_EXP = OperatorKey("mindspore", "mint.exp")
MINT_FLOOR_DIVIDE = OperatorKey("mindspore", "mint.floor_divide")
MINT_GATHER = OperatorKey("mindspore", "mint.gather")
MINT_HISTC = OperatorKey("mindspore", "mint.histc")
MINT_INDEX = OperatorKey("mindspore", "Tensor.__getitem__")
MINT_INDEX_SELECT = OperatorKey("mindspore", "mint.index_select")
MINT_LOG = OperatorKey("mindspore", "mint.log")
MINT_MATMUL = OperatorKey("mindspore", "mint.matmul")
MINT_MAX_DIM = OperatorKey("mindspore", "mint.max.dim")
MINT_MUL = OperatorKey("mindspore", "mint.mul.TensorTensor")
MINT_MUL_SCALAR = OperatorKey("mindspore", "mint.mul.TensorScalar")
MINT_NE = OperatorKey("mindspore", "mint.ne")
MINT_NEG = OperatorKey("mindspore", "mint.neg")
MINT_ONES = OperatorKey("mindspore", "mint.ones")
MINT_ONES_LIKE = OperatorKey("mindspore", "mint.ones_like")
MINT_OUTER = OperatorKey("mindspore", "mint.outer")
MINT_REMAINDER_SCALAR = OperatorKey(
    "mindspore",
    "mint.remainder.TensorScalar",
)
MINT_REPEAT = OperatorKey("mindspore", "Tensor.repeat")
MINT_RESHAPE = OperatorKey("mindspore", "mint.reshape")
MINT_SELECT = OperatorKey("mindspore", "Tensor.select")
MINT_SIGMOID = OperatorKey("mindspore", "mint.sigmoid")
MINT_SILU = OperatorKey("mindspore", "mint.nn.functional.silu")
MINT_SIN = OperatorKey("mindspore", "mint.sin")
MINT_SLICE = OperatorKey("mindspore", "Tensor.__getitem__.slice")
MINT_SOFTMAX = OperatorKey("mindspore", "mint.softmax")
MINT_SORT = OperatorKey("mindspore", "mint.sort")
MINT_SPLIT = OperatorKey("mindspore", "mint.split.size")
MINT_SPLIT_WITH_SIZE = OperatorKey("mindspore", "mint.split.sections")
MINT_SUB = OperatorKey("mindspore", "mint.sub")
MINT_SUM = OperatorKey("mindspore", "mint.sum")
MINT_TOPK = OperatorKey("mindspore", "mint.topk")
MINT_TRANSPOSE = OperatorKey("mindspore", "mint.transpose")
MINT_TRIL = OperatorKey("mindspore", "mint.tril")
MINT_UNSQUEEZE = OperatorKey("mindspore", "mint.unsqueeze")
MINT_ZEROS = OperatorKey("mindspore", "mint.zeros")
TENSOR_SETITEM = OperatorKey("mindspore", "Tensor.__setitem__")
TENSOR_SETITEM_TENSOR_INDEX = OperatorKey(
    "mindspore",
    "Tensor.__setitem__.TensorIndex",
)
TENSOR_SCATTER_INPLACE = OperatorKey("mindspore", "Tensor.scatter_")
TENSOR_ADD_INPLACE = OperatorKey("mindspore", "Tensor.add_")
OPS_CAST = OperatorKey("mindspore", "ops.cast")
OPS_FLASH_ATTENTION_SCORE = OperatorKey(
    "mindspore",
    "ops.FlashAttentionScore",
)
OPS_GROUPED_MATMUL = OperatorKey("mindspore", "ops.GroupedMatmul")
OPS_LINEAR = OperatorKey("mindspore", "mint.nn.functional.linear")
OPS_MASKED_FILL = OperatorKey("mindspore", "Tensor.masked_fill")
OPS_RMS_NORM = OperatorKey("mindspore", "ops.rms_norm")
OPS_SWIGLU = OperatorKey("mindspore", "ops.swiglu")


_ALL_OPERATORS = (
    MINT_ADD,
    MINT_ADD_SCALAR,
    MINT_ARANGE,
    MINT_ARGSORT,
    MINT_CAT,
    MINT_CONTIGUOUS,
    MINT_COS,
    MINT_CUMSUM,
    MINT_DIV,
    MINT_DIV_SCALAR,
    MINT_EXP,
    MINT_FLOOR_DIVIDE,
    MINT_GATHER,
    MINT_HISTC,
    MINT_INDEX,
    MINT_INDEX_SELECT,
    MINT_LOG,
    MINT_MATMUL,
    MINT_MAX_DIM,
    MINT_MUL,
    MINT_MUL_SCALAR,
    MINT_NE,
    MINT_NEG,
    MINT_ONES,
    MINT_ONES_LIKE,
    MINT_OUTER,
    MINT_REMAINDER_SCALAR,
    MINT_REPEAT,
    MINT_RESHAPE,
    MINT_SELECT,
    MINT_SIGMOID,
    MINT_SILU,
    MINT_SIN,
    MINT_SLICE,
    MINT_SOFTMAX,
    MINT_SORT,
    MINT_SPLIT,
    MINT_SPLIT_WITH_SIZE,
    MINT_SUB,
    MINT_SUM,
    MINT_TOPK,
    MINT_TRANSPOSE,
    MINT_TRIL,
    MINT_UNSQUEEZE,
    MINT_ZEROS,
    TENSOR_SETITEM,
    TENSOR_SETITEM_TENSOR_INDEX,
    TENSOR_SCATTER_INPLACE,
    TENSOR_ADD_INPLACE,
    OPS_CAST,
    OPS_FLASH_ATTENTION_SCORE,
    OPS_GROUPED_MATMUL,
    OPS_LINEAR,
    OPS_MASKED_FILL,
    OPS_RMS_NORM,
    OPS_SWIGLU,
)

_I0 = SavedTensorSelector(SaveSource.INPUT, 0)
_I1 = SavedTensorSelector(SaveSource.INPUT, 1)
_I2 = SavedTensorSelector(SaveSource.INPUT, 2)
_I3 = SavedTensorSelector(SaveSource.INPUT, 3)
_O0 = SavedTensorSelector(SaveSource.OUTPUT, 0)
_O1 = SavedTensorSelector(SaveSource.OUTPUT, 1)
_O2 = SavedTensorSelector(SaveSource.OUTPUT, 2)
_O3 = SavedTensorSelector(SaveSource.OUTPUT, 3)

# Operators absent from this table have an empty saved-tensor set.
_SAVED_TENSORS = {
    MINT_COS: (_I0,),
    MINT_DIV: (_I1, _O0),
    MINT_EXP: (_O0,),
    MINT_GATHER: (_I0, _I1),
    MINT_INDEX: (_I1,),
    MINT_INDEX_SELECT: (_I1,),
    MINT_LOG: (_I0,),
    MINT_MATMUL: (_I0, _I1),
    MINT_MAX_DIM: (_O1,),
    MINT_MUL: (_I0, _I1),
    MINT_OUTER: (_I0, _I1),
    MINT_SIGMOID: (_O0,),
    MINT_SILU: (_I0,),
    MINT_SIN: (_I0,),
    MINT_SOFTMAX: (_O0,),
    MINT_SORT: (_O1,),
    MINT_TOPK: (_O1,),
    OPS_FLASH_ATTENTION_SCORE: (
        _I0,
        _I1,
        _I2,
        _I3,
        _O0,
        _O1,
        _O2,
        _O3,
    ),
    OPS_GROUPED_MATMUL: (_I0, _I1, _I2),
    OPS_LINEAR: (_I0, _I1),
    OPS_MASKED_FILL: (_I1,),
    OPS_RMS_NORM: (_I0, _I1, _O1),
    OPS_SWIGLU: (_I0,),
    TENSOR_SETITEM_TENSOR_INDEX: (_I1, _I2),
    TENSOR_SCATTER_INPLACE: (_I1,),
}

_SAVED_TENSOR_DEPENDENCIES = {
    MINT_COS: ((0,),),
    MINT_DIV: ((0, 1), (1,)),
    MINT_EXP: ((0,),),
    MINT_GATHER: ((0,), (0,)),
    MINT_INDEX: ((0,),),
    MINT_INDEX_SELECT: ((0,),),
    MINT_LOG: ((0,),),
    MINT_MATMUL: ((1,), (0,)),
    MINT_MAX_DIM: ((0,),),
    MINT_MUL: ((1,), (0,)),
    MINT_OUTER: ((1,), (0,)),
    MINT_SIGMOID: ((0,),),
    MINT_SILU: ((0,),),
    MINT_SIN: ((0,),),
    MINT_SOFTMAX: ((0,),),
    MINT_SORT: ((0,),),
    MINT_TOPK: ((0,),),
    OPS_FLASH_ATTENTION_SCORE: ((0, 1, 2),) * 8,
    OPS_GROUPED_MATMUL: ((1,), (0,), (0, 1)),
    OPS_LINEAR: ((1,), (0,)),
    OPS_MASKED_FILL: ((0,),),
    OPS_RMS_NORM: ((1,), (0,), (0, 1)),
    OPS_SWIGLU: ((0,),),
    TENSOR_SETITEM_TENSOR_INDEX: ((0, 2), (0, 2)),
}

_AUXILIARY_SAVES: dict[OperatorKey, tuple[AuxiliarySaveSpec, ...]] = {}

def mindspore_pynative_operator_rules() -> tuple[BackwardSaveRule, ...]:
    """Return the complete rule set for the profiled single-card path."""

    return tuple(
        BackwardSaveRule(
            operator=operator,
            saved_tensors=_SAVED_TENSORS.get(operator, ()),
            auxiliary_saves=_AUXILIARY_SAVES.get(operator, ()),
            saved_tensor_dependencies=_SAVED_TENSOR_DEPENDENCIES.get(
                operator,
                (),
            ),
        )
        for operator in _ALL_OPERATORS
    )


def build_mindspore_operator_registry() -> OperatorRuleRegistry:
    return OperatorRuleRegistry(mindspore_pynative_operator_rules())


__all__ = [
    name
    for name in globals()
    if name.startswith(("MINT_", "OPS_"))
] + [
    "build_mindspore_operator_registry",
    "mindspore_pynative_operator_rules",
]
