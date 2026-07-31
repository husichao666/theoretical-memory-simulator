"""Closed profiler inventories for the DeepSeekV3 single-card forward."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from theoretical_memory_sim.ir import OperatorKey

from . import mindformers as mf


class ProfileDisposition(str, Enum):
    """How a profiler item participates in the logical IR."""

    OPERATOR_RULE = "operator_rule"
    FRAMEWORK_INTERNAL = "framework_internal"
    UNSUPPORTED_MUTATION = "unsupported_mutation"


@dataclass(frozen=True)
class ProfileCatalogEntry:
    name: str
    disposition: ProfileDisposition
    operators: tuple[OperatorKey, ...]
    note: str = ""

    def __post_init__(self) -> None:
        if self.disposition is ProfileDisposition.OPERATOR_RULE:
            if not self.operators:
                raise ValueError(f"{self.name!r} needs an operator mapping")
        elif self.operators:
            raise ValueError(
                f"{self.name!r} is not an IR operator and cannot have a rule"
            )


def _op(
    name: str,
    *operators: OperatorKey,
    note: str = "",
) -> ProfileCatalogEntry:
    return ProfileCatalogEntry(
        name,
        ProfileDisposition.OPERATOR_RULE,
        tuple(operators),
        note,
    )


def _non_ir(
    name: str,
    disposition: ProfileDisposition,
    note: str,
) -> ProfileCatalogEntry:
    return ProfileCatalogEntry(name, disposition, (), note)


# ACL/runtime view: one frontend operator can launch several kernels and one
# runtime API can serve several frontend overloads (notably InplaceOne).
DEEPSEEKV3_FORWARD_RUNTIME_CATALOG = (
    _op("aclnnCat", mf.MINT_CAT),
    _op("aclnnTopk", mf.MINT_TOPK),
    _op("aclnnAdd", mf.MINT_ADD),
    _op("aclnnMul", mf.MINT_MUL),
    _op("aclnnMatmul", mf.MINT_MATMUL),
    _non_ir(
        "aclnnInplaceCopy",
        ProfileDisposition.FRAMEWORK_INTERNAL,
        "copy emitted while materializing a contiguous/view result",
    ),
    _op("RmsNorm", mf.OPS_RMS_NORM),
    _op("aclnnReduceSum", mf.MINT_SUM),
    _op("aclnnNeg", mf.MINT_NEG),
    _op("aclnnFlashAttentionScore", mf.OPS_FLASH_ATTENTION_SCORE),
    _op("aclnnCast", mf.OPS_CAST),
    _op("aclnnMuls", mf.MINT_MUL_SCALAR),
    _op("aclnnContiguous", mf.MINT_CONTIGUOUS),
    _op("aclnnHistc", mf.MINT_HISTC),
    _op("aclnnSub", mf.MINT_SUB),
    _op("aclnnAdds", mf.MINT_ADD_SCALAR),
    _op("SwiGlu", mf.OPS_SWIGLU),
    _op("aclnnGather", mf.MINT_GATHER),
    _op("aclnnDiv", mf.MINT_DIV),
    _op(
        "aclnnIndexPutImpl",
        mf.TENSOR_SETITEM_TENSOR_INDEX,
        note="TensorSetItem is functionalized to a new SSA tensor version",
    ),
    _op("aclnnNeTensor", mf.MINT_NE),
    _op(
        "aclnnInplaceOne",
        mf.MINT_ONES,
        mf.MINT_ONES_LIKE,
        note="backend shared by ones and ones_like",
    ),
    _op("aclnnArange", mf.MINT_ARANGE),
    _op("aclnnRepeat", mf.MINT_REPEAT),
    _op(
        "aclnnInplaceScatterValue",
        mf.TENSOR_SCATTER_INPLACE,
        note="Tensor.scatter_ is functionalized to a new SSA tensor version",
    ),
    _op("aclnnRemainderTensorScalar", mf.MINT_REMAINDER_SCALAR),
    _op("aclnnDivs", mf.MINT_DIV_SCALAR),
    _op("aclnnInplaceZero", mf.MINT_ZEROS),
    _op("aclnnSort", mf.MINT_SORT),
    _op("aclnnIndex", mf.MINT_INDEX),
    _op("aclnnGroupedMatmulV3", mf.OPS_GROUPED_MATMUL),
    _op("aclnnMaxDim", mf.MINT_MAX_DIM),
    _op("aclnnTril", mf.MINT_TRIL),
    _op("aclnnIndexSelect", mf.MINT_INDEX_SELECT),
    _op("aclnnCos", mf.MINT_COS),
    _op("aclnnSin", mf.MINT_SIN),
    _op("aclnnSigmoid", mf.MINT_SIGMOID),
    _op("aclnnInplaceMaskedFillScalar", mf.OPS_MASKED_FILL),
    _op("aclnnCumsum", mf.MINT_CUMSUM),
    _op("aclnnFloorDivides", mf.MINT_FLOOR_DIVIDE),
    _op("aclnnExp", mf.MINT_EXP),
    _op("aclnnLog", mf.MINT_LOG),
)


# PyNative frontend view: this preserves the logical call name before ACL
# lowering.  Empty name, DoViewGrad, and the aggregate "View Operators" event
# are profiler bookkeeping buckets, not individual data-flow operations.
DEEPSEEKV3_FORWARD_FRONTEND_CATALOG = (
    _non_ir(
        "",
        ProfileDisposition.FRAMEWORK_INTERNAL,
        "unnamed PyNative scheduling event",
    ),
    _non_ir(
        "DoViewGrad",
        ProfileDisposition.FRAMEWORK_INTERNAL,
        "autograd metadata bookkeeping for views",
    ),
    _non_ir(
        "View Operators",
        ProfileDisposition.FRAMEWORK_INTERNAL,
        "aggregate profiler bucket; reshape/transpose rules are registered separately",
    ),
    _op("Concat", mf.MINT_CAT),
    _op("TensorGetItem", mf.MINT_INDEX),
    _op("Mul", mf.MINT_MUL),
    _op("MatMulExt", mf.MINT_MATMUL),
    _op("AddExt", mf.MINT_ADD),
    _op("RmsNorm", mf.OPS_RMS_NORM),
    _op("SumExt", mf.MINT_SUM),
    _op("Cast", mf.OPS_CAST),
    _op("Muls", mf.MINT_MUL_SCALAR),
    _op("Contiguous", mf.MINT_CONTIGUOUS),
    _op("Neg", mf.MINT_NEG),
    _op("TopkExt", mf.MINT_TOPK),
    _op("SubExt", mf.MINT_SUB),
    _op("AddScalar", mf.MINT_ADD_SCALAR),
    _op("Swiglu", mf.OPS_SWIGLU),
    _op("Div", mf.MINT_DIV),
    _op(
        "TensorSetItem",
        mf.TENSOR_SETITEM,
        mf.TENSOR_SETITEM_TENSOR_INDEX,
        note="indexed assignment is functionalized to a new SSA tensor version",
    ),
    _op("NotEqual", mf.MINT_NE),
    _op("Arange", mf.MINT_ARANGE),
    _op("Tile", mf.MINT_REPEAT),
    _op("FlashAttentionScore", mf.OPS_FLASH_ATTENTION_SCORE),
    _op("GatherD", mf.MINT_GATHER),
    _op("HistcExt", mf.MINT_HISTC),
    _op("Divs", mf.MINT_DIV_SCALAR),
    _op(
        "Zeros",
        mf.MINT_ZEROS,
        note=(
            "frontend aggregate also includes aclnnInplaceZero launches used "
            "internally to initialize outputs"
        ),
    ),
    _op("Ones", mf.MINT_ONES),
    _op("TrilExt", mf.MINT_TRIL),
    _op("IndexSelect", mf.MINT_INDEX_SELECT),
    _op("Outer", mf.MINT_OUTER),
    _op("Cos", mf.MINT_COS),
    _op("Sin", mf.MINT_SIN),
    _op("Dense", mf.OPS_LINEAR),
    _op("Sigmoid", mf.MINT_SIGMOID),
    _op("OnesLikeExt", mf.MINT_ONES_LIKE),
    _op(
        "InplaceScatterValue",
        mf.TENSOR_SCATTER_INPLACE,
        note="in-place scatter is functionalized to a new SSA tensor version",
    ),
    _op("MaskedFillScalar", mf.OPS_MASKED_FILL),
    _op("RemainderTensorScalar", mf.MINT_REMAINDER_SCALAR),
    _op(
        "InplaceAddExt",
        mf.TENSOR_ADD_INPLACE,
        note="in-place add is functionalized to a new SSA tensor version",
    ),
    _op("CumsumExt", mf.MINT_CUMSUM),
    _op("ArgSort", mf.MINT_ARGSORT),
    _op("FloorDivScalar", mf.MINT_FLOOR_DIVIDE),
    _op("MaxDim", mf.MINT_MAX_DIM),
    _op("Exp", mf.MINT_EXP),
    _op("Log", mf.MINT_LOG),
)


# RunOp view: unlike the frontend-task aggregate, this exposes individual view
# calls such as reshape, select, split, unsqueeze, and slice.
DEEPSEEKV3_FORWARD_RUN_OP_CATALOG = (
    _op("Reshape", mf.MINT_RESHAPE),
    _op("TransposeExtView", mf.MINT_TRANSPOSE),
    _op("Concat", mf.MINT_CAT),
    _op("MatMulExt", mf.MINT_MATMUL),
    _op("TransposeView", mf.MINT_TRANSPOSE),
    _op("SelectExtView", mf.MINT_SELECT),
    _op("RmsNorm", mf.OPS_RMS_NORM),
    _op("Cast", mf.OPS_CAST),
    _op("tensor.add", mf.MINT_ADD),
    _op("SplitWithSizeView", mf.MINT_SPLIT_WITH_SIZE),
    _op("Contiguous", mf.MINT_CONTIGUOUS),
    _op("SumExt", mf.MINT_SUM),
    _op("SplitTensorView", mf.MINT_SPLIT),
    _op("Neg", mf.MINT_NEG),
    _op("TopkExt", mf.MINT_TOPK),
    _op("tensor.mul", mf.MINT_MUL),
    _op("ExpandDimsView", mf.MINT_UNSQUEEZE),
    _op("Swiglu", mf.OPS_SWIGLU),
    _op("tensor.sum", mf.MINT_SUM),
    _op("tensor.div", mf.MINT_DIV),
    _op("tensor.reshape", mf.MINT_RESHAPE),
    _op("NotEqual", mf.MINT_NE),
    _op("Arange", mf.MINT_ARANGE),
    _op("Tile", mf.MINT_REPEAT),
    _op("FlashAttentionScore", mf.OPS_FLASH_ATTENTION_SCORE),
    _op("GatherD", mf.MINT_GATHER),
    _op("HistcExt", mf.MINT_HISTC),
    _op(
        "Zeros",
        mf.MINT_ZEROS,
        note=(
            "RunOp aggregate also includes aclnnInplaceZero launches used "
            "internally to initialize outputs"
        ),
    ),
    _op("GroupedMatmul", mf.OPS_GROUPED_MATMUL),
    _op("SliceExtView", mf.MINT_SLICE),
    _op("aclnnIndex", mf.MINT_INDEX),
    _op("Ones", mf.MINT_ONES),
    _op("TrilExt", mf.MINT_TRIL),
    _op("IndexSelect", mf.MINT_INDEX_SELECT),
    _op("Outer", mf.MINT_OUTER),
    _op("Cos", mf.MINT_COS),
    _op("Sin", mf.MINT_SIN),
    _op("Dense", mf.OPS_LINEAR),
    _op("Sigmoid", mf.MINT_SIGMOID),
    _op("OnesLikeExt", mf.MINT_ONES_LIKE),
    _op(
        "tensor.scatter_",
        mf.TENSOR_SCATTER_INPLACE,
        note="in-place scatter is functionalized to a new SSA tensor version",
    ),
    _op("tensor.unsqueeze", mf.MINT_UNSQUEEZE),
    _op("tensor.masked_fill", mf.OPS_MASKED_FILL),
    _op("tensor.__mod__", mf.MINT_REMAINDER_SCALAR),
    _op(
        "tensor.add_",
        mf.TENSOR_ADD_INPLACE,
        note="in-place add is functionalized to a new SSA tensor version",
    ),
    _op("CumsumExt", mf.MINT_CUMSUM),
    _op("ArgSort", mf.MINT_ARGSORT),
    _op("Exp", mf.MINT_EXP),
    _op("Log", mf.MINT_LOG),
    _non_ir(
        "aclnnInplaceCopy",
        ProfileDisposition.FRAMEWORK_INTERNAL,
        "backend copy exposed as a RunOp event",
    ),
    _op(
        "aclnnInplaceIndexPut",
        mf.TENSOR_SETITEM_TENSOR_INDEX,
        note="TensorSetItem is functionalized to a new SSA tensor version",
    ),
)


def _check_coverage(
    observed_names: Iterable[str],
    catalog: tuple[ProfileCatalogEntry, ...],
) -> dict[str, object]:
    observed = set(observed_names)
    catalogued = {entry.name for entry in catalog}
    return {
        "catalog_count": len(catalogued),
        "observed_count": len(observed),
        "missing_from_catalog": sorted(observed - catalogued),
        "catalog_not_observed": sorted(catalogued - observed),
        "complete": observed == catalogued,
    }


def check_runtime_api_coverage(
    observed_runtime_apis: Iterable[str],
) -> dict[str, object]:
    return _check_coverage(
        observed_runtime_apis,
        DEEPSEEKV3_FORWARD_RUNTIME_CATALOG,
    )


def check_frontend_task_coverage(
    observed_frontend_tasks: Iterable[str],
) -> dict[str, object]:
    return _check_coverage(
        observed_frontend_tasks,
        DEEPSEEKV3_FORWARD_FRONTEND_CATALOG,
    )


def check_run_op_coverage(
    observed_run_ops: Iterable[str],
) -> dict[str, object]:
    return _check_coverage(
        observed_run_ops,
        DEEPSEEKV3_FORWARD_RUN_OP_CATALOG,
    )


__all__ = [
    "DEEPSEEKV3_FORWARD_FRONTEND_CATALOG",
    "DEEPSEEKV3_FORWARD_RUN_OP_CATALOG",
    "DEEPSEEKV3_FORWARD_RUNTIME_CATALOG",
    "ProfileCatalogEntry",
    "ProfileDisposition",
    "check_frontend_task_coverage",
    "check_run_op_coverage",
    "check_runtime_api_coverage",
]
