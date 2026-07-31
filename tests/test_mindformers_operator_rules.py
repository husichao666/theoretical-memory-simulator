import json
from pathlib import Path

from theoretical_memory_sim.frameworks.deepseekv3_runtime import (
    DEEPSEEKV3_FORWARD_FRONTEND_CATALOG,
    DEEPSEEKV3_FORWARD_RUN_OP_CATALOG,
    DEEPSEEKV3_FORWARD_RUNTIME_CATALOG,
    ProfileDisposition,
    check_frontend_task_coverage,
    check_run_op_coverage,
    check_runtime_api_coverage,
)
from theoretical_memory_sim.frameworks.mindformers import (
    build_mindspore_operator_registry,
    mindspore_pynative_operator_rules,
)


FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "mindspore_deepseekv3_operator_probe_ms2_10.json"
)

OBSERVED_RUNTIME_APIS = (
    "aclnnCat",
    "aclnnTopk",
    "aclnnAdd",
    "aclnnMul",
    "aclnnMatmul",
    "aclnnInplaceCopy",
    "RmsNorm",
    "aclnnReduceSum",
    "aclnnNeg",
    "aclnnFlashAttentionScore",
    "aclnnCast",
    "aclnnMuls",
    "aclnnContiguous",
    "aclnnHistc",
    "aclnnSub",
    "aclnnAdds",
    "SwiGlu",
    "aclnnGather",
    "aclnnDiv",
    "aclnnIndexPutImpl",
    "aclnnNeTensor",
    "aclnnInplaceOne",
    "aclnnArange",
    "aclnnRepeat",
    "aclnnInplaceScatterValue",
    "aclnnRemainderTensorScalar",
    "aclnnDivs",
    "aclnnInplaceZero",
    "aclnnSort",
    "aclnnIndex",
    "aclnnGroupedMatmulV3",
    "aclnnMaxDim",
    "aclnnTril",
    "aclnnIndexSelect",
    "aclnnCos",
    "aclnnSin",
    "aclnnSigmoid",
    "aclnnInplaceMaskedFillScalar",
    "aclnnCumsum",
    "aclnnFloorDivides",
    "aclnnExp",
    "aclnnLog",
)

OBSERVED_FRONTEND_TASKS = (
    "",
    "DoViewGrad",
    "View Operators",
    "Concat",
    "TensorGetItem",
    "Mul",
    "MatMulExt",
    "AddExt",
    "RmsNorm",
    "SumExt",
    "Cast",
    "Muls",
    "Contiguous",
    "Neg",
    "TopkExt",
    "SubExt",
    "AddScalar",
    "Swiglu",
    "Div",
    "TensorSetItem",
    "NotEqual",
    "Arange",
    "Tile",
    "FlashAttentionScore",
    "GatherD",
    "HistcExt",
    "Divs",
    "Zeros",
    "Ones",
    "TrilExt",
    "IndexSelect",
    "Outer",
    "Cos",
    "Sin",
    "Dense",
    "Sigmoid",
    "OnesLikeExt",
    "InplaceScatterValue",
    "MaskedFillScalar",
    "RemainderTensorScalar",
    "InplaceAddExt",
    "CumsumExt",
    "ArgSort",
    "FloorDivScalar",
    "MaxDim",
    "Exp",
    "Log",
)

OBSERVED_RUN_OPS = (
    "Reshape",
    "TransposeExtView",
    "Concat",
    "MatMulExt",
    "TransposeView",
    "SelectExtView",
    "RmsNorm",
    "Cast",
    "tensor.add",
    "SplitWithSizeView",
    "Contiguous",
    "SumExt",
    "SplitTensorView",
    "Neg",
    "TopkExt",
    "tensor.mul",
    "ExpandDimsView",
    "Swiglu",
    "tensor.sum",
    "tensor.div",
    "tensor.reshape",
    "NotEqual",
    "Arange",
    "Tile",
    "FlashAttentionScore",
    "GatherD",
    "HistcExt",
    "Zeros",
    "GroupedMatmul",
    "SliceExtView",
    "aclnnIndex",
    "Ones",
    "TrilExt",
    "IndexSelect",
    "Outer",
    "Cos",
    "Sin",
    "Dense",
    "Sigmoid",
    "OnesLikeExt",
    "tensor.scatter_",
    "tensor.unsqueeze",
    "tensor.masked_fill",
    "tensor.__mod__",
    "tensor.add_",
    "CumsumExt",
    "ArgSort",
    "Exp",
    "Log",
    "aclnnInplaceCopy",
    "aclnnInplaceIndexPut",
)


def _observed_operators():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert fixture["capture_kind"] == (
        "mindspore-pynative-saved-tensors-hooks"
    )
    assert fixture["environment"]["mindspore"] == "2.10.0"
    assert fixture["environment"]["mindformers"] == "1.9.0"
    return {item["name"]: item for item in fixture["operators"]}


def _probe_name(rule):
    return f"{rule.operator.framework}.{rule.operator.name}"


def test_all_probed_rules_match_saved_tensor_fixture():
    observed = _observed_operators()
    rules_by_probe = {
        _probe_name(rule): rule
        for rule in mindspore_pynative_operator_rules()
    }

    assert len(observed) == 45
    assert set(observed) < set(rules_by_probe)
    for probe_name, probe in observed.items():
        rule = rules_by_probe[probe_name]
        expected = [selector.label() for selector in rule.saved_tensors]
        expected.extend(
            f"auxiliary[{index}]"
            for index, _ in enumerate(rule.auxiliary_saves)
        )
        actual = [
            saved_tensor["selector"]
            for saved_tensor in probe["saved_tensors"]
        ]
        assert actual == expected
        assert probe["fully_consumed"]
        assert probe["backward_completed"]


def test_unprobed_rules_are_explicitly_registered():
    observed = _observed_operators()
    unprobed = {
        _probe_name(rule): rule
        for rule in mindspore_pynative_operator_rules()
        if _probe_name(rule) not in observed
    }

    assert set(unprobed) == {
        "mindspore.mint.arange",
        "mindspore.mint.argsort",
        "mindspore.mint.floor_divide",
        "mindspore.mint.histc",
        "mindspore.mint.ne",
        "mindspore.mint.ones",
        "mindspore.mint.zeros",
        "mindspore.Tensor.__setitem__",
        "mindspore.Tensor.__setitem__.TensorIndex",
        "mindspore.Tensor.scatter_",
        "mindspore.Tensor.add_",
    }
    assert all(
        rule.operator.name
        in {
            "Tensor.__setitem__.TensorIndex",
            "Tensor.scatter_",
        }
        or not rule.saved_tensors
        for rule in unprobed.values()
    )


def test_runtime_api_catalog_is_an_exact_42_api_closure():
    result = check_runtime_api_coverage(OBSERVED_RUNTIME_APIS)

    assert len(DEEPSEEKV3_FORWARD_RUNTIME_CATALOG) == 42
    assert result == {
        "catalog_count": 42,
        "observed_count": 42,
        "missing_from_catalog": [],
        "catalog_not_observed": [],
        "complete": True,
    }


def test_frontend_task_catalog_is_an_exact_47_task_closure():
    result = check_frontend_task_coverage(OBSERVED_FRONTEND_TASKS)

    assert len(DEEPSEEKV3_FORWARD_FRONTEND_CATALOG) == 47
    assert result == {
        "catalog_count": 47,
        "observed_count": 47,
        "missing_from_catalog": [],
        "catalog_not_observed": [],
        "complete": True,
    }


def test_run_op_catalog_is_an_exact_51_op_closure():
    result = check_run_op_coverage(OBSERVED_RUN_OPS)

    assert len(DEEPSEEKV3_FORWARD_RUN_OP_CATALOG) == 51
    assert result == {
        "catalog_count": 51,
        "observed_count": 51,
        "missing_from_catalog": [],
        "catalog_not_observed": [],
        "complete": True,
    }


def test_every_logical_runtime_operator_has_a_registry_rule():
    registry = build_mindspore_operator_registry()
    entries = [
        entry
        for entry in DEEPSEEKV3_FORWARD_RUNTIME_CATALOG
        if entry.disposition is ProfileDisposition.OPERATOR_RULE
    ]

    assert len(entries) == 41
    for entry in entries:
        for operator in entry.operators:
            assert registry.require(operator).operator == operator


def test_internal_runtime_kernels_are_not_registered_as_fake_operators():
    entries = [
        entry
        for entry in DEEPSEEKV3_FORWARD_RUNTIME_CATALOG
        if entry.disposition is not ProfileDisposition.OPERATOR_RULE
    ]

    assert len(entries) == 1
    assert all(not entry.operators for entry in entries)


def test_every_logical_frontend_task_has_a_registry_rule():
    registry = build_mindspore_operator_registry()
    entries = [
        entry
        for entry in DEEPSEEKV3_FORWARD_FRONTEND_CATALOG
        if entry.disposition is ProfileDisposition.OPERATOR_RULE
    ]

    assert len(entries) == 44
    for entry in entries:
        for operator in entry.operators:
            assert registry.require(operator).operator == operator


def test_every_logical_run_op_has_a_registry_rule():
    registry = build_mindspore_operator_registry()
    entries = [
        entry
        for entry in DEEPSEEKV3_FORWARD_RUN_OP_CATALOG
        if entry.disposition is ProfileDisposition.OPERATOR_RULE
    ]

    assert len(entries) == 50
    for entry in entries:
        for operator in entry.operators:
            assert registry.require(operator).operator == operator
