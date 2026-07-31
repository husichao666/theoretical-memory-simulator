import pytest

from theoretical_memory_sim.frameworks.mindformers import (
    MINT_ADD,
    OPS_RMS_NORM,
    OPS_SWIGLU,
    build_mindspore_operator_registry,
)
from theoretical_memory_sim.ir import (
    AuxiliarySaveSpec,
    AuxiliaryShapeKind,
    BackwardSaveRule,
    DType,
    GraphIR,
    GraphValidationError,
    OperatorKey,
    OpSpec,
    OperatorRuleRegistry,
    RetainUntil,
    RetentionKind,
    SaveSource,
    ScopeKind,
    ScopeSpec,
    ShapeDimension,
    ShapeDimensionReference,
    TensorRole,
    TensorRetention,
    TensorSpec,
    simulate_forward_liveness,
)
from theoretical_memory_sim.ir.operator_rules import UnknownOperatorRule


def _tensor(
    tensor_id: str,
    *,
    role: TensorRole = TensorRole.ACTIVATION,
    shape: tuple[int, ...] = (2, 2),
    dtype: DType = DType.FLOAT32,
    requires_grad: bool = True,
    storage_id: str | None = None,
    storage_nbytes: int | None = None,
) -> TensorSpec:
    return TensorSpec(
        tensor_id,
        shape,
        dtype,
        role,
        requires_grad,
        storage_id,
        storage_nbytes,
    )


def test_tensor_size_is_shape_times_dtype_width():
    tensor = _tensor("x", shape=(2, 4), dtype=DType.BFLOAT16)

    assert tensor.numel == 8
    assert tensor.nbytes == 16


def test_graph_rejects_read_before_produce():
    with pytest.raises(GraphValidationError, match="before it is produced"):
        GraphIR(
            name="invalid",
            tensors=(_tensor("x"), _tensor("y"), _tensor("z")),
            ops=(OpSpec("add", MINT_ADD, ("z", "x"), ("y",)),),
            inputs=("x",),
            outputs=("y",),
        )


def test_forward_liveness_releases_dead_add_result_and_keeps_swiglu_input():
    graph = GraphIR(
        name="add-chain",
        tensors=(
            _tensor("x", role=TensorRole.INPUT, shape=(2, 4)),
            _tensor("bias", role=TensorRole.PARAMETER, shape=(2, 4)),
            _tensor("residual", role=TensorRole.PARAMETER, shape=(2, 4)),
            _tensor("t1", shape=(2, 4)),
            _tensor("t2", shape=(2, 4)),
            _tensor("y", role=TensorRole.OUTPUT, shape=(2, 2)),
        ),
        ops=(
            OpSpec("add-0", MINT_ADD, ("x", "bias"), ("t1",)),
            OpSpec("add-1", MINT_ADD, ("t1", "residual"), ("t2",)),
            OpSpec("swiglu-0", OPS_SWIGLU, ("t2",), ("y",)),
        ),
        inputs=("x", "bias", "residual"),
        outputs=("y",),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert result.snapshots[0].released == ("x",)
    assert result.snapshots[1].released == ("t1",)
    assert result.snapshots[2].saved_for_backward == ("t2",)
    assert result.snapshots[2].live_after == ("t2", "y")
    assert result.peak_activation_bytes == 64
    assert result.peak_op_id == "add-0"


def test_fused_rms_norm_saves_its_real_rstd_output():
    graph = GraphIR(
        name="rms-norm",
        tensors=(
            _tensor("x", role=TensorRole.INPUT, shape=(2, 4)),
            _tensor("weight", role=TensorRole.PARAMETER, shape=(4,)),
            _tensor("y", role=TensorRole.OUTPUT, shape=(2, 4)),
            _tensor("rstd", shape=(2, 1)),
        ),
        ops=(
            OpSpec(
                "rms-0",
                OPS_RMS_NORM,
                ("x", "weight"),
                ("y", "rstd"),
            ),
        ),
        inputs=("x", "weight"),
        outputs=("y",),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )
    snapshot = result.snapshots[0]

    assert snapshot.saved_for_backward == (
        "x",
        "weight",
        "rstd",
    )
    assert snapshot.activation_bytes_after_op == 72
    assert result.peak_activation_bytes == 72


def test_view_tensors_share_one_storage_allocation():
    graph = GraphIR(
        name="view-storage",
        tensors=(
            _tensor(
                "x",
                role=TensorRole.INPUT,
                shape=(2, 4),
                storage_id="storage:x",
                storage_nbytes=32,
            ),
            _tensor(
                "view",
                role=TensorRole.OUTPUT,
                shape=(4, 2),
                storage_id="storage:x",
                storage_nbytes=32,
            ),
        ),
        ops=(
            OpSpec(
                "reshape",
                OperatorKey("mindspore", "mint.reshape"),
                ("x",),
                ("view",),
            ),
        ),
        inputs=("x",),
        outputs=("view",),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert result.peak_activation_bytes == 32


def test_parameter_view_storage_is_not_counted_as_activation():
    graph = GraphIR(
        name="parameter-view-storage",
        tensors=(
            _tensor(
                "weight",
                role=TensorRole.PARAMETER,
                shape=(4, 2),
                storage_id="storage:weight",
                storage_nbytes=32,
            ),
            _tensor(
                "weight_view",
                role=TensorRole.OUTPUT,
                shape=(2, 4),
                storage_id="storage:weight",
                storage_nbytes=32,
            ),
        ),
        ops=(
            OpSpec(
                "reshape",
                OperatorKey("mindspore", "mint.reshape"),
                ("weight",),
                ("weight_view",),
            ),
        ),
        inputs=("weight",),
        outputs=("weight_view",),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert result.peak_activation_bytes == 0


def test_scope_local_retention_delays_release_until_after_scope_exit():
    graph = GraphIR(
        name="scope-retention",
        tensors=(
            _tensor("x", role=TensorRole.INPUT),
            _tensor("bias", role=TensorRole.PARAMETER),
            _tensor("t1"),
            _tensor("t2"),
            _tensor("y", role=TensorRole.OUTPUT),
        ),
        ops=(
            OpSpec("inside-0", MINT_ADD, ("x", "bias"), ("t1",)),
            OpSpec("inside-1", MINT_ADD, ("t1", "bias"), ("t2",)),
            OpSpec("outside", MINT_ADD, ("t2", "bias"), ("y",)),
        ),
        inputs=("x", "bias"),
        outputs=("y",),
        scopes=(
            ScopeSpec(
                "scope0",
                "custom.Function",
                ScopeKind.CUSTOM_AUTOGRAD,
                None,
                "inside-0",
                "inside-1",
            ),
        ),
        retentions=(
            TensorRetention(
                "t1",
                "scope0",
                RetentionKind.SCOPE_LOCAL,
                RetainUntil.SCOPE_EXIT,
            ),
        ),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert "t1" in result.snapshots[0].live_after
    assert "t1" in result.snapshots[1].released
    assert "t1" not in result.snapshots[2].live_after


def test_autograd_context_retention_keeps_tensor_through_forward():
    graph = GraphIR(
        name="context-retention",
        tensors=(
            _tensor("x", role=TensorRole.INPUT),
            _tensor("bias", role=TensorRole.PARAMETER),
            _tensor("t1"),
            _tensor("y", role=TensorRole.OUTPUT),
        ),
        ops=(
            OpSpec("inside", MINT_ADD, ("x", "bias"), ("t1",)),
            OpSpec("outside", MINT_ADD, ("t1", "bias"), ("y",)),
        ),
        inputs=("x", "bias"),
        outputs=("y",),
        scopes=(
            ScopeSpec(
                "scope0",
                "custom.Function",
                ScopeKind.CUSTOM_AUTOGRAD,
                None,
                "inside",
                "inside",
            ),
        ),
        retentions=(
            TensorRetention(
                "x",
                "scope0",
                RetentionKind.AUTOGRAD_CONTEXT,
                RetainUntil.BACKWARD,
            ),
        ),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert "x" in result.snapshots[-1].live_after


def test_runtime_saved_tensor_observation_overrides_static_rule():
    graph = GraphIR(
        name="runtime-save-override",
        tensors=(
            _tensor("x", role=TensorRole.INPUT),
            _tensor("y", role=TensorRole.OUTPUT),
        ),
        ops=(
            OpSpec(
                "swiglu",
                OPS_SWIGLU,
                ("x",),
                ("y",),
                saved_for_backward=(),
            ),
        ),
        inputs=("x",),
        outputs=("y",),
    )

    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )

    assert result.snapshots[0].saved_for_backward == ()
    assert result.snapshots[0].released == ("x",)


def test_graph_rejects_unknown_runtime_saved_tensor():
    with pytest.raises(GraphValidationError, match="saves unknown tensor"):
        GraphIR(
            name="invalid-runtime-save",
            tensors=(
                _tensor("x", role=TensorRole.INPUT),
                _tensor("y", role=TensorRole.OUTPUT),
            ),
            ops=(
                OpSpec(
                    "swiglu",
                    OPS_SWIGLU,
                    ("x",),
                    ("y",),
                    saved_for_backward=("missing",),
                ),
            ),
            inputs=("x",),
            outputs=("y",),
        )


def test_unregistered_operator_fails_loudly():
    graph = GraphIR(
        name="unknown-op",
        tensors=(
            _tensor("x", role=TensorRole.INPUT),
            _tensor("y", role=TensorRole.OUTPUT),
        ),
        ops=(
            OpSpec(
                "mystery-0",
                OperatorKey("another-framework", "mystery"),
                ("x",),
                ("y",),
            ),
        ),
        inputs=("x",),
        outputs=("y",),
    )

    with pytest.raises(UnknownOperatorRule, match="another-framework"):
        simulate_forward_liveness(
            graph,
            build_mindspore_operator_registry(),
        )


def test_expression_auxiliary_can_multiply_input_and_output_dimensions():
    operator = OperatorKey("test", "grouped")
    graph = GraphIR(
        name="expression-auxiliary",
        tensors=(
            _tensor("x", role=TensorRole.INPUT, shape=(16, 1, 128)),
            _tensor("routing", role=TensorRole.INPUT, shape=(16, 2)),
            _tensor("y", role=TensorRole.OUTPUT, shape=(16, 128)),
        ),
        ops=(OpSpec("grouped-0", operator, ("x", "routing"), ("y",)),),
        inputs=("x", "routing"),
        outputs=("y",),
    )
    rule = BackwardSaveRule(
        operator,
        auxiliary_saves=(
            AuxiliarySaveSpec(
                name="routed",
                shape_kind=AuxiliaryShapeKind.EXPRESSION,
                input_index=0,
                axes=(),
                keepdims=False,
                dtype=DType.FLOAT32,
                dimensions=(
                    ShapeDimension(
                        factors=(
                            ShapeDimensionReference(SaveSource.INPUT, 0, 0),
                            ShapeDimensionReference(SaveSource.INPUT, 0, 1),
                            ShapeDimensionReference(SaveSource.INPUT, 1, 1),
                        ),
                    ),
                    ShapeDimension(
                        factors=(
                            ShapeDimensionReference(SaveSource.OUTPUT, 0, -1),
                        ),
                    ),
                ),
            ),
        ),
    )

    result = simulate_forward_liveness(
        graph,
        OperatorRuleRegistry((rule,)),
    )

    assert result.snapshots[0].saved_for_backward == (
        "grouped-0::saved::routed",
    )
    assert result.snapshots[0].activation_bytes_after_op == (
        16 * 128 * 4 + 16 * 1 * 2 * 128 * 4
    )
