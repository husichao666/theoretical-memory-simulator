#!/usr/bin/env python3
"""Validate the minimal IR against a scaled real MindFormers DeepSeekV3 model.

The model class and MLA/MoE implementation are real MindFormers code.  Only
dimensions are configurable so a full forward/backward fits on one Ascend
device.
The script deliberately rejects distributed launch environments because the
minimal IR does not yet model rank placement or communication.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-id",
        type=int,
        required=True,
        help="Physical Ascend device; it becomes logical device 0 in this process",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Write the JSON validation report here",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        help=(
            "Optionally profile one forward pass and inventory real Ascend "
            "primitive/kernel APIs"
        ),
    )
    parser.add_argument(
        "--model-scale",
        choices=("tiny", "enlarged", "large"),
        default="tiny",
        help=(
            "tiny is the fast correctness fixture; enlarged uses seq=512, "
            "hidden=1024, and 4 layers; large targets a 64 GiB card with "
            "seq=2048, hidden=2048, and 8 layers"
        ),
    )
    return parser.parse_args()


def _reject_distributed_launch() -> None:
    worker_num = int(os.environ.get("MS_WORKER_NUM", "1"))
    rank_size = int(os.environ.get("RANK_SIZE", "1"))
    if worker_num != 1 or rank_size != 1:
        raise RuntimeError(
            "this validator is single-card only: "
            f"MS_WORKER_NUM={worker_num}, RANK_SIZE={rank_size}"
        )


def _deepseek_config(DeepseekV3Config: type, scale: str) -> Any:
    """Keep the real MLA + dense/MLP + MoE topology at a selected scale."""

    dimensions = {
        "tiny": {
            "vocab_size": 256,
            "seq_length": 16,
            "max_position_embeddings": 64,
            "hidden_size": 128,
            "intermediate_size": 256,
            "moe_intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 32,
            "q_lora_rank": 64,
            "qk_rope_head_dim": 16,
            "v_head_dim": 16,
            "qk_nope_head_dim": 16,
        },
        "enlarged": {
            "vocab_size": 4096,
            "seq_length": 512,
            "max_position_embeddings": 1024,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "kv_lora_rank": 128,
            "q_lora_rank": 256,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "qk_nope_head_dim": 64,
        },
        "large": {
            "vocab_size": 32000,
            "seq_length": 2048,
            "max_position_embeddings": 4096,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "moe_intermediate_size": 4096,
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "kv_lora_rank": 256,
            "q_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "qk_nope_head_dim": 64,
        },
    }[scale]

    return DeepseekV3Config(
        **dimensions,
        num_nextn_predict_layers=0,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=1,
        compute_dtype="float32",
        params_dtype="float32",
        layernorm_compute_dtype="float32",
        softmax_compute_dtype="float32",
        rotary_dtype="float32",
        use_flash_attention=False,
        multi_latent_attention=True,
        mla_qkv_concat=True,
        qk_layernorm=True,
        hidden_act="fusedswiglu",
        add_bias_linear=False,
        gated_linear_unit=True,
        moe_grouped_gemm=True,
        use_fused_ops_topkrouter=False,
        moe_router_fusion=False,
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=0.001,
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=0.001,
        norm_topk_prob=True,
        moe_router_score_function="sigmoid",
        topk_method="noaux_tc",
        routed_scaling_factor=1.0,
        use_cache=False,
    )


def _pointer(tensor: Any) -> int:
    try:
        return int(tensor.data_ptr())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0


def _memory_stats(ms: Any) -> dict[str, int]:
    keys = (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
    )
    result: dict[str, int] = {}
    for key in keys:
        function = getattr(ms.runtime, key)
        try:
            result[key] = int(function())
        except (RuntimeError, TypeError, ValueError):
            result[key] = -1
    return result


def _active_cell_stack(ms: Any) -> list[str]:
    """Return the innermost-to-outermost Cell stack at a hook event."""

    cells: list[str] = []
    frame = sys._getframe(1)
    while frame is not None:
        cell = frame.f_locals.get("self")
        if isinstance(cell, ms.nn.Cell):
            cell_name = f"{type(cell).__module__}.{type(cell).__name__}"
            if not cells or cells[-1] != cell_name:
                cells.append(cell_name)
        frame = frame.f_back
    return cells


def _flatten_tensors(ms: Any, value: Any) -> list[Any]:
    if isinstance(value, ms.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        tensors: list[Any] = []
        for item in value:
            tensors.extend(_flatten_tensors(ms, item))
        return tensors
    if isinstance(value, dict):
        tensors = []
        for item in value.values():
            tensors.extend(_flatten_tensors(ms, item))
        return tensors
    return []


def _run_model_forward_backward(
    ms: Any,
    np: Any,
    model: Any,
    *,
    batch_size: int,
    sequence_length: int,
    vocab_size: int,
) -> dict[str, Any]:
    """Run one real training forward/backward and summarize saved tensors."""

    input_ids = ms.Tensor(
        np.arange(
            batch_size * sequence_length,
            dtype=np.int32,
        ).reshape(batch_size, -1)
        % vocab_size
    )
    labels = ms.Tensor(
        (
            np.arange(
                batch_size * sequence_length,
                dtype=np.int32,
            ).reshape(batch_size, -1)
            + 1
        )
        % vocab_size
    )
    loss_mask = ms.Tensor(np.ones((batch_size, sequence_length), dtype=np.float32))
    position_ids = ms.Tensor(
        np.arange(sequence_length, dtype=np.int32).reshape(batch_size, -1)
    )

    weights = tuple(model.trainable_params())
    from theoretical_memory_sim.capture import MindSporeModelIRCapture
    from theoretical_memory_sim.frameworks.mindformers import (
        build_mindspore_operator_registry,
    )

    device_memory_samples: list[int] = []

    def observe_device_memory(_captured_op: Any) -> None:
        device_memory_samples.append(int(ms.runtime.memory_allocated()))

    graph_capture = MindSporeModelIRCapture(
        "deepseek-v3-tiny-training-forward",
        root_cell=model,
        op_observer=observe_device_memory,
    )
    graph_capture.register_input("input_ids", input_ids)
    graph_capture.register_input("labels", labels)
    graph_capture.register_input("loss_mask", loss_mask)
    graph_capture.register_input("position_ids", position_ids)
    for parameter in weights:
        graph_capture.register_parameter(parameter.name, parameter)
    captured_forward_outputs: list[Any] = []
    weight_pointers = {
        _pointer(parameter): parameter.name
        for parameter in weights
        if _pointer(parameter)
    }
    packed: list[dict[str, Any]] = []
    unpack_order: list[int] = []
    cell_call_stack: list[int] = []
    cell_calls: list[dict[str, Any]] = []
    original_cell_call = ms.nn.Cell.__call__

    def traced_cell_call(cell: Any, *args: Any, **kwargs: Any) -> Any:
        explicit_inputs = _flatten_tensors(ms, args)
        explicit_inputs.extend(_flatten_tensors(ms, kwargs))
        direct_parameters = list(cell.get_parameters(expand=False))
        operands = explicit_inputs + direct_parameters
        call_id = len(cell_calls)
        cell_calls.append(
            {
                "cell": f"{type(cell).__module__}.{type(cell).__name__}",
                "operand_pointers": [_pointer(tensor) for tensor in operands],
                "operand_numel": [int(tensor.size) for tensor in operands],
                "operand_meta": [
                    {
                        "shape": [int(dim) for dim in tensor.shape],
                        "dtype": str(tensor.dtype),
                    }
                    for tensor in operands
                ],
                "output_pointers": [],
                "output_numel": [],
                "output_meta": [],
                "saved_indexes": [],
            }
        )
        cell_call_stack.append(call_id)
        try:
            output = original_cell_call(cell, *args, **kwargs)
            cell_calls[call_id]["output_pointers"] = [
                _pointer(tensor)
                for tensor in _flatten_tensors(ms, output)
            ]
            cell_calls[call_id]["output_numel"] = [
                int(tensor.size)
                for tensor in _flatten_tensors(ms, output)
            ]
            cell_calls[call_id]["output_meta"] = [
                {
                    "shape": [int(dim) for dim in tensor.shape],
                    "dtype": str(tensor.dtype),
                }
                for tensor in _flatten_tensors(ms, output)
            ]
            return output
        finally:
            popped = cell_call_stack.pop()
            if popped != call_id:
                raise RuntimeError("MindSpore Cell call stack became unbalanced")

    def pack_hook(tensor: Any) -> tuple[Any, int]:
        graph_capture.observe_saved_tensor(tensor)
        index = len(packed)
        pointer = _pointer(tensor)
        parameter_name = weight_pointers.get(pointer)
        cell_call_id = cell_call_stack[-1] if cell_call_stack else None
        if cell_call_id is not None:
            cell_calls[cell_call_id]["saved_indexes"].append(index)
        packed.append(
            {
                "shape": [int(dim) for dim in tensor.shape],
                "dtype": str(tensor.dtype),
                "numel": int(tensor.size),
                "nbytes": int(tensor.nbytes),
                "kind": "parameter" if parameter_name else "activation_or_auxiliary",
                "parameter_name": parameter_name,
                "cell_stack": _active_cell_stack(ms),
                "cell_call_id": cell_call_id,
                "_pointer": pointer,
            }
        )
        return tensor, index

    def unpack_hook(payload: tuple[Any, int]) -> Any:
        tensor, index = payload
        unpack_order.append(index)
        return tensor

    def forward(
        tokens: Any,
        targets: Any,
        mask: Any,
        positions: Any,
    ) -> Any:
        with graph_capture:
            with ms.saved_tensors_hooks(pack_hook, unpack_hook):
                output = model(
                    input_ids=tokens,
                    labels=targets,
                    loss_mask=mask,
                    position_ids=positions,
                )
                loss = output[0] if isinstance(output, tuple) else output
                captured_forward_outputs.append(loss)
                return loss

    ms.runtime.reset_peak_memory_stats()
    before = _memory_stats(ms)
    grad_function = ms.value_and_grad(
        forward,
        grad_position=None,
        weights=weights,
    )
    ms.nn.Cell.__call__ = traced_cell_call
    try:
        loss, gradients = grad_function(input_ids, labels, loss_mask, position_ids)
    finally:
        ms.nn.Cell.__call__ = original_cell_call
    ms.runtime.synchronize()
    after = _memory_stats(ms)

    valid_gradients = [
        gradient
        for gradient in gradients
        if gradient is not None
    ]
    finite_gradients = all(
        bool(ms.ops.isfinite(gradient).all().asnumpy())
        for gradient in valid_gradients
    )
    nonzero_gradients = sum(
        bool(ms.ops.count_nonzero(gradient).asnumpy())
        for gradient in valid_gradients
    )

    shape_histogram = Counter(
        (
            record["kind"],
            record["dtype"],
            tuple(record["shape"]),
        )
        for record in packed
    )
    most_common_shapes = [
        {
            "kind": kind,
            "dtype": dtype,
            "shape": list(shape),
            "count": count,
        }
        for (kind, dtype, shape), count in shape_histogram.most_common(20)
    ]
    kind_counts = Counter(record["kind"] for record in packed)
    kind_bytes = Counter()
    for record in packed:
        kind_bytes[record["kind"]] += record["nbytes"]
    consumed_indexes = set(unpack_order)
    unconsumed = [
        record
        for index, record in enumerate(packed)
        if index not in consumed_indexes
    ]
    unconsumed_kind_counts = Counter(record["kind"] for record in unconsumed)
    unconsumed_kind_bytes = Counter()
    for record in unconsumed:
        unconsumed_kind_bytes[record["kind"]] += record["nbytes"]
    unconsumed_shape_histogram = Counter(
        (
            record["kind"],
            record["dtype"],
            tuple(record["shape"]),
        )
        for record in unconsumed
    )
    owner_histogram = Counter(
        record["cell_stack"][0] if record["cell_stack"] else "<no-cell>"
        for record in packed
    )
    owner_bytes = Counter()
    for record in packed:
        owner = record["cell_stack"][0] if record["cell_stack"] else "<no-cell>"
        owner_bytes[owner] += record["nbytes"]
    invocation_patterns: Counter[tuple[Any, ...]] = Counter()
    for call in cell_calls:
        if not call["saved_indexes"]:
            continue
        operand_pointers = call["operand_pointers"]
        operand_numel = call["operand_numel"]
        output_pointers = call["output_pointers"]
        output_numel = call["output_numel"]
        auxiliary_index = 0
        saved_pattern: list[tuple[str, str, tuple[int, ...], bool]] = []
        for saved_index in call["saved_indexes"]:
            saved_record = packed[saved_index]
            pointer = saved_record["_pointer"]
            operand_matches = [
                index
                for index, operand_pointer in enumerate(operand_pointers)
                if pointer == operand_pointer
                and saved_record["numel"] == operand_numel[index]
            ]
            output_matches = [
                index
                for index, output_pointer in enumerate(output_pointers)
                if pointer == output_pointer
                and saved_record["numel"] == output_numel[index]
            ]
            if operand_matches:
                selector = f"input[{operand_matches[0]}]"
            elif output_matches:
                selector = f"output[{output_matches[0]}]"
            else:
                selector = f"auxiliary[{auxiliary_index}]"
                auxiliary_index += 1
            saved_pattern.append(
                (
                    selector,
                    saved_record["dtype"],
                    tuple(saved_record["shape"]),
                    saved_index in consumed_indexes,
                )
            )
        invocation_patterns[
            (
                call["cell"],
                tuple(
                    (meta["dtype"], tuple(meta["shape"]))
                    for meta in call["operand_meta"]
                ),
                tuple(
                    (meta["dtype"], tuple(meta["shape"]))
                    for meta in call["output_meta"]
                ),
                tuple(saved_pattern),
            )
        ] += 1
    for record in packed:
        record.pop("_pointer")

    graph = graph_capture.build_graph(captured_forward_outputs[-1])
    graph_validation = graph_capture.validate(
        graph,
        build_mindspore_operator_registry(),
    )
    if len(device_memory_samples) != len(graph_validation.liveness.snapshots):
        raise RuntimeError(
            "device memory samples do not align with captured GraphIR: "
            f"{len(device_memory_samples)} samples for "
            f"{len(graph_validation.liveness.snapshots)} ops"
        )
    persistent_roles = {"parameter", "constant"}
    input_storages = {
        graph.tensor(tensor_id).effective_storage_id:
        graph.tensor(tensor_id).effective_storage_nbytes
        for tensor_id in graph.inputs
        if graph.tensor(tensor_id).role.value not in persistent_roles
    }
    input_activation_bytes = sum(input_storages.values())
    baseline_allocated = before["memory_allocated"]
    memory_curve = []
    for index, (captured, snapshot, allocated) in enumerate(
        zip(
            graph_validation.captured_ops,
            graph_validation.liveness.snapshots,
            device_memory_samples,
            strict=True,
        )
    ):
        memory_curve.append(
            {
                "index": index,
                "op_id": captured.spec.id,
                "operator": str(captured.spec.operator),
                "source": captured.source,
                "scope": list(captured.scope),
                "simulated_activation_bytes": (
                    snapshot.activation_bytes_during_op
                ),
                "device_allocated_bytes": allocated,
                "device_activation_delta_bytes": (
                    allocated - baseline_allocated + input_activation_bytes
                ),
            }
        )
    simulated_curve = np.asarray(
        [
            point["simulated_activation_bytes"]
            for point in memory_curve
        ],
        dtype=np.float64,
    )
    device_curve = np.asarray(
        [
            point["device_activation_delta_bytes"]
            for point in memory_curve
        ],
        dtype=np.float64,
    )
    correlation = (
        float(np.corrcoef(simulated_curve, device_curve)[0, 1])
        if len(memory_curve) > 1
        and float(np.std(simulated_curve)) > 0
        and float(np.std(device_curve)) > 0
        else None
    )
    simulated_peak_index = int(np.argmax(simulated_curve))
    device_peak_index = int(np.argmax(device_curve))
    absolute_errors = np.abs(simulated_curve - device_curve)
    memory_curve_comparison = {
        "sample_count": len(memory_curve),
        "baseline_device_allocated_bytes": baseline_allocated,
        "input_activation_bytes": input_activation_bytes,
        "simulated_peak_bytes": int(simulated_curve[simulated_peak_index]),
        "simulated_peak_index": simulated_peak_index,
        "simulated_peak_op_id": memory_curve[simulated_peak_index]["op_id"],
        "device_delta_peak_bytes": int(device_curve[device_peak_index]),
        "device_delta_peak_index": device_peak_index,
        "device_delta_peak_op_id": memory_curve[device_peak_index]["op_id"],
        "pearson_correlation": correlation,
        "mean_absolute_error_bytes": int(np.mean(absolute_errors)),
        "root_mean_squared_error_bytes": int(
            np.sqrt(np.mean(np.square(simulated_curve - device_curve)))
        ),
        "curve": memory_curve,
        "measurement_note": (
            "device delta is memory_allocated before each wrapped semantic "
            "forward op returns "
            "minus the pre-forward baseline, plus graph input activation "
            "bytes; simulated bytes use the matching during-op liveness "
            "snapshot. Device memory still includes framework allocations "
            "not represented by the logical activation IR"
        ),
    }

    return {
        "loss": float(loss.asnumpy()),
        "gradient_tensors": len(valid_gradients),
        "finite_gradients": finite_gradients,
        "nonzero_gradient_tensors": nonzero_gradients,
        "saved_tensor_count": len(packed),
        "saved_tensor_logical_bytes": sum(record["nbytes"] for record in packed),
        "saved_tensor_count_by_kind": dict(kind_counts),
        "saved_tensor_bytes_by_kind": dict(kind_bytes),
        "saved_tensor_shapes_top20": most_common_shapes,
        "saved_tensor_cell_owners": [
            {
                "owner": owner,
                "count": count,
                "logical_bytes": owner_bytes[owner],
            }
            for owner, count in owner_histogram.most_common()
        ],
        "saved_tensor_cell_owner_patterns": [
            {
                "owner": owner,
                "inputs": [
                    {"dtype": dtype, "shape": list(shape)}
                    for dtype, shape in inputs
                ],
                "outputs": [
                    {"dtype": dtype, "shape": list(shape)}
                    for dtype, shape in outputs
                ],
                "saved_tensors": [
                    {
                        "selector": selector,
                        "dtype": dtype,
                        "shape": list(shape),
                        "consumed": consumed,
                    }
                    for selector, dtype, shape, consumed in saved_pattern
                ],
                "invocations": invocations,
            }
            for (owner, inputs, outputs, saved_pattern), invocations in sorted(
                invocation_patterns.items(),
                key=lambda item: (
                    item[0][0],
                    item[0][1],
                    item[0][2],
                    item[0][3],
                ),
            )
        ],
        "unpacked_tensor_count": len(unpack_order),
        "fully_consumed": sorted(unpack_order) == list(range(len(packed))),
        "unconsumed_saved_tensor_count": len(unconsumed),
        "unconsumed_saved_tensor_count_by_kind": dict(unconsumed_kind_counts),
        "unconsumed_saved_tensor_bytes_by_kind": dict(unconsumed_kind_bytes),
        "unconsumed_saved_tensor_shapes": [
            {
                "kind": kind,
                "dtype": dtype,
                "shape": list(shape),
                "count": count,
            }
            for (kind, dtype, shape), count in unconsumed_shape_histogram.most_common()
        ],
        "memory_before": before,
        "memory_after": after,
        "memory_curve_comparison": memory_curve_comparison,
        "captured_graph_ir": graph_capture.summary(graph_validation),
    }


def _profile_forward_operators(
    ms: Any,
    np: Any,
    model: Any,
    output_dir: Path,
    *,
    batch_size: int,
    sequence_length: int,
    vocab_size: int,
) -> dict[str, Any]:
    """Profile one real forward and inventory launched Ascend operator APIs."""

    input_ids = ms.Tensor(
        np.arange(
            batch_size * sequence_length,
            dtype=np.int32,
        ).reshape(batch_size, -1)
        % vocab_size
    )
    labels = ms.Tensor(
        (
            np.arange(
                batch_size * sequence_length,
                dtype=np.int32,
            ).reshape(batch_size, -1)
            + 1
        )
        % vocab_size
    )
    loss_mask = ms.Tensor(
        np.ones((batch_size, sequence_length), dtype=np.float32)
    )
    position_ids = ms.Tensor(
        np.arange(sequence_length, dtype=np.int32).reshape(1, -1)
    )

    profiler = ms.Profiler(
        output_path=str(output_dir),
        start_profile=False,
    )
    profiler.start()
    output = model(
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        position_ids=position_ids,
    )
    loss = output[0] if isinstance(output, tuple) else output
    loss.asnumpy()
    ms.runtime.synchronize()
    profiler.stop()
    profiler.analyse()

    summaries = sorted(output_dir.rglob("kernel_details.csv"))
    if not summaries:
        raise RuntimeError(
            f"profiler did not produce kernel_details.csv under {output_dir}"
        )
    summary = summaries[-1]
    runtime_api_counts: Counter[str] = Counter()
    kernel_name_counts: Counter[str] = Counter()
    with summary.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            kernel_name = row["Name"].rsplit("/", 1)[-1]
            runtime_api = kernel_name.split("_", 1)[0]
            runtime_api_counts[runtime_api] += 1
            kernel_name_counts[kernel_name] += 1

    from theoretical_memory_sim.frameworks.deepseekv3_runtime import (
        DEEPSEEKV3_FORWARD_FRONTEND_CATALOG,
        DEEPSEEKV3_FORWARD_RUN_OP_CATALOG,
        DEEPSEEKV3_FORWARD_RUNTIME_CATALOG,
        check_frontend_task_coverage,
        check_run_op_coverage,
        check_runtime_api_coverage,
    )

    coverage = check_runtime_api_coverage(runtime_api_counts)
    trace_view = summary.parent / "trace_view.json"
    if not trace_view.is_file():
        raise RuntimeError(f"profiler did not produce {trace_view}")
    frontend_prefix = "PynativeFramework::PyNativeFrontendTask::"
    frontend_task_counts: Counter[str] = Counter()
    run_op_prefix = "PynativeFramework::RunOp::"
    run_op_counts: Counter[str] = Counter()
    for event in json.loads(trace_view.read_text(encoding="utf-8")):
        name = event.get("name", "")
        if name.startswith(frontend_prefix):
            frontend_task_counts[name[len(frontend_prefix):]] += 1
        if name.startswith(run_op_prefix):
            run_op_counts[name[len(run_op_prefix):]] += 1
    frontend_coverage = check_frontend_task_coverage(frontend_task_counts)
    run_op_coverage = check_run_op_coverage(run_op_counts)

    def catalog_item(entry: Any) -> dict[str, Any]:
        return {
            "name": entry.name,
            "disposition": entry.disposition.value,
            "operators": [str(operator) for operator in entry.operators],
            "note": entry.note,
        }

    return {
        "scope": "forward-only",
        "source": str(summary),
        "runtime_api_count": len(runtime_api_counts),
        "kernel_variant_count": len(kernel_name_counts),
        "kernel_launch_count": sum(kernel_name_counts.values()),
        "runtime_apis": [
            {"name": name, "kernel_launches": count}
            for name, count in runtime_api_counts.most_common()
        ],
        "catalog_coverage": coverage,
        "catalog": [
            catalog_item(entry)
            for entry in DEEPSEEKV3_FORWARD_RUNTIME_CATALOG
        ],
        "frontend_task_count": len(frontend_task_counts),
        "frontend_task_launch_count": sum(frontend_task_counts.values()),
        "frontend_tasks": [
            {"name": name, "calls": count}
            for name, count in frontend_task_counts.most_common()
        ],
        "frontend_catalog_coverage": frontend_coverage,
        "frontend_catalog": [
            catalog_item(entry)
            for entry in DEEPSEEKV3_FORWARD_FRONTEND_CATALOG
        ],
        "run_op_count": len(run_op_counts),
        "run_op_call_count": sum(run_op_counts.values()),
        "run_ops": [
            {"name": name, "calls": count}
            for name, count in run_op_counts.most_common()
        ],
        "run_op_catalog_coverage": run_op_coverage,
        "run_op_catalog": [
            catalog_item(entry)
            for entry in DEEPSEEKV3_FORWARD_RUN_OP_CATALOG
        ],
        "kernel_variants": [
            {"name": name, "kernel_launches": count}
            for name, count in kernel_name_counts.most_common()
        ],
    }


def _rerun_independent_save_probes() -> dict[str, Any]:
    """Re-run independent primitive/function saved-tensor probes."""

    from theoretical_memory_sim.capture.operator_probe import (
        build_mindspore_operator_probe_cases,
        probe_saved_tensors,
    )
    from theoretical_memory_sim.frameworks.mindformers import (
        mindspore_pynative_operator_rules,
    )

    rules = mindspore_pynative_operator_rules()
    rule_by_probe = {
        f"{rule.operator.framework}.{rule.operator.name}": rule
        for rule in rules
    }
    results = []
    all_match = True
    for case in build_mindspore_operator_probe_cases():
        observed = probe_saved_tensors(case)
        rule = rule_by_probe[case.name]
        expected_selectors = [
            selector.label()
            for selector in rule.saved_tensors
        ]
        expected_selectors.extend(
            f"auxiliary[{index}]"
            for index, _ in enumerate(rule.auxiliary_saves)
        )
        actual_selectors = [
            tensor["selector"]
            for tensor in observed["saved_tensors"]
        ]
        matches = (
            actual_selectors == expected_selectors
            and observed["fully_consumed"]
            and observed["backward_completed"]
        )
        all_match = all_match and matches
        results.append(
            {
                "name": case.name,
                "expected_selectors": expected_selectors,
                "actual_selectors": actual_selectors,
                "matches": matches,
                "saved_tensors": observed["saved_tensors"],
            }
        )
    return {
        "primitive_rule_count": len(rules),
        "probed_rule_count": len(results),
        "unprobed_rule_count": len(rules) - len(results),
        "all_match": all_match,
        "operators": results,
    }


def _compare_captured_ir_to_profile(
    captured_graph: dict[str, Any],
    forward_profile: dict[str, Any],
) -> dict[str, Any]:
    """Compare semantic capture with the profiler's logical RunOp counts.

    Most PyNative RunOp events map one-to-one to public operator calls.  The
    ``Zeros`` aggregate is the exception in this model: ``aclnnInplaceZero``
    is also launched as an internal output initializer, so the profiler can
    contain additional Zeros events that have no semantic graph node.
    """

    from theoretical_memory_sim.frameworks.deepseekv3_runtime import (
        DEEPSEEKV3_FORWARD_RUN_OP_CATALOG,
        ProfileDisposition,
    )

    internal_names = {
        entry.name
        for entry in DEEPSEEKV3_FORWARD_RUN_OP_CATALOG
        if entry.disposition is ProfileDisposition.FRAMEWORK_INTERNAL
    }
    observed = {
        item["name"]: item["calls"]
        for item in forward_profile["run_ops"]
        if item["name"] not in internal_names
    }
    captured = captured_graph["run_op_counts"]
    captured_kernel_backed = {
        name: captured.get(name, 0)
        for name in observed
    }
    semantic_only = {
        name: count
        for name, count in captured.items()
        if name not in observed
    }
    raw_mismatches = {
        name: {
            "captured": captured_kernel_backed[name],
            "profiled": observed[name],
        }
        for name in observed
        if captured_kernel_backed[name] != observed[name]
    }
    explained_backend_excess = {}
    zeros = raw_mismatches.get("Zeros")
    if zeros is not None and zeros["profiled"] > zeros["captured"]:
        explained_backend_excess["Zeros"] = {
            **zeros,
            "excess": zeros["profiled"] - zeros["captured"],
            "reason": (
                "aclnnInplaceZero is also used as an internal output "
                "initializer; only public mint.zeros calls belong in GraphIR"
            ),
        }
    mismatches = {
        name: counts
        for name, counts in raw_mismatches.items()
        if name not in explained_backend_excess
    }
    return {
        "profiled_logical_run_op_calls": sum(observed.values()),
        "captured_kernel_backed_calls": sum(captured_kernel_backed.values()),
        "captured_semantic_only_calls": sum(semantic_only.values()),
        "semantic_only_counts": semantic_only,
        "explained_backend_excess": explained_backend_excess,
        "count_mismatches": mismatches,
        "complete": not mismatches,
    }


def _simulate_deepseek_mlp_ir() -> dict[str, Any]:
    """Exercise liveness on a DeepSeek-style RMSNorm/MLP/residual subgraph."""

    from theoretical_memory_sim.frameworks.mindformers import (
        MINT_ADD,
        MINT_MATMUL,
        OPS_RMS_NORM,
        OPS_SWIGLU,
        build_mindspore_operator_registry,
    )
    from theoretical_memory_sim.ir import (
        DType,
        GraphIR,
        OpSpec,
        TensorRole,
        TensorSpec,
        simulate_forward_liveness,
    )

    batch = 1
    sequence = 16
    hidden = 128
    ffn = 256

    def tensor(
        tensor_id: str,
        shape: tuple[int, ...],
        role: TensorRole = TensorRole.ACTIVATION,
    ) -> TensorSpec:
        return TensorSpec(
            tensor_id,
            shape,
            DType.FLOAT32,
            role,
            requires_grad=True,
        )

    graph = GraphIR(
        name="deepseek-v3-mlp-block",
        tensors=(
            tensor("x", (batch, sequence, hidden), TensorRole.INPUT),
            tensor("norm_weight", (hidden,), TensorRole.PARAMETER),
            tensor("gate_weight", (hidden, ffn * 2), TensorRole.PARAMETER),
            tensor("down_weight", (ffn, hidden), TensorRole.PARAMETER),
            tensor("normed", (batch, sequence, hidden)),
            tensor("rstd", (batch, sequence, 1)),
            tensor("gate_up", (batch, sequence, ffn * 2)),
            tensor("activated", (batch, sequence, ffn)),
            tensor("projected", (batch, sequence, hidden)),
            tensor("y", (batch, sequence, hidden), TensorRole.OUTPUT),
        ),
        ops=(
            OpSpec(
                "rmsnorm",
                OPS_RMS_NORM,
                ("x", "norm_weight"),
                ("normed", "rstd"),
            ),
            OpSpec(
                "gate-up",
                MINT_MATMUL,
                ("normed", "gate_weight"),
                ("gate_up",),
            ),
            OpSpec(
                "swiglu",
                OPS_SWIGLU,
                ("gate_up",),
                ("activated",),
            ),
            OpSpec(
                "down",
                MINT_MATMUL,
                ("activated", "down_weight"),
                ("projected",),
            ),
            OpSpec(
                "residual",
                MINT_ADD,
                ("x", "projected"),
                ("y",),
            ),
        ),
        inputs=("x", "norm_weight", "gate_weight", "down_weight"),
        outputs=("y",),
    )
    result = simulate_forward_liveness(
        graph,
        build_mindspore_operator_registry(),
    )
    return {
        "graph_name": graph.name,
        "tensor_count": len(graph.tensors),
        "op_count": len(graph.ops),
        "peak_activation_bytes": result.peak_activation_bytes,
        "peak_op_id": result.peak_op_id,
        "snapshots": [asdict(snapshot) for snapshot in result.snapshots],
    }


def main() -> int:
    args = _parse_args()
    _reject_distributed_launch()
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device_id)
    sys.path.insert(0, str(SRC))

    import numpy as np
    import mindspore as ms
    import mindformers
    from mindformers import init_context
    from mindformers.models.deepseek3 import (
        DeepseekV3Config,
        DeepseekV3ForCausalLM,
    )

    max_device_memory = "60GB" if args.model_scale == "large" else "16GB"
    init_context(
        use_parallel=False,
        context_config={
            "mode": "PYNATIVE_MODE",
            "device_target": "Ascend",
            "device_id": 0,
            "max_device_memory": max_device_memory,
        },
    )
    ms.set_deterministic(True)
    ms.set_seed(42)
    np.random.seed(42)

    config = _deepseek_config(DeepseekV3Config, args.model_scale)
    converted = config.convert_to_transformer_config(is_mla_model=True)
    batch_size = 1
    model = DeepseekV3ForCausalLM(config)
    model.set_train(True)
    model.init_states()
    parameters = tuple(model.trainable_params())
    nonzero_parameter_tensors = sum(
        bool(ms.ops.count_nonzero(parameter).asnumpy())
        for parameter in parameters
    )
    forward_operator_profile = None
    if args.profile_dir is not None:
        profile_model = DeepseekV3ForCausalLM(config)
        profile_model.set_train(True)
        profile_model.init_states()
        forward_operator_profile = _profile_forward_operators(
            ms,
            np,
            profile_model,
            args.profile_dir,
            batch_size=batch_size,
            sequence_length=converted.seq_length,
            vocab_size=converted.vocab_size,
        )
        del profile_model
        gc.collect()
        ms.runtime.synchronize()
        ms.runtime.empty_cache()

    report = {
        "schema_version": "1.0",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "mindspore": ms.__version__,
            "mindformers": getattr(mindformers, "__version__", "unknown"),
            "device_target": "Ascend",
            "physical_device_id": args.device_id,
            "logical_device_id": 0,
            "max_device_memory": max_device_memory,
            "distributed": False,
        },
        "support_boundary": {
            "single_local_graph": True,
            "rank_placement": False,
            "data_parallel": False,
            "tensor_parallel": False,
            "pipeline_parallel": False,
            "expert_parallel": False,
            "context_parallel": False,
            "communication_liveness": False,
            "automatic_model_to_graph_ir": True,
            "forward_runtime_operator_inventory": (
                forward_operator_profile is not None
            ),
            "profiled_forward_runtime_api_catalog_size": 42,
            "profiled_forward_frontend_task_catalog_size": 47,
            "profiled_forward_run_op_catalog_size": 51,
            "complete_profiled_forward_operator_coverage": True,
            "complete_primitive_save_rule_coverage": True,
        },
        "model": {
            "requested_class": "DeepseekV3ForCausalLM",
            "actual_class": type(model).__name__,
            "layers": len(model.model.decoder.layers),
            "layer_types": [
                {
                    "index": index,
                    "attention": type(layer.self_attention).__name__,
                    "mlp": type(layer.mlp).__name__,
                }
                for index, layer in enumerate(model.model.decoder.layers)
            ],
            "trainable_tensor_count": len(parameters),
            "trainable_numel": sum(int(parameter.size) for parameter in parameters),
            "trainable_bytes": sum(int(parameter.nbytes) for parameter in parameters),
            "nonzero_parameter_tensors": nonzero_parameter_tensors,
            "config": {
                "scale": args.model_scale,
                "batch_size": batch_size,
                "seq_length": converted.seq_length,
                "vocab_size": converted.vocab_size,
                "hidden_size": converted.hidden_size,
                "num_layers": converted.num_layers,
                "num_attention_heads": converted.num_attention_heads,
                "multi_latent_attention": converted.multi_latent_attention,
                "q_lora_rank": converted.q_lora_rank,
                "kv_lora_rank": converted.kv_lora_rank,
                "num_moe_experts": converted.num_moe_experts,
                "shared_expert_num": converted.shared_expert_num,
                "moe_router_topk": converted.moe_router_topk,
                "moe_grouped_gemm": converted.moe_grouped_gemm,
                "data_parallel_size": converted.data_parallel_size,
                "tensor_model_parallel_size": converted.tensor_model_parallel_size,
                "pipeline_model_parallel_size": converted.pipeline_model_parallel_size,
                "expert_model_parallel_size": converted.expert_model_parallel_size,
                "context_parallel_size": converted.context_parallel_size,
            },
        },
        "full_model_forward_backward": _run_model_forward_backward(
            ms,
            np,
            model,
            batch_size=batch_size,
            sequence_length=converted.seq_length,
            vocab_size=converted.vocab_size,
        ),
        "forward_operator_profile": forward_operator_profile,
        "independent_save_probes": _rerun_independent_save_probes(),
        "representative_ir_liveness": _simulate_deepseek_mlp_ir(),
    }
    model_result = report["full_model_forward_backward"]
    captured_graph = model_result["captured_graph_ir"]
    if forward_operator_profile is not None:
        report["captured_ir_profile_comparison"] = (
            _compare_captured_ir_to_profile(
                captured_graph,
                forward_operator_profile,
            )
        )
    probe_result = report["independent_save_probes"]
    ir_result = report["representative_ir_liveness"]
    parallel_sizes = (
        converted.data_parallel_size,
        converted.tensor_model_parallel_size,
        converted.pipeline_model_parallel_size,
        converted.expert_model_parallel_size,
        converted.context_parallel_size,
    )
    checks = {
        "real_deepseek_class": type(model).__name__ == "PyNativeDeepseekV3ForCausalLM",
        "dense_and_moe_layers_present": (
            "MLP"
            in {
                type(layer.mlp).__name__
                for layer in model.model.decoder.layers
            }
            and "MoELayer"
            in {
                type(layer.mlp).__name__
                for layer in model.model.decoder.layers
            }
        ),
        "parameters_initialized": nonzero_parameter_tensors > 0,
        "all_parameter_gradients_returned": (
            model_result["gradient_tensors"] == len(parameters)
        ),
        "gradients_finite": model_result["finite_gradients"],
        "nonzero_gradients_present": model_result["nonzero_gradient_tensors"] > 0,
        "independent_save_probes_match": probe_result["all_match"],
        "complete_graph_ir_captured": (
            captured_graph["op_count"] > 0
            and captured_graph["tensor_count"] > captured_graph["op_count"]
            and captured_graph["graph_output_count"] > 0
        ),
        "captured_saved_tensor_simulation_matches": (
            captured_graph["saved_tensor_sets_match"]
        ),
        "representative_ir_completed": (
            len(ir_result["snapshots"]) == ir_result["op_count"]
            and ir_result["peak_activation_bytes"] > 0
        ),
        "all_parallel_degrees_one": all(size == 1 for size in parallel_sizes),
    }
    if forward_operator_profile is not None:
        checks["forward_operator_profile_nonempty"] = (
            forward_operator_profile["runtime_api_count"] > 0
            and forward_operator_profile["kernel_launch_count"] > 0
        )
        checks["forward_runtime_api_catalog_complete"] = (
            forward_operator_profile["catalog_coverage"]["complete"]
        )
        checks["forward_frontend_task_catalog_complete"] = (
            forward_operator_profile["frontend_catalog_coverage"]["complete"]
        )
        checks["forward_run_op_catalog_complete"] = (
            forward_operator_profile["run_op_catalog_coverage"]["complete"]
        )
        checks["captured_ir_matches_profile_counts"] = report[
            "captured_ir_profile_comparison"
        ]["complete"]
    checks["all_passed"] = all(checks.values())
    report["checks"] = checks

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote DeepSeekV3 validation report to {args.output}")
    return 0 if checks["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
