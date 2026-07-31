"""Minimal forward activation-liveness simulation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .core import GraphIR, TensorRole
from .operator_rules import OperatorRuleRegistry


_PERSISTENT_ROLES = {TensorRole.PARAMETER, TensorRole.CONSTANT}


@dataclass(frozen=True)
class ForwardSnapshot:
    op_id: str
    allocated: tuple[str, ...]
    saved_for_backward: tuple[str, ...]
    released: tuple[str, ...]
    live_after: tuple[str, ...]
    activation_bytes_during_op: int
    activation_bytes_after_op: int


@dataclass(frozen=True)
class ForwardLiveness:
    snapshots: tuple[ForwardSnapshot, ...]
    peak_activation_bytes: int
    peak_op_id: str | None


def simulate_forward_liveness(
    graph: GraphIR,
    registry: OperatorRuleRegistry,
) -> ForwardLiveness:
    """Simulate logical activation lifetimes in the graph's forward order.

    Parameters are treated as persistent model state and excluded from the
    activation total.  Saved operator-internal auxiliaries are counted as
    activations and remain live until a later backward simulation consumes
    them.
    """

    tensor_by_id = {tensor.id: tensor for tensor in graph.tensors}
    remaining_users = Counter(
        tensor_id
        for op in graph.ops
        for tensor_id in op.inputs
    )
    live = {
        tensor_id
        for tensor_id in graph.inputs
        if tensor_by_id[tensor_id].role not in _PERSISTENT_ROLES
    }
    saved: set[str] = set()
    auxiliary_bytes: dict[str, int] = {}
    graph_outputs = set(graph.outputs)
    snapshots: list[ForwardSnapshot] = []
    peak_bytes = 0
    peak_op_id: str | None = None

    def current_bytes() -> int:
        storages: dict[str, int] = {}
        for tensor_id in live:
            tensor = tensor_by_id[tensor_id]
            storages[tensor.effective_storage_id] = max(
                storages.get(tensor.effective_storage_id, 0),
                tensor.effective_storage_nbytes,
            )
        tensor_bytes = sum(storages.values())
        return tensor_bytes + sum(auxiliary_bytes.values())

    for op in graph.ops:
        missing = [
            tensor_id
            for tensor_id in op.inputs
            if tensor_by_id[tensor_id].role not in _PERSISTENT_ROLES
            and tensor_id not in live
        ]
        if missing:
            raise RuntimeError(f"{op.id}: inputs are not live: {missing}")

        allocated = tuple(
            tensor_id
            for tensor_id in op.outputs
            if tensor_by_id[tensor_id].role not in _PERSISTENT_ROLES
        )
        live.update(allocated)

        rule = registry.require(op.operator)
        saved_ids = (
            op.saved_for_backward
            if op.saved_for_backward is not None
            else rule.resolve_tensor_ids(op, graph)
        )
        saved.update(
            tensor_id
            for tensor_id in saved_ids
            if tensor_by_id[tensor_id].role not in _PERSISTENT_ROLES
        )
        auxiliary_ids: list[str] = []
        auxiliary_saves = (
            ()
            if op.saved_for_backward is not None
            else rule.materialize_auxiliary_saves(op, graph)
        )
        for tensor in auxiliary_saves:
            auxiliary_bytes[tensor.id] = tensor.nbytes
            auxiliary_ids.append(tensor.id)

        during_bytes = current_bytes()
        if during_bytes > peak_bytes:
            peak_bytes = during_bytes
            peak_op_id = op.id

        for tensor_id in op.inputs:
            remaining_users[tensor_id] -= 1

        released: list[str] = []
        candidates = tuple(dict.fromkeys(op.inputs + op.outputs))
        for tensor_id in candidates:
            tensor = tensor_by_id[tensor_id]
            if tensor.role in _PERSISTENT_ROLES:
                continue
            if (
                remaining_users[tensor_id] == 0
                and tensor_id not in saved
                and tensor_id not in graph_outputs
                and tensor_id in live
            ):
                live.remove(tensor_id)
                released.append(tensor_id)

        snapshots.append(
            ForwardSnapshot(
                op_id=op.id,
                allocated=allocated,
                saved_for_backward=tuple(saved_ids) + tuple(auxiliary_ids),
                released=tuple(released),
                live_after=tuple(sorted(live | set(auxiliary_bytes))),
                activation_bytes_during_op=during_bytes,
                activation_bytes_after_op=current_bytes(),
            )
        )

    return ForwardLiveness(
        snapshots=tuple(snapshots),
        peak_activation_bytes=peak_bytes,
        peak_op_id=peak_op_id,
    )
