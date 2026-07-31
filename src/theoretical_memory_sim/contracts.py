"""Executable interface contracts for the design.

This module intentionally contains no simulation implementation.  It gives the
design documents a type-checked vocabulary and a stable starting point for
Phase 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, NewType, Protocol, TypeAlias


TensorId = NewType("TensorId", str)
StorageId = NewType("StorageId", str)
OpId = NewType("OpId", str)
LayerId = NewType("LayerId", str)
TaskId = NewType("TaskId", str)
RankClass = NewType("RankClass", str)
LeaseId = NewType("LeaseId", str)
DimExpr: TypeAlias = int | str
JsonScalar: TypeAlias = str | int | float | bool | None


class TensorRole(str, Enum):
    PARAMETER = "parameter"
    ACTIVATION = "activation"
    GRADIENT = "gradient"
    OPTIMIZER_STATE = "optimizer_state"
    COMMUNICATION = "communication"
    WORKSPACE = "workspace"
    CHECKPOINT = "checkpoint"
    SWAP_BUFFER = "swap_buffer"
    FRAMEWORK = "framework"


class MemoryPool(str, Enum):
    DEVICE = "device"
    HOST = "host"
    COMMUNICATION = "communication"
    FRAMEWORK = "framework"


class Residency(str, Enum):
    NONE = "none"
    DEVICE = "device"
    HOST = "host"
    BOTH = "both"


class Phase(str, Enum):
    INIT = "init"
    FORWARD = "forward"
    BACKWARD = "backward"
    RECOMPUTE = "recompute"
    GRAD_SYNC = "grad_sync"
    OPTIMIZER = "optimizer"
    FINALIZE = "finalize"


class TaskKind(str, Enum):
    COMPUTE = "compute"
    COLLECTIVE = "collective"
    P2P_SEND = "p2p_send"
    P2P_RECV = "p2p_recv"
    RECOMPUTE = "recompute"
    OPTIMIZER = "optimizer"
    SWAP_OUT = "swap_out"
    SWAP_IN = "swap_in"
    BARRIER = "barrier"


class ActionKind(str, Enum):
    ALLOCATE = "allocate"
    ACQUIRE = "acquire"
    RELEASE = "release"
    CHANGE_RESIDENCY = "change_residency"
    ANNOTATE = "annotate"


@dataclass(frozen=True)
class Provenance:
    kind: str
    source: str
    confidence: str
    note: str = ""


@dataclass(frozen=True)
class MeshAxis:
    name: str
    degree: int


@dataclass(frozen=True)
class DeviceMesh:
    axes: tuple[MeshAxis, ...]


@dataclass(frozen=True)
class Shard:
    tensor_axis: int
    mesh_axis: str


@dataclass(frozen=True)
class Replicate:
    mesh_axis: str


@dataclass(frozen=True)
class Partial:
    mesh_axis: str
    reduce_op: str = "sum"


Placement: TypeAlias = Shard | Replicate | Partial


@dataclass(frozen=True)
class TensorSpec:
    id: TensorId
    shape: tuple[DimExpr, ...]
    dtype_bytes: int
    storage_id: StorageId
    role: TensorRole
    placement: tuple[Placement, ...] = ()
    alias_of: TensorId | None = None
    provenance: Provenance | None = None


@dataclass(frozen=True)
class StorageSpec:
    id: StorageId
    owner_tensor: TensorId
    alignment: int = 1
    pool: MemoryPool = MemoryPool.DEVICE
    persistent: bool = False


@dataclass(frozen=True)
class TemporarySpec:
    name: str
    bytes_expr: DimExpr
    role: TensorRole = TensorRole.WORKSPACE


@dataclass(frozen=True)
class OpSpec:
    id: OpId
    op_type: str
    inputs: tuple[TensorId, ...]
    outputs: tuple[TensorId, ...]
    parameters: tuple[TensorId, ...] = ()
    saves_for_backward: tuple[TensorId, ...] = ()
    workspace: tuple[TemporarySpec, ...] = ()
    backward_workspace: tuple[TemporarySpec, ...] = ()
    attrs: Mapping[str, JsonScalar] = field(default_factory=dict)
    provenance: Provenance | None = None


@dataclass(frozen=True)
class LayerSpec:
    id: LayerId
    layer_type: str
    ops: tuple[OpId, ...]
    attrs: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True)
class DataEdge:
    producer: OpId
    consumer: OpId
    tensor: TensorId


@dataclass(frozen=True)
class ModelIR:
    name: str
    dimensions: Mapping[str, int]
    tensors: Mapping[TensorId, TensorSpec]
    storages: Mapping[StorageId, StorageSpec]
    ops: Mapping[OpId, OpSpec]
    layers: tuple[LayerSpec, ...]
    edges: tuple[DataEdge, ...]
    schema_version: str = "1.0"


@dataclass(frozen=True)
class ResolvedTensor:
    tensor_id: TensorId
    rank_class: RankClass
    local_shape: tuple[int, ...]
    local_numel: int
    logical_bytes: int
    allocated_bytes: int
    placement: tuple[Placement, ...]


@dataclass(frozen=True)
class ResolvedModel:
    source: ModelIR
    mesh: DeviceMesh
    tensors: Mapping[tuple[RankClass, TensorId], ResolvedTensor]
    rank_classes: tuple[RankClass, ...]


@dataclass(frozen=True)
class EventLocation:
    stage: int
    phase: Phase
    microbatch: int | None = None
    virtual_chunk: int | None = None
    layer_id: LayerId | None = None
    op_id: OpId | None = None


@dataclass(frozen=True)
class MemoryAction:
    kind: ActionKind
    storage_id: StorageId
    bytes: int = 0
    bucket: str = ""
    lease_id: LeaseId | None = None
    residency: Residency | None = None
    note: str = ""


@dataclass(frozen=True)
class Task:
    id: TaskId
    kind: TaskKind
    phase: Phase
    rank_class: RankClass
    location: EventLocation
    dependencies: tuple[TaskId, ...]
    effects: tuple[MemoryAction, ...] = ()
    attrs: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPlan:
    tasks: Mapping[TaskId, Task]
    order_by_rank: Mapping[RankClass, tuple[TaskId, ...]]
    schedule_name: str
    metadata: Mapping[str, JsonScalar] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryEvent:
    index: int
    rank_class: RankClass
    task_id: TaskId
    location: EventLocation
    actions: tuple[MemoryAction, ...]


@dataclass(frozen=True)
class ParallelConfig:
    dp_replicate: int = 1
    dp_shard: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    sequence_parallel: bool = False
    context_parallel_method: str = "none"
    layers_per_stage: tuple[int, ...] | None = None
    virtual_pipeline_chunks: int = 1
    fsdp_prefetch_depth: int = 0
    reshard_after_forward: str = "default"


@dataclass(frozen=True)
class ScheduleConfig:
    name: str = "sequential"
    microbatches: int = 1
    gradient_accumulation_steps: int = 1


@dataclass(frozen=True)
class RecomputeRegion:
    id: str
    layer_ids: tuple[LayerId, ...] = ()
    op_selectors: tuple[str, ...] = ()
    replay_communication: bool = True


@dataclass(frozen=True)
class RecomputePolicy:
    mode: str = "none"
    regions: tuple[RecomputeRegion, ...] = ()


@dataclass(frozen=True)
class SwapPolicy:
    enabled: bool = False
    targets: tuple[str, ...] = ()
    mode: str = "optimistic"
    prefetch_distance: int = 1
    host_capacity_bytes: int | None = None


@dataclass(frozen=True)
class OffloadPolicy:
    parameters: bool = False
    gradients: bool = False
    optimizer_states: bool = False


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adamw"
    parameter_bytes_per_element: int = 2
    gradient_bytes_per_element: int = 4
    state_bytes_per_element: int = 12
    workspace_bytes: int = 0


@dataclass(frozen=True)
class HardwareConfig:
    device_capacity_bytes: int
    host_capacity_bytes: int | None = None
    communication_reserve_bytes: int = 0
    framework_reserve_bytes: int = 0


@dataclass(frozen=True)
class AllocatorConfig:
    name: str = "aligned"
    block_size: int = 512
    fragmentation_rate: float = 0.0


@dataclass(frozen=True)
class SimulationConfig:
    parallel: ParallelConfig
    schedule: ScheduleConfig
    recompute: RecomputePolicy
    swap: SwapPolicy
    offload: OffloadPolicy
    optimizer: OptimizerConfig
    hardware: HardwareConfig
    allocator: AllocatorConfig
    strict: bool = True


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    message: str
    location: str | None = None
    remediation: str | None = None


@dataclass(frozen=True)
class Peak:
    bytes: int
    event_index: int
    location: EventLocation
    by_bucket: Mapping[str, int]


@dataclass(frozen=True)
class MemorySnapshot:
    event_index: int
    location: EventLocation
    logical_total_bytes: int
    allocated_total_bytes: int
    reserved_estimate_bytes: int
    host_total_bytes: int
    by_bucket: Mapping[str, int]


@dataclass(frozen=True)
class RankMemoryReport:
    logical_peak: Peak
    allocated_peak: Peak
    reserved_peak: Peak
    host_peak: Peak
    timeline: tuple[MemorySnapshot, ...]
    swap_out_bytes: int = 0
    swap_in_bytes: int = 0


@dataclass(frozen=True)
class MemoryReport:
    model_name: str
    rank_reports: Mapping[RankClass, RankMemoryReport]
    tightest_rank: RankClass
    allocated_oom: bool
    reserved_oom: bool
    diagnostics: tuple[Diagnostic, ...] = ()
    provenance: tuple[Provenance, ...] = ()
    schema_version: str = "1.0"


class ModelProvider(Protocol):
    def load(self, source: object) -> ModelIR: ...


class PlacementResolver(Protocol):
    def resolve(
        self,
        model: ModelIR,
        parallel: ParallelConfig,
        allocator: AllocatorConfig,
    ) -> ResolvedModel: ...


class ScheduleProvider(Protocol):
    name: str

    def build(
        self,
        model: ResolvedModel,
        config: ScheduleConfig,
        backward: object,
    ) -> ExecutionPlan: ...


class PolicyPass(Protocol):
    name: str

    def apply(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
        config: SimulationConfig,
    ) -> ExecutionPlan: ...


class MemoryEventEmitter(Protocol):
    def emit(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
    ) -> Iterable[MemoryEvent]: ...


class LivenessAnalyzer(Protocol):
    def analyze(
        self,
        events: Iterable[MemoryEvent],
        hardware: HardwareConfig,
        allocator: AllocatorConfig,
    ) -> object: ...


class ReportBuilder(Protocol):
    def build(
        self,
        model: ResolvedModel,
        plan: ExecutionPlan,
        analysis: object,
    ) -> MemoryReport: ...


class TheoreticalMemoryEvaluator(Protocol):
    def evaluate(
        self,
        model: ModelIR,
        config: SimulationConfig,
    ) -> MemoryReport: ...

