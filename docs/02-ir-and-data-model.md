# IR 与数据模型

## 1. 设计目标

IR 必须同时满足：

- 框架无关；
- 支持符号 shape；
- 区分逻辑 Tensor 与物理 Storage；
- 显式描述 save-for-backward 和 workspace；
- 能承载 DP/TP/CP/EP/FSDP placement；
- 能实例化到 stage、microbatch、phase；
- 足够稳定，可由手写 ModelSpec、FX/export 或源码提取共同生成。

设计采用三层 IR：

```text
ModelIR        全局模型语义
ResolvedModel 已代入并行切分后的每-rank语义
ExecutionPlan 已展开训练调度和策略的逻辑任务
```

## 2. ModelIR

### 2.1 SymbolicDimension

Shape 维度使用受限符号表达式，不允许执行任意 Python：

```python
SymbolicDimension = int | Symbol | Add | Mul | ExactDiv | CeilDiv
```

支持示例：

```text
S
B
H
n_heads * head_dim
ceil_div(S * B * topk, n_experts)
```

所有除法必须显式选择：

- `ExactDiv(a, b)`：不能整除则报错；
- `CeilDiv(a, b)`：用于 capacity/padding；
- 禁止静默 floor。

### 2.2 TensorSpec

```python
@dataclass(frozen=True)
class TensorSpec:
    id: TensorId
    shape: tuple[DimExpr, ...]
    dtype: DType
    storage_id: StorageId
    role: TensorRole
    placement: PlacementSpec
    alias: AliasSpec | None = None
    provenance: Provenance | None = None
```

`role` 建议枚举：

```text
PARAMETER
ACTIVATION
GRADIENT
OPTIMIZER_STATE
COMMUNICATION
WORKSPACE
CHECKPOINT
SWAP_BUFFER
FRAMEWORK
```

### 2.3 StorageSpec

Tensor 与 Storage 分离：

```python
@dataclass(frozen=True)
class StorageSpec:
    id: StorageId
    owner_tensor: TensorId
    alignment: int = 1
    pool: MemoryPool = MemoryPool.DEVICE
    persistent: bool = False
```

以下 Tensor 必须共享 Storage：

- view/reshape；
- 不产生拷贝的 transpose；
- tied embedding/lm_head；
- 明确的参数共享；
- slice view。

以下操作通常产生新 Storage：

- contiguous；
- cast；
- clone；
- collective 输出；
- H2D prefetch 后的设备副本。

### 2.4 OpSpec

```python
@dataclass(frozen=True)
class OpSpec:
    id: OpId
    op_type: str
    inputs: tuple[TensorId, ...]
    outputs: tuple[TensorId, ...]
    parameters: tuple[TensorId, ...]

    saves_for_backward: tuple[TensorId, ...]
    workspace: tuple[TemporarySpec, ...] = ()
    backward_workspace: tuple[TemporarySpec, ...] = ()

    attrs: Mapping[str, JsonValue] = field(default_factory=dict)
    provenance: Provenance | None = None
```

`saves_for_backward` 是理论内存正确性的核心契约。无法确认时必须：

- 使用保守上界；或
- 标记 `UNKNOWN_SAVE_SET` 并拒绝严格模式评估。

### 2.5 LayerSpec 与 ModelIR

```python
@dataclass(frozen=True)
class LayerSpec:
    id: LayerId
    layer_type: str
    ops: tuple[OpId, ...]
    attrs: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelIR:
    name: str
    dimensions: Mapping[str, int]
    tensors: Mapping[TensorId, TensorSpec]
    storages: Mapping[StorageId, StorageSpec]
    ops: Mapping[OpId, OpSpec]
    layers: tuple[LayerSpec, ...]
    edges: tuple[DataEdge, ...]
    shared_parameters: tuple[SharedStorageGroup, ...] = ()
```

`ModelIR` 必须经过结构校验：

- ID 全局唯一；
- op 输入输出引用存在；
- DAG 无环，循环模型需先展开为有限训练 step；
- Storage owner 存在；
- alias 不形成循环；
- 同一 Storage 的 dtype/容量关系可证明；
- layer 顺序与 op 拓扑一致；
- 参数共享关系不冲突。

## 3. Placement 模型

### 3.1 DeviceMesh

```python
@dataclass(frozen=True)
class DeviceMesh:
    axes: tuple[MeshAxis, ...]


@dataclass(frozen=True)
class MeshAxis:
    name: str
    degree: int
```

典型轴：

```text
dp_replicate
dp_shard
tp
pp
cp
ep
```

EP 通常位于某个复合域内，不能默认作为 world size 的独立乘数。具体 mesh 关系由
`ParallelConfig` 和 placement rule 明确给出。

### 3.2 PlacementSpec

```python
Placement = Replicate | Shard | Partial

@dataclass(frozen=True)
class Shard:
    tensor_axis: int
    mesh_axis: str

@dataclass(frozen=True)
class Partial:
    mesh_axis: str
    reduce_op: str
```

示例：

```text
Q[S, B, N, D]
  S 轴按 CP shard
  N 轴按 TP shard

ExpertWeight[E, H, F]
  E 轴按 EP shard
  F 轴按 TP shard
  Storage 再按 expert-FSDP shard
```

### 3.3 ResolvedTensor

```python
@dataclass(frozen=True)
class ResolvedTensor:
    tensor_id: TensorId
    rank_class: RankClass
    local_shape: tuple[int, ...]
    local_numel: int
    logical_bytes: int
    allocated_bytes: int
    placement: ResolvedPlacement
```

不要求为每个物理 rank 复制对象。若若干 rank 具有相同 stage 和 placement，可使用 `RankClass` 聚合：

```text
RankClass(stage=0, expert_partition=0, tp_partition=any-equivalent)
```

只有存在不对称层分配、专家放置或硬件容量时才展开为单 rank。

## 4. ExecutionPlan IR

### 4.1 Task

```python
@dataclass(frozen=True)
class Task:
    id: TaskId
    kind: TaskKind
    phase: Phase
    rank_class: RankClass
    stage: int
    microbatch: int | None
    virtual_chunk: int | None
    layer_id: LayerId | None
    op_id: OpId | None
    dependencies: tuple[TaskId, ...]
    effects: tuple[MemoryEffect, ...]
    attrs: Mapping[str, JsonValue] = field(default_factory=dict)
```

`TaskKind`：

```text
COMPUTE
COLLECTIVE
P2P_SEND
P2P_RECV
RECOMPUTE
OPTIMIZER
SWAP_OUT
SWAP_IN
BARRIER
```

`Phase`：

```text
INIT
FORWARD
BACKWARD
RECOMPUTE
GRAD_SYNC
OPTIMIZER
FINALIZE
```

### 4.2 MemoryEffect

策略 Pass 可直接给 Task 添加标准化内存语义：

```python
MemoryEffect = (
    Allocate
    | AcquireLease
    | ReleaseLease
    | ChangeResidency
    | MarkLastUse
)
```

Effect 与最终 Event 的区别：

- Effect 隶属于 Task，可能带相对时机 `TASK_START/TASK_END`；
- Event 是计划线性化后带确定逻辑索引的记录。

### 4.3 ExecutionPlan

```python
@dataclass(frozen=True)
class ExecutionPlan:
    tasks: Mapping[TaskId, Task]
    order_by_rank: Mapping[RankClass, tuple[TaskId, ...]]
    schedule_name: str
    metadata: Mapping[str, JsonValue]
```

理论分析要求 `order_by_rank` 确定。若输入只有偏序图，Planner 必须按照稳定规则线性化，例如：

```text
stage → schedule slot → microbatch → virtual chunk → phase → layer → op
```

## 5. MemoryEvent

```python
@dataclass(frozen=True)
class MemoryEvent:
    index: int
    rank_class: RankClass
    task_id: TaskId
    location: EventLocation
    actions: tuple[MemoryAction, ...]
```

`MemoryAction`：

```text
ALLOCATE(storage, bucket, bytes)
ACQUIRE(storage, lease)
RELEASE(storage, lease)
CHANGE_RESIDENCY(storage, DEVICE|HOST|BOTH|NONE)
FREE(storage)
ANNOTATE(key, value)
```

建议 `FREE` 由 LivenessAnalyzer 根据 lease 自动推导；Emitter 只发 `RELEASE`。显式 `FREE` 仅用于
强制生命周期契约或测试。

## 6. 内存桶

桶只用于报告，不能决定生命周期：

```text
parameter
optimizer_state
activation_saved
checkpoint_boundary
recompute_temporary
gradient
gradient_accumulation
communication
fsdp_gather
p2p
workspace_forward
workspace_backward
optimizer_workspace
swap_device_buffer
swap_host
framework_reserve
```

同一 Storage 只能有一个主桶，避免汇总重复；可额外携带多个 tags 用于查询。

## 7. Provenance

```python
@dataclass(frozen=True)
class Provenance:
    kind: str
    # declared / source-derived / trace-validated / calibrated / assumed
    source: str
    confidence: str
    note: str = ""
```

报告应能回答：

```text
该 512 MiB 从哪一个 Tensor 来？
全局 shape 是什么？
为什么除以 TP/CP？
为什么在这个事件仍然驻留？
哪个 lease 阻止了释放？
这是理论规则还是标定常数？
```

