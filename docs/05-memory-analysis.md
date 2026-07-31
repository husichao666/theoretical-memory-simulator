# 理论内存分析算法

## 1. 输入与输出

输入：

```text
ResolvedModel
ExecutionPlan
ordered MemoryEvent stream
HardwareConfig
AllocatorConfig
```

输出：

```text
每 rank/stage logical timeline
allocated timeline
host timeline
peak event
peak breakdown
OOM 判断
对象级解释
```

## 2. 核心状态

```python
@dataclass
class StorageState:
    storage_id: StorageId
    logical_bytes: int
    allocated_bytes: int
    bucket: MemoryBucket
    residency: Residency
    leases: set[Lease]
    allocated: bool
    provenance: Provenance
```

Analyzer 为每个 `RankClass` 维护：

```python
@dataclass
class RankMemoryState:
    storages: dict[StorageId, StorageState]
    current_logical_by_bucket: dict[MemoryBucket, int]
    current_allocated_by_bucket: dict[MemoryBucket, int]
    host_bytes_by_bucket: dict[MemoryBucket, int]
    peak: PeakState
```

## 3. Lease 模型

Lease 表示 Storage 不能释放的原因：

```python
@dataclass(frozen=True)
class Lease:
    owner: str
    reason: LeaseReason
```

`LeaseReason`：

```text
PERSISTENT
FORWARD_CONSUMER
BACKWARD_SAVE
CHECKPOINT_BOUNDARY
COMMUNICATION
P2P_SEND
GRADIENT_ACCUMULATION
OPTIMIZER
SWAP_TRANSFER
HOST_COPY
```

释放规则：

```text
device leases 为空且 residency 不含 DEVICE
  → device storage 可 free

host leases 为空且 residency 不含 HOST
  → host storage 可 free
```

实现可将 device/host lease 分开，避免同一 lease 语义模糊。

## 4. Event Emitter

Emitter 根据 Task 生成事件，不负责统计：

```python
class MemoryEventEmitter:
    def emit(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
    ) -> Iterable[MemoryEvent]:
        ...
```

### 4.1 Compute task

Task start：

- 校验输入 DEVICE resident；
- 为输入添加 consumer lease；
- allocate forward/backward workspace；
- 必要时 allocate output Storage。

Task end：

- 输出获得下游或 backward lease；
- 释放输入 consumer lease；
- 释放 workspace；
- 若输入已 last-use 且无 lease，允许 free。

### 4.2 Collective task

根据 collective contract：

- allocate send/recv/output/staging buffer；
- 保持输入 communication lease；
- task end 释放临时 buffer；
- collective output 获得下游 lease。

### 4.3 Optimizer task

- 梯度保持 optimizer lease；
- allocate optimizer workspace；
- 更新结束后释放梯度；
- workspace 释放；
- 参数/状态按 offload policy 保留或改变 residency。

## 5. 顺序扫描算法

```python
def analyze(events):
    states = {}

    for event in events:
        state = states[event.rank_class]

        for action in event.actions:
            apply_action(state, action)

        release_unleased_storage(state)
        assert_invariants(state, event)

        snapshot = make_sparse_snapshot(state, event)
        update_peak(state, snapshot)

    assert_all_ephemeral_released(states)
    return build_analysis(states)
```

时间复杂度：

```text
O(number_of_actions + number_of_sparse_snapshots)
```

不应在每个事件重新遍历全部 Storage。当前总量通过 bucket 增量维护。

## 6. 快照

默认只记录内存发生变化的事件：

```python
@dataclass(frozen=True)
class MemorySnapshot:
    event_index: int
    location: EventLocation
    logical_total_bytes: int
    allocated_total_bytes: int
    host_total_bytes: int
    by_bucket: Mapping[MemoryBucket, int]
    deltas: tuple[StorageDelta, ...]
```

峰值快照额外保存完整 live-set 索引，普通快照只保存 delta，避免报告过大。

## 7. AllocatorModel

```python
class AllocatorModel(Protocol):
    def allocate(self, request_bytes: int, pool: MemoryPool) -> Allocation:
        ...

    def free(self, allocation: Allocation) -> None:
        ...

    def reserved_bytes(self, pool: MemoryPool) -> int:
        ...
```

### 7.1 IdealAllocator

```text
allocated = logical
reserved = allocated
```

用于公式验证和搜索快速模式。

### 7.2 AlignedAllocator

```text
allocated = align_up(logical, block_size)
reserved_estimate
  = allocated_live
  + configured_pool_reserve
  + fragmentation_rate × allocated_live
```

这是推荐 MVP。

### 7.3 CachingAllocator

可选扩展：

- size bins；
- block split/merge；
- cached free blocks；
- reserved pool；
- 大块/小块池。

它仍然只按逻辑事件工作，不需要物理时间。

## 8. 峰值与 OOM

每个 rank：

```text
logical_peak   = max(snapshot.logical_total)
allocated_peak = max(snapshot.allocated_total)
reserved_peak  = max(snapshot.reserved_estimate)
```

注意三个峰值可能发生在不同事件，必须分别记录对应 `peak_event`。

OOM：

```text
allocated_oom = allocated_peak > device_capacity
reserved_oom  = reserved_peak > device_capacity
```

等于容量是否判 OOM 由配置明确，默认采用严格大于。

## 9. 峰值解释

报告应能沿对象反查：

```text
Peak @ stage3 / mb7 / backward / layer42

activation_saved       12.0 GiB
fsdp_gather             8.4 GiB
gradient                6.1 GiB
optimizer_state         4.0 GiB
workspace_backward      2.2 GiB
...
```

对象详情：

```text
storage: mb7/l42/flash/q
global shape: [S, B, heads, head_dim]
local shape:  [S/CP, B, heads/TP, head_dim]
bytes: 512 MiB
resident because:
  BACKWARD_SAVE owned by bwd/l42/flash
provenance:
  source-derived save_for_backward
```

## 10. 重计算分析

Analyzer 不识别“重计算模式”，只看到：

- 首次 forward 缺少内部 backward lease；
- checkpoint boundary 仍保留；
- backward 前出现 replay task；
- replay 产生新的 temporary Storage。

因此 full/selective/custom 策略不会污染核心扫描逻辑。

## 11. Swap 分析

设备和主机状态分别统计：

```text
DEVICE → HOST
  device bytes 减少
  host bytes 增加

HOST → BOTH
  prefetch 时 device bytes 增加

BOTH → DEVICE/NONE
  consumer 后释放对应副本
```

理论报告必须附加：

```text
Swap timeline ignores bandwidth and transfer stalls.
```

## 12. 一致性不变量

每个事件后检查：

- 当前字节数非负；
- bucket 之和等于 total；
- allocated ≥ logical；
- 同一 rank 同一 Storage 不重复 allocate；
- 未驻留的 Storage 不能被消费；
- lease 不允许重复 acquire 或释放不存在的 lease；
- persistent Storage 不得在 finalize 前意外释放；
- ephemeral Storage 在 step 结束后全部释放；
- Host/Device BOTH 时两侧分别计数；
- alias Tensor 不产生额外 Storage；
- peak live-set 汇总等于 peak total。

严格模式中任何违反都应抛出结构化异常，而不是 warning 后继续出数。

