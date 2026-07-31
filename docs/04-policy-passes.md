# 策略 Pass：并行、重算与 Swap

## 1. Policy Pipeline

策略通过有序 Pass 应用到 `ResolvedModel` 或 `ExecutionPlan`：

```python
class PolicyPass(Protocol):
    name: str

    def apply(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
        config: SimulationConfig,
    ) -> ExecutionPlan:
        ...
```

推荐顺序：

```text
Placement/Communication Lowering
  → Autograd
  → Pipeline Expansion
  → Recompute
  → FSDP Lifecycle
  → Gradient/Optimizer Offload
  → Activation Swap
  → Plan Validation
```

顺序属于公共契约，不能由调用方任意重排。若两个 Pass 不可交换，应在测试中固化反例。

## 2. 并行与 Placement

### 2.1 TP

TP rule 负责：

- 指定权重和激活的 shard 轴；
- 计算 local shape；
- 标记 partial output；
- 在 placement mismatch 处插入 all-reduce/all-gather/reduce-scatter；
- 描述 sequence parallel。

TP 不直接修改当前内存计数，只产生：

- 更小的本地 Storage；
- 显式通信 Task；
- 通信输出和 buffer Storage。

### 2.2 CP

CP 必须区分算法：

- Ulysses；
- Ring Attention；
- Colossal；
- Hybrid。

不同算法可能让不同 Tensor 采用：

- query sequence shard；
- KV full-sequence gather；
- ring block buffer；
- all-to-all staging。

禁止用统一的“所有含 S 的 Tensor 除以 CP”规则。

### 2.3 EP

EP 至少描述：

- 专家权重放置；
- token dispatch/combine；
- capacity/padding/skew 口径；
- all-to-all staging；
- shared expert 是否复制；
- expert-FSDP 域。

理论 OOM 模式建议支持：

```text
balanced  理想均衡
capacity  capacity 上界
skew      用户给定最忙 rank 因子
```

### 2.4 PP/VPP

PP 由 ExecutionPlanner 实例化，不修改 Tensor 的非 stage 切分。参数和层只驻留在其归属 stage；
P2P boundary Tensor 通过显式任务跨 stage。

### 2.5 FSDP

FSDP 影响：

- 持久参数 shard；
- forward all-gather；
- backward re-gather；
- reduce-scatter gradient；
- prefetch depth；
- reshard-after-forward 生命周期；
- grouped-FSDP 子域；
- CPU offload。

每个参数组应拥有明确生命周期模板：

```text
PARAM_SHARD persistent
  → allocate GATHERED_PARAM
  → compute lease
  → optional keep-until-backward
  → release/free
  → backward regather
  → reduce-scatter gradient
```

## 3. Recompute Pass

### 3.1 输入

```python
@dataclass(frozen=True)
class RecomputePolicy:
    mode: str
    # none / full / selective
    regions: tuple[RecomputeRegion, ...] = ()


@dataclass(frozen=True)
class RecomputeRegion:
    id: str
    layer_ids: tuple[LayerId, ...]
    op_selectors: tuple[OpSelector, ...]
    replay_communication: bool = True
```

### 3.2 Full recompute 变换

原始：

```mermaid
flowchart LR
    F["Forward Region<br/>保存内部 activation"] --> B["Backward Region"]
```

变换后：

```mermaid
flowchart LR
    F["Forward Region<br/>仅保存边界"] --> R["Replay Forward<br/>临时 activation"]
    R --> B["Backward Region"]
```

Pass 必须：

1. 找出重算区域输入边界；
2. 移除首次 forward 内部 Tensor 的 backward lease；
3. 为边界 Tensor 添加 checkpoint lease；
4. 在对应 backward 前插入 replay tasks；
5. replay Tensor 使用新的 instance/storage ID；
6. backward 改为消费 replay Tensor；
7. backward 后释放 replay 与 checkpoint lease；
8. 根据配置决定通信是否重放。

### 3.3 Selective recompute

对选中的 op 形成 checkpoint islands。每个 island 的外部输入是边界，不能简单清除所有选中 op 的 saves。

算法：

```text
selected op induced subgraph
  → 连通分量
  → 对每个分量找 incoming boundary
  → 首次 forward 只保留 boundary
  → backward 前按拓扑重放分量
```

必须校验：

- selector 至少命中一个 op；
- region 不越界；
- 空字符串不作为通配符；
- replay 所需外部输入可达；
- 随机数和状态性 op 不允许在严格模式下无条件重放。

## 4. Swap Pass

### 4.1 目标

Swap Pass 只描述理论驻留变化，不预测传输耗时。

```python
@dataclass(frozen=True)
class SwapPolicy:
    enabled: bool
    targets: tuple[SwapSelector, ...]
    mode: str = "optimistic"
    prefetch_distance: int = 1
    host_capacity_bytes: int | None = None
```

### 4.2 Residency 状态

```text
NONE
DEVICE
HOST
BOTH
```

理论模式不需要 `D2H_INFLIGHT/H2D_INFLIGHT` 物理时间状态。保守模式可用 `BOTH` 表示双份逻辑窗口。

### 4.3 Swap-out

```text
producer last forward use
  → create/acquire HOST storage
  → optimistic: release DEVICE lease
  → conservative: DEVICE+HOST 保留到下一个逻辑边界
```

### 4.4 Prefetch

```text
consumer backward 前 prefetch_distance 个逻辑位置
  → allocate DEVICE storage
  → residency BOTH
  → consumer 获取 DEVICE lease
  → consumer 完成后释放 DEVICE/HOST
```

### 4.5 输出

除设备内存外，报告：

- host memory timeline；
- host peak；
- swap-out 总字节；
- swap-in 总字节；
- 最大同时设备/主机双份；
- 未建模带宽/stall 警告。

### 4.6 限制

以下问题不在理论模式中回答：

- 传输是否赶上 backward；
- 多路 Swap 是否争抢带宽；
- 是否与计算/通信重叠；
- 实际 step time 增量。

## 5. Offload

参数、梯度和优化器状态 offload 应分离：

```python
@dataclass(frozen=True)
class OffloadPolicy:
    parameters: bool = False
    gradients: bool = False
    optimizer_states: bool = False
```

不能使用一个 `cpu_offload` 布尔吞并三者，否则无法表达：

- 参数驻 CPU、优化器驻设备；
- 梯度规约后立即卸载；
- 仅 optimizer step 在 CPU；
- FSDP shard 与 CPU master state 分离。

## 6. Policy 冲突处理

Pass 应提供结构化诊断：

```python
@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    message: str
    location: str | None
    remediation: str | None
```

典型冲突：

- 同一 Tensor 同时标记“禁止 Swap”和“强制 Swap”；
- checkpoint boundary 被提前 Swap 且未安排 prefetch；
- PP 不支持的 activation swap；
- full recompute region 为空；
- optimizer offload 与设备 optimizer workspace 同时启用；
- FSDP prefetch depth 超出剩余参数组；
- VPP 配置与 microbatch 约束不兼容。

## 7. Pass 后不变量

每个 Pass 后运行 `PlanValidator`：

- 依赖无环；
- task ID 唯一；
- 每个 backward 输入存在生产者；
- 每个 replay Tensor 有唯一生产者；
- residency consumer 前必有 DEVICE；
- Host 容量配置存在时不允许理论峰值超容而不报告；
- lease owner 引用的 task 存在；
- 首次 forward 和 replay storage ID 不冲突。

