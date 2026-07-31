# 执行计划与流水调度

## 1. 为什么需要 ExecutionPlan

ModelIR 只给出依赖偏序，内存峰值取决于具体执行顺序。例如两个独立分支先后顺序不同，临时对象重叠程度
也可能不同。

因此理论模拟必须明确：

- forward op 顺序；
- backward op 顺序；
- optimizer/grad sync 位置；
- PP stage 和 microbatch 顺序；
- VPP virtual chunk 顺序；
- collective/p2p 插入位置；
- recompute replay 位置；
- Swap out/in 位置。

ExecutionPlan 只建模**逻辑顺序**，不包含任务耗时。

## 2. 基础训练计划

### 2.1 单 stage

```mermaid
flowchart LR
    F0["FWD L0"] --> F1["FWD L1"] --> F2["FWD L2"]
    F2 --> B2["BWD L2"] --> B1["BWD L1"] --> B0["BWD L0"]
    B0 --> G["Grad Sync"] --> O["Optimizer"]
```

基础规则：

- forward 按拓扑序；
- backward 按 autograd 依赖的逆拓扑序；
- microbatch > 1 时梯度按配置累积；
- grad sync 可在每层、每 bucket 或 backward 尾部；
- optimizer 在完成所需梯度后执行。

### 2.2 多 microbatch 梯度累积

非 PP 场景可以采用：

```text
FWD mb0 → BWD mb0
FWD mb1 → BWD mb1
...
Optimizer
```

或者：

```text
FWD mb0 → FWD mb1 → ... → BWD ... → Optimizer
```

两者内存不同，必须由 `ScheduleConfig` 显式选择，不能只记录一个 `num_microbatches`。

## 3. Pipeline Planner

### 3.1 接口

```python
class ScheduleProvider(Protocol):
    def build_slots(
        self,
        *,
        pp: int,
        microbatches: int,
        virtual_chunks: int,
    ) -> tuple[ScheduleSlot, ...]:
        ...
```

```python
@dataclass(frozen=True)
class ScheduleSlot:
    ordinal: int
    stage: int
    microbatch: int
    virtual_chunk: int
    phase: Phase
```

Planner 将每个 slot 展开为相应 layer/op tasks。

### 3.2 GPipe

每个 stage 先完成所有可执行 forward，再执行 backward。它通常产生较大的 activation 驻留。

```text
Stage 0: F0 F1 F2 F3 | B3 B2 B1 B0
Stage 1:    F0 F1 F2 F3 | B3 B2 B1 B0
```

### 3.3 1F1B

分 warmup、steady、cooldown：

```text
warmup:   若干 forward
steady:   一个 forward 与一个 backward 交替
cooldown: 剩余 backward
```

Planner 不使用“激活乘 warmup 数”的公式，而是实际展开每个 microbatch 的任务实例，使 LivenessAnalyzer
自然得到在途 activation 数。

### 3.4 VPP / Interleaved 1F1B

先把 stage 内层切成 virtual chunks：

```text
physical stage 0:
  virtual chunk 0: layers 0..3
  virtual chunk 1: layers 8..11
```

每个 Tensor/Storage 实例 ID 必须包含：

```text
stage + virtual_chunk + microbatch + layer + tensor
```

否则不同 chunk 或 microbatch 会发生错误去重。

## 4. P2P 语义

跨 stage 边界生成显式 task：

```text
Producer output
  → P2P_SEND(stage s)
  → P2P_RECV(stage s+1)
  → Consumer input
```

理论内存需配置以下语义：

- send 是否复用 producer Storage；
- send/recv 是否额外分配 buffer；
- overlap 开启时是否双缓冲；
- recv output 何时成为下游 activation；
- backward gradient P2P 是否对称；
- stage 边界 Tensor 是否被 checkpoint/swap。

建议通过 `P2PBufferPolicy` 明确：

```python
@dataclass(frozen=True)
class P2PBufferPolicy:
    send_copies: int = 0
    recv_copies: int = 1
    overlap_buffers: int = 1
```

## 5. backward 生成

两种来源：

1. ModelProvider 直接给出 backward IR；
2. `AutogradProvider` 根据 forward op 类型生成理论 backward。

```python
class AutogradProvider(Protocol):
    def backward_of(
        self,
        op: OpSpec,
        model: ModelIR,
    ) -> tuple[BackwardOpSpec, ...]:
        ...
```

无法识别的自定义算子应使用显式注册规则，不允许默认为零 workspace 或零保存。

## 6. 执行计划生成流程

```mermaid
flowchart LR
    M["ResolvedModel"] --> L["Stage / Chunk 分层"]
    S["ScheduleConfig"] --> T["Schedule Slots"]
    L & T --> I["实例化 FWD Tasks"]
    I --> B["生成 BWD Tasks"]
    B --> C["插入通信和 P2P"]
    C --> O["插入 Grad Sync / Optimizer"]
    O --> P["Base ExecutionPlan"]
```

## 7. 稳定性要求

相同输入必须生成字节级一致、事件顺序一致的计划：

- 禁止依赖无序 dict/set 迭代；
- task ID 采用结构化稳定编码；
- layer remainder 分配规则必须配置化；
- stage 伪层（embedding/head/loss）归属必须明确；
- 对非法 PP 层分配 fail-loud；
- 对 VPP 和 microbatch 的框架约束做可行性校验。

## 8. 规模控制

完整展开 `layers × microbatches × phases × ranks` 可能较大。按实现阶段提供两种模式：

### Exact logical mode

完整展开所有 task，用于 Explorer、单策略复核和测试。

### Template mode

保留：

- layer template；
- microbatch instance range；
- schedule slot；
- 重复段摘要。

分析器以流式方式实例化即将执行的任务，不一次性保存全部对象。Template mode 必须与 Exact mode 在小模型
上逐事件等价。

