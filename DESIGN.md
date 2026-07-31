# 理论内存时间线模拟器：完整设计

## 1. 背景与目标

大模型训练显存并非一个静态总和。参数、激活、梯度、通信缓冲、重算工作集和 Swap 副本在不同训练事件
间具有不同生命周期；PP/VPP 又会令多个 microbatch 同时驻留。

本设计的目标是构建一个可组合、可解释、可用于自动并行搜索的理论内存分析器：

```text
输入 = 模型结构 + 并行策略 + 调度策略 + 内存策略 + 硬件容量
输出 = 每 rank/stage 逻辑时间线 + 峰值 + 分桶 + OOM + 诊断
```

设计不追求物理时间精度。只要给定确定的逻辑执行顺序，就可以分析对象生命周期：

```text
FWD(s0, mb0, l0)
FWD(s0, mb0, l1)
FWD(s0, mb1, l0)
BWD(s0, mb0, l1)
...
```

## 2. 核心推导

对 rank `r` 和逻辑事件 `k`：

```text
M(r, k) = Persistent(r, k)
        + Activation(r, k)
        + Gradient(r, k)
        + Communication(r, k)
        + Workspace(r, k)
        + SwapBuffer(r, k)
        + FrameworkReserve(r, k)
```

每一项最终都可以归约为物理 Storage 的驻留集合：

```text
M(r, k) = Σ size_local(storage, r)
          where storage is resident on rank r at event k
```

因此系统只需正确回答：

1. `size_local`：全局张量经过 DP/TP/CP/EP/FSDP 后，在目标 rank 上有多少字节；
2. `resident`：在给定执行顺序、重计算和 Swap 策略下，Storage 在哪些逻辑事件间驻留。

架构由这两个问题直接推导而来。

## 3. 总体架构

```mermaid
flowchart TB
    subgraph ACCESS["接入层"]
        UI["Explorer / CLI"]
        API["Evaluator API"]
        SEARCH["Strategy Searcher"]
    end

    subgraph DOMAIN["领域层"]
        MODEL["Model IR<br/>Tensor · Op · Storage"]
        CONFIG["Strategy Config<br/>并行 · 调度 · 重算 · Swap"]
        PLACE["Placement Resolver"]
        PLAN["Execution Planner"]
        PASS["Policy Passes"]
    end

    subgraph ANALYSIS["分析内核"]
        EVENTS["Memory Event Emitter"]
        LIVE["Liveness Analyzer"]
        ALLOC["Allocator Model"]
        REPORT["Memory Report"]
    end

    subgraph ADAPTER["适配层"]
        YAML["YAML / Preset Adapter"]
        SOURCE["FX / Export / Source Adapter"]
        TRACE["Profiler / Trace Validator"]
    end

    UI & API & SEARCH --> MODEL
    UI & API & SEARCH --> CONFIG
    YAML --> CONFIG
    SOURCE --> MODEL

    MODEL & CONFIG --> PLACE
    PLACE --> PLAN
    CONFIG --> PLAN
    PLAN --> PASS
    PASS --> EVENTS
    EVENTS --> LIVE
    ALLOC --> LIVE
    LIVE --> REPORT

    REPORT --> UI
    REPORT --> SEARCH
    TRACE -. "校准与差异对账" .-> REPORT
```

模块间只传递不可变或逻辑不可变的数据对象。任何策略都不得直接修改分析器内部计数，而应通过
`ExecutionPlan` 或 `MemoryEvent` 表达其语义。

## 4. 端到端执行流程

```mermaid
sequenceDiagram
    participant C as Client
    participant A as Config/Model Adapter
    participant P as Placement Resolver
    participant E as Execution Planner
    participant X as Policy Pipeline
    participant M as Memory Event Emitter
    participant L as Liveness Analyzer
    participant R as Report Builder

    C->>A: model + strategy + hardware
    A-->>C: normalized ModelIR/SimulationConfig
    C->>P: resolve(ModelIR, Mesh, ParallelConfig)
    P-->>C: ResolvedModel
    C->>E: build(ResolvedModel, ScheduleConfig)
    E-->>C: base ExecutionPlan
    C->>X: apply(plan, recompute/fsdp/swap)
    X-->>C: transformed ExecutionPlan
    C->>M: emit(plan)
    M-->>C: ordered MemoryEvent stream
    C->>L: analyze(events, allocator)
    L-->>C: MemoryAnalysis
    C->>R: build(analysis, provenance)
    R-->>C: MemoryReport
```

## 5. 分层职责

### 5.1 接入层

接入层负责参数收集和展示，不包含内存公式：

- CLI：批量评估策略矩阵；
- API：供 Explorer 和搜索器调用；
- Explorer：展示模型、stage、事件时间线和峰值断面；
- Searcher：把 Evaluator 当作纯函数评分器。

### 5.2 适配层

适配层把外部格式规范化：

- 训练 YAML → `SimulationConfig`；
- 模型 preset → `ModelIR`；
- PyTorch FX/export 或源代码提取 → `ModelIR`；
- profiler/trace → 验证数据，不直接作为理论 IR 的唯一来源。

适配器必须 fail-loud：未知且可能影响内存的字段不能静默忽略。

### 5.3 领域层

领域层不维护可变显存状态：

- `ModelIR` 描述模型逻辑结构；
- `PlacementResolver` 计算本地 shape、字节和必要通信；
- `ExecutionPlanner` 生成 forward/backward/optimizer 与 PP microbatch 顺序；
- `PolicyPass` 把 recompute、FSDP、Swap 降低为显式任务和生命周期语义。

### 5.4 分析内核

分析内核只消费标准化计划：

- `MemoryEventEmitter` 将任务语义转成 allocate/retain/release/free/residency 事件；
- `LivenessAnalyzer` 顺序扫描事件、维护 Storage 状态；
- `AllocatorModel` 把 logical bytes 映射到 allocated/reserved estimate；
- `ReportBuilder` 生成稳定输出。

## 6. 关键设计原则

### 6.1 理论时间线，而非物理时间

横轴是稳定的逻辑事件索引：

```text
event_index = 0, 1, 2, ...
```

事件同时携带人类可读位置：

```text
stage=1, microbatch=3, phase=backward, layer=17, op=flash_attention
```

不提供毫秒时间，也不声明 Swap 一定能隐藏。需要性能模型时，可在不改变内存 IR 的前提下额外增加
`DurationProvider`。

### 6.2 图与执行顺序分离

`ModelIR` 是偏序依赖图；峰值分析必须消费一个确定的 `ExecutionPlan`。同一模型可以配不同计划：

- 单 stage 顺序训练；
- GPipe；
- 1F1B；
- interleaved 1F1B；
- 自定义流水表。

### 6.3 策略通过 Pass 表达

禁止在 LivenessAnalyzer 中写组合分支：

```python
if pp > 1 and recompute and swap:
    ...
```

策略必须提前降低为统一任务或 MemoryEvent，使分析器保持策略无关。

### 6.4 Storage 是计数单位

Tensor 是逻辑值，Storage 才占物理内存。view、reshape、切片别名、tied embedding 必须共享
`storage_id`，否则会重复计数。

### 6.5 Lease 决定释放

一个 Storage 可能同时被 forward consumer、backward、通信或 Swap 传输持有。使用 lease/refcount
管理原因，而不是由单个模块直接 free。所有 lease 释放后，设备 Storage 才能释放。

### 6.6 数值与来源可追溯

每个内存对象和报告分量携带：

- 来源字段；
- shape 公式；
- placement；
- 生命周期原因；
- 理论、配置、校准或近似 provenance；
- 未建模警告。

## 7. 规范化主接口

```python
class TheoreticalMemoryEvaluator(Protocol):
    def evaluate(
        self,
        model: ModelIR,
        config: SimulationConfig,
    ) -> MemoryReport:
        ...
```

内部编排：

```python
resolved = placement_resolver.resolve(model, config.parallel)
base_plan = execution_planner.build(resolved, config.schedule)
plan = policy_pipeline.apply(base_plan, resolved, config)
events = memory_event_emitter.emit(plan, resolved)
analysis = liveness_analyzer.analyze(events, config.hardware)
return report_builder.build(resolved, plan, analysis)
```

## 8. 输出契约

`MemoryReport` 至少包含：

- `per_rank`：每 rank 或等价 rank class 的报告；
- `per_stage`：每 PP stage 的峰值和时间线；
- `tightest_stage`；
- `logical_peak_bytes`；
- `allocated_peak_bytes`；
- `reserved_estimate_bytes`；
- `allocated_oom` 与 `reserved_oom`；
- `peak_event`；
- `peak_breakdown`；
- `timeline`；
- `warnings`；
- `provenance`。

时间线默认使用稀疏记录：仅在内存状态变化时保存快照，避免为无变化的 op 生成冗余样本。

## 9. 关键边界

### 9.1 理论值的含义

报告是“在给定 IR 和策略语义下”的理论结果，不自动等于框架真机值。差异来源可能包括：

- 框架实际 save-for-backward 与声明不一致；
- 自定义算子内部 workspace；
- allocator 池和碎片；
- 框架未及时释放引用；
- HCCL/vendor runtime 保留；
- graph compiler 融合或重排；
- PyNative host 异步造成的额外在途对象。

### 9.2 Swap 的含义

理论模式支持两种口径：

- `optimistic`：D2H 事件后立即移除设备驻留；
- `conservative`：在一个指定逻辑窗口内保留 Host/Device 双份。

报告 Swap 传输总量和 Host 峰值，但不预测 stall。

### 9.3 Reserved 的含义

`reserved_estimate` 是可配置模型，不应伪装成严格真值。推荐默认：

```text
reserved_estimate
  = allocated_peak
  + communication_reserve
  + configured_framework_reserve
  + allocator_fragmentation_estimate
```

## 10. 可扩展性

新增能力时优先选择扩展点：

| 新能力 | 扩展位置 |
|---|---|
| 新模型结构 | `ModelProvider` / `ModelIR` builder |
| 新并行方式 | `PlacementRule` / communication lowering |
| 新流水调度 | `ScheduleProvider` |
| 新重算语义 | `PolicyPass` |
| 新 offload 策略 | `PolicyPass` + residency event |
| 新 allocator | `AllocatorModel` |
| 新报告格式 | `ReportRenderer` |
| 真实时间预测 | 可选 `DurationProvider`，不修改内存核心 |

## 11. 文档索引

- [IR 与数据模型](docs/02-ir-and-data-model.md)
- [执行计划与流水调度](docs/03-execution-planning.md)
- [策略 Pass](docs/04-policy-passes.md)
- [内存分析算法](docs/05-memory-analysis.md)
- [接口定义](docs/06-interfaces.md)
- [验证与测试](docs/07-validation-and-testing.md)
- [实施路线](docs/08-implementation-roadmap.md)

