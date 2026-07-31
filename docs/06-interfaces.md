# 模块接口定义

## 1. 模块依赖

```mermaid
flowchart LR
    MP["ModelProvider"] --> PR["PlacementResolver"]
    CA["ConfigAdapter"] --> PR
    PR --> EP["ExecutionPlanner"]
    EP --> PP["PolicyPipeline"]
    PP --> ME["MemoryEventEmitter"]
    ME --> LA["LivenessAnalyzer"]
    AM["AllocatorModel"] --> LA
    LA --> RB["ReportBuilder"]
```

依赖方向固定。下游接口不得 import UI、外部框架模型或具体 YAML schema。

## 2. ModelProvider

```python
class ModelProvider(Protocol):
    def load(self, source: ModelSource) -> ModelIR:
        """生成未经并行切分的全局 ModelIR。

        Raises:
            UnsupportedModelError
            UnknownMemorySemanticsError
            InvalidModelIRError
        """
```

实现：

- `PresetModelProvider`
- `DeclarativeModelProvider`
- `TorchExportModelProvider`
- `SourceExtractedModelProvider`

## 3. ConfigAdapter

```python
class ConfigAdapter(Protocol):
    def parse(self, source: ConfigSource) -> SimulationConfig:
        """外部配置到内部规范配置的无损转换。"""

    def roundtrip(self, config: SimulationConfig) -> Mapping[str, object]:
        """供 UI 回填和审计，不要求重建原始注释。"""
```

要求：

- 影响内存但未映射的字段 fail-loud；
- 已知中性字段列入有理由的 allowlist；
- 所有默认值在 `SimulationConfig` 中可见；
- 解析警告进入报告 provenance。

## 4. PlacementResolver

```python
class PlacementResolver(Protocol):
    def resolve(
        self,
        model: ModelIR,
        parallel: ParallelConfig,
        allocator: AllocatorConfig,
    ) -> ResolvedModel:
        """计算 rank classes、本地 shape/bytes、参数放置和 placement mismatch。"""
```

输入不变，输出新对象。不得在这里展开 microbatch 或 recompute。

### 4.1 PlacementRule

```python
class PlacementRule(Protocol):
    op_type: str

    def infer(
        self,
        op: OpSpec,
        input_placements: tuple[ResolvedPlacement, ...],
        context: PlacementContext,
    ) -> PlacementDecision:
        ...
```

`PlacementDecision`：

- output placements；
- parameter placements；
- required redistributions；
- local temporary shapes；
- 规则 provenance。

## 5. AutogradProvider

```python
class AutogradProvider(Protocol):
    def derive(
        self,
        model: ResolvedModel,
    ) -> BackwardIR:
        """产生 backward op、依赖、保存集消费和理论 workspace。"""
```

显式 backward IR 优先于规则推导。自定义算子无规则时，严格模式拒绝评估。

## 6. ScheduleProvider

```python
class ScheduleProvider(Protocol):
    name: str

    def build(
        self,
        model: ResolvedModel,
        config: ScheduleConfig,
        backward: BackwardIR,
    ) -> ExecutionPlan:
        ...
```

注册示例：

```text
sequential
gpipe
one_f_one_b
interleaved_one_f_one_b
custom_table
```

## 7. PolicyPass 与 PolicyPipeline

```python
class PolicyPass(Protocol):
    name: str

    def validate(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
        config: SimulationConfig,
    ) -> tuple[Diagnostic, ...]:
        ...

    def apply(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
        config: SimulationConfig,
    ) -> ExecutionPlan:
        ...
```

```python
class PolicyPipeline(Protocol):
    def apply(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
        config: SimulationConfig,
    ) -> ExecutionPlan:
        ...
```

Pipeline 在每个 Pass 后调用 `PlanValidator`。

## 8. PlanValidator

```python
class PlanValidator(Protocol):
    def validate(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
    ) -> None:
        """失败时抛出 InvalidExecutionPlanError。"""
```

验证：

- task 引用；
- 依赖无环；
- rank 顺序完整；
- producer/consumer 可达；
- storage 实例唯一；
- residency 可达；
- replay 输入闭包；
- schedule slot 合法；
- strategy feasibility。

## 9. MemoryEventEmitter

```python
class MemoryEventEmitter(Protocol):
    def emit(
        self,
        plan: ExecutionPlan,
        model: ResolvedModel,
    ) -> Iterable[MemoryEvent]:
        """按 rank 的确定顺序惰性生成内存事件。"""
```

Emitter 必须确定性输出。相同输入的 event index、task ID 和 action 顺序必须一致。

## 10. AllocatorModel

```python
class AllocatorModel(Protocol):
    def allocate(
        self,
        *,
        storage_id: StorageId,
        logical_bytes: int,
        pool: MemoryPool,
    ) -> Allocation:
        ...

    def free(self, allocation_id: AllocationId) -> None:
        ...

    def snapshot(self) -> AllocatorSnapshot:
        ...
```

MVP 只要求 `IdealAllocator` 和 `AlignedAllocator`。

## 11. LivenessAnalyzer

```python
class LivenessAnalyzer(Protocol):
    def analyze(
        self,
        events: Iterable[MemoryEvent],
        *,
        hardware: HardwareConfig,
        allocator_factory: AllocatorFactory,
    ) -> MemoryAnalysis:
        ...
```

Analyzer 不接受 `ParallelConfig`、`RecomputePolicy` 或 `SwapPolicy`。若它需要读取这些配置，说明策略没有
被完整降低。

## 12. ReportBuilder

```python
class ReportBuilder(Protocol):
    def build(
        self,
        *,
        model: ResolvedModel,
        plan: ExecutionPlan,
        analysis: MemoryAnalysis,
        diagnostics: tuple[Diagnostic, ...],
    ) -> MemoryReport:
        ...
```

## 13. 顶层 Evaluator

```python
@dataclass
class DefaultTheoreticalMemoryEvaluator:
    placement_resolver: PlacementResolver
    autograd_provider: AutogradProvider
    schedule_registry: ScheduleRegistry
    policy_pipeline: PolicyPipeline
    event_emitter: MemoryEventEmitter
    analyzer: LivenessAnalyzer
    report_builder: ReportBuilder

    def evaluate(
        self,
        model: ModelIR,
        config: SimulationConfig,
    ) -> MemoryReport:
        validate_model_ir(model)
        validate_config(config)

        resolved = self.placement_resolver.resolve(
            model,
            config.parallel,
            config.allocator,
        )
        backward = self.autograd_provider.derive(resolved)
        planner = self.schedule_registry.get(config.schedule.name)
        base_plan = planner.build(resolved, config.schedule, backward)
        plan = self.policy_pipeline.apply(base_plan, resolved, config)
        events = self.event_emitter.emit(plan, resolved)
        analysis = self.analyzer.analyze(
            events,
            hardware=config.hardware,
            allocator_factory=allocator_factory(config.allocator),
        )
        return self.report_builder.build(
            model=resolved,
            plan=plan,
            analysis=analysis,
            diagnostics=(),
        )
```

## 14. 配置接口

```python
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
```

```python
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
```

```python
@dataclass(frozen=True)
class ScheduleConfig:
    name: str = "sequential"
    microbatches: int = 1
    gradient_accumulation_steps: int = 1
    custom_table: tuple[ScheduleSlot, ...] = ()
```

```python
@dataclass(frozen=True)
class HardwareConfig:
    device_capacity_bytes: int
    host_capacity_bytes: int | None = None
    communication_reserve_bytes: int = 0
    framework_reserve_bytes: int = 0
```

## 15. 输出接口

```python
@dataclass(frozen=True)
class MemoryReport:
    model_name: str
    rank_reports: Mapping[RankClass, RankMemoryReport]
    tightest_rank: RankClass
    allocated_oom: bool
    reserved_oom: bool
    diagnostics: tuple[Diagnostic, ...]
    provenance: tuple[Provenance, ...]
```

```python
@dataclass(frozen=True)
class RankMemoryReport:
    logical_peak: Peak
    allocated_peak: Peak
    reserved_peak: Peak
    host_peak: Peak
    timeline: tuple[MemorySnapshot, ...]
    swap_out_bytes: int
    swap_in_bytes: int
```

## 16. 错误模型

错误按层分类：

```text
ModelIRError
PlacementError
ScheduleError
PolicyError
PlanValidationError
MemoryInvariantError
UnsupportedSemanticsError
```

错误消息必须包含：

- 稳定错误码；
- 字段或 IR 位置；
- 当前值；
- 被违反的不变量；
- 合法范围或修复建议。

Warning 只用于：

- 可计算但有近似；
- 理论与真机可能偏离；
- provenance 置信度不足；
- reserved 估算不严格。

会导致错误内存语义的情况不得降级为 warning。

## 17. 版本兼容

所有持久化 IR/report 顶层包含：

```python
schema_version: str
producer_version: str
```

兼容规则：

- patch：仅修复实现，不改 schema；
- minor：增加有默认值字段；
- major：改变字段语义或删除字段；
- Reader 对未知 major fail-loud；
- Report 不承诺跨 major 字节级结构一致。

