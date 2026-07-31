# ADR-0003：策略通过 Pass 降低

- 状态：Accepted
- 日期：2026-07-29

## 背景

并行、重算、FSDP 和 Swap 的组合数量很大。如果 LivenessAnalyzer 直接识别策略配置，会产生大量组合
分支，难以测试。

## 决策

所有策略在分析前降低为统一的 ExecutionPlan 和 MemoryEffect：

```text
Recompute → 保存集变化 + replay tasks
FSDP      → gather/reshard/reduce-scatter tasks
Swap      → residency effects + host/device storage
PP/VPP    → stage/microbatch task order
```

LivenessAnalyzer 不接受任何策略配置，只消费 MemoryEvent。

## 结果

优点：

- 核心分析器稳定；
- 新策略可插拔；
- 每个 Pass 可独立测试；
- 避免策略组合爆炸。

代价：

- Pass 顺序成为公共契约；
- Pass 间冲突需要 PlanValidator；
- 策略语义必须在 lowering 阶段完整表达。

