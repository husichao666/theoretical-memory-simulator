# Theoretical Memory Simulator

面向大模型训练策略的**理论内存时间线模拟器**设计。

本仓库定义一套框架无关的方案：输入模型 IR、并行切分、流水调度、重计算和 Swap 策略，输出每个
rank/stage 的逻辑内存时间线、理论峰值、峰值构成与 OOM 判断。

这里的“时间线”以**逻辑执行事件序号**为横轴，而不是物理毫秒。设计刻意不模拟算子耗时、通信竞争和
DMA 性能；它回答的是：

- 每个张量在目标 rank 上有多大；
- 在既定调度和策略下，它从哪个事件驻留到哪个事件；
- 哪个逻辑断面形成峰值；
- 参数、激活、梯度、通信、重算和 Swap 各贡献多少；
- 理论上是否超过给定设备容量。

## 设计边界

覆盖：

- DP、TP、PP、VPP、CP、EP、FSDP/grouped-FSDP；
- GPipe、1F1B、交错式 1F1B、梯度累积；
- full/selective recompute；
- FSDP all-gather、prefetch、reshard；
- activation/parameter/gradient/optimizer offload；
- 设备与主机两条逻辑内存时间线；
- logical、allocated、reserved-estimate 三种口径；
- 按 stage、microbatch、phase、bucket、owner 追踪峰值来源。

非目标：

- 预测 step time；
- 判断通信或 Swap 能否被计算隐藏；
- 模拟 PCIe/HCCS/HBM 带宽争抢；
- 复现特定框架 allocator 的每一个实现细节；
- 直接执行真实模型。

## 文档导航

1. [完整设计总览](DESIGN.md)
2. [IR 与数据模型](docs/02-ir-and-data-model.md)
3. [执行计划与流水调度](docs/03-execution-planning.md)
4. [策略 Pass：并行、重算与 Swap](docs/04-policy-passes.md)
5. [理论内存分析算法](docs/05-memory-analysis.md)
6. [模块接口定义](docs/06-interfaces.md)
7. [验证与测试方案](docs/07-validation-and-testing.md)
8. [实施路线](docs/08-implementation-roadmap.md)
9. [最小 IR 与 MindFormers 算子规则](docs/10-minimal-ir-and-operator-rules.md)
10. [最小 IR：架构与代码走读](docs/11-minimal-ir-architecture-and-code-walkthrough.md)
11. [MindFormers DeepSeekV3 单卡验证](docs/12-deepseekv3-single-card-validation.md)
12. [真实模型到完整 GraphIR：实现与验证](docs/13-real-model-graph-ir-capture.md)
13. [接口骨架](src/theoretical_memory_sim/contracts.py)

## 最小主链

```text
Model IR
  → Placement Resolver
  → Execution Planner
  → Policy Passes
  → Memory Event Emitter
  → Liveness Analyzer
  → Memory Report
```

核心公式：

```text
memory(rank, event)
  = Σ aligned_size(storage)
    for storage resident on rank at event
```

## 当前状态

当前仓库保留完整设计与接口契约，并实现了第一条最小闭环：

```text
GraphIR
  + MindFormers OperatorRuleRegistry
  → Forward Liveness
  → allocate / save / release / live 快照
```

当前实现包括：

- 框架无关的 `TensorSpec + OpSpec + GraphIR`；
- Graph 引用、single-producer 和拓扑顺序校验；
- 框架无关的反向保存规则模型与严格注册表；
- 56 条 MindSpore primitive/function 保存规则，其中 45 条由独立反向探针实测；
- DeepSeekV3 forward profiler 的 42 类 runtime API、47 类 frontend task、51 类 RunOp 均已完整闭包；
- Cell 仅用于调用栈归属诊断，不进入规则库和内存计算；
- 从真实 MindFormers PyNative 模型自动捕获完整 `GraphIR`；
- view/alias 和 mutation SSA 版本共享 Storage，按唯一 Storage 计算前向峰值；
- 真实模型捕获到的 80 个非持久、hook 可见反向保存激活与模拟结果逐 Tensor 一致；
- 用 `ScopeSpec + TensorRetention` 表达自定义反向函数的局部变量和 `ctx` 生命周期。
- 64 GiB 卡放大复测中，IR 与 Ascend 逐算子 allocated-memory 曲线相关系数为
  0.99995，activation 峰值误差约 1.29%。

运行测试：

```bash
python -m pytest -q
```

在具备 MindSpore 2.10、MindFormers 1.9 和 Ascend 的环境中，可重新运行算子探针：

```bash
python scripts/probe_mindformers_operators.py \
  --device-id 4 \
  --output operator-probe.json
```

也可以用一张 Ascend 卡运行缩小尺寸但保留真实 MLA、dense MLP 和 MoE 的
MindFormers DeepSeekV3 前反向验证：

```bash
python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 7 \
  --output /tmp/deepseekv3-minimal-ir-report.json
```

完整 backward 生命周期、并行与重计算策略仍属于后续实现。
