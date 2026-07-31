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
9. [接口骨架](src/theoretical_memory_sim/contracts.py)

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

当前仓库是设计与接口契约仓。`src/theoretical_memory_sim/contracts.py` 提供可执行的数据结构和协议骨架，
用于验证文档中的模块边界；尚未实现完整模拟器。

