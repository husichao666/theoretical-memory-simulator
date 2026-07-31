# 实施路线

## 1. 原则

实施顺序围绕“最小可验证闭环”展开，而不是按功能数量展开。每个阶段必须：

- 有明确输入输出；
- 有手算 fixture；
- 端到端可运行；
- 不提前引入物理时间模型；
- 新策略通过 Pass 扩展；
- 不破坏之前的不变量。

## 2. Phase 0：接口与契约

目标：

- 固化 dataclass/Protocol；
- 建立 schema version；
- 建立 ModelIR/ExecutionPlan/MemoryEvent validator；
- 配置错误模型；
- 建立测试框架。

交付：

```text
contracts.py
validator.py
errors.py
serialization.py
基础单元测试
```

退出条件：

- IR 可 JSON round-trip；
- 非法引用/alias/shape 能 fail-loud；
- 接口无外部框架依赖。

## 3. Phase 1：单 rank 基础闭环

支持：

- 顺序 forward/backward；
- 参数、激活、梯度；
- save-for-backward；
- forward/backward workspace；
- ideal/aligned allocator；
- sparse timeline；
- peak 与 bucket breakdown。

暂不支持：

- PP；
- collective；
- recompute；
- Swap。

退出条件：

- 两算子手算图逐事件一致；
- alias/tied weight 正确；
- step 结束 ephemeral Storage 全释放。

## 4. Phase 2：Placement 与静态并行

支持：

- DeviceMesh；
- DP replicate/shard；
- TP；
- CP 基础规则；
- EP/MoE；
- FSDP 参数 shard；
- rank class 聚合；
- collective Storage contract。

退出条件：

- 参数量与 shard 守恒；
- placement mismatch 自动产生通信任务；
- 退化并行度为 1 时逐事件回到 Phase 1。

## 5. Phase 3：Pipeline 与 microbatch

支持：

- stage 层分配；
- embedding/head/loss 归属；
- GPipe；
- 1F1B；
- gradient accumulation；
- P2P buffer；
- VPP。

退出条件：

- PP=1 退化一致；
- 手算 PP2/MB2 时间线一致；
- 各 stage 参数集合无丢失/无重复；
- 激活在途数量由任务实例自然产生。

## 6. Phase 4：Recompute

支持：

- full region；
- selective op；
- checkpoint island；
- replay task；
- replay communication；
- region/layer selector。

退出条件：

- none/full/selective 手算图一致；
- selector 零命中 fail-loud；
- replay Tensor 与首次 forward Tensor 实例隔离；
- PP + multiple microbatch 组合测试通过。

## 7. Phase 5：FSDP 生命周期与 Offload

支持：

- all-gather；
- backward re-gather；
- prefetch depth；
- reshard policy；
- reduce-scatter gradient；
- grouped-FSDP；
- parameters/gradients/optimizer states 分离 offload。

退出条件：

- gathered parameter 生命周期逐事件可解释；
- prefetch 双驻留峰值正确；
- offload 三项分离生效；
- FSDP + recompute 组合通过。

## 8. Phase 6：理论 Swap

支持：

- activation selector；
- optimistic/conservative；
- host timeline；
- prefetch distance；
- host capacity；
- swap volume；
- device/host residency。

退出条件：

- device/host 字节分别守恒；
- consumer 前 device resident；
- no-swap 退化一致；
- 报告明确不包含带宽与 stall。

## 9. Phase 7：产品化

支持：

- CLI；
- JSON schema；
- Explorer API；
- timeline 压缩；
- strategy matrix；
- golden 管理；
- trace 对账工具；
- 插件式 ModelProvider。

退出条件：

- 能被自动并行搜索器以纯函数调用；
- 100 层、8 stage、32 microbatch 在目标时间/内存预算内；
- 报告可定位任一峰值对象的来源与 lease。

## 10. 可选 Phase 8：时间扩展

只有明确需要以下问题时再做：

- Swap 是否来得及；
- 通信是否隐藏；
- step time；
- pipeline bubble；
- host launch bottleneck。

扩展方式：

```text
现有 Task/MemoryEffect
  + DurationProvider
  + ResourceAssignment
  → 可选 DiscreteTimeSimulator
```

不得修改现有理论内存接口语义；逻辑事件模式继续保留。

## 11. 推荐里程碑

| 里程碑 | 能回答的问题 |
|---|---|
| M1 | 单卡模型理论峰值是多少 |
| M2 | TP/CP/EP/FSDP 后每卡多大 |
| M3 | PP/VPP 各 stage 峰值是多少 |
| M4 | 重计算具体省了哪些对象、增加了哪些 replay |
| M5 | FSDP prefetch/reshard 峰值在哪里 |
| M6 | 理论 Swap 后设备和主机峰值是多少 |
| M7 | 可用于搜索器和 Explorer |

## 12. 暂缓项

以下内容容易扩大范围，建议在 M7 前不做：

- 精确 CUDA/NPU caching allocator 复刻；
- 算子毫秒级时间；
- 拓扑通信带宽；
- DMA 争抢；
- 自动 Swap 优化器；
- 全自动从任意 Python eager 程序提取完整 IR；
- 推理 KV-cache；
- 动态控制流概率模型。

