# ADR-0002：以 Storage 和 Lease 管理生命周期

- 状态：Accepted
- 日期：2026-07-29

## 背景

Tensor 不一定对应独立物理内存。view、reshape、切片和 tied weight 可能共享 Storage；同一个 Storage
也可能同时被 backward、P2P、通信或 Swap 持有。

直接在固定事件中加减 bucket，容易重复计数或提前释放。

## 决策

- Tensor 表示逻辑值；
- Storage 表示物理分配；
- 内存计数以 Storage 为单位；
- 各消费者以 Lease 表示持有原因；
- 所有相关 Lease 释放后，Storage 才能释放；
- bucket 只用于报告，不决定生命周期。

## 结果

优点：

- alias 和共享权重不会重复计算；
- 策略组合不需要修改分析器；
- 峰值可解释到具体持有原因；
- 能统一 forward、backward、通信、重算和 Swap。

代价：

- IR 构建器必须正确提供 storage/alias；
- lease 错误会导致内存泄漏或提前释放，因此需要严格不变量。

