# 验证与测试方案

## 1. 验证目标

验证分成五层：

```text
L0 数据结构不变量
L1 手算小图
L2 策略组合性质
L3 参考实现/公式对账
L4 真机 trace 与 profiler 对账
```

理论模拟器必须先证明结构和生命周期正确，再讨论与真机的误差。

## 2. L0：数据结构与状态机

覆盖：

- 符号表达式 exact-div/ceil-div；
- ModelIR 引用完整性；
- alias/storage 去重；
- ExecutionPlan DAG；
- lease acquire/release；
- residency 状态转换；
- allocator 对齐；
- bucket 守恒；
- 序列化 round-trip。

关键断言：

```text
current_bytes >= 0
sum(bucket_bytes) == total_bytes
allocated_bytes >= logical_bytes
peak.live_set sum == peak.total
```

## 3. L1：可手算小图

建立极小 fixture：

### 3.1 两算子 forward/backward

```text
x --op1--> a --op2--> y
```

手工列出：

- parameter；
- op workspace；
- `a` 的 backward lease；
- backward workspace；
- 最终释放顺序。

逐事件比较，不只比较最终峰值。

### 3.2 alias

```text
x → view(x) → consumer
```

断言 view 不增加 Storage。

### 3.3 tied weight

embedding 和 lm_head 共享 Storage，断言持久态只计算一次。

### 3.4 checkpoint

一个三 op region：

- none；
- full；
- selective middle op。

断言 boundary、replay 和临时峰值符合手算。

### 3.5 swap

一个 activation：

- no swap；
- optimistic；
- conservative。

同时断言 device/host 时间线。

## 4. L2：策略性质测试

使用 property-based testing 随机生成小合法图和策略。

可验证性质：

- `tp=1/cp=1/ep=1` 为 placement 恒等；
- 关闭策略 Pass 时计划保持等价；
- ideal allocator 下 allocated == logical；
- aligned allocator 下 allocated >= logical；
- 无 alias 时参数局部切分满足全局守恒；
- full recompute 不保留 region internal backward lease；
- recompute replay task 数大于等于无重算；
- swap 开启后 host 使用量不小于关闭时；
- no-swap 不出现 host activation；
- microbatch=1 时 GPipe 与基础顺序计划在单 stage 等价；
- PP stage 参数集合并集等于全模型参数集合；
- 共享参数不能因 stage 展开而重复计数。

注意：不能笼统断言“重计算峰值一定更低”，因为 replay workspace 可能形成新峰值。

## 5. L3：公式与参考实现

对以下结构做参数量和本地切分守恒：

- Dense Transformer；
- GQA/MHA；
- MLA；
- MoE + shared expert；
- embedding/head tied 与 untied；
- FSDP；
- TP+EP 复合。

检查：

```text
Σ unique global parameter storage
== 模型理论参数量
```

以及在非复制分片轴上：

```text
Σ shard local_numel == global_numel
```

复制轴单独记录 replication factor，不能误判守恒。

## 6. L4：真机对账

真机验证不是把残差静默吸收到公式，而是建立分层差异报告：

```text
理论 logical live
理论 allocated
框架 max_memory_allocated
框架 max_memory_reserved
对象/算子归属 trace
```

优先采集：

- saved tensor；
- allocation/free；
- tensor shape/dtype；
- kernel workspace；
- collective buffer；
- stage/microbatch/phase；
- allocator snapshot。

差异分类：

```text
IR 缺失
save-set 错误
placement 错误
schedule 错误
workspace 缺失
allocator 差异
framework retention
vendor/runtime reserve
```

禁止用一个全局校准因子掩盖结构错误。

## 7. Golden 测试

Golden 应包含：

- 输入 config；
- schema version；
- 模型 IR hash；
- per-stage peak；
- peak event；
- peak bucket breakdown；
- 关键事件的 timeline；
- provenance。

更新 golden 时要求显式说明：

- 哪项语义改变；
- 哪些桶改变；
- 为什么方向合理；
- 是否影响 OOM 判定。

## 8. 组合矩阵

最小组合矩阵：

| 维度 | 值 |
|---|---|
| TP | 1, 2 |
| PP | 1, 2 |
| CP | 1, 2 |
| EP | 1, 2 |
| FSDP | off, on |
| Recompute | none, full, selective |
| Swap | off, optimistic, conservative |
| Schedule | sequential, GPipe, 1F1B |
| Microbatch | 1, 2, 4 |

不必穷举笛卡尔积。采用 pairwise 组合，加上关键三元组合：

- PP + recompute + multiple microbatches；
- FSDP + prefetch + recompute；
- EP + TP + MoE；
- Swap + recompute + PP；
- VPP + selective recompute。

## 9. 性能测试

目标规模：

```text
100+ layers
8+ PP stages
32+ microbatches
数十万 MemoryAction
```

指标：

- plan build time；
- event generation time；
- analysis time；
- peak resident process memory；
- report serialized size。

要求：

- Analyzer 对 action 数近似线性；
- 普通 snapshot 使用 delta；
- 支持关闭对象级 trace；
- 支持 RankClass 聚合；
- 支持事件流惰性生成。

## 10. CI 门槛

```text
格式/静态检查
→ 单元测试
→ property tests
→ golden tests
→ 小型组合矩阵
→ 文档 Mermaid/链接检查
```

需要外部框架或真机的测试标记为 integration，不阻塞纯离线单元测试，但发布前必须有最新验证报告。

