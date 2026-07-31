# MindFormers DeepSeekV3 单卡验证

## 1. 结论

当前最小 IR 只描述一张卡上的一个本地逻辑图，并且已经能从一次真实
MindFormers PyNative execution 自动生成这张图。

更准确地说，它目前：

- 能表示本地张量、算子依赖、反向保存规则和前向存活状态；
- 没有 `rank`、设备放置、通信算子或并行组等数据结构；
- 不能表示 DP、TP、PP、EP、CP，也不能计算它们引入的通信与跨 rank 生命周期；
- 捕获入口只接受本地 eager execution；本验证程序会在发现
  `MS_WORKER_NUM != 1` 或 `RANK_SIZE != 1` 时立即报错，避免误把多卡运行当作已支持。

因此，“当前只支持单卡”是正确的功能边界。验证覆盖“真实模型前反向 + 完整执行路径
GraphIR 捕获 + 真实保存集合对照 + Storage-aware 前向存活分析”。

## 2. 为什么不用 671B 原尺寸

MindFormers 自带的 `pretrain_deepseek3_671b.yaml` 是多卡配置，默认包含
`DP=4、TP=8、PP=8、EP=32`；671B 参数本身也不可能放进单张 910B。

本测试保留真实的 MindFormers DeepSeekV3 类和关键拓扑，只缩小维度：

| 项目 | 测试值 |
|---|---:|
| 实际模型类 | `PyNativeDeepseekV3ForCausalLM` |
| batch / sequence | 1 / 16 |
| vocab / hidden | 256 / 128 |
| Transformer 层数 | 2 |
| Attention | 两层均为真实 `MLASelfAttention` |
| MLA | 4 heads，Q LoRA rank 64，KV LoRA rank 32 |
| 第 0 层 FFN | `MLP` |
| 第 1 层 FFN | `MoELayer` |
| MoE | 4 个 routed experts，top-2，1 个 shared expert |
| 参数量 | 726,336（26 个可训练张量，2,905,344 bytes） |
| DP / TP / PP / EP / CP | 全部为 1 |

`use_flash_attention=False`，因此这里验证的是 eager MLA 路径；MoE 使用当前
MindFormers 1.9 可运行的 grouped GEMM 路径。它不是 671B 权重正确性或 Flash
Attention 的验证。

## 3. 如何复现

环境：

- Python 3.11.4
- MindSpore 2.10.0
- MindFormers 1.9.0
- Ascend 910B2

选择一张空闲卡运行：

```bash
python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 7 \
  --output /tmp/deepseekv3-minimal-ir-report.json
```

`--device-id 7` 是物理卡号。程序通过 `ASCEND_RT_VISIBLE_DEVICES` 只暴露这张卡，
MindSpore 进程内使用逻辑 `device_id=0`。

验证多卡启动会被拒绝：

```bash
MS_WORKER_NUM=2 python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 7 \
  --output /tmp/should-not-exist.json
```

预期错误：

```text
RuntimeError: this validator is single-card only:
MS_WORKER_NUM=2, RANK_SIZE=1
```

普通单元测试：

```bash
python -m pytest -q
```

## 4. 测试分层

### 4.1 真实模型前向与反向

验证程序实例化 MindFormers 的真实 `DeepseekV3ForCausalLM`，并确认实际分发到
`PyNativeDeepseekV3ForCausalLM`。PyNative 的延迟初始化必须显式执行
`model.init_states()`；否则参数仍处于未初始化状态，这样即使前反向不报错，结果也
没有验证价值。

固定随机种子后执行一次带 labels 的训练前向和 `value_and_grad` 反向。结果：

| 检查 | 结果 |
|---|---:|
| loss | 5.546969413757324 |
| 返回梯度张量 | 26 / 26 |
| 梯度全部有限 | 是 |
| 非零梯度张量 | 26 / 26 |
| 非零参数张量 | 26 / 26 |

这说明 MLA、dense MLP、MoE、loss 和反向链路确实执行了，而不是只完成模型构造。

### 4.2 整模型保存张量观测

使用 MindSpore `saved_tensors_hooks` 观测这次完整前反向：

| 指标 | 结果 |
|---|---:|
| 保存次数 | 117 |
| 保存张量逻辑字节累计 | 3,214,480 |
| 激活或辅助张量 | 92 次，440,208 bytes |
| 参数 | 25 次，2,774,272 bytes |
| 反向取回次数 | 108 |
| 未取回 | 9 次，2,464 bytes |

9 个未取回项全部是激活或辅助张量，形状集中在 attention mask 和 MoE 路由索引一类
的小张量上，例如 `[1, 16]`、`[16, 1]`、`[16, 2]`、`[16, 2, 2]`。这表示某些
primitive 在前向登记了可用于反向的数据，但本次 loss 路径没有实际取回它们；不是
参数或主激活泄漏。

这里的 3,214,480 bytes 是所有 pack 事件的逻辑字节累计，不是峰值，也不对重复底层
storage 去重。

带 hook 的运行中，MindSpore 报告：

| 指标 | 结果 |
|---|---:|
| 运行前 allocated / reserved | 2,919,424 / 6,291,456 bytes |
| 最大 allocated / reserved | 40,859,648 / 44,040,192 bytes |
| 运行后 allocated / reserved | 5,842,432 / 44,040,192 bytes |

这些数值包含完整两层模型、算子 workspace、框架运行时与 allocator 行为。当前 hook
直接保留设备 Tensor，以便逐算子曲线反映真实激活驻留；这些物理数值仍不能直接当作
IR 的纯逻辑峰值。

### 4.3 算子规则逐条回归

程序重新执行 45 个真实算子探针，并把 hook 观测到的 selector 与注册表比较。另有
`arange`、`histc`、`ne`、整数 `floor_divide`、`ones`、`zeros` 6 条 source/不可微
规则通过源码和梯度语义确认。

| 代表算子 | 规则 |
|---|---|
| `mindspore.mint.add.TensorTensor` | 不保存 |
| `mindspore.mint.mul.TensorTensor` | `input[0]`, `input[1]` |
| `mindspore.mint.matmul` | `input[0]`, `input[1]` |
| `mindspore.mint.div.TensorTensor` | `input[1]`, `output[0]` |
| `mindspore.mint.gather` | `input[0]`, `input[1]` |
| `mindspore.mint.topk/sort/max.dim` | `output[1]` |
| `mindspore.ops.rms_norm` | `input[0]`, `input[1]`, `auxiliary[0]` |
| `mindspore.ops.swiglu` | `input[0]` |
| `mindspore.ops.GroupedMatmul` | `input[0]`, `input[1]`, `input[2]` |
| `mindspore.ops.FlashAttentionScore` | `input[0..3]`, `output[0..3]` |

最终规则库共有 56 条 primitive/function 规则：45 / 45 独立反向探针匹配；其余
11 条覆盖 source/不可微、`argsort` variant 和 4 类 mutation。独立探针中保存的
张量都被反向完全消费，mutation 又由完整模型 trace 校验。

### 4.4 DeepSeekV3 Cell 调用栈诊断

验证程序在每次 pack 时记录最内层 MindFormers Cell，并在 Cell 返回后用输入、直接参数
和输出的 storage 指针及元素数解析 selector。这样 117 个保存事件都能归属到实际路径：

| 保存事件所有者 | 保存次数 | 累计逻辑字节 |
|---|---:|---:|
| `FusedRMSNorm` | 27 | 57,152 |
| `Linear` | 26 | 1,290,240 |
| `TopKRouter` | 17 | 12,864 |
| `FlashAttention` | 16 | 57,864 |
| `GroupedMLP` | 12 | 1,655,744 |
| `ApplyRotaryPosEmb` | 8 | 8,192 |
| `CrossEntropyLoss` | 4 | 136 |
| `FusedSwiGlu` | 3 | 131,072 |
| `GPTModel` 直接保存 | 2 | 128 |
| `CausalMaskGenerate` | 1 | 1,024 |
| `VocabEmbedding` | 1 | 64 |

这只是调用栈诊断：用于查看保存事件发生在哪个模块内部。Cell 不登记为规则，不进入
GraphIR liveness，也不会与内部 primitive 重复计数。

### 4.5 真实 forward 算子清单

MindSpore profiler 对一次 forward-only 运行记录了：

```text
runtime API 类型       42
kernel variant         62
kernel launch         210
```

完整映射如下。这里“无”表示 backward 不保存 Tensor，不代表 forward 没有输出。

| runtime API | GraphIR 逻辑算子 | 反向保存 / 处理 |
|---|---|---|
| `aclnnCat` | `mint.cat` | 无 |
| `aclnnTopk` | `mint.topk` | indices 输出 |
| `aclnnAdd` | `mint.add.TensorTensor` | 无 |
| `aclnnMul` | `mint.mul.TensorTensor` | 两个输入 |
| `aclnnMatmul` | `mint.matmul` | 两个输入 |
| `aclnnInplaceCopy` | — | contiguous/view lowering，不建 IR 节点 |
| `RmsNorm` | `ops.rms_norm` | 两个输入、内部 FP32 `rstd` |
| `aclnnReduceSum` | `mint.sum` | 无 |
| `aclnnNeg` | `mint.neg` | 无 |
| `aclnnFlashAttentionScore` | `ops.FlashAttentionScore` | 4 个输入、4 个输出 |
| `aclnnCast` | `ops.cast` | 无 |
| `aclnnMuls` | `mint.mul.TensorScalar` | 无 |
| `aclnnContiguous` | `Tensor.contiguous` | 无 |
| `aclnnHistc` | `mint.histc` | 不可微 |
| `aclnnSub` | `mint.sub` | 无 |
| `aclnnAdds` | `mint.add.TensorScalar` | 无 |
| `SwiGlu` | `ops.swiglu` | 输入 |
| `aclnnGather` | `mint.gather` | 数据输入、index 输入 |
| `aclnnDiv` | `mint.div.TensorTensor` | 除数输入、输出 |
| `aclnnIndexPutImpl` | `Tensor.__setitem__.TensorIndex` | 函数化成共享 Storage 的 SSA 版本 |
| `aclnnNeTensor` | `mint.ne` | 不可微 |
| `aclnnInplaceOne` | `mint.ones` / `mint.ones_like` | source / 无 |
| `aclnnArange` | `mint.arange` | source op，无可微输入 |
| `aclnnRepeat` | `Tensor.repeat` | 无 |
| `aclnnInplaceScatterValue` | `Tensor.scatter_` | 函数化成共享 Storage 的 SSA 版本 |
| `aclnnRemainderTensorScalar` | `mint.remainder.TensorScalar` | 无 |
| `aclnnDivs` | `mint.div.TensorScalar` | 无 |
| `aclnnInplaceZero` | `mint.zeros` | source op |
| `aclnnSort` | `mint.sort` | indices 输出 |
| `aclnnIndex` | `Tensor.__getitem__` | index 输入 |
| `aclnnGroupedMatmulV3` | `ops.GroupedMatmul` | 数据、weight、group list |
| `aclnnMaxDim` | `mint.max.dim` | indices 输出 |
| `aclnnTril` | `mint.tril` | 无 |
| `aclnnIndexSelect` | `mint.index_select` | index 输入 |
| `aclnnCos` | `mint.cos` | 输入 |
| `aclnnSin` | `mint.sin` | 输入 |
| `aclnnSigmoid` | `mint.sigmoid` | 输出 |
| `aclnnInplaceMaskedFillScalar` | `Tensor.masked_fill` | mask 输入 |
| `aclnnCumsum` | `mint.cumsum` | 无 |
| `aclnnFloorDivides` | `mint.floor_divide` | 不可微整数运算 |
| `aclnnExp` | `mint.exp` | 输出 |
| `aclnnLog` | `mint.log` | 输入 |

这里 profiler 给出的是 runtime/kernel API。`reshape`、`transpose/permute` 等 view
操作可能不启动独立 NPU kernel，因此还需要结合框架级 primitive trace，不能仅靠这
42 项就构造完整数据流。

目录检查要求 observed set 与 catalog set 完全相等。本次 runtime 结果是 42 / 42：
`missing_from_catalog=[]`，`catalog_not_observed=[]`。41 类映射到有严格规则的逻辑算子；
1 类是 view materialization 内部 copy。

同一份 profiler 的 PyNative frontend trace 还观察到 47 类 task，也完成 47 / 47 闭包：
44 类映射逻辑算子，其中 3 类 mutation 被函数化；3 类是 profiler/autograd 内部
汇总事件。frontend
层能够说明 `aclnnInplaceMaskedFillScalar` 实际对应非 inplace 的
`Tensor.masked_fill`，避免仅凭 ACL 名称误判。

41 类逻辑 frontend task 为：

```text
Concat             TensorGetItem      Mul                 MatMulExt
AddExt             RmsNorm            SumExt              Cast
Muls               Contiguous         Neg                 TopkExt
SubExt             AddScalar          Swiglu              Div
NotEqual           Arange             Tile                FlashAttentionScore
GatherD            HistcExt           Divs                Zeros
Ones               TrilExt            IndexSelect         Outer
Cos                Sin                Dense               Sigmoid
OnesLikeExt        MaskedFillScalar   RemainderTensorScalar
CumsumExt          ArgSort            FloorDivScalar      MaxDim
Exp                Log
```

3 类 mutation 是 `TensorSetItem`、`InplaceScatterValue`、`InplaceAddExt`；它们进入
GraphIR 时生成新的 SSA Tensor ID，但共享原 Storage。3 类内部事件是空名调度事件、
`DoViewGrad`、`View Operators` 汇总桶。

为了解开 `View Operators` 汇总桶，验证器还读取同一 trace 的 `RunOp` 层。这里观察到
51 类、209 次调用，目录闭包为 51 / 51；其中 50 类映射逻辑算子，1 类是内部 copy。
`Reshape`、`TransposeExtView`、`SelectExtView`、
`SplitWithSizeView`、`SplitTensorView`、`ExpandDimsView`、`SliceExtView` 等 view
名字因此不再被汇总桶隐藏，也都有显式空保存规则。

### 4.6 完整真实模型 GraphIR 与保存集合验证

验证器在真实 forward 内捕获公共算子调用和 Tensor 边，得到：

| 指标 | 结果 |
|---|---:|
| `OpSpec` | 240 |
| `TensorSpec` | 306 |
| Graph 输入 / 输出 | 34 / 1 |
| `ScopeSpec` / `TensorRetention` | 2 / 13 |
| 唯一非持久 activation Storage | 170 |
| 非持久且 hook 可见的真实 / 模拟保存 activation | 80 / 80 |
| 加上自定义 ctx 后的反向保留 Tensor | 83 |
| 反向保留的唯一 Storage | 451,376 bytes |
| 保存集合缺失 / 多余 / 无法归属 | 0 / 0 / 0 |
| Storage-aware 前向峰值 | 484,392 bytes |

比较的是排除参数 Storage 后 80 个 Tensor ID 的集合，不只是保存次数。view 和
mutation SSA 版本通过 `storage_id` 共享底层分配，因此不会重复计算整块 activation。

此外还单独捕获 `_LogSoftmax`、`_NLLLoss` 两个自定义反向作用域：10 条
`scope_local → scope_exit` 关系表示 forward Python 局部变量，3 条
`autograd_context → backward` 关系表示直接写入 `ctx` 的 Tensor。后者不会出现在
`saved_tensors_hooks` 中，因此不能只靠算子保存集合建模。

通用规则按局部 `requires_grad` 推导时，有 8 个算子实例的 selector 与真实 tape
不同；真实捕获图使用 `OpSpec.saved_for_backward` 记录 hook 结果，因此最终保存集合
仍是逐 Tensor 精确一致。该诊断提醒我们：脱离 execution trace 的规则 variant 还需
继续表达全局 grad mask。

捕获器与 profiler 还进行了独立计数交叉验证。唯一非一一映射项是 `Zeros`：profiler
的第二次 `aclnnInplaceZero` 是后端内部输出初始化，不对应第二个公共 `mint.zeros`
调用。另有 32 个没有独立 kernel 的 eager 语义算子由捕获 trace 补齐。

逐算子 Ascend `memory_allocated` 对照得到 0.9972 的 Pearson 相关系数。模拟曲线峰值
484,392 bytes，真实曲线峰值 533,696 bytes，相差 49,304 bytes（低估 9.24%），两者
都位于 `op0230`。作用域生命周期和峰值位置已经吻合；allocator 绝对值仍包含框架
对象、分配粒度等逻辑 IR 不表示的部分。

详细实现见
[真实模型到完整 GraphIR：实现与验证](13-real-model-graph-ir-capture.md)。

### 4.7 代表性 DeepSeek 子图的 IR 存活分析

手工构造下面的最小 DeepSeek FFN / residual 子图：

```text
x
├─ FusedRMSNorm ─ Linear(gate/up) ─ FusedSwiGlu ─ Linear(down) ─ Add ─ y
└───────────────────────────────────────────────────────────────┘
```

该图包含 9 个张量和 5 个算子。模拟器得到的前向峰值为 81,984 bytes，发生在
`residual Add` 的输出刚分配、其最后一个输入尚未释放的瞬间；Add 完成后
`projected` 释放，存活字节回落到 73,792。

这个峰值只属于手工构造的 5 算子逻辑子图，不应与上一节完整两层模型的 Ascend
allocator 峰值作数值比较。

## 5. 本次验证通过了什么

最终报告的总检查全部通过：

- 确实使用真实 DeepSeekV3 PyNative 模型类；
- 同时包含 MLA、dense MLP 和 MoE 层；
- 参数已初始化，全部参数得到有限且非零的梯度；
- 56 条 primitive/function 规则齐备，其中 45 条独立反向探针与真实运行一致；
- 117 个保存事件带有 Cell 调用栈诊断信息；
- profiler 的 42 类 runtime API、47 类 frontend task、51 类 RunOp 三层目录都完整闭包；
- 自动捕获 240 个真实算子、306 个 Tensor、2 个自定义反向作用域和 13 条保留关系，
  生成结构合法的完整 GraphIR；
- 80 个非持久且 hook 可见的真实保存 activation 与模拟保存集合逐 Tensor 一致；
- 代表性 GraphIR 的 5 个算子全部完成存活分析；
- DP、TP、PP、EP、CP 均为 1。

## 6. 仍然缺少什么

这次测试也暴露出下一步的清晰边界：

1. 当前图是一组具体输入和配置下的 execution trace；未执行的 Python 分支需要换输入
   或配置再次采集。
2. FlashAttention layout、dtype、MoE 算法、chunked/vocab-parallel loss 等其他分支
   仍需要各自的规则 variant。
3. 当前 liveness 只扫描 forward；Tensor/Storage 别名已经覆盖，但反向释放时点与完整
   forward-backward 峰值仍未实现。
4. 没有 kernel workspace、allocator 对齐、碎片和 reserved memory。
5. 没有 rank placement、collective/point-to-point 通信和并行调度，因此不能模拟
   多卡 DeepSeekV3。

合理的下一步是加入显式 backward 顺序，按真实反向消费逐项释放 saved Tensor，再扩展
并行 placement 与通信事件。
