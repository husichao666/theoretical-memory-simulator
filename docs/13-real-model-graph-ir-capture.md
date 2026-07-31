# 真实模型到完整 GraphIR：实现与验证

## 1. 这次实现了什么

现在不再需要手工抄一张代表性子图。`MindSporeModelIRCapture` 会执行一次真实
MindFormers PyNative forward，并把实际走到的 primitive/function 调用转换成完整
`GraphIR`：

```text
真实 DeepSeekV3 Cell
        │
        │ 只提供作用域，不创建 IR 节点
        ▼
MindSpore public op / Tensor method / fused primitive
        │
        ├── 记录输入、输出、dtype、shape
        ├── 记录执行顺序和 Cell scope
        ├── 记录 view 的 Storage 别名
        └── 记录 saved_tensors_hooks 的真实保存对象
        ▼
TensorSpec + OpSpec + ScopeSpec + TensorRetention + GraphIR
        │
        ├── Graph 结构校验
        ├── 真实保存集合与规则 fallback 对照
        ├── 自定义反向函数的局部变量与 ctx 生命周期
        └── Storage-aware forward liveness
```

公开入口在
[`capture/model_ir.py`](../src/theoretical_memory_sim/capture/model_ir.py)，验证入口在
[`validate_deepseekv3_minimal_ir.py`](../scripts/validate_deepseekv3_minimal_ir.py)。

## 2. 捕获边界

MindSpore 2.10 的 PyNative 路径不能只 patch `Primitive.__call__`。很多 `mint`
算子经过 PyBoost，另一些函数又会在 Cell 构造时缓存成 `self.reshape`、
`self.zeros` 之类的属性。因此捕获器同时处理：

1. `mindspore.mint.*` 和 `mindspore.ops.*` 公共函数；
2. `Tensor.reshape`、`Tensor.__getitem__`、`Tensor.scatter_` 等方法；
3. `FlashAttentionScore`、`GroupedMatmul` 等融合 primitive 类；
4. root Cell 树里已经缓存的上述 callable；
5. `Cell.__call__`，但它只维护定位用的 scope 栈；
6. MindSpore `_Function.forward`，用于建立自定义反向作用域和张量保留关系。

这里有一条硬边界：

> Cell 是算子的组合，只用于定位“这个 primitive 在哪个模块里执行”，不会成为
> `OpSpec`，也不会和内部 primitive 重复计算内存。

捕获器采用最外层语义调用作为一个 IR 节点。包装函数内部再次调用的低层函数不会被
重复记录。

## 3. Tensor、Storage 与 mutation

`TensorSpec.id` 是逻辑值身份，`storage_id` 是底层分配身份。

- 普通算子输出：新 Tensor、新 Storage；
- reshape/transpose/select/split/slice 等 view：新 Tensor、复用输入 Storage；
- `setitem`、`scatter_`、`add_`：生成新的 SSA Tensor 版本、复用原 Storage；
- 被框架消掉的同 shape/no-op view：直接复用原 Tensor ID，不伪造算子。

所以 liveness 的集合仍然是逻辑 Tensor，但字节数按 live Tensor 指向的唯一 Storage
去重。这样不会因为一个 activation 有多个 view 就重复计算整块内存。

`OpSpec.saved_for_backward` 是一次真实执行的保存集合覆盖值：

- 真实捕获图使用 `saved_tensors_hooks` 的实际结果；
- 手工 IR 或没有 hook 的导入器仍使用 `OperatorRuleRegistry`；
- 规则依然是严格 fallback，未知算子不会默认为“不保存”。

这一区分很重要。静态规则描述一个已知 variant 的通常行为，而真实 tape 还会受
grad mask、dtype、框架版本和具体 kernel 影响。

### 3.1 为什么仅有算子规则还不够

自定义 autograd Function 的 forward 本身仍由 primitive 组成，但 Python 层还会改变
这些 Tensor 的生命周期。例如 `_LogSoftmax.forward` 中：

- `shifted`、`exp_vals` 等局部变量在 forward 返回前一直存在；
- `ctx.logits = logits` 不经过 `saved_tensors_hooks`，但会一直保留到 backward；
- Function 返回时 MindSpore 可能创建新的 Tensor 包装对象，但逻辑上仍是内部最后一个
  primitive 的输出。

因此没有把 Cell 当成大算子，而是在 primitive 图旁增加两种正交信息：

| 结构 | 含义 |
|---|---|
| `ScopeSpec` | 一段 primitive 的结构边界；当前支持 `custom_autograd` |
| `TensorRetention` | 某个 Tensor 因何被保留，以及保留到 `scope_exit` 还是 `backward` |

`scope_local → scope_exit` 表示 Python 局部引用；`autograd_context → backward`
表示写入 `ctx` 的引用。这样 primitive 仍是唯一计算节点，作用域只影响生命周期，
不会重复计算 Cell 内存。

## 4. DeepSeekV3 实测结果

验证模型是 MindFormers 1.9 的真实 `DeepseekV3ForCausalLM`，运行在 MindSpore
2.10 / Ascend PyNative。模型缩小到 2 层，但保留真实 MLA、dense MLP、MoE、
grouped matmul 和 loss；所有并行度均为 1。

一次完整训练 forward/backward 的结果：

| 项目 | 结果 |
|---|---:|
| 可训练参数张量 | 26 |
| 返回梯度 | 26 / 26 |
| 有限且非零梯度 | 26 / 26 |
| GraphIR 算子 | 240 |
| GraphIR Tensor | 306 |
| Graph 输入 / 输出 | 34 / 1 |
| 自定义反向作用域 | 2 |
| 作用域局部 / ctx 保留关系 | 10 / 3 |
| 唯一非持久 activation Storage | 170 |
| 唯一非持久 activation Storage 容量 | 689,624 bytes |
| 非持久且 hook 可见的真实保存 activation | 80 |
| 模拟的算子保存 activation | 80 |
| 加上自定义 ctx 后的反向保留 Tensor | 83 |
| 反向保留的唯一 Storage | 451,376 bytes |
| 缺失 / 多余 / 无法归属保存项 | 0 / 0 / 0 |
| 前向逻辑峰值 | 484,392 bytes |
| 峰值算子 | `op0230` |

最关键的正确性检查不是只比较总数，而是比较 Tensor ID 集合：

```text
captured saved tensor ids == simulated saved tensor ids
```

结果完全相等。这一集合比较专门验证非持久 Storage 上、hook 可见的 primitive
保存项；参数 view 即使是新的逻辑 Tensor，也仍属于参数 Storage。直接写进自定义
Function `ctx` 的 Tensor 由 `TensorRetention` 另行建模，因为 MindSpore 的
`saved_tensors_hooks` 不会报告 `ctx.foo = tensor`。

报告中另有 `fallback_rule_mismatch_count=8`。它不是上述集合比较失败，而是提示：
仅靠 Tensor 的局部 `requires_grad` 和通用规则，不能恢复全局 loss 路径对某个算子
输入梯度的实际需求。8 个实例的 selector 与通用 fallback 不同，所以真实捕获图把
hook 结果写入 `OpSpec.saved_for_backward`；最终 92 / 92 的模拟使用的是这份实际 tape。
没有执行期 hook 的手工 IR 仍会使用规则 fallback，其精度边界必须按 grad mask 和
kernel variant 继续细分。

## 5. 与 profiler 的独立交叉验证

捕获模型和 profiler 模型使用两个独立实例，避免第一次 forward 产生的 mask/cache
改变第二次的算子路径。

profiler 中可一一对应到公共调用的 kernel-backed RunOp 共 208 次；捕获器对应到
207 个语义调用。唯一的数量差异是 `Zeros`：

- 捕获图中有 1 次真实 `mint.zeros`；
- profiler 中有 2 次 `aclnnInplaceZero`；
- 多出的 1 次位于后端内部输出初始化，不是模型源码中的第二个 `zeros`。

另外捕获器记录了 32 个 profiler 没有独立 kernel 的语义算子：

| 算子 | 次数 |
|---|---:|
| `Mul` | 15 |
| `AddExt` | 10 |
| `SubExt` | 3 |
| `Div` | 2 |
| `FloorDivScalar` | 1 |
| `MaxDim` | 1 |

因此 profiler 用来检查 kernel-backed 覆盖，捕获 trace 用来恢复完整逻辑数据流。不能
把 profiler kernel 数机械地当作 GraphIR 节点数。

## 6. 与 Ascend 真实内存曲线对照

保存 hook 直接保留设备 Tensor，不再转存 host；每个被包装的语义算子即将返回前读取
一次 `ms.runtime.memory_allocated()`。实测曲线扣除 forward 前的参数/运行时
baseline，再补回 Graph 输入 activation，与模拟器的
`activation_bytes_during_op` 对齐。

| 指标 | 结果 |
|---|---:|
| 对齐样本 | 240 个算子 |
| Pearson 相关系数 | 0.9972 |
| 平均绝对误差 | 34,467 bytes |
| RMSE | 38,493 bytes |
| 模拟峰值 | 484,392 bytes，`op0230` |
| 实测峰值 | 533,696 bytes，`op0230` |
| 峰值低估 | 49,304 bytes / 9.24% |
| 峰值位置差 | 0 个算子 |

结论是：生命周期变化和模型阶段已经高度吻合，但物理绝对值还没有完全对上。实测值
额外包含框架 bookkeeping、分配粒度和 IR 未表示的临时对象；逐算子采样又发生在算子
返回后，不包含 kernel 执行中的瞬时 workspace。当前模型应称为逻辑 activation
估计，而不是 allocator 的逐字节复刻。

这轮对照发现并修复了三个真实问题：参数 weight 的 view 必须排除持久 Storage；
自定义 Function 的局部变量和 `ctx` 不能只靠算子 hook 推断；Function 边界可能改变
Python Tensor 身份，但不能因此切断内部输出到后续算子的逻辑数据边。

## 7. 如何复现

```bash
PYTHONPATH=src python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 6 \
  --output /tmp/deepseekv3-ir/report.json \
  --profile-dir /tmp/deepseekv3-ir/profile
```

64 GiB 卡上的放大复测：

```bash
PYTHONPATH=src python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 6 \
  --model-scale large \
  --output /tmp/deepseekv3-large-ir/report.json
```

报告中的 `full_model_forward_backward.captured_graph_ir.graph` 是完整、可序列化的
GraphIR；`checks.all_passed` 必须为 `true`。

普通回归：

```bash
PYTHONPATH=src pytest -q
ruff check src tests scripts
```

报告中的
`full_model_forward_backward.memory_curve_comparison.curve` 保存全部逐算子数据。

## 8. 64 GiB 卡放大复测

为避免 tiny 配置掩盖 allocator 和大 activation 问题，又运行了一档明显放大的真实
模型：

| 配置 | 数值 |
|---|---:|
| sequence / hidden | 2048 / 2048 |
| Transformer 层数 | 8 |
| attention heads | 16 |
| vocab | 32,000 |
| routed / shared experts | 4 / 1 |
| 可训练参数 | 1,105,297,408 |
| 参数字节 | 4,421,189,632 |

完整前反向和自动导图结果：

| 指标 | 结果 |
|---|---:|
| GraphIR 算子 / Tensor | 1,032 / 1,290 |
| 自定义反向作用域 / 保留关系 | 2 / 13 |
| 非持久且 hook 可见的真实 / 模拟保存 activation | 344 / 344 |
| 加上自定义 ctx 后的反向保留 Tensor | 347 |
| 反向保留的唯一 Storage | 4,663,562,728 bytes |
| 保存集合缺失 / 多余 | 0 / 0 |
| 曲线 Pearson 相关系数 | 0.999945 |
| 模拟 activation 峰值 | 5,187,883,488 bytes（4.831 GiB） |
| Ascend activation 增量峰值 | 5,255,710,208 bytes（4.895 GiB） |
| 峰值低估 | 67,826,720 bytes / 1.29% |
| 平均绝对误差 | 52,873,803 bytes（50.4 MiB） |
| RMSE | 57,877,518 bytes（55.2 MiB） |
| 峰值位置差 | 0 个算子 |
| 完整前反向 max allocated | 9,693,188,096 bytes（9.027 GiB） |
| 完整前反向 max reserved | 9,699,328,000 bytes（9.033 GiB） |

仅使用算子规则时，放大配置在 loss 尾部低估约 1.06 GiB。新增作用域生命周期后，
模拟与实测峰值都定位到 `_LogSoftmax` 最后一个 `sub`（`op1022`），峰值误差缩小到
64.7 MiB。剩余误差量级接近贯穿曲线的 allocator / framework baseline，已经不再是
某个大 activation 生命周期缺失。

## 9. 仍然没有覆盖的部分

- 这是一次具体输入、具体配置的 eager execution trace；未执行的 Python 控制流分支
  不会出现在图中，需要换输入或配置再采一张图；
- shape 仍是具体整数，不是 symbolic shape；
- 只计算 forward 逻辑 activation 峰值，尚未按真实 backward 顺序逐项释放；
- 不包含 kernel workspace、allocator 对齐、碎片和 reserved memory；
- 不包含 rank placement、通信和 DP/TP/PP/EP/CP，因此仍然只支持单卡本地图。

这些边界意味着当前峰值是“该真实执行路径的逻辑 activation 峰值”，不是设备
allocator 的物理峰值。
