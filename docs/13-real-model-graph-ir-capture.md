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
TensorSpec + OpSpec + GraphIR
        │
        ├── Graph 结构校验
        ├── 真实保存集合与规则 fallback 对照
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
5. `Cell.__call__`，但它只维护 scope 栈。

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
| GraphIR 算子 | 239 |
| GraphIR Tensor | 309 |
| Graph 输入 / 输出 | 38 / 1 |
| 唯一 activation Storage | 183 |
| 逻辑 activation 字节和 | 2,388,300 |
| 唯一 activation Storage 字节和 | 1,885,912 |
| 真实保存 activation | 92 |
| 模拟保存 activation | 92 |
| 缺失 / 多余 / 无法归属保存项 | 0 / 0 / 0 |
| 前向逻辑峰值 | 1,647,400 bytes |
| 峰值算子 | `op0225` |

最关键的正确性检查不是只比较总数，而是比较 Tensor ID 集合：

```text
captured saved tensor ids == simulated saved tensor ids
```

结果完全相等。也就是说，每一个真实 autograd tape 保留的 activation 都在模拟中被
保留，模拟没有额外多留 activation。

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

## 6. 如何复现

```bash
PYTHONPATH=src python scripts/validate_deepseekv3_minimal_ir.py \
  --device-id 6 \
  --output /tmp/deepseekv3-ir/report.json \
  --profile-dir /tmp/deepseekv3-ir/profile
```

报告中的 `full_model_forward_backward.captured_graph_ir.graph` 是完整、可序列化的
GraphIR；`checks.all_passed` 必须为 `true`。

普通回归：

```bash
PYTHONPATH=src pytest -q
ruff check src tests scripts
```

## 7. 仍然没有覆盖的部分

- 这是一次具体输入、具体配置的 eager execution trace；未执行的 Python 控制流分支
  不会出现在图中，需要换输入或配置再采一张图；
- shape 仍是具体整数，不是 symbolic shape；
- 只计算 forward 逻辑 activation 峰值，尚未按真实 backward 顺序逐项释放；
- 不包含 kernel workspace、allocator 对齐、碎片和 reserved memory；
- 不包含 rank placement、通信和 DP/TP/PP/EP/CP，因此仍然只支持单卡本地图。

这些边界意味着当前峰值是“该真实执行路径的逻辑 activation 峰值”，不是设备
allocator 的物理峰值。
