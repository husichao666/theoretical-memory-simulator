# 最小 IR 与 MindFormers 算子规则

## 1. 当前最小闭环

第一版只实现四个概念：

```text
TensorSpec
    shape + dtype → nbytes

OpSpec
    inputs → operator → outputs

GraphIR
    有序 Op 列表 + 数据依赖校验

BackwardSaveRule
    一个算子在反向前必须保留哪些 Tensor
```

代码位于：

- `theoretical_memory_sim.ir.core`：Tensor、Op、Graph；
- `theoretical_memory_sim.ir.operator_rules`：保存规则与注册表；
- `theoretical_memory_sim.ir.liveness`：最小前向激活生命周期扫描；
- `theoretical_memory_sim.frameworks.mindformers`：首批 MindFormers/MindSpore 规则。

Graph 的 `ops` 顺序是本次前向执行顺序，同时 `inputs/outputs` 构成数据依赖。每个中间 Tensor
只能由一个 Op 产生；引用不存在的 Tensor、重复 producer、未按拓扑排序都会直接报错。

## 2. 最小示例

```python
from theoretical_memory_sim.frameworks.mindformers import (
    MINT_ADD,
    MINT_SOFTMAX,
    build_mindspore_operator_registry,
)
from theoretical_memory_sim.ir import (
    DType,
    GraphIR,
    OpSpec,
    TensorRole,
    TensorSpec,
    simulate_forward_liveness,
)

graph = GraphIR(
    name="add-then-softmax",
    tensors=(
        TensorSpec("x", (2, 4), DType.FLOAT32, TensorRole.INPUT),
        TensorSpec("bias", (2, 4), DType.FLOAT32, TensorRole.PARAMETER),
        TensorSpec("t1", (2, 4), DType.FLOAT32),
        TensorSpec("y", (2, 4), DType.FLOAT32, TensorRole.OUTPUT),
    ),
    ops=(
        OpSpec("add", MINT_ADD, ("x", "bias"), ("t1",)),
        OpSpec("softmax", MINT_SOFTMAX, ("t1",), ("y",)),
    ),
    inputs=("x", "bias"),
    outputs=("y",),
)

timeline = simulate_forward_liveness(
    graph,
    build_mindspore_operator_registry(),
)
```

`add` 的反向不保存输入，因此 `x` 在没有后续消费者后可以释放。`softmax` 的反向保存
输出，所以 `y` 会驻留到反向。

## 3. 规则探针

规则不是仅根据公式填写。MindSpore 2.10 的 `saved_tensors_hooks` 能直接观察：

- forward 中哪些 Tensor 被 pack；
- backward 中这些 Tensor 何时被 unpack；
- 保存对象是输入、输出还是算子内部辅助量；
- shape、dtype 和字节数。

重新执行探针前先用 `npu-smi info` 选择空闲卡：

```bash
python scripts/probe_mindformers_operators.py \
  --device-id 4 \
  --output operator-probe.json
```

当前仓库固定了一份实测 fixture：

```text
MindSpore   2.10.0
MindFormers 1.9.0
mode        PYNATIVE_MODE
device      Ascend
```

当前闭包：

| 类别 | 数量 | 校验方式 |
|---|---:|---|
| primitive/function 规则 | 56 | 注册表严格查询 |
| 真实 forward/backward 探针 | 45 | `saved_tensors_hooks` |
| 未独立探针规则 | 11 | source/不可微、argsort variant、4 类 mutation |
| profiler runtime API | 42 | 真实 DeepSeekV3 forward |
| profiler frontend task | 47 | 真实 PyNative frontend trace |
| profiler RunOp | 51 | 包含具体 view op 名称 |
| runtime API → 逻辑算子 | 41 | 进入 GraphIR |
| runtime 内部事件 | 1 | 明确不伪装成普通 SSA 算子 |

有保存内容的关键规则包括：

| 算子 | 实测保存 |
|---|---|
| `mint.mul.TensorTensor`、`mint.matmul` | 两个输入 |
| `mint.div.TensorTensor` | 除数输入、输出 |
| `mint.gather` | 数据输入、index 输入 |
| `Tensor.__getitem__`、`mint.index_select` | index 输入 |
| `mint.topk`、`mint.sort`、`mint.max.dim` | indices 输出 |
| `mint.cos`、`mint.sin`、`mint.log` | 输入 |
| `mint.sigmoid`、`mint.exp`、`mint.softmax` | 输出 |
| `ops.rms_norm` | 两个输入、内部 FP32 `rstd` |
| `ops.swiglu`、`mint.nn.functional.silu` | 输入 |
| `ops.GroupedMatmul` | 数据、weight、group list |
| `ops.FlashAttentionScore` | 4 个输入、4 个输出 |

这些结果成立的前提是所有浮点 operand 都请求梯度。关闭某一路梯度后，框架有可能减少保存项，因此未来
规则 variant 需要继续区分 grad mask、dtype、融合 kernel 和 inplace 等条件。

`FusedRMSNorm` 和 `FusedSwiGlu` 不作为 Cell 规则登记；它们已经下沉为真实的
`ops.rms_norm` 与 `ops.swiglu` primitive。当前 56 条规则全部是 primitive/function。

Cell 调用栈只用于诊断“某个保存事件发生在哪个模块内部”，不参与 liveness，也不与
内部 primitive 同时计数。profiler 观察到的 42 类 runtime API、47 类 frontend task
和 51 类 RunOp 均已全部进入严格目录；mutation 被函数化成共享 Storage 的 SSA
版本，profiler 内部事件不创建伪造规则。详细映射见
[MindFormers DeepSeekV3 单卡验证](12-deepseekv3-single-card-validation.md)。

## 4. 当前边界

这仍然是刻意受限的第一版：

- Graph tensor shape 仍是具体整数；内部辅助张量支持引用输入/输出维度的乘积表达式；
- 只模拟 forward 结束前的逻辑 activation liveness；
- saved Tensor 尚未在 backward 执行时逐个释放；
- Tensor 与物理 Storage 尚未分离，view/alias 不能用于精确字节去重；
- 没有 workspace、allocator、重计算、通信和并行 placement；
- 未注册算子在严格模拟中直接报错。

下一步应先加入显式 backward 顺序并释放 saved Tensor，然后再引入 Tensor/Storage 分离。
