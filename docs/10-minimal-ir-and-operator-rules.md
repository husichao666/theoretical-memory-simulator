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
    MF_SILU,
    MINT_ADD,
    build_mindformers_registry,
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
    name="add-then-silu",
    tensors=(
        TensorSpec("x", (2, 4), DType.FLOAT32, TensorRole.INPUT),
        TensorSpec("bias", (2, 4), DType.FLOAT32, TensorRole.PARAMETER),
        TensorSpec("t1", (2, 4), DType.FLOAT32),
        TensorSpec("y", (2, 4), DType.FLOAT32, TensorRole.OUTPUT),
    ),
    ops=(
        OpSpec("add", MINT_ADD, ("x", "bias"), ("t1",)),
        OpSpec("silu", MF_SILU, ("t1",), ("y",)),
    ),
    inputs=("x", "bias"),
    outputs=("y",),
)

timeline = simulate_forward_liveness(
    graph,
    build_mindformers_registry(),
)
```

`add` 的反向不保存输入，因此 `x` 在没有后续消费者后可以释放。MindFormers `SiLU` 的反向保存输入，
所以 `t1` 会驻留到反向。

## 3. 规则证据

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

首批覆盖：

| 算子 | 实测保存 |
|---|---|
| `mint.add` | 无 |
| `mint.mul` | 两个输入 |
| `mint.matmul` | 两个输入 |
| `mint.reshape` | 无 |
| `mint.transpose` | 无 |
| `ops.cast` | 无 |
| `mint.softmax` | 输出 |
| MindFormers `SiLU` | 输入 |
| MindFormers `FusedSwiGlu` | 输入 |
| MindFormers `FusedRMSNorm` | 输入、weight、内部 FP32 rstd |
| MindFormers `Linear` | 输入、weight；不保存 bias |

这些结果成立的前提是所有浮点 operand 都请求梯度。关闭某一路梯度后，框架有可能减少保存项，因此未来
规则 variant 需要继续区分 grad mask、dtype、融合 kernel 和 inplace 等条件。

## 4. 当前边界

这仍然是刻意受限的第一版：

- shape 只支持具体整数，尚未引入符号表达式；
- 只模拟 forward 结束前的逻辑 activation liveness；
- saved Tensor 尚未在 backward 执行时逐个释放；
- Tensor 与物理 Storage 尚未分离，view/alias 不能用于精确字节去重；
- 没有 workspace、allocator、重计算、通信和并行 placement；
- 未注册算子在严格模拟中直接报错。

下一步应先加入显式 backward 顺序并释放 saved Tensor，然后再引入 Tensor/Storage 分离。
