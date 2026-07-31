# 最小 IR：架构与代码走读

这篇文档面向第一次接触 IR 图的读者。我们先只建立一个足够工作的心智模型，然后沿着一张最小计算图，
走读当前仓库中已经实现的代码。

读完后应该能回答四个问题：

1. 最小数据流为什么以 `TensorSpec`、`OpSpec` 和 `GraphIR` 为主干？
2. 为什么“反向需要保存什么”不应该写死在图节点里？
3. 真实 MindFormers 算子如何变成可复查的保存规则？
4. 前向执行到某个算子后，模拟器如何判断哪些激活可以释放？

---

## 1. 先建立最小概念

IR 是 **Intermediate Representation（中间表示）**。在这里，它不是一套复杂编译器技术，可以先把它理解为：

> 用普通数据结构描述一张计算图，使后续程序不运行模型，也能分析张量依赖和内存生命周期。

计算数据流中只有两种核心对象：

- **Tensor**：数据，以及它占用多少字节；
- **Op**：计算步骤，说明读取哪些 Tensor、产生哪些 Tensor。

例如：

```text
x ──┐
    ├── Add ──> t1 ──┐
bias┘                ├── Add ──> t2 ──> SiLU ──> y
            residual ┘
```

把算子按照前向执行顺序排成列表：

```text
1. add-0: (x, bias) -> t1
2. add-1: (t1, residual) -> t2
3. silu-0: (t2) -> y
```

这已经同时表达了两件事：

- **执行顺序**：先 `add-0`，再 `add-1`，最后 `silu-0`；
- **数据依赖**：`add-1` 必须等待 `t1`，`silu-0` 必须等待 `t2`。

第一版不需要单独设计 `Edge` 类，因为 Tensor ID 已经充当了连接 Op 的边。

---

## 2. 当前最小架构

理解当前实现时，可以按职责从下往上分成三层：

1. **IR 数据结构层**：描述 Tensor、Op、作用域、保留关系和 Graph；
2. **算子知识层**：描述不同框架的算子为了反向保存什么；
3. **生命周期分析层**：结合图依赖与算子规则，计算分配、保留和释放。

### 2.1 第一层：IR 数据结构

这是整个模拟器的地基。`GraphIR` 是聚合根，持有完整的 `TensorSpec` 表和有序
`OpSpec` 表；图中还可附带 `ScopeSpec` 和 `TensorRetention`，表达不能由 primitive
数据依赖本身推出的生命周期约束。

![最小 IR 数据结构关系](assets/minimal-ir-data-structure.svg)

上图先展示最常用的数据流主干。完整字段还包括：

- `GraphIR.scopes: tuple[ScopeSpec, ...]`：一段有起止算子的结构边界；
- `GraphIR.retentions: tuple[TensorRetention, ...]`：Tensor 因局部变量或 autograd
  context 被保留到作用域退出或 backward。

图中需要特别注意两种关系：

- **持有关系**：`GraphIR.tensors` 和 `GraphIR.ops` 直接持有对象；
- **ID 引用关系**：`OpSpec.inputs/outputs` 保存 Tensor ID，不直接嵌套 `TensorSpec`。

因此 Graph 既有一张集中的 Tensor 表，也能通过 Op 中的 ID 把这些 Tensor 连接成计算图。

### 2.2 第二层：算子知识

IR 只说明“谁读取谁、谁产生谁”，并不知道反向实现要保存什么。第二层通过
`BackwardSaveRule` 和 `OperatorRuleRegistry` 补充这部分框架知识。

这一层适合用 **UML 类图**，因为重点是注册表、规则以及多个值对象之间的组合关系：

![第二层算子知识 UML 类图](assets/operator-knowledge-uml.svg)

MindFormers 适配层负责提供具体规则，真实算子探针和 JSON fixture 负责验证规则没有偏离框架行为。

### 2.3 第三层：生命周期分析

`simulate_forward_liveness()` 同时消费：

- 第一层的 `GraphIR`；
- 第二层的 `OperatorRuleRegistry`。

它按 `GraphIR.ops` 顺序扫描，同时读取 `GraphIR.retentions`，生成每个 Op 的
`ForwardSnapshot`。

这一层没有额外的分析器类，核心是函数 `simulate_forward_liveness()`。因此这里使用
**UML 依赖与结果模型图**，表达两个输入、调用期间的局部状态，以及返回对象的组成：

![第三层生命周期分析 UML 依赖与结果模型](assets/liveness-analysis-uml.svg)

三层之间的核心关系可以概括为：

> Graph 决定数据依赖，Rule 决定 primitive 为反向保存什么，Retention 补充作用域
> 与 ctx 引用，Liveness 决定其他张量何时释放。

### 2.4 三层分别落到哪些目录

```text
src/theoretical_memory_sim/
│
├── ir/                              # 框架无关核心
│   ├── core.py                      # Tensor / Op / Scope / Retention / Graph
│   ├── operator_rules.py            # 通用保存规则与注册表
│   └── liveness.py                  # 前向生命周期扫描
│
├── frameworks/
│   └── mindformers.py               # MindFormers 具体规则包
│
└── capture/
    ├── model_ir.py                  # 捕获完整图、作用域和保留关系
    └── operator_probe.py            # 真实运行算子，采集保存行为

tests/
├── fixtures/
│   └── mindspore_deepseekv3_operator_probe_ms2_10.json
├── test_mindformers_operator_rules.py
└── test_minimal_ir.py
```

依赖方向是有意设计的：

- `ir/` 不导入 MindSpore 或 MindFormers，因此 IR 本身是框架无关的；
- 框架适配层只负责提供 `BackwardSaveRule`；
- 探针不是模拟器运行时的必需依赖，只负责校验规则；
- liveness 只消费 `GraphIR + OperatorRuleRegistry`，不关心规则是手写、探测还是从其他框架导入的。

---

## 3. 用一张图贯穿整个过程

测试中的最小图位于
[`tests/test_minimal_ir.py`](../tests/test_minimal_ir.py)：

```python
graph = GraphIR(
    name="add-chain",
    tensors=(
        TensorSpec("x", (2, 2), DType.FLOAT32, TensorRole.INPUT),
        TensorSpec("bias", (2, 2), DType.FLOAT32, TensorRole.PARAMETER),
        TensorSpec("residual", (2, 2), DType.FLOAT32, TensorRole.PARAMETER),
        TensorSpec("t1", (2, 2), DType.FLOAT32),
        TensorSpec("t2", (2, 2), DType.FLOAT32),
        TensorSpec("y", (2, 2), DType.FLOAT32, TensorRole.OUTPUT),
    ),
    ops=(
        OpSpec("add-0", MINT_ADD, ("x", "bias"), ("t1",)),
        OpSpec("add-1", MINT_ADD, ("t1", "residual"), ("t2",)),
        OpSpec("silu-0", MINT_SILU, ("t2",), ("y",)),
    ),
    inputs=("x", "bias", "residual"),
    outputs=("y",),
)
```

每个 `(2, 2) float32` Tensor 是：

```text
2 × 2 × 4 bytes = 16 bytes
```

注意：`bias` 和 `residual` 同时出现在 `graph.inputs` 中，但角色是 `PARAMETER`。

- `graph.inputs` 表示执行图开始前已经可用；
- `TensorRole.PARAMETER` 表示它属于持久模型状态；
- 当前函数只统计 activation，所以参数不计入 activation bytes。

这两个概念不要混在一起。

---

## 4. 第一层：最小图结构 `core.py`

代码：
[`src/theoretical_memory_sim/ir/core.py`](../src/theoretical_memory_sim/ir/core.py)

### 4.1 `DType`：得到一个元素的字节数

```python
class DType(str, Enum):
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"

    @property
    def byte_width(self) -> int:
        ...
```

当前只需要知道 dtype 的字节宽度。它与 shape 一起决定 Tensor 的逻辑大小。

### 4.2 `TensorRole`：区分内存用途

```python
class TensorRole(str, Enum):
    INPUT = "input"
    PARAMETER = "parameter"
    ACTIVATION = "activation"
    OUTPUT = "output"
```

这一版最重要的区别是：

- `PARAMETER` 是持久状态，不计入本函数的 activation 内存；
- 其余角色都可能进入 activation liveness。

`INPUT`、`ACTIVATION`、`OUTPUT` 目前主要表达语义。真正决定能否释放的仍是消费者计数、反向保存和
graph output 三个条件。

### 4.3 `OperatorKey`：跨框架定位一条规则

```python
@dataclass(frozen=True)
class OperatorKey:
    framework: str
    name: str
    variant: str = "pynative"
```

它不是算子实现，而是算子规则的稳定查询键，例如：

```python
OperatorKey("mindspore", "mint.add", "pynative")
OperatorKey("mindspore", "mint.nn.functional.silu", "pynative")
```

保留 `framework` 是为了以后同时注册 PyTorch、MindSpore 等框架中同名但行为不同的算子。
保留 `variant` 是因为同一算子在 PyNative、图模式、不同融合 kernel 下可能保存不同对象。

### 4.4 `TensorSpec`：描述逻辑 Tensor

```python
@dataclass(frozen=True)
class TensorSpec:
    id: str
    shape: tuple[int, ...]
    dtype: DType
    role: TensorRole = TensorRole.ACTIVATION

    @property
    def numel(self) -> int:
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.dtype.byte_width
```

这里的关键是 **逻辑 Tensor**。当前尚未建模物理 Storage，因此两个 view 即使共享底层内存，也会被当成
两个 Tensor。这个限制后面会专门处理，现在先保持模型简单。

### 4.5 `OpSpec`：只描述输入和输出

```python
@dataclass(frozen=True)
class OpSpec:
    id: str
    operator: OperatorKey
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
```

`OpSpec` 不包含“反向保存哪些 Tensor”。这是重要的架构选择：

- 数据依赖属于图本身；
- 保存行为属于具体框架和执行 variant；
- 同一张抽象图可以替换不同框架的规则库。

### 4.6 `GraphIR`：Tensor 表 + 有序 Op 表

```python
@dataclass(frozen=True)
class GraphIR:
    name: str
    tensors: tuple[TensorSpec, ...]
    ops: tuple[OpSpec, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    def __post_init__(self) -> None:
        validate_graph(self)
```

`ops` 既是节点集合，也是前向执行顺序。第一版要求调用方已经给出拓扑序，不在 Graph 内部再做调度。

### 4.7 `validate_graph()`：错误的图不能进入模拟

校验依次检查：

1. Graph、Tensor、Op 的 ID 合法且不重复；
2. graph input/output 引用的 Tensor 存在；
3. Op 读取的 Tensor 已经可用；
4. 一个 Tensor 只有一个 producer；
5. 除 graph input 外，每个 Tensor 都有 producer；
6. graph output 最终确实可用。

核心状态只有一个 `available` 集合：

```python
available = set(graph.inputs)

for op in graph.ops:
    # 输入必须已经 available
    ...
    # 执行后输出加入 available
    available.add(output_id)
```

如果 Op 读取了尚未产生的 `z`，会在构造 `GraphIR` 时立即报错，而不是等到 liveness 中产生难懂的结果。

---

## 5. 第二层：算子保存规则 `operator_rules.py`

代码：
[`src/theoretical_memory_sim/ir/operator_rules.py`](../src/theoretical_memory_sim/ir/operator_rules.py)

### 5.1 为什么需要规则库

只看前向图，我们知道 `mint.nn.functional.silu` 读取 `t2`、产生 `y`，却不知道反向实现需要
`t2` 还是 `y`。

因此每种算子需要一条规则：

```text
operator key
    → 保存哪些输入
    → 保存哪些输出
    → 保存哪些算子内部辅助 Tensor
```

### 5.2 `SavedTensorSelector`：选择输入或输出

```python
SavedTensorSelector(SaveSource.INPUT, 0)   # input[0]
SavedTensorSelector(SaveSource.OUTPUT, 0)  # output[0]
```

selector 存的是位置而不是具体 Tensor ID，因为规则是算子级别的，可以复用于图中的每一个算子实例。

`BackwardSaveRule.resolve_tensor_ids(op)` 才会把它解析成当前 Op 的实际 Tensor ID：

```text
mint.nn.functional.silu 规则中的 input[0]
    + silu-0.inputs == ("t2",)
    → 实际保存 "t2"
```

### 5.3 `AuxiliarySaveSpec`：表示图外的内部保存量

有些反向所需 Tensor 既不是 Op 输入，也不是 Op 输出。例如 fused RMSNorm 会保存内部计算出的 `rstd`。

```python
AuxiliarySaveSpec(
    name="rstd",
    shape_kind=AuxiliaryShapeKind.REDUCE_INPUT,
    input_index=0,
    axes=(-1,),
    keepdims=True,
    dtype=DType.FLOAT32,
)
```

假设输入 shape 是 `(2, 4)`，沿最后一维归约并保留维度，materialize 后得到：

```text
id    = rms-0::saved::rstd
shape = (2, 1)
dtype = float32
size  = 2 × 1 × 4 = 8 bytes
```

它不必成为 GraphIR 的正常输出，但必须计入 forward 结束后仍然驻留的 activation 内存。

### 5.4 `OperatorRuleRegistry`：严格查询

```python
rule = registry.require(op.operator)
```

如果没有规则，当前实现抛出 `UnknownOperatorRule`，不会猜一个默认值。

这是内存分析中更安全的策略：少算一个 saved Tensor 会低估峰值，而静默低估通常比明确失败更危险。

---

## 6. 第三层：MindFormers 规则适配

代码：
[`src/theoretical_memory_sim/frameworks/mindformers.py`](../src/theoretical_memory_sim/frameworks/mindformers.py)

这个模块做两件事：

1. 定义 MindSpore primitive/function 的 `OperatorKey`；
2. 把真实探测结果写成框架无关的 `BackwardSaveRule`。

当前共有 56 条规则。下面是最初子图中最常用的一组：

| 算子 | 反向保存 |
|---|---|
| `mint.add` | 无 |
| `mint.mul` | `input[0]`、`input[1]` |
| `mint.matmul` | `input[0]`、`input[1]` |
| `mint.reshape` | 无 |
| `mint.transpose` | 无 |
| `ops.cast` | 无 |
| `mint.softmax` | `output[0]` |
| `mint.nn.functional.silu` | `input[0]` |
| `ops.rms_norm` | 两个输入和内部 FP32 `rstd` |
| `ops.swiglu` | `input[0]` |

Cell 规则已从核心库移除。`FusedRMSNorm`、`FusedSwiGlu` 分别下沉为
`ops.rms_norm`、`ops.swiglu` primitive。完整 56 条规则、42 类 runtime API、47 类
frontend task、51 类 RunOp 的映射和 mutation 边界见
[MindFormers DeepSeekV3 单卡验证](12-deepseekv3-single-card-validation.md)。

例如：

```python
BackwardSaveRule(
    OPS_SWIGLU,
    saved_tensors=(input_0,),
)
```

`build_mindspore_operator_registry()` 最终把这些规则装进注册表，交给模拟器使用。

### 6.1 “算子是否保存输入”是固定的吗？

更准确的说法是：

> 在执行条件完全相同的一个 variant 内，可以把它当成固定规则；跨条件则不一定固定。

可能改变保存行为的条件包括：

- 哪些 operand 请求梯度；
- PyNative 或图模式；
- 框架版本；
- dtype；
- 是否使用 fused kernel；
- inplace、view 或 alias 行为；
- kernel 的具体反向实现。

当前规则成立的边界是：

```text
MindSpore      2.10.0
MindFormers    1.9.0
执行模式       PYNATIVE_MODE
设备           Ascend
梯度条件       所有浮点 operand 请求梯度
```

当前 `OperatorKey.variant` 只写了 `"pynative"`，还没有把 grad mask、dtype 和 kernel 等条件完整编码进 key。
这是最小实现的已知边界，不应该把现有表误认为跨版本的数学定律。

---

## 7. 第四层：真实算子探针

核心代码：
[`src/theoretical_memory_sim/capture/operator_probe.py`](../src/theoretical_memory_sim/capture/operator_probe.py)

入口脚本：
[`scripts/probe_mindformers_operators.py`](../scripts/probe_mindformers_operators.py)

实测结果：
[`tests/fixtures/mindspore_deepseekv3_operator_probe_ms2_10.json`](../tests/fixtures/mindspore_deepseekv3_operator_probe_ms2_10.json)

### 7.1 一个探针 case 描述什么

```python
@dataclass(frozen=True)
class OperatorProbeCase:
    name: str
    function: Callable[..., Any]
    args: tuple[Any, ...]
    grad_positions: int | tuple[int, ...]
    weights: tuple[Any, ...] = ()
```

它描述：

- 要真实执行哪个 primitive/function；
- 传入哪些 Tensor；
- 对哪些普通输入求梯度；
- 作为 weight 参与求导的参数有哪些。

### 7.2 `saved_tensors_hooks` 看到了什么

探针把真实调用包在：

```python
with ms.saved_tensors_hooks(pack_hook, unpack_hook):
    return case.function(*args)
```

MindSpore 在 forward 为 backward 保存 Tensor 时调用 `pack_hook`，在 backward 取回它时调用
`unpack_hook`。

因此我们可以观察：

- 保存了几个 Tensor；
- 每个 Tensor 的 shape、dtype、numel 和 nbytes；
- backward 是否真的消费了它；
- 消费顺序是什么。

### 7.3 为什么 pack 时保存 NumPy 副本

```python
return tensor.asnumpy(), tensor.dtype, index
```

如果 hook 自己一直持有原 Tensor，可能人为延长它的生命周期，干扰我们要观察的行为。保存 NumPy 副本，
backward unpack 时再恢复为 Tensor，可以避免探针本身保留原 storage。

### 7.4 如何区分输入、输出和内部辅助量

探针记录 Tensor 指针，并与：

- case 的输入和 weights；
- forward 的输出；

进行匹配。

匹配到输入就标为 `input[i]`，匹配到输出就标为 `output[i]`，两边都匹配不到的保存对象标为
`auxiliary[i]`。

这就是我们发现 RMSNorm 内部 `rstd` 的方式。

### 7.5 如何重新运行

先检查空闲 Ascend 卡，再执行：

```bash
python scripts/probe_mindformers_operators.py \
  --device-id 4 \
  --output operator-probe.json
```

入口脚本负责设置设备、构造全部 case、执行 forward/backward，并写出带环境版本和 commit 信息的 JSON。

---

## 8. 第五层：前向 liveness 扫描

代码：
[`src/theoretical_memory_sim/ir/liveness.py`](../src/theoretical_memory_sim/ir/liveness.py)

调用入口：

```python
result = simulate_forward_liveness(
    graph,
    build_mindspore_operator_registry(),
)
```

### 8.1 扫描前准备四份状态

```python
remaining_users  # 每个 Tensor 还有多少个未来前向消费者
live             # 当前仍驻留的普通 activation Tensor ID
saved            # 已被 backward 规则要求保留的 Tensor ID
auxiliary_bytes  # 算子内部保存量及其字节数
```

其中 `remaining_users` 从所有 Op 输入出现次数统计得到：

```python
remaining_users = Counter(
    tensor_id
    for op in graph.ops
    for tensor_id in op.inputs
)
```

### 8.2 每执行一个 Op，固定做五步

![前向生命周期扫描的五个步骤](assets/forward-liveness-five-steps.svg)

释放普通 Tensor 必须同时满足：

```python
remaining_users[tensor_id] == 0
and tensor_id not in saved
and tensor_id not in graph_outputs
and tensor_id in live
```

也就是：

1. 前向后面没有算子再读取它；
2. 反向没有要求保存它；
3. 它不是调用方仍要拿到的 graph output；
4. 它目前确实在 live 集合中。

### 8.3 为什么先算 `during_op`，再释放

一个 Op 刚产生输出时，它的输入通常还没有释放，因此峰值断面可能同时包含输入和输出：

```text
执行期间：旧输入 + 新输出 + 已保存辅助量
执行之后：释放 dead 输入后的 live 集合
```

所以 `ForwardSnapshot` 同时记录：

```python
activation_bytes_during_op
activation_bytes_after_op
```

只记录执行后内存，会漏掉许多算子边界上的峰值。

---

## 9. 手工推演最小图

回到开头的图。每个 activation 是 16 bytes，参数不计入当前 activation 总量。

规则：

```text
mint.add  不保存输入或输出
SiLU      保存 input[0]
```

### 9.1 初始状态

```text
live  = {x}
saved = {}
bytes = 16
```

### 9.2 执行 `add-0`

```text
读取       x, bias
分配       t1
执行期间   {x, t1} = 32 bytes
规则保存   无
前向余量   x 已无消费者
释放       x
执行之后   {t1} = 16 bytes
```

`bias` 是参数，因此虽然被读取，但不进入 activation live 集合。

### 9.3 执行 `add-1`

```text
读取       t1, residual
分配       t2
执行期间   {t1, t2} = 32 bytes
规则保存   无
释放       t1
执行之后   {t2} = 16 bytes
```

### 9.4 执行 `silu-0`

```text
读取       t2
分配       y
规则保存   t2
执行期间   {t2, y} = 32 bytes
释放       无：t2 虽无前向消费者，但反向需要
执行之后   {t2, y} = 32 bytes
```

最终结果：

```text
forward peak = 32 bytes
peak op      = add-0
forward 结束仍驻留 = t2 + y
```

这正是测试
`test_forward_liveness_releases_dead_add_result_and_keeps_silu_input()` 验证的结果。

---

## 10. RMSNorm 例子：为什么只看图输入输出还不够

图：

```text
x, weight ──> FusedRMSNorm ──> y
```

shape：

```text
x      (2, 4) float32 = 32 bytes
weight (4,)   float32 = 参数，本函数不计 activation
y      (2, 4) float32 = 32 bytes
rstd   (2, 1) float32 =  8 bytes
```

规则要求保存 `x`、`weight` 和内部 `rstd`。

因此执行后 activation 是：

```text
x + y + rstd = 32 + 32 + 8 = 72 bytes
```

虽然 `weight` 出现在 `saved_for_backward` 中，但它是参数，已经作为持久模型状态存在，不在当前
activation bytes 中重复计算。

测试
`test_fused_rms_norm_counts_runtime_observed_rstd_auxiliary()` 防止以后漏掉这 8 bytes 的内部保存量。

---

## 11. 测试如何把各层连起来

### 11.1 IR 和生命周期测试

[`tests/test_minimal_ir.py`](../tests/test_minimal_ir.py) 检查：

- shape × dtype 是否得到正确字节数；
- Graph 是否拒绝 read-before-produce；
- Add → Add → SiLU 的释放行为；
- RMSNorm 内部 `rstd` 是否计入内存；
- 未注册算子是否明确失败。

这些测试适合当成最小可执行示例来阅读。

### 11.2 规则与真实探针的一致性测试

[`tests/test_mindformers_operator_rules.py`](../tests/test_mindformers_operator_rules.py) 同时读取：

- Python 中定义的规则；
- Ascend 实测得到的 JSON fixture。

对 45 条独立探针规则比较：

```text
规则声明的 input/output/auxiliary selector
                        ==
探针真实观察到的 selector
```

同时要求所有保存对象都在 backward 中被消费，并且 backward 正常完成。

这条测试链防止“代码里的规则表”和“真实框架行为”悄悄漂移。

DeepSeekV3 验证程序还会把整模型的每次保存标记到最内层 Cell，作为调用栈诊断。
这些 Cell 信息不进入规则库和 liveness。forward profiler 观察到的 42 类 runtime
API、47 类 PyNative frontend task 和 51 类 RunOp 都已完成严格目录闭包。

---

## 12. 推荐的代码阅读顺序

第一次走读时，不建议从完整设计文档或 `contracts.py` 开始。按下面顺序最容易形成闭环：

1. [`tests/test_minimal_ir.py`](../tests/test_minimal_ir.py)
   先看我们最终想得到什么结果。
2. [`ir/core.py`](../src/theoretical_memory_sim/ir/core.py)
   看 Tensor、Op、Graph 如何表达测试中的图。
3. [`ir/operator_rules.py`](../src/theoretical_memory_sim/ir/operator_rules.py)
   看“保存输入/输出”如何从具体 Tensor ID 中抽象出来。
4. [`frameworks/mindformers.py`](../src/theoretical_memory_sim/frameworks/mindformers.py)
   看具体框架怎样填充规则。
5. [`capture/model_ir.py`](../src/theoretical_memory_sim/capture/model_ir.py)
   看真实 PyNative 调用怎样产生 Tensor、Storage、Op 和保存集合。
6. [`ir/liveness.py`](../src/theoretical_memory_sim/ir/liveness.py)
   带着最小图逐行推演 live、saved 和 remaining users。
7. [`capture/operator_probe.py`](../src/theoretical_memory_sim/capture/operator_probe.py)
   最后看规则是怎样用真实运行校验的。
8. [`tests/test_mindformers_operator_rules.py`](../tests/test_mindformers_operator_rules.py)
   看探针结果怎样约束规则库。

---

## 13. 当前实现刻意没有做什么

这仍是最小闭环，不是完整内存模拟器：

- 只支持具体整数 shape，没有 symbolic shape；
- 只走到 forward 结束，没有执行 backward 并逐个释放 saved Tensor；
- Tensor 和 Storage 已分离，已覆盖本次真实路径中的 view/alias 和 mutation SSA 版本；
- 没有临时 workspace 和 kernel 内部瞬时内存；
- 没有 allocator 对齐、碎片和 reserved memory；
- 没有重计算、通信、流水调度和并行 placement；
- 规则 variant 尚未完整表达 grad mask、dtype、框架版本和 kernel。

这些边界不妨碍当前闭环回答最初的问题：

> 最小 GraphIR、算子保存规则和显式 TensorRetention 已经可以模拟前向执行中哪些
> 逻辑激活被创建、哪些能释放、哪些因 primitive、Python 局部变量或 autograd ctx
> 必须继续保留。

---

## 14. 下一步建议

下一步最自然的是加入 **显式 backward 顺序**：

![从前向生命周期扩展到反向生命周期](assets/forward-backward-lifetime.svg)

这样我们就能从“forward 峰值”推进到“完整训练 step 的 activation 时间线”。

Tensor/Storage 分离已经在真实模型捕获中落地。下一步直接扩展 backward 事件和 saved
Tensor 的逐项释放，继续复用现在的 Storage 去重模型。
