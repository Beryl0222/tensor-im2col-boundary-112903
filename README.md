# 卷材边界张量

周期横边、缺曝光行与边界复制发生在同一小块不规则卷材上。
`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。
解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## 能力

`roll_tensor` 把「分块卷积 + 输入伴随 + 内核伴随」做成可复用的 CPU 能力，
并在此之上核对训练批的损失录入与优化器闸门。

| 模块 | 作用 |
| --- | --- |
| `exchange.py` | 解析并校验交换包（形状、条带、请求、别名、批、版本）。 |
| `sheet.py` | 由 seed **逐行**生成条带；`null`/未曝光行是未知值而非零；逻辑分块边界。 |
| `geom.py` | 分块前向、两路输入伴随、两路内核伴随、按轴边界映射。 |
| `ledger.py` | 训练批登记、重叠窗补交、争议与依据、优化器闸门、诊断查询。 |
| `reference.py` | 逐窗稠密参照实现，仅用于核对（不建全幅 im2col）。 |
| `cli.py` | `forward` / `backward` / `batch` 三个命令，换包即换参数。 |

### 卷积语义

- 输出 `(r,c)` 的窗中心是 `(r*step_r, c*step_c)`；槽 `(kr,kc)` 的偏移为
  `(kr-ctr_r)*dil_r, (kc-ctr_c)*dil_c`，`ctr = (kernel_axis-1)//2`（逐轴）。
- 逐轴边界：`zero` 越界为常量（**无输入伴随**）；`clamp` / `periodic` 映射回真实像素，
  由此产生的**重复引用**逐次计入，绝不去重。
- 未曝光行只在真正读到它的输出上阻断，绝不当作零扩展。
- 每个分块最多 `workspace_cells` 个逻辑输出格，只收集该块局部输入，**不展开全幅 im2col**；
  条带按行流式生成，内存与整幅无关。

两路伴随各自独立并在测试中逐位一致：

- 输入：`input_adjoint_scatter`（逐引用散布）对 `input_adjoint_by_reference`（按物理像素归并）；
- 内核：`kernel_adjoint`（散布到物理下标）对 `kernel_adjoint_by_alias`（逐槽求和）。
  同一内核槽可被多个逻辑组使用，伴随只交到**物理**权重下标。

### 训练批语义

- 批开始登记所需输出与损失头（`expected`），各工位再补交重叠窗。
- 身份 `(label, 行, 列, 组)`：同身份同值多源 = 数值重送，**只计一次**；
  同身份异值 = **有争议**，各源保留自己的窗与值作为依据，撤掉冲突来源前不参与聚合；
  同一物理输出的**不同损失头**是独立贡献，**相加**。
- 晚到条带可补齐同语义前向；改变步幅、空洞率、物理内核、边界规则或已取得的旧值，
  属于另一个前向上下文，旧输出与上游值不得拼入（`ContextMismatch`）。
- 优化器只接收来自同一合法前向、全数受理且无争议的**物理**梯度（`sealed_physical_gradients`），
  且只能消费一次。
- 诊断仍可读取未受争议影响的独立特征与局部梯度（`independent_features`、`local_gradients`）。
- `cell_report` / `status_table` 可查询哪些格可靠、哪些梯度卡在曝光或损失争议上。

## 命令行

```sh
python3 -m roll_tensor.cli forward  --request roll-v1
python3 -m roll_tensor.cli backward --request roll-v1
python3 -m roll_tensor.cli batch    --batch surface-pass
python3 -m roll_tensor.cli batch    --batch surface-pass --dispute
```

`--bundle` 可指向换了幅面 / 边界 / 上报窗口的另一份交换包；`--budget` 覆盖工作区上限。

## 测试覆盖

`tests/test_roll_tensor.py` 覆盖：逐请求与稠密参照一致、分块预算与覆盖不重叠、
周期/复制重复引用计数、未曝光阻断、两路伴随逐位一致、输入与内核伴随的有限差分、
争议/重送/独立头相加、上下文失效、优化器闸门、大图（`limits.large_shape`）预算约束，
以及换窗/换包后仍可从项目运行。`tests/test_im2col_boundary_exchange.py` 保留原始交换包检查。
