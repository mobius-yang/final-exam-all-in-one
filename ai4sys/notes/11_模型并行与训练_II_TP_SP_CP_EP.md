# Lecture 11：模型并行与训练 II——TP、SP、CP 与 EP（Parallelization and Training II）

> **本讲核心主线**：当单个大层都装不下、或者上下文拉长到 128K/1M、或者 MoE 专家数暴增时，需要在**层内（Intra-layer）**切分计算与激活！本讲系统讲透四大层内并行维度：
> 1. **张量并行（TP）**：列切分 + 行切分配对原理、前反向集合通信对偶关系（$f$ 与 $\bar{f}$）、MLP 与 Attention/GQA 切分；
> 2. **序列并行（SP）**：用 `All-Gather + Reduce-Scatter` 替代 TP 的 `All-Reduce`，零增加通信量把 LayerNorm/Dropout 激活压为 $1/p$；
> 3. **上下文并行（CP）**：**Ring Attention（KV 环传 + 双缓冲隐藏 + 因果不均）** vs. **DeepSpeed Ulysses（All-to-All 头/Token 转置）** 的精确通信量对比；
> 4. **专家并行（EP）**：MoE 的 Dispatch / Combine（All-to-All）、**EP vs. TP 通信量判据 $fk < p - 1$**、热专家容量瓶颈。

---

## 0. 本讲英文缩写全解

| 缩写 | 英文全称 | 中文含义 | 一句话作用 |
| :--- | :--- | :--- | :--- |
| **TP** | Tensor Parallelism | 张量并行（Megatron-LM） | 在单个线性层/注意力层内部按特征列或行切分权重矩阵 |
| **SP** | Sequence Parallelism | 序列并行（Megatron-LM v3） | 在 TP 之外的 LayerNorm/Dropout 区域沿序列维度切分 Token，消除冗余激活复制 |
| **CP** | Context Parallelism | 上下文并行 | 针对超长序列，沿 Token 维度切分序列并跨卡协作计算完整注意力（Ring / Ulysses） |
| **EP** | Expert Parallelism | 专家并行 | 将 MoE 的不同专家（FFN）放置到不同卡上，通过 `All-to-All` 路由 Token |
| **AG / RS** | All-Gather / Reduce-Scatter | 全收集 / 归约散射 | SP 与 FSDP 中最核心的一对互补集合通信原语 |
| **MoE** | Mixture of Experts | 混合专家模型 | 用路由器（Router/Gate）为每个 Token 动态选择 Top-$k$ 个专家 FFN 计算 |
| **MLP / FC1 / FC2** | Multi-Layer Perceptron / Fully Connected 1 & 2 | 多层感知机 / 第一、二全连接层 | Transformer 块中经典的“升维（列并行）$\to$ 激活 $\to$ 降维（行并行）”结构 |

---

## 1. 张量并行（TP）：列切分与行切分的完美配对

### 1.1 为什么“列切分 $\to$ 非线性 $\to$ 行切分”只需一次通信？（核心推导！）
考虑 Transformer 中的标准两层 MLP：$Y = \text{GeLU}(XA),\; Z = Y B$。

1. **第一层（FC1）用列切分（Column Parallel）**：
   把权重 $A$ 按列切为 $A = [A_1, A_2]$ 分给两张卡，输入 $X$ 完整复制到两张卡：
   $$X A = X [A_1, A_2] = [X A_1,\; X A_2]$$
   * **关键性质**：两张卡产出的是**不同的特征维度（Distinct Features）**！
   * 因此**逐元素非线性激活（GeLU / ReLU）可以直接在本地独立执行，完全不需要通信**！
     $$Y = \text{GeLU}([X A_1, X A_2]) = [\text{GeLU}(X A_1),\; \text{GeLU}(X A_2)] = [Y_1, Y_2]$$
   * **⚠️ 反例（Slide 6 经典考点）**：如果两张卡存的是**同一个特征的两个部分和**（例如 $-2$ 和 $3$），则 $\text{ReLU}(-2) + \text{ReLU}(3) = 0 + 3 = 3 \neq \text{ReLU}(-2 + 3) = 1$！**绝对不能在部分和上先做非线性再相加！**
2. **第二层（FC2）用行切分（Row Parallel）**：
   把权重 $B$ 按行切为 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，恰好与刚才本地已有的分片输入 $[Y_1, Y_2]$ 严丝合缝匹配！
   $$Z = [Y_1, Y_2] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2$$
   * 两张卡各自算出局部部分和 $Z_1 = Y_1 B_1$、$Z_2 = Y_2 B_2$，最后执行一次 **`All-Reduce (SUM)`** 即可在每张卡上得到完整输出 $Z$！

### 1.2 前向与反向的集合通信对偶（$f$ 与 $\bar{f}$ 必考！）
在 Megatron-LM 经典 TP 中，定义两个共轭算子：
* **$f$（列并行入口）**：前向是 **Identity（恒等，无通信）**；反向是 **`All-Reduce`（求和输入梯度）**——因为每张卡的分支 $A_r$ 都对输入 $X$ 贡献了局部梯度 $\frac{\partial L}{\partial X} = \sum_r \frac{\partial L}{\partial Y_r} A_r^\top$（Slide 7 算例：Rank 0 贡献 $[4, -2]$，Rank 1 贡献 $[0, -6]$，求和得 $[4, -8]$）。
* **$\bar{f}$（行并行出口）**：前向是 **`All-Reduce`（求和部分输出）**；反向是 **Identity（恒等，无通信）**——因为完整的上游梯度 $\frac{\partial L}{\partial Z}$ 已经存在于每张卡上，可直接与本地 $B_r^\top$ 相乘。

* **Attention 切分**：完全同构！$Q, K, V$ 投影按**头维度（即列切分）**分配给不同卡（对于 GQA，如 8 个 Q 头、4 个 KV 头、2 卡，则 Rank 0 管 `Q0–Q3, KV0–KV1`，Rank 1 管 `Q4–Q7, KV2–KV3`，每卡独立算各自头的完整注意力），最后输出投影 $W^O$ 做**行切分 + `All-Reduce`**。
* **一个完整 Transformer Block（Attention + MLP）在 Classic TP 下的通信量**：
  * 前向有 **2 次 `All-Reduce`**（Attention 输出 1 次 + MLP 输出 1 次）；
  * 反向也有 **2 次 `All-Reduce`**（Attention 输入 1 次 + MLP 输入 1 次）；
  * 若完整激活大小为 $M = B \cdot S \cdot H \cdot b$ 字节，TP 度为 $p$，每次 Ring `All-Reduce` 单卡发送量为：
    $$V_{\text{send, AR}} = 2 \cdot \frac{p - 1}{p} M$$
    因此**每层前向单卡发送总字节数**为 $2 \times 2\frac{p-1}{p}M = 4\frac{p-1}{p}M$！（Slide 13 算例：$p=4, M=16\text{ MiB} \implies$ 单次 AR 发 $24\text{ MiB}$，每层前向 2 次共发 $48\text{ MiB}$！）

---

## 2. 序列并行（SP）：零额外通信消灭冗余激活！

* **Classic TP 的痛点**：在 TP 区域之外的 **LayerNorm、Dropout 和残差连接**上，每张卡都保存了**完整一份一模一样的激活 $M$**（例如 16 MiB），随上下文变长导致激活显存爆炸！
* **SP 的绝妙改造**：
  * 把 LayerNorm / Dropout / 残差区域的激活沿**序列（Token）维度**均匀切分到 $p$ 张卡上，每卡只存 $M/p$（因为 LayerNorm 和 Dropout 都是逐 Token 独立的，不需要跨 Token 通信！）。
  * 在进入 TP 列并行区域前（算子 $g$）：前向做 **`All-Gather`** 拼出完整序列，反向做 **`Reduce-Scatter`** 把输入梯度归约并切回各卡自己的 Token 分片！
  * 在离开 TP 行并行区域后（算子 $\bar{g}$）：前向直接用 **`Reduce-Scatter`**（代替原来的 `All-Reduce`！）归约部分和并只保留自己负责的 Token，反向做 **`All-Gather`**！
* **🔥 通信量对比（完美零开销！Slide 18）**：
  * **Classic TP（单子层前向）**：`Identity (0)` + `All-Reduce (`$2\frac{p-1}{p}M$`)` $= 2\frac{p-1}{p}M$；Norm 输入显存 $= M$。
  * **TP + SP（单子层前向）**：`All-Gather (`$\frac{p-1}{p}M$`)` + `Reduce-Scatter (`$\frac{p-1}{p}M$`)` $= 2\frac{p-1}{p}M$；Norm 输入显存 $= M/p$！
  * **结论**：**总通信字节数一字节都没增加，却把所有非 TP 区域的激活显存直接压缩了 $p$ 倍！**

### 2.1 单层保存激活显存的工程精确计算（Slide 19–20）
设隐藏宽度 $H$、总 KV 宽度 $K$、门控 MLP 中间宽度 $I$，批大小 $B$、序列长 $S$、元素字节数 $b$、TP 度 $p$：
* 典型单层每卡保存激活宽度：
  * 两个 Norm 输入：$2H$
  * $Q, K, V$ 及 Attention 输出投影输入：$2H + 2K$
  * 门控 MLP 两个中间态：$2I$
  * 合计 $4H + 2K + 2I$（若额外保存归一化后的 MLP 输入则 $+H$ 变为 $5H + 2K + 2I$）。
* 单层每卡保存激活字节数：
  $$\text{Mem}_{\text{act/layer/rank}} = \frac{\text{SavedWidth} \times B \times S \times b}{p}$$
  *(Slide 20：80 层、$B=1, S=131072, p=8, \text{BF16}$ 时，多存 1 个 $H$ 宽度就会让 80 层总激活暴增 **20 GiB**！)*

---

## 3. 上下文并行（CP）：Ring Attention vs. DeepSpeed Ulysses

当序列长度 $S$ 达到 128K~1M 时，单卡就算开了 TP+SP 也放不下整个序列的 KV 与激活，必须沿序列维度进一步切分跨卡做 **Context Parallelism（CP）**。两大主流方案如下：

### 3.1 Ring Attention
* **切分方式**：$p$ 张卡各持有本地 $S/p$ 个 Token 的 $(Q_r, K_r, V_r)$。**Query 永远留在本地不动**，只把 $(K, V)$ 块沿逻辑环传递给邻居！
* **执行流程**：共 $p$ 轮计算、$p - 1$ 次相邻 KV 块传递：
  * 每轮用本地 $Q_r$ 与当前收到的 $(K_j, V_j)$ 计算局部注意力，利用 **Running Max + LSE（Slide 23）** 增量合并：
    $$m = \max(m_A, m_B), \quad w_j = e^{m_j - m}, \quad \ell = w_A \ell_A + w_B \ell_B, \quad u = w_A u_A + w_B u_B, \quad O = \frac{u}{\ell}$$
* **双缓冲隐藏通信条件（Slide 30）**：
  * 设单块注意力计算耗时 $t_{\text{comp}}$，单次邻居 KV 传输耗时 $t_{\text{comm}}$：
    * 串行耗时：$p \cdot t_{\text{comp}} + (p - 1) \cdot t_{\text{comm}}$；
    * 理想双缓冲（边算当前块、边传下一块）：**只要 $t_{\text{comm}} \le t_{\text{comp}}$，所有 $p - 1$ 次传输全部被隐藏**，总耗时仅为 $p \cdot t_{\text{comp}}$！（一般公式为 $t_{\text{comp}} + (p-1)\max(t_{\text{comp}}, t_{\text{comm}})$）。
* **因果掩码负载不均（Slide 31）**：连续切块时，Rank 0 的 $Q_0$ 只需算 1 个对角因果块，Rank 3 的 $Q_3$ 要算 3 个全块 + 1 个因果块，严重不均！（工业界通常用**首尾对称配对切分 Striped/ZigZag Ring Attention** 解决。）

### 3.2 DeepSpeed Ulysses（All-to-All 头/Token 转置）
* **核心思想**：注意力计算前，用一次 **`All-to-All`** 把布局从 **“按 Token 切分、拥有全部头”** 转置为 **“按 Head 切分、拥有全部 Token”**；各卡在本地用标准 FlashAttention 算完所负责头的全序列注意力后，再用一次 **`All-to-All`** 转置回 **“按 Token 切分”**！

### 3.3 Ulysses vs. Ring Attention 精确对比与通信量计算（Slide 35–36 必考！）

设总卡数 $p$，总 Token 数 $S$，每头宽度 $d$，头数 $H$（总宽度 $D = H d$），元素字节数 $b$，单卡本地单张量（如 $Q$）大小为 $M_{\text{local}} = \frac{S}{p} D b$：

| 对比维度 | DeepSpeed Ulysses | Ring Attention |
| :--- | :--- | :--- |
| **注意力阶段每卡持有** | **全部 $S$ 个 Token**，但仅 $H/p$ 个头 | 仅 $S/p$ 个本地 Token，但拥有全部头 |
| **通信模式** | 前后各 1 次 `All-to-All`（前：Q, K, V；后：O） | $p - 1$ 轮环状点对点传递 K, V |
| **单卡前向发送字节数** | $4 \cdot \dfrac{p - 1}{p} M_{\text{local}}$（Q,K,V 共 $3 M_{\text{local}}$ + O 占 $1 M_{\text{local}}$，各有 $\frac{p-1}{p}$ 发给远端） | $(p - 1) \cdot 2 M_{\text{local}}$（每轮发 K, V 共 $2 M_{\text{local}}$，发 $p-1$ 跳） |
| **并行度上限约束** | **受限于注意力头数 $p \le H$**（GQA 下甚至受限于 $H_{kv}$，否则需复制 KV） | **无头数限制**，序列块数可远超头数 |
| **与计算重叠能力** | `All-to-All` 是阻塞边界，较难隐藏 | 天然支持双缓冲，只要 $t_{\text{comm}} \le t_{\text{comp}}$ 可完全隐藏 |

* **Slide 36 算例验证**（$p=4, S=4096, H=8, d=64, \text{BF16}$）：
  * 单卡单个张量 $M_{\text{local}} = \frac{4096}{4} \times (8 \times 64) \times 2\text{ B} = 1024 \times 512 \times 2\text{ B} = 1\text{ MiB}$。
  * **Ulysses 单卡发送**：QKV 发 $3 \times \frac{3}{4} = 2.25\text{ MiB}$ + 输出 O 发 $1 \times \frac{3}{4} = 0.75\text{ MiB}$ $\implies$ 共 **$3\text{ MiB}$**！
  * **Ring Attention 单卡发送**：KV 占 $2\text{ MiB}$，传 $p - 1 = 3$ 跳 $\implies 2 \times 3 =$ **$6\text{ MiB}$**！

---

## 4. 专家并行（EP）与 MoE 通信判据（必考公式！）

### 4.1 MoE 执行四步曲
对于每个 Token $x$，Router 选出 Top-$k$ 个专家并重归一化门控权重 $w_i$，输出 $y = \sum_{i \in \text{Top-}k} w_i E_i(x)$。在 EP 下，每个完整专家独占一张卡：
1. **Dispatch（`All-to-All`）**：按目标专家所在 Rank 打包，把路由到远端专家的 Token 发送过去；
2. **Local Expert Compute**：每个专家收到自己的专属 Mini-batch 并独立跑 FFN；
3. **Combine（`All-to-All`）**：把专家计算结果按原路由发回源 Rank，按门控权重加权求和恢复原 Token 顺序；
4. **Backward**：反向严格沿原路由回传（先乘门控权重 $w_i$，再由专家反传梯度，最后 `All-to-All` 汇总回源 Token）。

### 4.2 关键推导：什么时候 EP 比 TP 发送字节更少？（Slide 46 必考！）
考虑全集群所有 $p$ 张卡合并统计，总 Token 数 $T$，隐藏宽度 $H$，每元素 $b$ 字节，比较 MoE 层前向交换的总通信字节数：

1. **$p$-way TP（每个专家跨所有 $p$ 张卡切分）**：
   * 前向需执行 1 次 Ring `All-Gather` + 1 次 Ring `Reduce-Scatter`。
   * 每张卡发送 $\frac{p-1}{p} (T H b)$ 两次（注意：这里 $T$ 是全集群总 Token 数，每卡本地有 $T/p$ 个 Token，每次 AG 或 RS 全集群总发送字节为 $p \times \frac{p-1}{p} (T H b) = (p - 1) T H b$！）。
   * 两次合计全集群总发送字节：
     $$V_{\text{TP}} = 2(p - 1) T H b$$
2. **EP（每个专家放单卡，每 Token 选 $k$ 个专家，跨卡远端路由比例为 $f \in [0, 1]$）**：
   * 全集群总路由分配次数为 $k T$，其中跨卡远端发送次数为 $f k T$（均匀随机路由下 $f = \frac{p-1}{p}$）。
   * Dispatch 发 $f k T H b$，Combine 发回 $f k T H b$，合计：
     $$V_{\text{EP}} = 2 f k T H b$$
3. **EP 优于 TP 的精确判据**：
   $$V_{\text{EP}} < V_{\text{TP}} \iff 2 f k T H b < 2(p - 1) T H b \iff \boxed{f k < p - 1}$$
* **符号说明**：$p$ 为并行组卡数；$k$ 为每 Token 激活的 Top-$k$ 专家数；$f$ 为路由落到其他卡（Remote）的比例；$T$ 为总 Token 数；$H$ 为隐藏维；$b$ 为单元素字节数。
* **直观结论**：只要卡数 $p$ 较大而 Top-$k$ 较小（例如 $p = 8, k = 2, f \le 7/8 \implies fk \le 1.75 < 7$），**EP 的通信量远低于 TP**！
* **EP 的隐形杀手——热专家（Hot Expert）与负载不均（Slide 47）**：若 8 个 Token 中有 5 个都路由到 Expert 0，而固定容量（Capacity Factor）只给每个专家 2 个槽位，不仅会丢弃 3 个 Token（Token Drop）或撑爆显存，而且整个 `All-to-All` 同步栅栏的完成时间将完全被最忙的那张卡拖死！

---

## 5. 考试大题精编与完整解析

### 大题 11.1（TP vs. TP+SP 通信与激活显存 + Ring vs. Ulysses 对比）
1. 某 Transformer 模型隐藏维度 $H = 4096$，批大小 $B = 2$，序列长度 $S = 2048$，BF16 精度（$b = 2$ 字节），部署在 $p = 4$ 张卡上。
   * 计算完整一份激活张量 $M$ 的大小（以 MiB 计）。
   * 比较 **Classic TP** 与 **TP + SP** 在一个完整 Transformer Block（Attention + MLP）的**前向传播**中，每张卡的集合通信类型、总发送字节数（MiB）以及 LayerNorm 输入激活的显存占用（MiB）。
2. 将该模型部署到 $p = 8$ 张卡做双向多头注意力上下文并行（$S = 16384$，头数 $H_{\text{attn}} = 16$，每头维度 $d = 128$，BF16，$B = 1$）：
   * 分别计算 **DeepSpeed Ulysses** 与 **Ring Attention** 在前向注意力阶段单卡发送给其他卡的总字节数（MiB）。
   * 若将模型改为 GQA 且仅有 $H_{kv} = 4$ 个 KV 头，继续在 $p = 8$ 张卡上使用 Ulysses 会遇到什么问题？相比之下 Ring Attention 有何优势？

**【参考解析】**
1. **TP vs. TP+SP 计算**：
   * 完整激活大小：$M = B \cdot S \cdot H \cdot b = 2 \times 2048 \times 4096 \times 2\text{ B} = 33{,}554{,}432\text{ B} = 32\text{ MiB}$。
   * **Classic TP（1 Block 前向 = 2 个子层）**：
     * 通信：2 次 `All-Reduce`（Attention 出口 1 次 + MLP 出口 1 次）。
     * 单卡总发送：$2 \times 2\frac{p-1}{p}M = 4 \times \frac{3}{4} \times 32 = 96\text{ MiB}$。
     * LayerNorm 输入显存：完整复制，每卡 **$32\text{ MiB}$**。
   * **TP + SP（1 Block 前向 = 2 个子层）**：
     * 通信：2 次 `All-Gather` + 2 次 `Reduce-Scatter`。
     * 单卡总发送：$2 \times \frac{3}{4}\times 32 + 2 \times \frac{3}{4}\times 32 = 48 + 48 = 96\text{ MiB}$（**与 Classic TP 完全相同！**）。
     * LayerNorm 输入显存：按序列切分，每卡 $32 / 4 =$ **$8\text{ MiB}$**（节省 $75\%$！）。
2. **Ulysses vs. Ring Attention 计算**：
   * 总隐藏维 $D = 16 \times 128 = 2048$。单卡本地单张量大小：
     $$M_{\text{local}} = \frac{16384}{8} \times 2048 \times 2\text{ B} = 2048 \times 4096\text{ B} = 8\text{ MiB}$$
   * **Ulysses 单卡发送**：Q, K, V（$3 M_{\text{local}}$）+ O（$1 M_{\text{local}}$），各有 $\frac{7}{8}$ 发给远端：
     $$V_{\text{Ulysses}} = 4 \times \frac{7}{8} \times 8\text{ MiB} = 28\text{ MiB}$$
   * **Ring Attention 单卡发送**：每轮传递 K, V（$2 M_{\text{local}} = 16\text{ MiB}$），共传 $p - 1 = 7$ 跳：
     $$V_{\text{Ring}} = 7 \times 16\text{ MiB} = 112\text{ MiB}$$
   * **GQA（$H_{kv} = 4, p = 8$）的问题**：Ulysses 要求按头均匀切分，当卡数 $p = 8 > H_{kv} = 4$ 时，无法让每张卡分到独立的 KV 头，必须跨卡复制 KV 头导致额外通信与显存浪费；而 **Ring Attention 按序列切分，完全不受头数限制**，且只要单块计算时间大于单跳 KV 传输时间，通信可被双缓冲完全隐藏！

---

### 大题 11.2（MoE 专家并行路由推演与 EP vs. TP 通信判据）
某 MoE 层采用 Top-2 路由（$k = 2$），共有 4 个专家：Rank 0 拥有 E0、E1，Rank 1 拥有 E2、E3（$p = 2$）。每个 Token 为宽度 $H = 4096$ 的 BF16 向量（每条向量 $8\text{ KiB}$）。现有 4 个 Token（Rank 0 有 A, B；Rank 1 有 C, D），路由如下：
* A $\to$ (E0 × 0.75, E2 × 0.25)；B $\to$ (E2 × 0.50, E3 × 0.50)
* C $\to$ (E1 × 0.25, E3 × 0.75)；D $\to$ (E0 × 0.50, E1 × 0.50)
1. 统计 Dispatch 阶段从 Rank 0 发往 Rank 1、以及从 Rank 1 发往 Rank 0 的具体 Token–Expert 对，并计算前向 Dispatch + Combine 合计跨卡发送的总字节数（KiB）。
2. 计算本次路由的远端比例 $f$，并代入判据 $fk < p - 1$ 判断在本例（$p=2, k=2$）下，EP 还是 TP 发送字节更少？
3. 若集群扩展到 $p = 8$ 张卡（每卡放不同专家），保持 Top-2 路由且路由均匀随机（$f = \frac{p-1}{p}$），此时 EP 相比 TP 节省了多少比例的通信量？

**【参考解析】**
1. **Dispatch 统计与总字节数**：
   * Rank 0 $\to$ Rank 1（发给 E2/E3）：`A→E2`, `B→E2`, `B→E3`，共 **3 条**远端分配。
   * Rank 1 $\to$ Rank 0（发给 E0/E1）：`C→E1`, `D→E0`, `D→E1`，共 **3 条**远端分配。
   * Dispatch 总远端条目 = $3 + 3 = 6$ 条（$6 \times 8\text{ KiB} = 48\text{ KiB}$）；Combine 发回同样 6 条（$48\text{ KiB}$）；前向合计 **$96\text{ KiB}$**。
2. **EP vs. TP 比较（$p=2, k=2$）**：
   * 总分配次数 $= 4\text{ tokens} \times 2 = 8$ 次，远端 6 次 $\implies f = 6/8 = 0.75$。
   * 检查判据：$f k = 0.75 \times 2 = 1.5$，而 $p - 1 = 2 - 1 = 1$。
   * 因为 $1.5 > 1$（即 $V_{\text{EP}} = 96\text{ KiB} > V_{\text{TP}} = 2(2-1)\times 4 \times 8\text{ KiB} = 64\text{ KiB}$），在仅 2 卡、Top-2 且远端率高达 75% 时，**TP 反而比 EP 发得更少**！
3. **扩展到 $p = 8$ 卡**：
   * 均匀随机路由时 $f = \frac{7}{8}$，$f k = \frac{7}{8}\times 2 = 1.75$，而 $p - 1 = 7$。
   * 通信量比值：$\frac{V_{\text{EP}}}{V_{\text{TP}}} = \frac{fk}{p-1} = \frac{1.75}{7} = 0.25$，即 **EP 比 TP 整整节省了 $75\%$ 的通信量**！
