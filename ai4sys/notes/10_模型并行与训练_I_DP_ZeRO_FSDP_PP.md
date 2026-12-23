# Lecture 10：模型并行与训练 I——DP、ZeRO、FSDP 与流水线并行（Parallelization and Training I）

> **本讲核心主线**：单卡装不下大模型、算不完大数据集怎么办？本讲系统拆解三大分布式训练支柱：
> 1. **数据并行（DP / DDP）**：数学等价性、梯度分桶重叠、梯度累积（`no_sync`）；
> 2. **零冗余优化器（ZeRO-1 / 2 / 3）与 PyTorch FSDP1 / FSDP2**：精准拆解 **16 字节/参数** 的模型状态账本、各阶段显存与通信量公式、峰值内存账本（含 Prefetch 权衡）、混合精度与混合分片（Hybrid Sharding）；
> 3. **流水线并行（PP）**：**GPipe $\to$ 1F1B $\to$ Interleaved 1F1B $\to$ Zero-Bubble（ZB1P / ZB2P / ZBV）** 的气泡公式、激活显存峰值与数学原理。

---

## 0. 本讲英文缩写全解

| 缩写 | 英文全称 | 中文含义 | 一句话作用 |
| :--- | :--- | :--- | :--- |
| **DP / DDP** | Data Parallelism / Distributed Data Parallel | 数据并行 / 分布式数据并行 | 每卡复制完整模型、切分数据 Batch，反向后同步梯度 |
| **PS** | Parameter Server | 参数服务器 | 中心化保存参数的旧架构，易产生中心网络带宽瓶颈 |
| **ZeRO** | Zero Redundancy Optimizer | 零冗余优化器（DeepSpeed） | 通过分片优化器状态（Stage 1）、梯度（Stage 2）、参数（Stage 3）消除 DP 的冗余显存 |
| **FSDP1 / FSDP2** | Fully Sharded Data Parallel v1 / v2 | PyTorch 全分片数据并行 | ZeRO-3 思想的 PyTorch 官方实现；FSDP1 用扁平组包装器，FSDP2 用逐参数 `DTensor` 钩子 |
| **DTensor** | Distributed Tensor | 分布式张量 | PyTorch FSDP2 的核心抽象，记录张量的全局形状与分片规则（如 `Shard(0)`） |
| **DCP** | Distributed Checkpoint | 分布式检查点 | 各卡直接并行保存/加载各自的分布式参数与优化器分片，避免单卡汇总 OOM |
| **PP** | Pipeline Parallelism | 流水线并行 | 按层（Layer）切分模型到多个 Stage，通过 Microbatch 流水线执行 |
| **1F1B** | One Forward One Backward | 一前向一反向调度 | 流水线稳态下交替执行一个前向和一个反向，把峰值激活显存从 $O(m)$ 压到 $O(p)$ |
| **ZB1P / ZB2P / ZBV** | Zero-Bubble 1P / 2P / V-schedule | 零气泡流水线调度 | 把反向拆成**输入梯度 $B$** 和**权重梯度 $W$**，延迟执行 $W$ 来填满气泡 |

---

## 1. 数据并行（DP / DDP）与梯度累积

### 1.1 数学等价性与加权平均陷阱
设 $k$ 个 Rank，每 Rank 处理 $b$ 个样本，每个 Rank 上计算局部平均损失梯度 $g_r = \frac{1}{b}\sum_{j=1}^b \nabla \ell_{r,j}(w)$：
* **等 Batch 大小**：全局梯度直接算术平均：$g = \frac{1}{k}\sum_{r=0}^{k-1} g_r$，再更新 $w^+ = w - \eta g$。
* **⚠️ 不等 Batch 大小陷阱（Slide 9）**：若 Rank 0 有 $n_0 = 2$ 个样本（均值梯度 2），Rank 1 有 $n_1 = 6$ 个样本（均值梯度 6），**不能直接 $(2+6)/2 = 4$**！必须按样本数加权：
  $$g = \frac{n_0 g_0 + n_1 g_1}{n_0 + n_1} = \frac{2\times 2 + 6\times 6}{2 + 6} = 5$$

### 1.2 DDP 工程两大加速技巧
1. **梯度分桶（Gradient Bucketing）与通信计算重叠**：反向传播从最后一层 $L_4 \to L_3 \to L_2 \to L_1$ 依次算出梯度；DDP 不等全部算完，而是每填满一个 Bucket（如 $G_4$ 就绪）就立刻异步发起 `All-Reduce`，与前一层 $L_3$ 的反向计算**重叠执行**！
2. **梯度累积（Gradient Accumulation）**：显存装不下大 Batch 时，每卡连续跑 $m$ 个微批次（Microbatch，每个 $b$ 样本），全局有效 Batch 大小为：
   $$B_{\text{global}} = d \times m \times b$$
   （$d$ 为 DP 副本数/Rank 数）。
   * **代码关键点**：前 $m - 1$ 个微批次用 `with ddp.no_sync():` 关闭跨卡通信，**仅在最后一个微批次**放开同步；且每个微批次的 `loss` 必须先除以 $m$（`loss / m`），使累积后的本地梯度恰好等于这 $m$ 个微批次的均值！

---

## 2. ZeRO（Stage 1 / 2 / 3）显存账本与通信量公式（绝对必考！）

### 2.1 为什么 DDP 显存爆炸？——“16 字节/参数”混合精度 Adam 账本
设模型总参数量为 $M$（例如 Qwen3-32B 有 $M = 32.8\text{B}$；注意 **MoE 模型必须按总参数量计**，如 Qwen3-235B-A22B 按 235B 算，而非 22B 激活参数！）。

在标准 BF16 混合精度 + AdamW 训练中，**单份完整模型状态（Model States，不含激活值）** 占用的字节数为：
1. **BF16 参数（Parameters）**：$2M$ 字节
2. **BF16 梯度（Gradients）**：$2M$ 字节
3. **FP32 主权重副本（Master Weights）**：$4M$ 字节（防止 BF16 小步长更新下溢丢精度）
4. **FP32 一阶动量（First Moment, $m_t$）**：$4M$ 字节
5. **FP32 二阶动量（Second Moment, $v_t$）**：$4M$ 字节

$$\text{Total Model States} = \underbrace{2M}_{\text{BF16 Params}} + \underbrace{2M}_{\text{BF16 Grads}} + \underbrace{4M + 4M + 4M}_{\text{12M FP32 Optimizer States}} = 16M\text{ bytes}$$
* 例如 Qwen3-32B（$M = 32.8\text{B}$）：仅模型状态就需要 $16 \times 32.8 = 524.8\text{ GB}$，单张 H200（141 GB）连模型状态都装不下！

### 2.2 ZeRO-1 / 2 / 3 分片策略、显存公式与通信量公式（必背！）

设分片度（数据并行 Rank 数）为 $k$，记 Ring 因子 $q = \frac{k - 1}{k}$，完整参数字节数 $P = 2M$，完整梯度字节数 $G = 2M$（混合精度下 $P = G$）：

| 策略 | 分片对象 | 每卡持久化模型状态显存（Bytes） | 每步核心集合通信流程 | 每卡发送字节数（Bytes） | 相对 DDP 通信倍数（$P=G$） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DDP** | 无（全复制） | $16M$ | 梯度 `All-Reduce` | $2 q G$ | **$1.0\times$** |
| **ZeRO-1** | 仅分片 **优化器状态** ($12M$) | $4M + \dfrac{12M}{k}$ | 梯度 `Reduce-Scatter` + 更新后参数 `All-Gather` | $q G + q P$ *(注：Slide 65 记为 $qG + P$ 简写或 $q(G+P)$)* | **$1.0\times$**（不增加通信！） |
| **ZeRO-2** | 分片 **梯度 + 优化器状态** ($14M$) | $2M + \dfrac{14M}{k}$ | 逐层算完梯度立刻 `Reduce-Scatter` 并释放非己梯度 + 更新后参数 `All-Gather` | $q G + q P$ | **$1.0\times$**（不增加通信！） |
| **ZeRO-3** | 分片 **参数 + 梯度 + 优化器状态** ($16M$) | $\dfrac{16M}{k}$ | 前向逐层 `All-Gather` 参数（用完即释放）+ 反向逐层**再次 `All-Gather`** 参数 + 梯度 `Reduce-Scatter` | $q G + 2 q P$ *(Slide 65: $qG + 2P$)* | **$1.5\times$**（多一次前向/反向重聚参数！） |

* **符号说明**：
  * $M$：模型总参数个数；
  * $k$：数据并行/分片 Rank 数；
  * $q = \frac{k-1}{k}$：Ring Reduce-Scatter / All-Gather 单卡发送占比系数；
  * $P, G$：完整模型参数字节数、完整梯度字节数。
* **核心洞察**：
  * **ZeRO-1 和 ZeRO-2 几乎是“免费午餐”**——把 DDP 的 `All-Reduce` 拆成 `Reduce-Scatter`（归约梯度到 Owner）+ `All-Gather`（Owner 更新完参数后广播），总通信量与 DDP **完全持平**，但显存从 $16M$ 直降至 $2M + 14M/k$！
  * **ZeRO-3** 释放了前向后的完整参数，因此反向必须再 `All-Gather` 一遍参数，通信量变为 DDP 的 **$1.5\times$**，换取持久化显存线性缩减为 $16M/k$！

---

## 3. PyTorch FSDP1 vs. FSDP2 与峰值显存账本

### 3.1 FSDP1 与 FSDP2 核心对比

| 维度 | FSDP1 | FSDP2 |
| :--- | :--- | :--- |
| **集成方式** | `FSDP(module)` 包装器（Wrapper） | `fully_shard(module)` 原地注册 Hook（自底向上：先子块再根模型） |
| **参数存储布局** | 把组内所有参数**拍平拼接成 1D FlatParameter** 再切分 | **逐参数按第 0 维（`Shard(0)`）切分为 `DTensor`**，同组参数仍打包进一次分组 `All-Gather` |
| **是否释放完整参数** | `ShardingStrategy.FULL_SHARD` | `reshard_after_forward=True`（False 则等价 ZeRO-2 保留参数少一次 Gather） |
| **跳过梯度同步** | `with model.no_sync():` | `model.set_requires_gradient_sync(False)`（⚠️ 注意：跳过同步时必须保留**完整未分片的累积梯度**，临时梯度显存涨 $k$ 倍！） |
| **混合精度控制** | `MixedPrecision` | `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`：持久化存 FP32 分片，计算用 BF16，规约用 FP32 |

### 3.2 FSDP 峰值显存账本与 Prefetch 权衡（Slide 80–84 必考！）
**切记：持久化状态 $16M/k$ 只是峰值显存的一部分！** 实际运行时每卡峰值显存为：
$$\text{Peak Mem} = \underbrace{\text{Persistent State Shards}}_{\frac{16M}{k}} + \underbrace{\text{Materialized Full Params}}_{\text{1 块（无预取）或 2 块（开启 Prefetch）}} + \underbrace{\text{Saved Activations}}_{\text{随层数累积，反向首块达到最高！}} + \underbrace{\text{Full Gradient Buffer}}_{\text{当前反向块的完整梯度}} + \text{Workspace}$$
* **峰值出现的时刻**：**反向传播刚开始处理最后一个 Block（Block D）的瞬间**！因为此时所有前向层（A, B, C, D）的激活值都还没释放，同时还要装当前块的完整参数 $P$ 和完整梯度 $G$！
* **Prefetch（预取）权衡**：在反向计算 Block D 时提前异步 `All-Gather` Block C 的参数，可把通信藏在计算后面（如串行 $3+4+3=10\text{ ms} \to$ 预取后 $7\text{ ms}$，仅暴露 $1\text{ ms}$ 通信），但代价是**峰值显存多占 1 个 Block 的完整参数缓冲区**（Slide 84：无预取 25 GB $\to$ 预取 27 GB）！
* **Hybrid Sharding（2D Mesh 混合分片）**：例如 2 机 8 卡，**机内（行，NVLink）做 FSDP 全分片**（`All-Gather` + `Reduce-Scatter`），**机间（列，慢速网络）做 DDP 复制**（只对匹配梯度分片做 `All-Reduce`），大幅减少跨机高频参数拉取！
* **Meta Device 大模型初始化流程**：`meta model`（只建形状不占显存）$\to$ `fully_shard`（建分片布局）$\to$ `to_empty(device="cuda")`（只分配本地 $1/k$ 显存）$\to$ 初始化/加载权重。

---

## 4. 流水线并行（Pipeline Parallelism）：气泡公式与演进（必考！）

将模型按层均匀切分到 $p$ 个流水线阶段（Stage $0, 1, \dots, p-1$），一个训练步切分为 $m$ 个微批次（Microbatch）。设每个 Stage 处理 1 个微批次的前向耗时为 $t_F$、反向耗时为 $t_B$（忽略 Stage 间点对点通信与优化器时间）。

### 4.1 GPipe 与 1F1B 的气泡公式推导（核心！）
* **有效计算时间（单 Stage）**：每个 Stage 必须跑完 $m$ 次前向和 $m$ 次反向：
  $$T_{\text{compute}} = m (t_F + t_B)$$
* **气泡时间（Bubble Time）**：
  * 前向填充（Warm-up）：第 1 个微批次从 Stage 0 传到 Stage $p-1$，Stage $p-1$ 必须先干等 $p - 1$ 个 $t_F$；
  * 反向排空（Cooldown）：最后一个微批次反向传回 Stage 0，Stage $p-1$ 结束后还要等 $p - 1$ 个 $t_B$ 才能全局同步更新权重。
  * 因此每个 Stage 在一步内的总气泡时间为：
    $$T_{\text{bubble}} = (p - 1)(t_F + t_B)$$
* **单步总时间**：
  $$T_{\text{step}} = T_{\text{compute}} + T_{\text{bubble}} = (m + p - 1)(t_F + t_B)$$
* **⚠️ 区分两个极易混淆的指标（Slide 99 专门强调！）**：
  1. **气泡额外开销比（Bubble Overhead）**：气泡时间 / 有效计算时间：
     $$\text{Bubble Overhead} = \frac{T_{\text{bubble}}}{T_{\text{compute}}} = \frac{p - 1}{m}$$
  2. **空闲率（Idle Fraction / Bubble Ratio）**：气泡时间 / 总步时间：
     $$\text{Idle Fraction} = \frac{T_{\text{bubble}}}{T_{\text{step}}} = \frac{p - 1}{m + p - 1}$$
* **符号说明**：$p$ 为流水线阶段数（卡数）；$m$ 为微批次个数；$t_F, t_B$ 为单微批次在单 Stage 上的前向、反向时间。

### 4.2 GPipe $\to$ 1F1B $\to$ Interleaved 1F1B $\to$ Zero-Bubble 全对比

| 调度策略 | 核心思想 | Bubble Overhead | 峰值保存激活份数（最差 Stage 0） | 优缺点权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **GPipe** | 先把全部 $m$ 个微批次前向跑完，再统一跑全部 $m$ 个反向 | $\dfrac{p - 1}{m}$ | **$m$ 份**（全 Stage 都是 $m$ 份！） | 实现简单，但增大 $m$ 降气泡会导致激活显存爆炸 |
| **1F1B（同步）** | Warm-up 后进入稳态：每做 1 个 Backward 立刻释放 1 份激活，再做 1 个 Forward | $\dfrac{p - 1}{m}$（**与 GPipe 气泡完全相同！**） | **$p$ 份**（Stage $s$ 最多存 $p - s$ 份，与 $m$ 无关！） | **不减气泡，但把峰值激活显存从 $O(m)$ 压到 $O(p)$**，允许用更大的 $m$ 降气泡 |
| **Interleaved 1F1B** | 每张卡分配 $v$ 个不连续的虚拟小块（Chunk，如 Device 0 管 Chunk 0 和 4），缩短每块单步时间至 $1/v$ | $\dfrac{p - 1}{m v}$ | 略高于 1F1B（约 $p(1 + \frac{v-1}{v})$ 级） | 气泡除以 $v$，但 **Stage 间通信量乘以 $v$** |
| **Zero-Bubble (ZB1P / ZB2P / ZBV)** | 将反向拆为 **输入梯度 $B$**（决定上游 Stage 能否立刻开始）和 **权重梯度 $W$**（不阻塞上游，可延迟执行用来填气泡！） | 趋近 **$0$**（理想条件下） | ZB1P 与 1F1B 相当；ZB2P 约 $2\times$ 1F1B | 需满足：拆分 $B/W$、保留激活直到延迟的 $W$ 完成、考虑真实 $F/B/W$ 耗时不等及优化器同步 |

> 💡 **直觉比喻**：
> * **GPipe** 像洗碗流水线：先一口气洗完 8 个盘子全堆在桌上，再统一擦干，桌面堆满 8 个盘子（$m$ 份激活）。
> * **1F1B** 则是桌子上刚凑够 4 个盘子（$p$ 份）就开始“擦干 1 个放柜子 + 洗 1 个新盘子”交替进行，桌面永远不超过 4 个盘子！
> * **Zero-Bubble** 发现“擦盘子（Backward）”其实分两步：把盘子递给下一个人（$B$，紧急！）和顺手记一下洗碗工时账本（$W$，不急！），于是先把盘子递出去消除上游干等，等空闲气泡来了再补记账本 $W$！

---

## 5. 考试大题精编与完整解析

### 大题 10.1（ZeRO 显存与通信量核算 + FSDP 峰值显存与 Prefetch）
1. **ZeRO 选型（Slide 95 改编）**：训练 Qwen3-32B（$M = 32.8\text{B}$ 参数），采用 BF16 参数/梯度 + FP32 主权重与 Adam 一二阶动量，部署在 $k = 8$ 张 NVIDIA H200（每卡 141 GB，其中持久化模型状态预算上限为 120 GB/卡，十进制 GB）。
   * 分别计算 DDP、ZeRO-1、ZeRO-2、ZeRO-3 的每卡持久化模型状态显存（GB），指出哪些阶段满足 120 GB 预算？
   * 除了持久化模型状态，H200 的 141 GB 显存中还必须装下哪些内容？
   * 若将 $k = 8$ 上的单步全模型参数量记为 $P = 65.6\text{ GB}$（$G = P$），分别计算 DDP 与 ZeRO-3 每卡单步的总发送字节数（GB）。
2. **FSDP 峰值内存账本**：某模型有 4 个相同 Block（A, B, C, D），每 Block 1B 参数，在 4 张卡上跑 FSDP（`reshard_after_forward=True`）。已知每卡持久化状态 16 GB，单个 Block 完整参数 2 GB，每 Block 保存的激活 1 GB，单 Block 完整梯度缓冲 2 GB，固定 Workspace 1 GB。
   * 不开启 Prefetch 时，峰值显存出现在哪一阶段？大小为多少 GB？
   * 若开启 Backward Prefetch（在反向算某 Block 时预取下一个待算 Block 的完整参数），峰值显存变为多少 GB？

**【参考解析】**
1. **ZeRO 计算**（$M = 32.8\text{B}, k = 8$）：
   * **DDP**：$16M = 16 \times 32.8 = 524.8\text{ GB}$（超限）。
   * **ZeRO-1**：$4M + \frac{12M}{8} = 5.5M = 5.5 \times 32.8 = 180.4\text{ GB}$（超限）。
   * **ZeRO-2**：$2M + \frac{14M}{8} = 3.75M = 3.75 \times 32.8 = 123.0\text{ GB}$（略超 120 GB 预算！）。
   * **ZeRO-3**：$\frac{16M}{8} = 2M = 2 \times 32.8 = 65.6\text{ GB}$（**唯一满足 120 GB 预算！**）。
   * **141 GB 中其余必需项**：前向保存的激活值（Activations）、FSDP 当前物化的完整参数缓冲区（含预取缓冲）、临时完整梯度与通信缓冲区、框架/cuBLAS Workspace 与显存碎片。
   * **单卡发送字节数**（$q = \frac{8-1}{8} = 0.875, P = G = 65.6\text{ GB}$）：
     * DDP：$2 q G = 2 \times 0.875 \times 65.6 = 114.8\text{ GB}$。
     * ZeRO-3：$q G + 2 q P = 3 \times 0.875 \times 65.6 = 172.2\text{ GB}$（精确为 DDP 的 $1.5\times$）。
2. **FSDP 峰值显存**：
   * **无 Prefetch**：峰值出现在 **Backward Block D**（最后一个 Block 刚开始反向时，4 块激活全在内存里，同时存在当前块完整参数和完整梯度）：
     $$\text{Peak}_{\text{no-prefetch}} = 16 + 2 + 4\times 1 + 2 + 1 = 25\text{ GB}$$
   * **开启 Prefetch**：Backward D 的同时额外常驻 Block C 的完整参数（$+2\text{ GB}$）：
     $$\text{Peak}_{\text{prefetch}} = 25 + 2 = 27\text{ GB}$$

---

### 大题 10.2（流水线并行气泡、Batch Size 与调度对比，Slide 114 原题扩展）
某分布式训练系统配置为：流水线阶段数 $p = 4$，每个训练步微批次数 $m = 8$，每个微批次含 $b = 4$ 个样本，数据并行副本数 $d = 2$。每个 Stage 处理单个微批次的前向耗时 $t_F = 2\text{ ms}$，反向耗时 $t_B = 4\text{ ms}$（忽略通信与优化器时间）。
1. 计算 GPipe 调度下的单步总耗时 $T_{\text{step}}$、气泡额外开销比（Bubble Overhead）与空闲率（Idle Fraction）。
2. 计算全局有效 Batch Size $B_{\text{global}}$，以及整个集群共使用了多少张 GPU？
3. 若将 GPipe 改为同步 1F1B 调度，总耗时、空闲率以及 Stage 0 的峰值保存激活份数分别如何变化？
4. 若进一步采用 Interleaved 1F1B（每张卡切分为 $v = 2$ 个虚拟 Chunk），理想 Bubble Overhead 降为多少？为此付出的主要代价是什么？

**【参考解析】**
1. **GPipe 耗时与气泡**：
   * $T_{\text{step}} = (m + p - 1)(t_F + t_B) = (8 + 4 - 1) \times (2 + 4) = 11 \times 6 = 66\text{ ms}$。
   * 有效计算时间：$T_{\text{compute}} = 8 \times 6 = 48\text{ ms}$；气泡时间：$T_{\text{bubble}} = 3 \times 6 = 18\text{ ms}$。
   * Bubble Overhead $= \frac{p-1}{m} = \frac{3}{8} = 37.5\%$。
   * Idle Fraction $= \frac{p-1}{m+p-1} = \frac{3}{11} \approx 27.27\%$。
2. **Global Batch 与总卡数**：
   * $B_{\text{global}} = d \times m \times b = 2 \times 8 \times 4 = 64$ 个样本。
   * 总 GPU 数 $= d \times p = 2 \times 4 = 8$ 张 GPU（2 个 DP 副本，每个副本占 4 张 PP 卡；同 Stage 的两张卡组成 DP 组做梯度同步）。
3. **改为同步 1F1B 后的变化**：
   * 总耗时仍为 **$66\text{ ms}$**，空闲率仍为 **$27.27\%$**（**不变！**）；
   * **核心变化在显存**：Stage 0 的峰值保存激活份数从 GPipe 的 $m = 8$ 份骤降为 $p = 4$ 份（减少 50%，一般 Stage $s$ 最多保存 $p - s$ 份）。
4. **Interleaved 1F1B（$v = 2$）**：
   * 理想 Bubble Overhead $= \frac{p-1}{m v} = \frac{3}{8 \times 2} = \frac{3}{16} = 18.75\%$（减半！）。
   * **主要代价**：每个微批次要绕行所有设备 $v = 2$ 遍，**Stage 间点对点激活通信量翻倍（$\times v$）**，且峰值激活显存比普通 1F1B 略有上升。
