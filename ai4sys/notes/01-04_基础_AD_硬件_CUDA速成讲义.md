# Lecture 01–04 速成讲义：MLSys 基础、自动微分、硬件加速与 CUDA 编程

> **本讲义覆盖范围**：课程 **Lecture 01 至 Lecture 04**（对应原版课件 `01-introduction-to-mlsys.pdf` ~ `04-cuda-programming.pdf`），与 `notes/05–13` 衔接构成全课程完整闭卷复习体系。内容按**概念脉络 → 核心公式与推导 → 必考手算例题**编排，直击闭卷计算题与原理简答题。

---

## 0. 核心英文缩写全解

| 缩写 | 英文全称 | 中文含义 | 一句话定位 |
| :--- | :--- | :--- | :--- |
| **DAG** | Directed Acyclic Graph | 有向无环图 | 计算图的数学抽象：节点为输入/算子，有向边表示数据依赖 |
| **AD / AutoDiff** | Automatic Differentiation | 自动微分 | 在计算图上沿前向或反向拓扑序自动应用链式法则求精确导数 |
| **JVP / VJP** | Jacobian–Vector / Vector–Jacobian Product | 雅可比-向量积 / 向量-雅可比积 | 前向模式 AD 计算 $Jv$；反向模式 AD 计算 $v^\top J$（或 $J^\top v$） |
| **SISD / SIMD** | Single Instruction Single / Multiple Data | 单指令单数据 / 单指令多数据 | SIMD 用一条向量指令同时对多个连续数据做相同运算（如 CPU AVX-512） |
| **SIMT / MIMD** | Single Instruction Multiple Threads / Multiple Inst. Multiple Data | 单指令多线程 / 多指令多数据 | GPU 采用 SIMT：32 线程组成 Warp 共享取指译码，各线程保留私有寄存器状态 |
| **SM** | Streaming Multiprocessor | 流多处理器 | GPU 的核心计算簇，内含 Warp 调度器、CUDA/Tensor Cores、寄存器堆与 Shared Mem/L1 |
| **Warp** | Warp (32 Threads) | 线程束 | CUDA 硬件调度的基本单位，由块内 32 个连续线性线程 ID 组成 |
| **HBM / DRAM** | High Bandwidth Memory / Dynamic RAM | 高带宽显存 / 全局动态内存 | 容量大、延迟高、带宽相对片上存储受限的主存/显存层级 |
| **SRAM / SMEM** | Static RAM / Shared Memory | 片上静态内存 / 共享内存 | 位于 SM 片上的高速可编程缓存，供同一 Thread Block 内线程协作复用 |
| **TMA** | Tensor Memory Accelerator | 张量内存加速器 | Hopper（H100）等架构中负责 Global ↔ Shared 异步张量拷贝的硬件引擎 |
| **FMA** | Fused Multiply-Add | 融合乘加 | 单条指令完成 $a \times b + c$，计为 **2 FLOPs** |
| **Occupancy** | SM Occupancy | SM 占用率 | 某 SM 上实际驻留 Warp 数与硬件上限之比，受寄存器、Shared Mem 与块数上限共同制约 |

---

## 1. Lecture 01：MLSys 全景与深度学习系统四层抽象

### 1.1 训练与推理的核心区别
* **训练（Training）**：改变模型参数 $\theta$。单步闭环为：
  1. **前向（Forward）**：给定输入 $x$ 计算预测 $\hat{y}=f_\theta(x)$ 与标量损失 $L(\hat{y}, y)$，并保留反向所需中间值；
  2. **反向（Backward）**：计算梯度 $\nabla_\theta L$；
  3. **更新（Optimizer Step）**：如 SGD $\theta \leftarrow \theta - \eta \nabla_\theta L$。
* **推理（Inference）**：冻结参数 $\theta$，仅执行前向预测。在自回归 LLM 中拆分为计算密集的 **Prefill**（并行处理完整 Prompt，写入 KV Cache）与访存密集的 **Decode**（逐步生成新 Token，读取全部历史 KV 并追加）。

### 1.2 张量、计算图与主流模型架构的系统特征
* **Tensor**：深度学习的统一数据抽象，三要素为 **`shape + dtype + device`**；**Operator** 是作用于张量的计算。
* **计算图（Computational Graph）**：节点表示输入或算子，边传递张量值并编码数据依赖。
* **四大架构的系统并行特征**：
  * **CNN**：空间滑动点积卷积，局部空间复用极强；
  * **RNN**：隐状态在时间步间传递，形成 **$O(T)$ 串行依赖链**，限制单序列内部的时间维并行（批内样本间与单步矩阵乘仍可并行）；
  * **Transformer**：Self-Attention 在训练和 Prefill 阶段可跨全部已知位置并行计算，因果掩码保证位置 $t$ 仅见前缀 $1,\dots,t$；
  * **MoE（Mixture-of-Experts）**：路由器为每个 Token 仅激活 Top-$K$ 专家，将**总参数量**与**单 Token 激活计算量**解耦。

### 1.3 ML Systems 四层技术栈与 `torch.compile`
从上到下四层抽象：**① 自动微分（AD）→ ② 图优化（Graph Optimization）→ ③ 并行与分布式（Parallelism）→ ④ 硬件加速（Hardware Acceleration）**，辅以跨层优化（训练图捕获融合、计算通信重叠、Mega-Kernel）。
* **`torch.compile` 流水线**：
  1. **TorchDynamo**：捕获 Python/PyTorch 代码生成 **FX Graph + Guards**（检查 shape/dtype/device 等复用条件；条件失效触发重编译；遇到数据依赖 Python 控制流时发生 **Graph Break** 切分图）；
  2. **AOTAutograd**：提前构建前向图与反向图；
  3. **TorchInductor**：算子融合与底层代码生成（如 Triton/C++）。
* **算子融合收益**：将 `Add` 与 `ReLU` 融合为单核 `max(x+b, 0)`，省去中间张量 $u$ 在全局内存的“写回 + 读回”两次访存。
* **编译摊销盈亏点**：设编译耗时 $T_{\text{compile}}$，单次运行耗时从 $t_{\text{eager}}$ 降至 $t_{\text{compiled}}$，回本调用次数为：
  $$R^* = \frac{T_{\text{compile}}}{t_{\text{eager}} - t_{\text{compiled}}}$$

---

## 2. Lecture 02：自动微分（Automatic Differentiation）

### 2.1 三种求导方法对比

| 方法 | 核心公式 / 原理 | 优点 | 缺点与适用场景 |
| :--- | :--- | :--- | :--- |
| **数值微分** | 中心差分：$\dfrac{\partial f(\theta)}{\partial \theta_i} = \dfrac{f(\theta+\epsilon e_i)-f(\theta-\epsilon e_i)}{2\epsilon} + O(\epsilon^2)$ | 实现极简，黑盒可用 | 存在截断/舍入误差；$n$ 维输入需 $O(n)$ 次前向；**常用于数值梯度校验（`gradcheck`）** |
| **符号微分** | 对闭合公式应用和/积/链式法则展开 | 精确解析式 | 表达式膨胀，存在大量重复计算（如 $n$ 项独立连乘求全偏导需 $n(n-2)$ 次乘法） |
| **自动微分（AD）** | 在计算图上复用中间节点数值，按拓扑序传播局部导数 | 机器精度精确，复用公共子表达式 | 需管理计算图或中间激活存储 |

> **方向导数梯度校验公式（Slide 5）**：任取单位方向 $\delta$，在容差内比对 $\delta^\top \nabla_\theta f(\theta) \approx \dfrac{f(\theta+\epsilon\delta)-f(\theta-\epsilon\delta)}{2\epsilon}$。

### 2.2 前向模式（Forward Mode）vs. 反向模式（Reverse Mode）
设函数 $f:\mathbb{R}^n \to \mathbb{R}^k$，单次前向计算代价为 $C_f$：
* **前向模式（Forward Mode）**：定义切线值 $\dot{v}_i = \dfrac{\partial v_i}{\partial x_j}$，按**前向拓扑序**一次遍历得到某输入 $x_j$ 对所有 $k$ 个输出的导数（雅可比矩阵的一列）。求完整雅可比需 **$O(n C_f)$**。
* **反向模式（Reverse Mode）**：定义伴随值（Adjoint）$\bar{v}_i = \dfrac{\partial y}{\partial v_i}$，先执行一次前向记录必要中间值，再按**反向拓扑序**一次遍历得到某输出 $y$ 对所有 $n$ 个输入的导数（雅可比矩阵的一行）。求完整雅可比需 **$O(k C_f)$**。
* **深度学习必选反向模式的原因**：训练损失为标量（$k=1$），参数量 $n$ 巨大（百万至千亿级），反向模式仅需 **1 次前向 + 1 次反向遍历**即可算出损失对全部参数的梯度。

### 2.3 反向传播核心法则与算法
1. **为什么反向需要保存部分前向数值？** 许多算子的局部导数显式依赖前向输入或输出（例如 $z = u \times v$ 的局部导数 $\frac{\partial z}{\partial u}=v, \frac{\partial z}{\partial v}=u$；$\ln u$ 的局部导数为 $1/u$）。
2. **分支汇聚法则（Branching）**：若节点 $v_i$ 被多个下游节点 $j \in \text{out}(i)$ 使用，定义边 $(i \to j)$ 的**部分伴随值（Partial Adjoint）**：
   $$\bar{v}_{i \to j} = \bar{v}_j \cdot \frac{\partial v_j}{\partial v_i}, \qquad \bar{v}_i = \sum_{j \in \text{out}(i)} \bar{v}_{i \to j}$$
   **口诀**：沿每条路径相乘，在共享输入节点处相加。
3. **两种实现策略对比**：
   * **原地数值计算（Compute in-place）**：直接在正向图上按逆序算出数值伴随量；
   * **扩展计算图（Extend Computational Graph）**：把梯度运算本身建为图节点加入计算图。优势在于**统一执行运行时**、可对前反向联合图做**编译优化**、天然支持**高阶导数**（PyTorch 中设置 `create_graph=True`）。

### 2.4 PyTorch Dynamic Autograd 必背机制
* **动态构图**：前向执行时动态记录已走过的分支（Python `if` 条件本身不参与求导）；`leaf` 节点（如输入参数 `x`）`grad_fn=None`，反向后梯度写入 `x.grad`；非叶中间节点默认释放 `.grad`，需调用 `u.retain_grad()` 才保留。
* **向量输出与 VJP**：对向量输出 $y$ 调用 `torch.autograd.grad(y, x, grad_outputs=v)`，返回 $J^\top v$（标量损失默认 `v=1`）。
* **梯度累加**：多次 `backward()` 默认累加到 `.grad`，每轮训练需先 `optimizer.zero_grad(set_to_none=True)`。
* **图生命周期**：默认 `backward()` 后立即释放保存的中间张量；需二次反传时加 `retain_graph=True`；需对梯度再求导（二阶导）时加 `create_graph=True`。原地修改（in-place edit）被保存的张量会破坏反向计算。
* **四大控制开关辨析**：
  * `p.requires_grad_(False)`：冻结单个叶参数；
  * `with torch.no_grad():`：关闭作用域内的计算图记录（推理或参数更新）；
  * `z = y.detach()`：切断 `z` 与上游历史图的连接（共享底层存储）；
  * `model.eval()`：仅切换 Dropout/BatchNorm 等模块行为，**与梯度追踪相互独立**。

### 2.5 必考手算例题精解

#### 例题 1：经典双变量计算图 $f(x_1, x_2) = \ln x_1 + x_1 x_2 - \sin x_2$ 在 $(x_1, x_2) = (2, 5)$
* **前向拓扑序**：$v_1=2,\; v_2=5,\; v_3=\ln 2\approx 0.693,\; v_4=v_1 v_2=10,\; v_5=\sin 5\approx -0.959,\; v_6=v_3+v_4\approx 10.693,\; v_7=v_6-v_5\approx 11.652$。
* **反向拓扑序**（种子 $\bar{v}_7 = 1$）：
  $$\bar{v}_6 = 1,\quad \bar{v}_5 = -1,\quad \bar{v}_4 = 1,\quad \bar{v}_3 = 1$$
  $$\bar{v}_2 = \bar{v}_5 \cos v_2 + \bar{v}_4 v_1 = (-1)\cos(5) + 1 \times 2 \approx -0.284 + 2 = 1.716$$
  $$\bar{v}_1 = \bar{v}_4 v_2 + \bar{v}_3 \cdot \frac{1}{v_1} = 1 \times 5 + 1 \times \frac{1}{2} = 5.5$$

#### 例题 2：残差分支 $a = wx,\; b = a + x,\; L = b^2$（$w=3, x=2$）
* 前向：$a=6,\; b=8,\; L=64$。
* 反向：$\bar{b} = 2b = 16$；$x$ 经由 $a$ 的分支贡献 $16 \times w = 48$，经由直连分支贡献 $16 \times 1 = 16$，故 $\frac{\partial L}{\partial x} = 48 + 16 = 64$；$\frac{\partial L}{\partial w} = 16 \times x = 32$。

#### 例题 3：单查询 Attention 完整前向与反向（Slides 41–44 必会！）
给定 $Q=\begin{bmatrix}1 & 1\end{bmatrix},\; K=\begin{bmatrix}1 & -1\\ -1 & 1\end{bmatrix},\; V=\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix},\; T=\begin{bmatrix}0 & 1\end{bmatrix}$，$S=\frac{QK^\top}{\sqrt{2}},\; P=\text{softmax}(S),\; O=PV,\; L=\frac{1}{2}\|O-T\|^2$：
1. **前向**：$QK^\top=[0, 0] \implies S=[0, 0] \implies P=[1/2, 1/2] \implies O=[1, 1] \implies L=\frac{1}{2}(1^2+0^2)=\frac{1}{2}$。
2. **反向核心公式与结果**：
   * $G = \dfrac{\partial L}{\partial O} = O - T = [1, 0]$；
   * $dV = P^\top G = \begin{bmatrix}1/2\\ 1/2\end{bmatrix}\begin{bmatrix}1 & 0\end{bmatrix} = \begin{bmatrix}1/2 & 0\\ 1/2 & 0\end{bmatrix}$；
   * $dP = G V^\top = [1, 0]\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix} = [2, 0]$；
   * **Softmax 反向公式**：$dS_i = P_i\bigl(dP_i - \sum_j P_j dP_j\bigr)$。此处 $\sum_j P_j dP_j = \frac{1}{2}\cdot 2 + \frac{1}{2}\cdot 0 = 1$，故 $dS = \bigl[\frac{1}{2}(2-1),\; \frac{1}{2}(0-1)\bigr] = \bigl[\frac{1}{2},\; -\frac{1}{2}\bigr]$（**必查验和恒为 0**：$dS_1+dS_2=0$）；
   * $dQ = \dfrac{dS\, K}{\sqrt{2}} = \dfrac{1}{\sqrt{2}}\begin{bmatrix}1 & -1\end{bmatrix}$；
   * $dK = \dfrac{dS^\top Q}{\sqrt{2}} = \dfrac{1}{2\sqrt{2}}\begin{bmatrix}1 & 1\\ -1 & -1\end{bmatrix}$。
3. **系统启示**：若直接保存完整概率矩阵 $P \in \mathbb{R}^{N\times N}$，FP16 下 $N=4096$ 单头即占 $32\text{ MiB}$（$N$ 翻倍显存变 $4\times$），由此引出 FlashAttention 的分块重算（保存 $Q, K$ 与行统计量 $m, L$）。

---

## 3. Lecture 03：硬件加速、数据局部性与 Roofline 模型

### 3.1 向量化、多线程与 Amdahl 定律
* **SIMD（单线程内数据并行）+ 多线程（跨核任务并行）**：不同线程处理互不重叠的数组区间，线程内部使用 SIMD 指令；小数组可能因线程调度开销反而变慢。**注意**：SIMD 减少的是指令发射条数，对同一数组运算所需读写的数据字节总量保持不变。
* **Amdahl 定律**：设总工作量单核耗时 $T_1 = T_s + T_{\text{par}}$（$T_s$ 为不可并行串行部分），$p$ 核理想并行耗时与加速比为：
  $$T_p = T_s + \frac{T_{\text{par}}}{p}, \qquad \text{Speedup}(p) = \frac{T_1}{T_p}, \qquad \text{Speedup}_{\max} = \lim_{p\to\infty}\frac{T_1}{T_p} = \frac{T_1}{T_s}$$
  > 例：单核 100 ms（串行 20 ms + 并行 80 ms），4 核耗时 $20 + 80/4 = 40\text{ ms}$，加速比 $2.5\times$，无限核上限 $100/20 = 5\times$。

### 3.2 内存布局、字节 Stride 与重排（Packing）盈亏点
* **行优先（Row-Major）地址映射**：对 $M \times N$ 矩阵（单元素 $b$ 字节），元素 $A[i][j]$ 的字节偏移为 $(i \cdot N + j)\cdot b$。
  * **字节 stride**：行 stride $= N \cdot b$，列 stride $= b$。
  * **转置视图（Transpose View）**：`T = A.T` 共享底层内存、零拷贝，仅交换元数据中的 shape 与 strides，因此 `T` 的字节 stride 为 $(b,\; N \cdot b)$。
  * **物理打包（Packing / `ascontiguousarray`）**：分配新内存按目标顺序重排数据，换取连续访存。
* **缓存行（Cache Line）利用率**：FP32（4 B）配 64 B 缓存行（16 元素/行）。连续访问 4 个元素仅触及 **1 条缓存行**；步长 16（列遍历）访问 4 个元素触及 **4 条缓存行**，导致大规模矩阵列遍历比行遍历慢一个数量级。
* **布局重排复用盈亏点**：设原方案每次计算耗时 $t_{\text{old}}$，重排一次耗时 $t_{\text{pack}}$，重排后每次耗时 $t_{\text{new}}$，串行复用 $K$ 次：
  $$\text{持平条件：} t_{\text{pack}} + K t_{\text{new}} = K t_{\text{old}} \implies K_{\text{eq}} = \frac{t_{\text{pack}}}{t_{\text{old}} - t_{\text{new}}}$$
  **严格更优的最小整数 $K$ 为 $\lfloor K_{\text{eq}} \rfloor + 1$**（如 $t_{\text{pack}}=4, t_{\text{old}}=2, t_{\text{new}}=1$，则持平 $K=4$，严格更优最小 $K=5$）。

### 3.3 Roofline 性能模型（绝对必考！）
设算子计算量为 $F$（FLOPs），DRAM 总读写量为 $Q$（Bytes），硬件计算峰值 $P$（FLOP/s），DRAM 带宽峰值 $B$（Bytes/s）：
$$I = \frac{F}{Q}\;(\text{FLOP/Byte}), \qquad I_{\text{ridge}} = \frac{P}{B}$$
$$\text{Perf}_{\text{bound}} = \min(P,\; B \times I), \qquad T_{\min} = \max\!\left(\frac{F}{P},\; \frac{Q}{B}\right)$$
* **$I < I_{\text{ridge}}$**：**带宽受限（Memory-bound）**，翻倍算力 $P$ 对 $T_{\min}$ 毫无改善，唯有提升算术强度（减少 $Q$，如算子融合/分块复用/增大 Batch）或提升带宽 $B$ 才能缩短下界；
* **$I \ge I_{\text{ridge}}$**：**计算受限（Compute-bound）**，此时提升算力 $P$ 才能改善理论边界。
* **典型算例**：
  * **FP32 Vector Add**（`C[i]=A[i]+B[i]`）：每元素 1 FLOP，读 2 写 1 共 12 B $\implies I = 1/12 \approx 0.083\text{ FLOP/B}$（极度访存受限）；
  * **Linear Layer（$4096\times 4096$ FP32 权重 64 MiB）**：Batch=1 时 $I \approx 0.50$（访存受限，单批下界 $0.67\text{ ms}$）；Batch=64 时权重复用 64 次，$I \approx 31.03$（计算受限，打满算力，单批下界 $2.15\text{ ms}$）。**结论：高吞吐与更短的单批延迟属于不同指标**（Batch 64 吞吐暴涨，单批耗时反而比 Batch 1 更长）。

### 3.4 流水线与双缓冲（Double Buffering）
依次处理 $K$ 块数据，每块搬运耗时 $t_L$，计算耗时 $t_C$，搬运与计算资源独立可并发：
* **串行耗时**：$T_{\text{serial}} = K(t_L + t_C)$；
* **理想双缓冲流水线**：设两个缓冲区 A、B，每块从搬运开始到计算结束全程占用其缓冲区。
  * **RAW 依赖**：计算 $C_i$ 必须等 $L_i$ 完成；
  * **WAR 依赖（核心易错点！）**：$L_3$ 要复用 Buffer A，必须等到 **$C_1$ 完成并释放 Buffer A** 才能启动！
  * 若 $t_C \ge t_L$，只要双缓冲排布合法，计算单元从 $t_L$ 起可连续满载至结束，最短总耗时为：
    $$T_{\text{pipe}} = t_L + K \cdot t_C \quad (\text{当 } t_C \ge t_L)$$
  * 一般情形下（两级流水）：$T_{\text{pipe}} = t_L + t_C + (K - 1)\max(t_L, t_C)$。

### 3.5 矩阵乘法分块访存分析（$C = A B^\top$，规模 $n \times n$）

| 版本 | DRAM 读取 $A$（元素数） | DRAM 读取 $B$（元素数） | 片上存储需求（元素数） |
| :--- | :--- | :--- | :--- |
| **Naive（无复用）** | $n^3$ | $n^3$ | 标量寄存器 $O(1)$ |
| **Register Tiling**（块 $t_i, t_j, t_k$） | $\dfrac{n^3}{t_j}$ | $\dfrac{n^3}{t_i}$ | 寄存器：$t_i t_k + t_j t_k + t_i t_j$ |
| **L1 Cache Blocking**（块 $b_i, b_j$，内循环 $j$） | $n^2$ | $\dfrac{n^3}{b_i}$ | Cache：$(b_i + b_j)\cdot n$ |
| **Cache + Register 二级联合** | DRAM→L1：$n^2 + \dfrac{n^3}{b_i}$ | L1→Reg：$\dfrac{n^3}{t_j} + \dfrac{n^3}{t_i}$ | 两级总成本加权求和 |

> **推导口诀**：外层循环顺序决定谁常驻——$i$ 在外、$j$ 在内时，$A$ 的面板只需读入一次（共 $n^2$），而整个 $B$ 要为每个 $A$ 面板重复扫一遍（共 $(n/b_i)\cdot n^2 = n^3/b_i$）。

---

## 4. Lecture 04：GPU 架构与 CUDA 编程

### 4.1 GPU / SM 硬件架构与 SIMT 执行模型
* **GPU 层级**：多个 **SM** 共享片上 **L2 Cache** 与片外 **Device Global Memory（DRAM/HBM）**。单个 SM 内部包含：Warp Schedulers、执行单元（标量 CUDA Cores + 矩阵 Tensor Cores）、Register File、Shared Memory / L1 Cache（及 Hopper TMA）。
* **逻辑线程 vs. 物理资源**：CUDA thread 是带有独立索引与寄存器状态的逻辑实例；物理执行单元在不同发射机会上动态服务不同 resident warp，线程数与物理核心数彼此解耦。
* **延迟隐藏（Latency Hiding）**：当 Warp 0 因长延迟访存（如 Global Load）进入等待状态时，Warp Scheduler 零开销切换并发射已就绪的 Warp 1、Warp 2 指令，前提是 SM 上有足够多的 **Resident Warps（Occupancy）**。
* **SM 驻留资源限制计算（Slide 56 / 116 必会）**：
  $$\text{每 SM 最大驻留 Block 数} = \min\!\left(\left\lfloor\frac{\text{SM Shared Mem}}{\text{Block Shared Mem}}\right\rfloor,\;\left\lfloor\frac{\text{SM Registers}}{\text{Block Registers}}\right\rfloor,\;\left\lfloor\frac{\text{Max Warps/SM}}{\text{Warps/Block}}\right\rfloor,\;\text{Max Blocks/SM}\right)$$
  > 例：SM 可用 Shared Mem = 48 KiB，每 Block 占 20 KiB、256 线程（8 Warps），则最多驻留 $\lfloor 48/20 \rfloor = 2$ 个 Block（16 Warps），余下 8 KiB 无法再塞第 3 个 Block。

### 4.2 CUDA 编程层次与内存空间
* **线程层次**：`Grid`（`gridDim`）→ `Block`（`blockIdx`, `blockDim`）→ `Thread`（`threadIdx`）。
  * 1D 全局索引：`int i = blockIdx.x * blockDim.x + threadIdx.x;`
  * 2D 全局索引：`int col = blockIdx.x * blockDim.x + threadIdx.x; int row = blockIdx.y * blockDim.y + threadIdx.y;`
  * 向上取整网格数：`int numBlocks = (n + block - 1) / block;`
* **Block 调度原则**：一个 Block 完整映射到一个 SM 上执行；Block 间相互独立，必须能以任意顺序调度。
* **内存空间作用域**：

| 内存空间 | 可见作用域 | 管理者 | 特点 |
| :--- | :--- | :--- | :--- |
| **Registers** | 单线程私有 | 编译器 / 硬件 | 速度最快，超限会溢出（Spill）到 Local Memory |
| **Shared Memory** | 单 Block 内共享 | 程序员（`__shared__`） | 片上高速，跨线程协作必须配合 `__syncthreads()` |
| **Global Memory** | 全 Grid 可见 | 程序员（`cudaMalloc`） | 容量最大，延迟高，需重视合并访存与数据复用 |
| **L1 / L2 Cache** | 自动缓存请求 | 硬件 | 透明缓存，可改变实际 DRAM 流量 |

* **主机-设备同步陷阱**：`kernel<<<...>>>` 对 CPU 是**异步启动**的，主机侧必须经过 `cudaDeviceSynchronize()` 或同步 `cudaMemcpy(..., D2H)` 后才能安全读取结果。
* **部分尾块协作加载陷阱（1D Conv Halo，Slide 82）**：当线程既负责合作加载 Shared Memory 又负责写出结果时，**严禁按输出越界条件提前 `return`**，否则尾块中无输出任务的线程会跳过加载 Halo 元素或跳过 `__syncthreads()` 导致错误或死锁。

### 4.3 Warp 发散、合并访存与 Bank Conflict（三大性能核心！）

#### ① Warp 划分与分支发散（Warp Divergence）
* 块内线程按线性 ID（`x` 维变化最快）每 32 个划为一个 Warp。
* **同构执行（Coherent）**：同一 Warp 内所有活跃通道走同一分支，效率最高。
* **发散执行（Divergent）**：同一 Warp 内部分线程走 `if`、部分走 `else`，硬件串行回放两条路径并屏蔽非活跃通道。通过重排映射让同一 Warp 落入同一路径可消除发散（需权衡重排成本）。

#### ② 全局内存合并访存（Coalesced Access）
* 现代 GPU（CC $\ge 6.0$）按 **32-byte Sector** 发起全局内存事务。
* 1 个 Warp（32 线程）读 32 个 FP32（共 128 B 有效数据）：
  * **连续访问（Stride = 1 float，对齐）**：仅触及 **4 个 32-B Sector**（128 B），有效利用率 **100%**；
  * **跨步访问（Stride = 8 floats）**：每条通道落入不同 Sector，触及 **32 个 Sector**（1024 B），有效利用率骤降至 **12.5%**！

#### ③ 共享内存 Bank Conflict 与 Padding
* 共享内存划分为 **32 个独立 Bank**，每个 Bank 每周期带宽 32-bit（4 B），字地址映射规则为：
  $$\text{bank} = \text{wordAddress} \bmod 32$$
* **三种情形区分**：
  1. **Bank Conflict**：同一 Warp 内多线程访问**同一 Bank 的不同字地址**（如 `float tile[32][32]` 按列读 `tile[lane][0]`，字地址 $0, 32, 64, \dots$ 全落入 Bank 0 $\implies$ **32-way 冲突**，串行化为 32 轮服务）；
  2. **Broadcast（无冲突）**：多线程同时**读同一字地址**，硬件广播一次完成；
  3. **Data Race**：多线程并发**写同一地址**，属未定义行为。
* **Padding 消除冲突**：将 `float tile[32][32]` 改为 `float tile[32][33]`，列访问 `tile[lane][0]` 的字地址变为 $33 \cdot \text{lane}$，映射到 $\text{bank} = (33 \cdot \text{lane}) \bmod 32 = \text{lane}$，32 条通道分布到 32 个独立 Bank，1 轮完成（仅多占 $32 \times 4 = 128\text{ B}$ 共享内存）。**注意**：`__syncthreads()` 仅控制读写时序，不改变 Bank 映射。

### 4.4 CUDA Tiled GEMM 访存量模型与双屏障（必考大题！）
计算 $C = A \times B$（$N \times N$ 方阵，FP32 每元素 $b=4\text{ B}$），采用 $T \times T$ 线程块分块：
1. **Naive 方案（程序级全局内存请求）**：
   * 每个输出元素读 $N$ 个 $A$ 和 $N$ 个 $B$，共 $N^2$ 个输出；
   * 输入读取请求：$2 N^3$ 个元素（$2 N^3 b$ 字节）；输出写回：$N^2$ 个元素（$N^2 b$ 字节）。
2. **Shared Memory Tiled 方案**：
   * 网格共 $(N/T)^2$ 个 Block，每个 Block 沿 $K$ 维循环 $N/T$ 轮；
   * 每轮合作加载 $A_s[T][T]$ 和 $B_s[T][T]$（共 $2 T^2$ 个元素）；
   * 全部 Block 输入读取请求：$(N/T)^2 \times (N/T) \times 2T^2 = \dfrac{2N^3}{T}$ 个元素（**缩减为 Naive 的 $1/T$**）；输出写回仍为 $N^2$ 个元素。
3. **两个 `__syncthreads()` 缺一不可**：
   * **第 1 个屏障**（加载之后、乘加之前）：保护 **RAW（写后读）**，确保块内所有线程都把本轮 `As/Bs` 写入完毕后再开始计算；
   * **第 2 个屏障**（乘加之后、下一轮加载之前）：保护 **WAR（读后写）**，防止跑得快的 Warp 提前把下一轮数据覆写进旧的 `As/Bs`，破坏慢 Warp 尚未读完的本轮数据。
4. **程序请求量 vs. 实际 DRAM 流量（高频辨析）**：分块使程序级全局内存输入请求降为 $1/T$，而实际 DRAM 读取量还取决于 L1/L2 缓存命中复用情况以及 32-B 事务粒度，两者分属不同统计口径。
5. **Register Tiling（线程级粗化）**：让每个线程负责 $2\times 2$ 输出块，在共享内存与寄存器间进一步复用输入，使每步 $kk$ 的共享内存读取减半，代价是单线程寄存器占用增加（可能限制 Occupancy）。

### 4.5 并行归约（Parallel Reduction）演进路线
将一个 Block 内 $B$ 个元素归约求和（需 $\log_2 B$ 轮，每轮后 `__syncthreads()`）：
1. **Interleaved Addressing**（`if (t % (2*stride) == 0) s[t] += s[t+stride]`）：每个 Warp 内奇偶线程分化，**全 Warp 严重发散**；
2. **Contiguous Threads + Strided Index**（`idx = 2*stride*t; s[idx] += s[idx+stride]`）：前一半线程连续活跃（减少前期发散），但步长为 2 导致 `T0` 读 word 0、`T16` 读 word 32，引发 **2-way Bank Conflict**；
3. **Sequential Addressing**（`for (stride=B/2; stride>0; stride/=2) if (t<stride) s[t] += s[t+stride]`）：活跃线程连续且访问地址连续，**早期轮次整 Warp 同构且零 Bank Conflict**（仅最后 `stride < 32` 的尾部落在单个 Warp 内）；
4. **Two Inputs per Thread**：加载阶段每线程直接读两处并相加写入 `s[t]`，使 Block 数与首轮空闲线程减半。
* **浮点非结合律提醒**：FP32 归约改变加法结合顺序会引入舍入差异（如 $(2^{24}+1)-2^{24}=0$，而 $2^{24}+(1-2^{24})=1$），验证正确性时需用合理容差。
