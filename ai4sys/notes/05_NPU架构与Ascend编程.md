# Lecture 05：NPU 架构与 Ascend C 编程（NPU Architecture & Ascend Programming）

> **本讲核心主线**：为什么同一份算子 $Y = \text{LeakyReLU}(AB)$，在 NVIDIA GPU 和华为昇腾（Ascend）NPU 上的执行计划截然不同？本讲从 **达芬奇（Da Vinci）AI Core 硬件架构**出发，讲透 **多级非全互联片上存储**、**指令流水线与双缓冲（Double Buffering）**、**RAW/WAR 数据冒险与同步机制**、**Regbase（SIMD/SIMT）与 NDDMA**、以及 **Cube–Vector 算子融合** 的底层原理与定量计算。

---

## 0. 本讲英文缩写全解

| 缩写 | 英文全称 | 中文含义 | 一句话作用 |
| :--- | :--- | :--- | :--- |
| **NPU** | Neural Processing Unit | 神经网络处理器 | 专为深度学习矩阵/向量计算设计的领域专用加速器（如华为 Ascend 昇腾） |
| **GPU** | Graphics Processing Unit | 图形处理器 | 以大规模线程/Warp（SIMT）为核心的通用并行处理器 |
| **AI Core** | Artificial Intelligence Core | 人工智能计算核心 | 昇腾 NPU 的核心计算单元，包含 Scalar、Vector、Cube 及各级片上缓存 |
| **AIC** | AI Cube Core | 矩阵计算核 | 910B/C 分离式架构中专门负责矩阵乘法（Matmul）的核心 |
| **AIV** | AI Vector Core | 向量计算核 | 910B/C 分离式架构中专门负责逐元素/归约向量运算的核心 |
| **ALU** | Arithmetic Logic Unit | 算术逻辑单元 | 执行算术与逻辑运算的硬件电路 |
| **GM** | Global Memory | 全局内存（片外高带宽内存，如 HBM） | 容量大（百 GB 级）但延迟高、带宽相对片上缓存低的片外主存 |
| **UB** | Unified Buffer | 统一缓冲区 | AIV（向量核）的主要片上高速 SRAM，存放向量计算输入/输出 |
| **L1 / L0A / L0B / L0C** | Level 1 / Level 0 A, B, C Buffer | 一级缓存 / 零级 A、B、C 缓存 | AIC（矩阵核）的专用分级片上缓存：L0A 存左矩阵块、L0B 存右矩阵块、L0C 存累加结果 |
| **BT / FP Buffer** | Bias Table / FixPipe Buffer | 偏置表缓冲区 / FixPipe 参数缓冲区 | 存放矩阵乘偏置（Bias）及后处理量化/激活参数的专用小缓存 |
| **FixPipe** | Fix Pipeline Unit | 后处理流水单元 | 将 L0C 的累加结果做随路处理（如类型转换、反量化、ReLU 等）并搬出到 GM/L1/UB |
| **DMA** | Direct Memory Access | 直接内存访问 | 不占用算术单元即可在内存之间异步搬运数据的硬件引擎 |
| **MTE1 / MTE2 / MTE3** | Memory Transfer Engine 1 / 2 / 3 | 内存搬运引擎 1 / 2 / 3 | 昇腾专用的异步 DMA 引擎：MTE2 负责 GM→片上（L1/UB），MTE1 负责 L1→L0A/L0B，MTE3 负责片上（UB）→GM |
| **SIMD** | Single Instruction, Multiple Data | 单指令多数据 | 一条向量指令同时对连续多个数据通道（Lane）做相同运算 |
| **SIMT** | Single Instruction, Multiple Threads | 单指令多线程 | 多个线程各自持有独立索引与寄存器，但以相同指令流并行执行（适合 Gather 等不规则访存） |
| **VF** | Vector Function | 向量函数（CANN 9.1 Regbase 概念） | 在寄存器级复用的 SIMD/SIMT 设备端函数 |
| **ND / NZ** | N-Dimensional / Fractal NZ | 行主序普通排布 / 分形块排布 | ND 是普通行主序张量；分形排布（Tile-major）将小矩阵块内元素连续存放以匹配 Cube 读取 |
| **NDDMA** | N-Dimensional DMA | 多维直接内存访问 | 通过步长（Stride）和维度大小直接从多维张量中切片搬运到连续片上内存 |
| **CANN** | Compute Architecture for Neural Networks | 昇腾异构计算架构 | 华为 NPU 的底层软件栈（地位类似 NVIDIA 的 CUDA） |
| **RAW / WAR** | Read-After-Write / Write-After-Read | 写后读冒险 / 读后写冒险 | 并行流水线中因指令乱序/异步执行导致的数据竞争依赖 |
| **IF / ID / EX / MEM / WB** | Instruction Fetch / Decode / Execute / Memory / Write Back | 取指 / 译码 / 执行 / 访存 / 写回 | 经典 CPU 五级指令流水线 |

---

## 1. 来龙去脉：为什么 NPU 架构与 GPU 不同？

考虑一个深度学习中最常见的融合工作负载：
$$Y = \text{LeakyReLU}(AB)$$
其中 $\text{LeakyReLU}(z) = \max(z, \alpha z)$（如 $\alpha = 0.1$，则输入 $[-2, 0, 3]$ 输出 $[-0.2, 0, 3]$）。

* **NVIDIA GPU 的哲学（线程/Warp 中心）**：把计算拆成成千上万个线程（Thread），按 Warp（32 线程）和 Block 组织；寄存器（Register）和共享内存（Shared Memory）由线程块统一访问，Tensor Core 和 CUDA Core 紧耦合在同一个 SM（Streaming Multiprocessor，流多处理器）内。
* **华为昇腾 NPU 的哲学（功能单元解耦 + 显式流水线）**：
  * **为什么解耦？** 深度学习算子天然分成两大类：**计算密集型的矩阵乘（Matmul）** 和 **访存/逐元素型的向量算子（Activation、Softmax、LayerNorm）**。
  * 因此昇腾 NPU 的 **AI Core** 内部明确划分了三大执行单元：
    1. **Scalar Unit（标量单元）**：负责控制流、循环计数、地址计算、指令发射与同步（`c = a + b`）。
    2. **Vector Unit（向量单元）**：负责一维向量运算（`C[0:1024] = A[0:1024] + B[0:1024]`）。
    3. **Cube Unit（矩阵单元）**：负责固定尺寸的矩阵乘累加（如 FP16 下单拍完成 $16 \times 16 \times 16$ 的 `C[0:16, 0:16] += A[0:16, 0:16] * B[0:16, 0:16]`）。
  * **分离式架构（Disaggregated AI Core，如 Ascend 910B/910C）**：把 Cube 和 Vector 拆分成独立的 **AIC（AI Cube Core）** 和 **AIV（AI Vector Core）**，比例为 $1:N$（典型为 **1:2**，例如 Ascend 950 一个 AI 子系统包含 1 个 Cube Core + 2 个 Vector Core）。
  * **关键硬件约束：多级存储非“全互联（Not Full-Mesh）”**！
    * Cube 不能直接读写 GM，必须经由 **MTE2 (GM → L1)** $\to$ **MTE1 (L1 → L0A/L0B)** $\to$ **Cube 计算** $\to$ **L0C 累加** $\to$ **FixPipe 搬出**。
    * Vector 不能直接读写 GM，必须经由 **MTE2 (GM → UB)** $\to$ **Vector 计算** $\to$ **MTE3 (UB → GM)**。

> 💡 **直觉比喻**：GPU 像一个“全能厨师团队”，每个厨师（线程）自己拿菜、切菜、炒菜、装盘；而 NPU 像一个“现代化中央厨房流水线”——有专门管调度的大堂经理（Scalar）、专门炒大锅菜的爆炒灶（Cube）、专门切配调味的凉菜台（Vector），以及专门在冷库（GM）和灶台缓存（L1/L0/UB）之间推小车的传菜员（MTE1/MTE2/MTE3）。传菜员和厨师**各自独立并行工作**，但路线固定，不能乱串门！

### 1.1 Ascend 950 架构与 950PR / 950DT 硬件权衡

在 Ascend 950 中，一个典型的 AI 子系统物理组织如下：
* **1 个 Cube Core**：$16 \times 16 \times 16$（FP16），配 L1 = 512 KB，L0A = 64 KB，L0B = 64 KB，L0C = 256 KB。
* **2 个 Vector Core（Vector 0 / Vector 1）**：支持 SIMD/SIMT，各配 Register File 与 **UB = 256 KB**。
* **3 个 Scalar Unit（Scalar 0/1/2）**：分别调度对应核心的指令。

**950PR vs. 950DT 的内存带宽/容量权衡**：

| 规格指标 | Ascend 950PR | Ascend 950DT |
| :--- | :--- | :--- |
| Cube / Vector 核数 | 最多 32 / 64 | 最多 36 / 72 |
| 显存容量 | 最多 128 GB | 最多 144 GB |
| **显存带宽** | 最多 **1.6 TB/s** | 最多 **4.0 TB/s**（高 2.5 倍！） |
| **适用工作负载** | **Prefill（预填充）、推荐系统**（计算密集为主） | **Decode（解码）、训练**（带宽敏感/大状态读写） |

---

## 2. Ascend C 编程模型：AIV 流水线、分块与性能公式

### 2.1 三阶段任务与数据分块（Tiling）

在 AIV 上编程（如向量加法 $z = x + y$），必须把数据切分成能装进 UB 的 **Tile（分块）**，每个 Tile 经历严格的三阶段流水线：
1. **CopyIn**（MTE2 执行）：`AllocTensor` $\to$ `DataCopy(GM → UB)` $\to$ `EnQue(VEC_IN)`
2. **Compute**（Vector ALU 执行）：`DeQue(VEC_IN)` $\to$ `AllocTensor(out)` $\to$ `Add(...)` $\to$ `FreeTensor(in)` $\to$ `EnQue(VEC_OUT)`
3. **CopyOut**（MTE3 执行）：`DeQue(VEC_OUT)` $\to$ `DataCopy(UB → GM)` $\to$ `FreeTensor(out)`

#### 地址偏移公式（多核 + 分块）
假设总元素数为 $N$，均匀分配给 $P$ 个核心（每核处理 $N_{\text{core}} = N / P$ 个元素），每个 Tile 大小为 $L_{\text{tile}}$，则第 $c$ 个核处理第 $t$ 个 Tile 时的全局内存起始偏移量为：
$$\text{offset}(c, t) = c \cdot N_{\text{core}} + t \cdot L_{\text{tile}}$$
* **符号说明**：
  * $c \in \{0, 1, \dots, P-1\}$：当前核编号（`core_id`）；
  * $N_{\text{core}}$：单个核负责的总元素个数；
  * $t \in \{0, 1, \dots, N_{\text{core}}/L_{\text{tile}} - 1\}$：当前核内的分块编号（`tile_id`）；
  * $L_{\text{tile}}$：每个 Tile 包含的元素个数。
* **算例**（Slide 14）：$N = 8192$，$P = 2$（$N_{\text{core}} = 4096$），$L_{\text{tile}} = 1024$。当 $c = 1, t = 2$ 时，$\text{offset} = 1 \times 4096 + 2 \times 1024 = 6144$。

### 2.2 双缓冲（Double Buffering）与片上内存占用公式

**为什么需要双缓冲？**
如果输入队列 `TQue<VecIn, 1>` 的深度（buffer 数量）只有 $B = 1$：
* CopyIn 把 Tile 0 搬进 buffer A 后，Compute 开始读 A；
* 此时 CopyIn **不能**马上搬运 Tile 1 到 A（否则会覆盖正在读取的 Tile 0，发生 **WAR 冒险**！），必须干等 Compute 结束并 `FreeTensor(A)`。流水线完全退化为串行！

当开启双缓冲（$B = 2$，即 buffer A 和 buffer B 交替使用）：
* Compute 计算 A（Tile 0）的同时，MTE2 可以异步把 Tile 1 搬进 B；
* 计算完 A 释放 A 后，MTE2 马上把 Tile 2 搬进 A，同时 Compute 计算 B（Tile 1）。实现**搬运与计算的完全重叠（Overlap）**！

#### 双缓冲 UB 内存占用公式
$$\text{Mem}_{\text{UB}} = B_{\text{buf}} \times N_{\text{tensors}} \times L_{\text{tile}} \times b$$
* **符号说明**：
  * $B_{\text{buf}}$：每个队列的缓冲深度（单缓冲为 1，双缓冲为 2）；
  * $N_{\text{tensors}}$：每个 Tile 同时在 UB 中驻留的张量个数（如向量加法 $z = x + y$ 有 $x, y, z$ 共 3 个）；
  * $L_{\text{tile}}$：每个 Tile 的元素个数；
  * $b$：单个元素的字节数（FP32 为 4 字节，FP16/BF16 为 2 字节）。
* **算例**（Slide 18）：双缓冲（$B_{\text{buf}}=2$），3 个张量（$x, y, z$），$L_{\text{tile}}=1024$，FP32（$b=4$）：
  $$\text{Mem}_{\text{UB}} = 2 \times 3 \times 1024 \times 4\text{ bytes} = 24\text{ KiB}$$

### 2.3 三级流水线总耗时与加速比推导（必考！）

设总共有 $K$ 个 Tile，三阶段独立硬件单元（MTE2、Vector ALU、MTE3）处理单个 Tile 的耗时分别为 $t_{\text{in}}$、$t_{\text{comp}}$、$t_{\text{out}}$，且缓冲足够、无其他开销。

1. **串行执行总时间**：
   $$T_{\text{serial}} = K \cdot (t_{\text{in}} + t_{\text{comp}} + t_{\text{out}})$$
2. **流水线执行总时间推导**：
   * 第 1 个 Tile 必须依次走完三个阶段（流水线填满 + 首个流出）：耗时 $t_{\text{in}} + t_{\text{comp}} + t_{\text{out}}$。
   * 在稳态下，每经过一个**瓶颈阶段时间** $t_{\text{max}} = \max(t_{\text{in}}, t_{\text{comp}}, t_{\text{out}})$，就能完成下一个 Tile。剩余 $K - 1$ 个 Tile 贡献 $(K - 1) \cdot t_{\text{max}}$。
   * 因此流水线总耗时为：
     $$T_{\text{pipe}} = (t_{\text{in}} + t_{\text{comp}} + t_{\text{out}}) + (K - 1) \cdot \max(t_{\text{in}}, t_{\text{comp}}, t_{\text{out}})$$
   * **符号说明**：
     * $K$：Tile 总数；
     * $t_{\text{in}}, t_{\text{comp}}, t_{\text{out}}$：单 Tile 的 CopyIn、Compute、CopyOut 耗时；
     * $t_{\text{max}} = \max(t_{\text{in}}, t_{\text{comp}}, t_{\text{out}})$：最慢阶段（瓶颈阶段）耗时。
3. **加速比**：
   $$\text{Speedup} = \frac{T_{\text{serial}}}{T_{\text{pipe}}} = \frac{K(t_{\text{in}} + t_{\text{comp}} + t_{\text{out}})}{(t_{\text{in}} + t_{\text{comp}} + t_{\text{out}}) + (K-1)t_{\text{max}}} \xrightarrow{K \to \infty} \frac{t_{\text{in}} + t_{\text{comp}} + t_{\text{out}}}{\max(t_{\text{in}}, t_{\text{comp}}, t_{\text{out}})}$$
   * 当三阶段完全均衡（$t_{\text{in}} = t_{\text{comp}} = t_{\text{out}}$）且 $K \to \infty$ 时，理论最大加速比为 **3×**。
* **算例验证**（Slide 19）：$K = 5$ 个 Tile：
  * 均衡情形（$1 / 1 / 1\ \mu\text{s}$）：$T_{\text{serial}} = 5 \times 3 = 15\ \mu\text{s}$，$T_{\text{pipe}} = 3 + 4 \times 1 = 7\ \mu\text{s}$，加速比 $15/7 \approx 2.14\times$。
  * 计算受限情形（$1 / 3 / 1\ \mu\text{s}$）：$T_{\text{serial}} = 5 \times 5 = 25\ \mu\text{s}$，$T_{\text{pipe}} = 5 + 4 \times 3 = 17\ \mu\text{s}$，加速比 $25/17 \approx 1.47\times$。

---

## 3. 底层同步机制：EnQue/DeQue 与 AllocTensor/FreeTensor（Appendix A & B 重点！）

Scalar 单元按顺序读取指令并异步派发到 DMA（MTE2/MTE3）和 ALU 各自的指令队列，各单元并行执行。如何保证不错乱？靠 **硬件事件同步指令 `SetFlag` / `WaitFlag`**！

| API 配对 | 解决的数据冒险 | 发送信号方 (`SetFlag`) | 等待信号方 (`WaitFlag`) | 物理含义 |
| :--- | :--- | :--- | :--- | :--- |
| **`EnQue` / `DeQue`** | **RAW（写后读，Read-After-Write）** | 生产者写完数据后调 `EnQue` 发 `SetFlag` | 消费者读数据前调 `DeQue` 等 `WaitFlag` | 确保“数据已经写好，可以安全读取” |
| **`AllocTensor` / `FreeTensor`** | **WAR（读后写，Write-After-Read）** | 消费者读完数据后调 `FreeTensor` 发 `SetFlag` | 生产者复用同一块内存前调 `AllocTensor` 等 `WaitFlag` | 确保“上一轮的数据已经被读完，可以安全覆写” |

> 💡 **直觉比喻**：传菜窗口的盘子（UB Buffer）。
> * **RAW（EnQue/DeQue）** = 厨师炒完装盘后按铃（`EnQue` = `SetFlag`），服务员听到铃响才能端走（`DeQue` = `WaitFlag`），否则端走空盘子。
> * **WAR（FreeTensor/AllocTensor）** = 服务员把菜倒进客人的碗后把空盘子放回窗口并按铃（`FreeTensor` = `SetFlag`），厨师等空盘子回来才能盛下一道菜（`AllocTensor` = `WaitFlag`），否则会把新菜直接盖在还没端走的旧菜上！

---

## 4. CANN 9.1 进阶：Regbase（SIMD / SIMT）与 NDDMA

### 4.1 Regbase 寄存器复用（减少 UB 访存）
计算 $y = 2x + 1$：
* **传统 UB 中间态做法**：`UB(x) → ×2 → UB(t)`（1读1写）+ `UB(t) → +1 → UB(y)`（1读1写），共 **4 次 UB 访存/元素**。
* **Regbase SIMD VF 做法**：`LoadAlign(Reg, UB(x))` $\to$ 寄存器内 `×2` $\to$ 寄存器内 `+1` $\to$ `StoreAlign(UB(y), Reg)`，共 **2 次 UB 访存/元素**，减少 50% UB 带宽压力！

### 4.2 SIMD 尾部掩码（Tail Masking）
设向量寄存器一次能并行处理 $W = \text{GetVecLen}() / \text{sizeof}(\text{dtype})$ 个元素（例如 FP32 下 $W = 64$）。处理 `count` 个元素需要的轮数为：
$$\text{steps} = \left\lceil \frac{\text{count}}{W} \right\rceil = \left\lfloor \frac{\text{count} + W - 1}{W} \right\rfloor$$
最后一轮有效元素个数为 $\text{rem} = \text{count} - (\text{steps} - 1)W$，其余 $W - \text{rem}$ 个通道通过 `UpdateMask` 屏蔽（Masked），确保不越界写脏数据。
* **算例**（Slide 21）：$\text{count} = 70, W = 64 \implies \text{steps} = \lceil 70/64 \rceil = 2$。第 0 轮 64 个全有效；第 1 轮 6 个有效、58 个屏蔽。

### 4.3 SIMT 与 SIMD 协作
* **SIMT VF（`__simt_vf__`）**：每个线程有独立索引 `i = threadIdx.x`，极适合**不规则访存**（如 `out[i] = x[index[i]]` 的 Gather 操作）。
* **SIMD VF（`__simd_vf__`）**：极适合**规整连续向量计算**（如 `add_one`）。
* 二者通过 **UB** 交换中间数据，在写回 GM 前需显式插入硬件同步（`SetFlag<V_MTE3>` / `WaitFlag<V_MTE3>`）。

### 4.4 NDDMA 多维切片搬运
从二维源矩阵 `[H, W]` 中提取一个子块 `[h, w]` 到连续 UB 时，只需指定：
* 起始偏移：$\text{start} = r_0 \cdot W + c_0$；
* 源步长（`src strides`）：$[1, W]$（内维步长 1，外维步长 $W$）；
* 目标步长（`dst strides`）：$[1, w]$；
* 搬运尺寸（`size`）：$[w, h]$（内维宽 $w$，外维高 $h$）。
一次 `DataCopy` 即可完成二维非连续切片到连续 UB 的搬运，无需循环多次发射 DMA。

---

## 5. AIC 矩阵编程与 Cube–Vector 算子融合

### 5.1 AIC 分块矩阵乘与 $K$ 维累加
矩阵乘 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$ 在 AIC 上的数据流：
* `A1`（L1）$\to$ `A2`（L0A），`B1`（L1）$\to$ `B2`（L0B）$\to$ Cube 计算 $\to$ `CO1`（L0C 累加）$\to$ `CO2`（GM 或 UB）。
* **$K$ 维累加原则**：固定输出块 $C_{i,j}$，沿 $K$ 维按步长 $K_{\text{step}}$ 循环，把每一段的局部矩阵乘结果**一直累加在 L0C 中**，直到整个 $K$ 维遍历完毕才写出一次，极大减少输出写回流量！
* **数据排布（Layout）**：普通行主序（ND）读取小分块时跨行跳跃、局部性差；分形块排布（Tile-major）把每个 $16 \times 16$ 小块内元素连续存储，匹配 Cube 的突发读取。

### 5.2 算子融合（Cube + Vector）节省的 GM 流量公式
考虑 $Y = \text{LeakyReLU}(AB)$，其中输出矩阵 $C = AB$ 尺寸为 $M \times N$，精度为 $b$ 字节/元素：
* **非融合（两个独立 Kernel）**：Matmul 把 $C$ 写入 GM（写 $MNb$ 字节），Activation 再从 GM 读回 $C$（读 $MNb$ 字节）。
* **融合（按 Tile 流水直传）**：Cube 算出一个输出 Tile 后，不写回 GM，直接传给 Vector（在 950 上可通过 `T.dual_copy(C_l0c, C_ub)` 直接把 L0C 的 $256 \times 224$ FP32 结果拆半送入 Vector 0 和 Vector 1 各自的 UB，各 $128 \times 224$ = 112 KiB），做完激活后再一次性写回最终结果 $Y$。
* **节省的中间 GM 流量**：
  $$\Delta \text{Traffic}_{\text{GM}} = 2 \times M \times N \times b$$
  * **符号说明**：因子 $2$ 来自“省去 1 次写回 GM + 1 次从 GM 读出”；$M, N$ 为输出矩阵行列数；$b$ 为中间张量元素字节数。
  * **算例**（Slide 31）：$M=N=1024$，FP32（$b=4$），节省流量 $= 2 \times 1024 \times 1024 \times 4\text{ bytes} = 8\text{ MiB}$。

---

## 6. 考试大题精编与完整解析

### 大题 5.1（流水线耗时、双缓冲内存与瓶颈分析）
某 Ascend AIV 向量算子计算 $z = \alpha x + \beta y$（FP16 精度，$b=2$ 字节），总长度为 $N = 65536$，分配到 $P = 4$ 个 AIV 核上并行执行，每个 Tile 大小 $L_{\text{tile}} = 2048$。已知单个 Tile 的三阶段耗时分别为：$t_{\text{in}} = 2\ \mu\text{s}$，$t_{\text{comp}} = 4\ \mu\text{s}$，$t_{\text{out}} = 1.5\ \mu\text{s}$。
1. 计算每个核需要处理多少个 Tile（$K$），并求第 2 号核（`core_id = 2`）第 5 个 Tile（`tile_id = 5`）的全局内存偏移量。
2. 若对输入队列（$x, y$）和输出队列（$z$）均开启双缓冲（$B_{\text{buf}} = 2$），共需占用多少 KiB 的 UB 空间？若 UB 容量为 256 KiB，是否放得下？
3. 分别计算单核串行执行时间、双缓冲流水线执行时间与加速比；若希望进一步提速，应该优先优化 DMA 搬运还是 Vector 计算？请定量说明理论上限。

**【参考解析】**
1. **分块数与偏移量**：
   * 单核元素数：$N_{\text{core}} = 65536 / 4 = 16384$。
   * 单核 Tile 数：$K = 16384 / 2048 = 8$。
   * 全局偏移量：$\text{offset}(2, 5) = 2 \times 16384 + 5 \times 2048 = 32768 + 10240 = 43008$（以元素计；若以字节计则为 $43008 \times 2 = 86016$ 字节）。
2. **双缓冲 UB 占用**：
   * 张量数为 3（$x, y, z$），$\text{Mem}_{\text{UB}} = 2 \times 3 \times 2048 \times 2\text{ B} = 24576\text{ B} = 24\text{ KiB}$。
   * $24\text{ KiB} \ll 256\text{ KiB}$，完全放得下，且可考虑进一步增大 $L_{\text{tile}}$ 以摊薄指令开销。
3. **耗时与瓶颈分析**：
   * 单 Tile 总耗时：$t_{\text{sum}} = 2 + 4 + 1.5 = 7.5\ \mu\text{s}$。
   * 串行总时间：$T_{\text{serial}} = 8 \times 7.5 = 60\ \mu\text{s}$。
   * 瓶颈阶段：$t_{\text{max}} = \max(2, 4, 1.5) = 4\ \mu\text{s}$（Compute 阶段）。
   * 流水线总时间：$T_{\text{pipe}} = 7.5 + (8 - 1) \times 4 = 35.5\ \mu\text{s}$。
   * 加速比：$60 / 35.5 \approx 1.69\times$。
   * **优化方向**：当前瓶颈在 Compute（$4\ \mu\text{s}$），优化 DMA 只能缩短首尾填充/排空时间，对稳态吞吐几乎无影响；必须优先优化 Vector 计算（如使用 Regbase 寄存器复用减少 UB 访存，把 $t_{\text{comp}}$ 压低至 $\le 2\ \mu\text{s}$）。当 $t_{\text{comp}}$ 降至 $2\ \mu\text{s}$ 时，$T_{\text{pipe}} = (2+2+1.5) + 7 \times 2 = 19.5\ \mu\text{s}$。

---

### 大题 5.2（RAW / WAR 冒险与 Cube–Vector 融合设计）
1. 在 Ascend C 异步流水线编程中，如果程序员漏掉了 `EnQue/DeQue`，或者漏掉了 `AllocTensor/FreeTensor` 内部的同步信号，分别会发生什么硬件级数据冒险？请结合 `SetFlag` / `WaitFlag` 解释二者方向上的本质区别。
2. 某模型执行 $Y = \text{ReLU}(A B)$，其中 $A \in \mathbb{R}^{4096 \times 1024}$（BF16），$B \in \mathbb{R}^{1024 \times 2048}$（BF16），累加及输出 $C = AB$ 与 $Y$ 为 FP32。
   * 若拆成两个独立算子执行，相比 Cube–Vector 融合算子，多产生了多少 MiB 的 GM 访存流量？
   * 若在 Ascend 950 上以 $256 \times 224$ 为单个 L0C 输出 Tile（FP32），解释 `T.dual_copy` 如何利用 1 Cube + 2 Vector 的硬件拓扑，并验证 L0C（256 KB）与两个 UB（各 256 KB）的容量是否满足需求。

**【参考解析】**
1. **冒险类型与同步方向**：
   * 漏掉 `EnQue/DeQue` $\implies$ **RAW（写后读）冒险**：消费者（如 Vector ALU）在生产者（MTE2）尚未把数据完整写入 UB 时就提前读取，读到脏数据/旧数据。同步方向是 **上游 $\to$ 下游**（生产者写完后 `SetFlag`，消费者读前 `WaitFlag`）。
   * 漏掉 `AllocTensor/FreeTensor` 的同步 $\implies$ **WAR（读后写）冒险**：生产者（MTE2）在消费者（Vector ALU）尚未读完上一轮 UB 缓冲区时，就提前复用该地址写入下一轮 Tile，覆盖了正在被消费的数据。同步方向是 **下游 $\to$ 上游**（消费者读完后 `FreeTensor` 发出 `SetFlag`，生产者下次 `AllocTensor` 前 `WaitFlag`）。
2. **融合流量与 950 容量核算**：
   * 输出矩阵维度 $M = 4096, N = 2048$，中间结果 FP32（$b = 4$ 字节）。
   * 节省的 GM 流量：$\Delta \text{Traffic} = 2 \times 4096 \times 2048 \times 4\text{ B} = 67,108,864\text{ B} = 64\text{ MiB}$。
   * **950 容量验证**：
     * 单个 L0C 输出 Tile 大小：$256 \times 224 \times 4\text{ B} = 229,376\text{ B} = 224\text{ KiB} < 256\text{ KiB}$（L0C 容量满足）。
     * `T.dual_copy` 利用 1:2 的 Cube–Vector 互联，将 $256 \times 224$ 沿行均分为两份 $128 \times 224$，直接从 L0C 搬运至 Vector 0 的 UB 和 Vector 1 的 UB，每份占 $128 \times 224 \times 4\text{ B} = 112\text{ KiB} < 256\text{ KiB}$（甚至允许双缓冲 $2 \times 112 = 224\text{ KiB} < 256\text{ KiB}$！），两个 Vector 核并行做 ReLU 后直接写回 GM，完全消除中间结果的 GM 往返。
