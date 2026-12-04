# GPU 性能优化与 MLIR 概念学习路线图

**版本：** v1.0\
**日期：** 2026-12-04\
**学习定位：** 以 AMD GPU 性能优化岗位为近期切入点，逐步建立 GPU
Kernel、AI 框架、编译器与硬件架构之间的完整概念体系。\
**当前阶段边界：** 本文只搭建概念框架，不安排代码实战、环境安装或 Issue
认领。概念框架建立后，再单独设计实战路线。

------------------------------------------------------------------------

## 0. 这份路线图要解决什么问题

目标不是尽快学会一组工具，而是形成一套能够解释真实性能问题的知识体系：

-   一个大模型算子如何从 PyTorch 进入 GPU？
-   一个 Kernel 为什么会受限于计算能力、显存带宽、寄存器或同步？
-   如何判断性能瓶颈在模型、框架、算子库、编译器还是硬件？
-   HIP、Triton、Composable Kernel、AITER、LLVM、MLIR 分别处于什么位置？
-   编译器如何把高层计算表达转换为 GPU 可以执行的指令？
-   KV Cache、Attention、GEMM、MoE
    等大模型工作负载，为什么会呈现不同的性能特征？

最终形成的能力画像是：

> 能够从模型计算语义出发，理解算子如何映射到 GPU
> 执行模型，分析数据移动与计算资源的瓶颈，理解编译器如何完成中间表示转换，并能在框架、Kernel、编译器和硬件之间定位性能问题。

### 0.1 学习重心

建议采用"主线优先、编译器副线并行"的安排：

  ----------------------------------------------------------------------------------------------------
  学习主线                                       建议精力 目标
  -------------------------- ---------------------------- --------------------------------------------
  GPU 架构与执行模型                                  20% 理解 GPU 提供了哪些计算和存储资源

  GPU Kernel 与性能模型                               25% 理解计算如何映射到硬件，以及性能为什么受限

  大模型算子与推理工作负载                            15% 把硬件知识与 Attention、KV Cache、GEMM、MoE
                                                          联系起来

  ROCm、HIP 与框架集成                                15% 理解 AMD GPU 软件栈和算子调用链

  编译器、LLVM 与 MLIR                                25% 建立从 IR 到机器代码的概念体系
  ----------------------------------------------------------------------------------------------------

这不是严格的时间配额。前四项服务于近期 GPU
性能优化岗位；最后一项为后续向 AI 编译器和软硬件协同设计延伸做准备。

### 0.2 近期目标与长期目标

-   **近期目标：** 具备理解和讨论 AMD GPU Kernel 性能问题的知识基础。
-   **中期目标：** 能够读懂 HIP、Triton、CK、AITER
    中的关键设计，并理解性能分析结果。
-   **长期目标：** 能够理解 MLIR/LLVM
    的编译过程，分析模型算子如何映射到具体 GPU 架构，逐步走向 AI
    加速器软硬件协同设计。

------------------------------------------------------------------------

# 第一部分：先建立整张技术地图

## 1. AI 计算从模型到 GPU 的完整链路

先记住下面这条主链路。不同框架和编译路径会有所差异，但它是理解技术栈的基础。

``` text
模型与计算语义
  PyTorch / TensorFlow / ONNX
            |
            v
框架与图层
  FX / ATen / Dispatcher / Graph
            |
            v
算子实现与算子库
  AITER / CK / rocBLAS / MIOpen / 自定义算子
            |
            v
GPU 编程抽象
  HIP / Triton / 其他 Kernel DSL
            |
            v
编译器
  前端与 IR -> 优化 Pass -> LLVM IR -> AMDGPU 后端
            |
            v
机器代码与指令
  AMDGPU ISA / Code Object
            |
            v
GPU 硬件
  CU / Wavefront / Matrix Core / Register / LDS / Cache / HBM
```

这条链路中有三个不同的问题：

1.  **计算表达问题：** 模型要计算什么？算子的数学语义是什么？
2.  **程序映射问题：** 如何把计算分配给线程、Wavefront、CU
    和矩阵计算单元？
3.  **硬件执行问题：** 指令、访存、同步和资源分配最终如何影响性能？

GPU 性能工程师需要跨越这三个问题，而不只是熟悉某一个 API。

## 2. 六个核心层次

  -------------------------------------------------------------------------------------------------------
  层次                    核心问题                           典型概念与技术
  ----------------------- ---------------------------------- --------------------------------------------
  模型与算法              要计算什么？                       Transformer、Attention、GEMM、MoE、KV Cache

  框架与运行时            谁负责组织和调用计算？             PyTorch、ATen、Dispatcher、Runtime、Stream

  算子与 Kernel           计算如何并行化？                   HIP Kernel、Triton、CK、AITER

  编译器                  程序如何被转换和优化？             IR、LLVM、MLIR、Lowering、Codegen

  指令集                  GPU 最终执行什么？                 AMDGPU ISA、指令选择、寄存器分配

  硬件                    指令在哪里执行、数据在哪里存放？   CU、Wavefront、VGPR、LDS、Cache、HBM
  -------------------------------------------------------------------------------------------------------

**重要区分：**

-   框架负责组织模型计算，不等于框架自己实现所有底层 Kernel。
-   算子是计算语义，Kernel 是一种具体执行实现；一个算子可能有多个 Kernel
    实现。
-   编译器负责转换和优化程序，不等于运行时调度器。
-   ISA 是硬件指令集，不等于 GPU 微架构。
-   GPU 性能分析是用证据定位瓶颈，不是单纯观察 GPU 利用率。

------------------------------------------------------------------------

# 第二部分：GPU 硬件与执行模型（主线基础）

## 3. GPU 为什么适合并行计算

### 3.1 CPU 与 GPU 的设计取向

-   CPU 更强调单线程延迟、复杂控制流、分支预测和通用任务处理。
-   GPU 更强调吞吐量，通过大量并行执行隐藏访存和指令延迟。
-   GPU 的优势不意味着所有任务都适合
    GPU：小任务、串行依赖强的任务、频繁启动 Kernel
    的任务，可能无法充分利用 GPU。

需要建立的概念：

-   Latency：完成一次任务需要多久。
-   Throughput：单位时间完成多少任务。
-   Parallelism：可同时执行的工作量。
-   Latency Hiding：当一组线程等待数据或指令结果时，调度其他可运行线程。
-   SIMT：单条指令作用于多个线程的执行模型。
-   SIMD：单条指令对多个数据元素执行相同操作的硬件或编程抽象。

不要把 SIMT、SIMD、线程、Lane、Wavefront
当成完全相同的概念。它们处于不同抽象层次。

## 4. AMD GPU 的计算组织

需要理解以下概念之间的关系：

``` text
GPU
 └── Compute Unit (CU)
      ├── 执行管线 / SIMD 资源
      ├── Scalar 与 Vector Register File
      ├── Local Data Share (LDS)
      ├── Cache 与访存接口
      └── 多个可驻留的 Wavefront
             └── 多个 Lane / Work-item
```

  -------------------------------------------------------------------------------------------------
  概念                    含义                         为什么重要
  ----------------------- ---------------------------- --------------------------------------------
  GPU                     整个加速器设备               容纳大量并行计算资源

  CU（Compute Unit）      GPU 的核心计算组织单元       Kernel 的线程组会被分配到 CU 上执行

  SIMD                    向量化执行资源               决定一类指令如何并行处理数据

  Wavefront               一组协同执行的 Work-item     影响线程调度、访存合并和分支行为

  Lane                    Wavefront 中的执行通道       影响数据到线程的映射

  Work-item               GPU 上的逻辑执行实例         执行 Kernel 中的单个线程工作

  Work-group              一组可协作的 Work-item       影响同步、LDS 使用和 CU 资源占用

  VGPR                    Vector General-Purpose       保存向量线程数据，使用量会影响并发驻留能力
                          Register                     

  SGPR                    Scalar General-Purpose       保存 Wavefront 共享的标量状态等信息
                          Register                     

  LDS                     Local Data Share             CU 内可由 Work-group 协作访问的片上存储

  Matrix Core / MFMA      矩阵计算相关硬件能力与指令   加速矩阵乘法等密集计算
  -------------------------------------------------------------------------------------------------

注意：

1.  AMD 不同 GPU 架构的资源组织和指令能力并不完全相同。
2.  Wavefront 的宽度、寄存器容量、LDS 容量、矩阵指令能力都应以目标 GPU
    架构和编程模式为准，不要把某一代 GPU 的数字当成通用常数。
3.  CU 可以粗略类比 NVIDIA SM，但两者不是完全相同的硬件单元。
4.  数据中心 AI 加速器应重点关注 CDNA 产品线；RDNA 更偏图形与通用 GPU
    产品线，但也在扩展 AI 计算能力。

## 5. GPU 的存储层次

GPU 性能问题中，数据移动经常比算术运算更值得关注。

从线程私有数据到设备外部显存，建立以下概念：

  ---------------------------------------------------------------------------------
  存储层次                典型作用                       关注点
  ----------------------- ------------------------------ --------------------------
  VGPR / SGPR             线程或 Wavefront               寄存器压力、Spill
                          执行状态与临时数据             

  LDS                     CU 内 Work-group 共享数据      数据复用、同步、Bank
                                                         Conflict

  L0 / L1 Cache           近端缓存，具体组织依架构而定   局部性、缓存命中

  L2 Cache                更大范围的片上缓存             跨 CU 数据复用、缓存行为

  HBM / GDDR              设备主存储                     带宽、访问延迟、访问模式

  Host Memory             CPU 侧内存                     PCIe
                                                         或其他互联传输、Pinned
                                                         Memory
  ---------------------------------------------------------------------------------

需要理解的关键概念：

-   **带宽（Bandwidth）：** 单位时间可传输的数据量。
-   **延迟（Latency）：** 一次数据访问从发起到可用所需的时间。
-   **Coalescing：** 多个线程的访存请求能否合并为较少的内存事务。
-   **Bank Conflict：** 多个并发访问落到 LDS 同一 Bank
    的不同地址，可能导致访问串行化。
-   **Data Reuse：** 数据被加载后能否在片上重复使用。
-   **Register Spill：**
    寄存器需求超过可有效分配的资源时，部分值可能被放到更慢的存储层次。
-   **Memory Locality：** 空间局部性与时间局部性。
-   **DMA：** 在设备或存储层次之间搬运数据的机制。

要形成一个重要认识：

> 高性能 Kernel
> 通常不只是减少计算量，还要减少不必要的数据搬运，并让必要的数据尽可能在合适的存储层次中复用。

## 6. GPU 并发、同步与资源约束

需要理解：

-   Kernel Launch：CPU 如何提交 GPU 计算任务。
-   Stream：一条有序的异步工作队列。
-   Event：用于记录和建立异步任务依赖。
-   Barrier：线程组内的同步机制。
-   Atomic Operation：对共享状态执行不可分割的更新。
-   Memory Fence：约束不同内存操作的可见性与顺序。
-   Race Condition：并发访问缺少正确同步，导致结果依赖执行时序。
-   Divergence：同一执行组中的线程走不同控制流路径。
-   Occupancy：活跃 Wavefront 数量相对于硬件上限的比例。
-   Latency Hiding：利用其他可运行 Wavefront 隐藏等待时间。

**特别注意 Occupancy：**

Occupancy 高不等于性能一定高。它只是衡量资源允许多少 Wavefront
同时驻留，不直接等价于执行单元利用率。某些矩阵计算密集型 Kernel 即使
Occupancy 不高，也可能充分利用计算管线。

需要理解 Occupancy 与以下因素的关系：

-   每个线程的 VGPR 使用量；
-   每个 Work-group 的 LDS 使用量；
-   Work-group 大小；
-   CU 的寄存器、LDS 和 Wavefront 槽位上限；
-   Kernel 的计算和访存特征。

------------------------------------------------------------------------

# 第三部分：Kernel 与性能优化（近期核心能力）

## 7. Kernel 是什么

Kernel 是在 GPU
上执行的一段并行程序。它通常将一个算子的计算工作拆分给大量
Work-item，并组织这些工作访问数据、执行计算、同步和写回结果。

理解 Kernel 时，始终从四个角度思考：

1.  **计算：** 每个线程或线程组负责什么数学运算？
2.  **数据：** 每个线程读取和写入哪些地址？
3.  **映射：** 数据元素如何分配给 Lane、Wavefront、Work-group 和 CU？
4.  **资源：** 需要多少寄存器、LDS、访存事务和同步操作？

## 8. Kernel 设计的常见模式

  ----------------------------------------------------------------------------------------
  模式                    概念                                     常见应用
  ----------------------- ---------------------------------------- -----------------------
  Elementwise             每个元素独立计算                         Add、Activation

  Reduction               多个元素归约为较少结果                   Sum、Max、Softmax

  Tiling                  将大问题划分为小块                       GEMM、Attention

  Data Layout             定义逻辑数据到线程和存储位置的映射       GEMM、Attention

  Vectorization           一次处理多个数据元素                     访存和算术优化

  Fusion                  将多个算子合并，减少中间结果与启动开销   Bias +
                                                                   Activation、Norm +
                                                                   Residual

  Pipeline                让数据搬运与计算形成流水                 GEMM、Attention

  Double Buffering        使用多缓冲重叠数据准备与计算             访存密集型计算

  Reduction Tree          分层合并局部结果                         Softmax、Norm、统计量

  Persistent Kernel       让 Kernel 长时间驻留并循环处理任务       某些调度和推理场景
  ----------------------------------------------------------------------------------------

这里要区分：

-   **算子融合**是图或计算层面的优化意图。
-   **Kernel Fusion**是将多个计算步骤放进同一个 Kernel 实现。
-   **Tiling**不只是把矩阵切小，还涉及数据布局、线程映射和片上资源分配。

## 9. GPU 性能分析的基本框架

性能优化不能从"我觉得这里慢"开始，而应从可验证的瓶颈假设开始。

### 9.1 两类典型瓶颈

**Compute-bound（计算受限）**

-   计算吞吐接近硬件可提供的上限；
-   访存不是主要限制；
-   需要关注矩阵计算单元利用率、指令效率、数据类型和计算映射。

**Memory-bound（访存受限）**

-   数据搬运限制了计算速度；
-   需要关注 HBM 带宽、Cache 命中、Coalescing、数据复用和访存延迟；
-   即使算术单元很多，也可能因为等数据而无法充分工作。

真实 Kernel
也可能受限于启动开销、同步、指令依赖、寄存器压力、通信或多个因素的组合。

### 9.2 Roofline Model

Roofline 模型用于建立计算吞吐与内存带宽之间的关系。

\[ P `\leq `{=tex}`\min`{=tex}(P\_{`\text{peak}`{=tex}},
B\_{`\text{memory}`{=tex}}`\times `{=tex}I) \]

其中：

-   (P)：可达到的计算性能；
-   (P\_{`\text{peak}`{=tex}})：硬件理论峰值计算性能；
-   (B\_{`\text{memory}`{=tex}})：内存带宽；
-   (I)：Arithmetic Intensity，即每搬运一个字节对应的算术操作数。

直观理解：

-   Arithmetic Intensity 低：更容易受内存带宽限制。
-   Arithmetic Intensity 高：更有机会受计算吞吐限制。
-   优化方向取决于 Kernel 当前处于 Roofline 的哪个区域。

### 9.3 性能分析要看哪些指标

  指标                                想回答的问题
  ----------------------------------- ------------------------------
  Kernel Duration                     Kernel 实际运行多久？
  Achieved Bandwidth                  实际使用了多少内存带宽？
  FLOPs / Throughput                  计算吞吐达到什么水平？
  Occupancy                           有多少 Wavefront 能够驻留？
  VGPR / SGPR Usage                   寄存器资源是否构成约束？
  LDS Usage                           片上共享存储是否限制并发？
  Cache Hit Rate                      数据是否有效地被缓存复用？
  Memory Transactions                 访存是否合并、是否存在浪费？
  Stall / Wait                        执行管线为什么在等待？
  Launch / Synchronization Overhead   启动与同步开销是否占主导？

**不要把 GPU Utilization 一个数字当成完整的性能结论。**
利用率、Occupancy、计算吞吐和带宽利用率回答的是不同问题。

### 9.4 Benchmark 的基本原则

即使当前阶段不做实战，也要先理解可信 Benchmark 的条件：

-   区分冷启动、编译时间和稳定运行时间；
-   区分 Kernel 延迟与端到端延迟；
-   进行 Warm-up；
-   正确处理异步执行和同步；
-   控制输入 Shape、Batch、数据类型和测试环境；
-   多次测量并观察分布，不只报告单次最好成绩；
-   同时检查数值正确性；
-   比较相同工作负载和相同精度要求。

------------------------------------------------------------------------

# 第四部分：把 GPU 性能知识连接到大模型

## 10. 必须理解的六类 AI 算子

### 10.1 GEMM（矩阵乘法）

核心数学形式：

\[ C = A `\times `{=tex}B \]

重点理解：

-   M、N、K 三个维度；
-   Matrix Tiling；
-   数据复用；
-   Matrix Core / MFMA；
-   FP16、BF16、FP8 等数据类型；
-   Accumulation Precision；
-   寄存器与 LDS 的使用；
-   计算吞吐与访存带宽的平衡。

GEMM 是理解 GPU 矩阵计算能力的基础，也是理解 Transformer 线性层和 MoE
专家计算的基础。

### 10.2 Attention

核心计算由 Query、Key、Value 组成：

\[
Attention(Q,K,V)=Softmax`\left`{=tex}(`\frac{QK^T}{\sqrt{d}}`{=tex}`\right`{=tex})V
\]

重点理解：

-   Q、K、V 的 Shape；
-   Attention Head 与 Head Dimension；
-   Prefill 与 Decode 的区别；
-   Softmax 的数值稳定性；
-   Attention 中间矩阵的存储成本；
-   FlashAttention 如何减少 HBM 与片上存储之间的数据搬运；
-   Attention Kernel 的数据分块和复用。

### 10.3 KV Cache 与 PagedAttention

重点理解：

-   KV Cache 为什么能够避免重复计算历史 Token 的 Key、Value；
-   Prefill 如何生成并写入 KV Cache；
-   Decode 如何读取历史 KV Cache；
-   KV Cache 的容量、布局、Block 和 Block Table；
-   PagedAttention 如何通过分页管理非连续 KV Block；
-   Sequence Length、Batch Size 和并发请求如何影响访存；
-   Sliding Window 如何改变有效上下文范围。

**需要形成的判断：** Decode 阶段经常会受到 KV Cache
读取带宽和访存模式影响，但实际瓶颈取决于模型结构、Batch、上下文长度、硬件和
Kernel 实现，不能简单地认为所有 Decode 都是 Memory-bound。

### 10.4 RMSNorm、LayerNorm 与 RoPE

重点理解：

-   Reduction；
-   Elementwise；
-   数据复用；
-   访存与算术比例；
-   算子融合；
-   精度和数值稳定性。

这些算子看起来计算简单，但可能因为数据搬运和 Kernel Launch
开销而影响端到端性能。

### 10.5 MoE

重点理解：

-   Router / Gating；
-   Top-K Expert Selection；
-   Token Dispatch；
-   Grouped GEMM；
-   Expert Load Balance；
-   All-to-All Communication；
-   通信与计算重叠。

MoE 不只是多个 GEMM 的组合，它还包含动态路由、负载不均衡和跨 GPU 通信。

### 10.6 Quantization

重点理解：

-   FP32、FP16、BF16、FP8、INT8、INT4；
-   Weight Quantization 与 Activation Quantization；
-   Scale、Zero Point；
-   Quantize / Dequantize；
-   Accumulation Precision；
-   低精度计算对吞吐、带宽和精度的影响。

量化不等于单纯减少存储：反量化开销、数据布局和硬件指令支持都会影响实际收益。

------------------------------------------------------------------------

# 第五部分：AMD GPU 软件生态与框架集成

## 11. ROCm、HIP 与 CUDA 的关系

需要明确三个层次：

-   **ROCm：** AMD 面向 GPU 计算的软件平台和生态。
-   **HIP：** AMD GPU 编程模型、语言扩展和运行时 API，提供类似 CUDA
    的编程体验。
-   **AMDGPU Compiler / LLVM：** 负责将设备代码编译为 AMD GPU
    可执行代码。

HIP 不是 ROCm 的同义词；ROCm 也不只是一个 Kernel API。

## 12. 需要认识的 AMD 软件组件

  ---------------------------------------------------------------------------------
  组件                    主要职责                应该建立的认识
  ----------------------- ----------------------- ---------------------------------
  HIP                     GPU 编程与运行时接口    如何组织 Host/Device 代码和
                                                  Kernel 执行

  ROCm                    GPU 软件平台            编译、运行、库、工具和驱动生态

  rocBLAS                 BLAS 与矩阵计算库       标准矩阵计算的高性能实现

  hipBLASLt               高性能矩阵乘法接口      更灵活的矩阵计算与算法选择

  MIOpen                  深度学习算子库          常见神经网络算子实现

  CK（Composable Kernel） 组合式高性能 GPU Kernel 通过模板和组件组织底层算子
                          库                      

  AITER                   AMD AI 算子库           面向训练和推理的高性能算子集合

  Triton                  GPU Kernel              以较高抽象表达 GPU 并行计算
                          编程语言与编译器        

  RCCL                    多 GPU 集合通信库       AllReduce、AllGather 等通信操作

  ROCprofiler-SDK         性能分析基础设施        Trace、性能计数器和硬件行为分析
  ---------------------------------------------------------------------------------

注意：

-   CK 与 NVIDIA CUTLASS 可以做功能层面的类比，但不是完全等价的实现。
-   AITER 可以包含不同后端实现，例如 Triton、CK 和手工优化代码。
-   一个框架算子可能调用算子库，也可能走自定义 Kernel 或其他编译路径。
-   不要假设每个 PyTorch 算子都经过同一条固定的软件调用链。

## 13. PyTorch 到 AMD GPU 的概念调用链

建议用下面的方式理解：

``` text
Python Model
    |
    v
PyTorch API
    |
    v
ATen Operator / Dispatcher
    |
    +----> 已有算子库
    |
    +----> 自定义 HIP Kernel
    |
    +----> Triton / 编译器生成的 Kernel
    |
    v
HIP Runtime / ROCm Runtime
    |
    v
GPU Kernel Dispatch
    |
    v
AMD GPU
```

这里的分支是概念性表示，真实路径由算子、框架版本、后端和运行配置决定。

需要掌握的概念：

-   ATen：PyTorch 的核心张量与算子实现层。
-   Dispatcher：根据设备、数据类型、布局等选择算子实现。
-   Backend：某种设备的具体执行实现。
-   Custom Operator：框架中注册的自定义算子。
-   Runtime：负责设备资源、内存、任务提交和同步。
-   Operator Library：封装经过优化的算子实现。

------------------------------------------------------------------------

# 第六部分：多 GPU 与多节点计算

## 14. Scale-up 与 Scale-out

  方向        含义                 主要问题
  ----------- -------------------- ----------------------------
  Scale-up    单机内增加 GPU       GPU 之间如何高效交换数据
  Scale-out   多台服务器组成集群   网络通信、同步和分布式调度

需要理解的硬件与软件概念：

-   PCIe；
-   AMD Infinity Fabric / GPU 互联；
-   RDMA；
-   GPU Direct RDMA；
-   RCCL；
-   Network Topology；
-   Collective Communication；
-   Communication / Computation Overlap。

## 15. 必须认识的集合通信

  ---------------------------------------------------------------------------
  通信操作                基本含义                   常见场景
  ----------------------- -------------------------- ------------------------
  AllReduce               聚合各 GPU                 数据并行梯度同步
                          数据，并把结果分发给所有   
                          GPU                        

  AllGather               收集各 GPU                 张量并行、分片参数聚合
                          的数据并分发给所有 GPU     

  ReduceScatter           先聚合，再将结果分片分发   分片梯度与参数同步

  All-to-All              每个 GPU 向其他 GPU        MoE Token Dispatch
                          交换不同数据               
  ---------------------------------------------------------------------------

理解多 GPU 性能时，不能只看单个 Kernel 的速度。还要分析：

-   通信量；
-   通信拓扑；
-   消息大小；
-   通信延迟；
-   链路带宽；
-   同步等待；
-   计算与通信能否重叠。

这部分在第一轮概念学习中属于第二优先级，不需要先深入通信库实现。

------------------------------------------------------------------------

# 第七部分：编译器基础与 MLIR（长期差异化能力）

## 16. 先理解编译器在解决什么问题

编译器将一种程序表示转换为另一种程序表示，并在转换过程中进行分析和优化。

一个简化的编译流程：

``` text
源程序 / 模型图
      |
      v
前端解析与语义分析
      |
      v
中间表示 IR
      |
      v
优化与分析 Pass
      |
      v
Lowering 到更低层 IR
      |
      v
LLVM IR / 目标相关 IR
      |
      v
指令选择、寄存器分配、指令调度
      |
      v
目标机器代码
```

核心概念：

-   Frontend：理解输入语言或模型格式。
-   IR（Intermediate Representation）：编译器内部使用的程序表示。
-   Pass：针对 IR 执行分析或转换的编译阶段。
-   Optimization：在保持语义正确的前提下改善程序。
-   Lowering：将高层抽象逐步转换为更低层、更接近目标执行方式的表示。
-   Code Generation：生成目标机器代码。
-   Runtime：负责程序执行期间的资源和任务管理。

## 17. LLVM：先建立必要的概念

重点理解：

  概念                              含义
  --------------------------------- -----------------------------------------------------
  LLVM IR                           LLVM 使用的低层中间表示
  SSA                               Static Single Assignment，每个 SSA Value 只定义一次
  Basic Block                       控制流图中的基本执行块
  Control Flow Graph                基本块及其控制流关系
  Instruction Selection             选择目标机器指令
  Register Allocation               将虚拟寄存器映射到物理寄存器
  Instruction Scheduling            安排指令执行顺序
  Backend                           面向特定硬件目标生成机器代码
  Target Triple / Target Features   描述目标平台与硬件特性

要特别理解：

> LLVM IR 不是 AMD GPU 机器指令。LLVM IR
> 还需要经过目标后端处理，才能生成对应 GPU 架构的代码。

对 AMD GPU，需要认识 LLVM AMDGPU Backend、目标架构标识（如 gfx
系列）以及 AMDGPU ISA 的基本关系。

当前阶段不需要深入 LLVM 每一种优化 Pass
的实现，也不需要从头学习编译器理论的所有分支。

## 18. MLIR 是什么

MLIR（Multi-Level Intermediate
Representation）是一个多层次中间表示基础设施。

它的核心价值是：

-   允许不同抽象层次的程序表示共存；
-   允许不同领域定义自己的 Dialect；
-   支持通过 Pass 在不同抽象层次之间转换；
-   能够表达计算图、循环、张量、内存、GPU 等不同层次的概念；
-   为从模型计算图到目标机器代码提供统一的表示和转换基础。

MLIR 不只是"另一种 LLVM IR"。它的重点在于多层抽象、可扩展 Dialect
和渐进式 Lowering。

## 19. MLIR 的核心对象

这是 MLIR 概念体系中最重要的一组词。

``` text
Module
 └── Operation
      ├── Operands
      ├── Results
      ├── Attributes
      ├── Types
      └── Regions
           └── Blocks
                └── Operations
```

  ------------------------------------------------------------------------------
  概念                                解释
  ----------------------------------- ------------------------------------------
  Operation                           MLIR
                                      的核心节点，表示一次操作或一个结构化实体

  Operand                             Operation 使用的输入 Value

  Result                              Operation 产生的输出 Value

  Value                               SSA 值，可以来自 Operation Result 或 Block
                                      Argument

  Type                                描述 Value
                                      的类型，如整数、浮点数、Tensor、MemRef

  Attribute                           编译期附着在 Operation 上的元数据或参数

  Region                              由一个或多个 Block 组成的嵌套程序区域

  Block                               包含 Block Argument 和一系列 Operation

  Module                              组织更大范围 IR 的容器

  Dialect                             一组相关 Operation、Type、Attribute
                                      和接口的命名空间与扩展机制

  Pass                                在 IR 上执行分析或转换的处理单元
  ------------------------------------------------------------------------------

### 19.1 Dialect

Dialect 是 MLIR 的可扩展机制。不同 Dialect 表示不同抽象层次或领域语义。

需要认识这些常见 Dialect：

  Dialect   主要抽象
  --------- ----------------------------
  builtin   基础 IR 结构与内置类型
  arith     算术运算
  func      函数与函数调用
  tensor    张量值语义
  linalg    结构化线性代数运算
  scf       结构化控制流，如循环和条件
  cf        更低层的控制流
  memref    显式内存引用与缓冲区
  vector    向量化运算
  gpu       GPU 相关抽象
  llvm      面向 LLVM IR 的低层表示
  rocdl     AMD GPU 相关的目标特定表示

不需要第一天就记住所有 Dialect。先理解：**Dialect
是一套领域语言；Operation 是其中的具体操作。**

### 19.2 ODS 与 TableGen

-   ODS：Operation Definition Specification。
-   TableGen：LLVM/MLIR 生态中用于声明式描述和生成代码的工具。
-   ODS 常用于描述 Operation 的输入、输出、属性、类型约束、Traits
    和文档。
-   通过生成机制减少大量重复 C++ 声明和样板代码。

### 19.3 Pass 与 Rewrite Pattern

-   Pass：一次 IR 分析或转换工作。
-   Rewrite Pattern：描述某类 IR 结构如何被匹配并替换。
-   Canonicalization：把等价或冗余表示规范化。
-   CSE：Common Subexpression Elimination，消除重复计算。
-   Fusion：将相关计算合并。
-   Tiling：将计算划分为块。
-   Bufferization：把 Tensor 风格的值语义转换为显式内存缓冲区语义。
-   Dialect Conversion：在不同 Dialect 之间执行合法性驱动的转换。

**不要把 Pass、Pattern、Dialect 混为一谈：**

-   Dialect 定义"用什么语言表达"；
-   Operation 定义"具体表达什么操作"；
-   Pattern 定义"某种结构如何被重写"；
-   Pass 组织和执行分析、重写或转换。

## 20. Lowering：连接模型、编译器和硬件的关键

Lowering 的本质是逐步降低程序抽象层次，同时保持程序语义。

例如，一个高层 Attention 算子可能经历以下概念转换：

``` text
llm.attention
      |
      v
tensor / linalg 表示
      |
      v
循环、分块与数据布局表示
      |
      v
gpu / vector 等更接近硬件的表示
      |
      v
llvm / rocdl 等目标相关表示
      |
      v
AMDGPU ISA
```

这只是示意路径。真实编译器可能保留专用算子、调用外部 Kernel
库，或使用不同的中间 Dialect。

Lowering 需要解决：

-   高层语义如何被正确表达；
-   Tensor Shape 如何变化；
-   数据布局如何映射到线程；
-   控制流如何转换；
-   内存如何分配和访问；
-   哪些优化应该在高层完成，哪些应该在低层完成；
-   如何保证转换前后的语义一致。

## 21. 动态 Shape 与符号维度

静态 Shape：

\[ X
`\in `{=tex}`\mathbb{R}`{=tex}\^{8`\times 2048`{=tex}`\times 4096`{=tex}}
\]

动态 Shape：

\[ X
`\in `{=tex}`\mathbb{R}`{=tex}\^{B`\times `{=tex}S`\times 4096`{=tex}}
\]

其中 B、S 是运行时才确定的维度。

需要掌握：

-   Static Shape：编译期已知的维度。
-   Dynamic Shape：运行时才确定的维度。
-   Symbolic Dimension：用符号表示的维度。
-   Shape Inference：推导算子输出 Shape。
-   Shape Constraint：维度之间的约束关系。
-   Shape Specialization：针对特定 Shape 生成专门实现。
-   Runtime Guard：运行时检查特定假设是否成立。
-   Dynamic Allocation：运行时根据 Shape 分配内存。

动态 Shape 带来的关键权衡：

-   越多信息在编译期确定，越容易进行静态优化；
-   越多 Shape 保持动态，程序越通用，但可能增加运行时开销或限制优化；
-   可以通过特化、Guard 和多版本 Kernel 在通用性与性能之间折中。

## 22. Triton 在这套体系中的位置

Triton 不只是一个 Python Kernel 库，它也包含编译器。

概念上可以这样理解：

``` text
Triton Kernel Source
        |
        v
Triton IR（如 TTIR）
        |
        v
Triton GPU IR（如 TTGIR）
        |
        v
LLVM IR
        |
        v
AMD GPU Backend
        |
        v
AMDGPU Machine Code
```

不同版本、后端和编译选项可能采用不同的具体 Pass 序列。

需要建立的概念：

-   Triton Language：用于表达 GPU 并行计算的语言。
-   TTIR：较高层的 Triton 中间表示。
-   TTGIR：包含 GPU 执行与布局信息的中间表示。
-   Layout：逻辑 Tensor 元素如何映射到线程、Lane 和寄存器。
-   Lowering：从 Triton 的抽象逐步转为更低层表示。
-   LLVM IR：进入 LLVM 后端的中间表示。
-   AMD Backend：面向 AMD GPU 的目标代码生成路径。

这部分是 GPU Kernel 主线与 MLIR 副线的交汇点，值得重点理解。

## 23. ONNX 与 MLIR 的关系

ONNX 是模型交换格式和计算图表示；MLIR 是编译器 IR
基础设施。二者不是同一类东西。

一个基于 ONNX 的编译器通常需要：

1.  读取 ONNX 模型与算子定义；
2.  理解图结构、Tensor 类型和 Shape；
3.  将 ONNX 图导入内部 IR 或对应 Dialect；
4.  执行图优化和算子 Lowering；
5.  转换到目标后端；
6.  生成可执行代码或运行时调用。

需要认识：

-   ONNX Operator / Opset；
-   ONNX Graph；
-   Value、Initializer；
-   Shape Inference；
-   Dynamic Dimension；
-   Control-flow Operators，例如 Loop、If；
-   ONNX Runtime；
-   ONNX-MLIR。

当前主攻 GPU 性能优化，不需要先深入 ONNX 编译器实现；但了解 ONNX
有助于未来转向模型编译器岗位。

------------------------------------------------------------------------

# 第八部分：正确性、数值与性能的统一视角

## 24. 数值正确性不是性能优化之外的附加项

GPU Kernel 优化必须同时满足：

1.  数学语义正确；
2.  并发访问正确；
3.  数值误差可接受；
4.  性能确实改善；
5.  对目标 Shape 和数据类型稳定。

需要理解的概念：

-   Floating-point Rounding；
-   Accumulation Error；
-   Non-associativity：浮点加法不满足严格结合律；
-   Mixed Precision；
-   Determinism；
-   Race Condition；
-   Atomic Operation；
-   Memory Ordering；
-   Deadlock；
-   Out-of-bounds Access；
-   Numerical Tolerance。

例如，改变 Reduction
的并行树结构可能改变浮点加法顺序，从而产生微小数值差异。性能更好的实现不一定逐位等价，但必须满足定义好的正确性标准。

你对 GPU 并发正确性和 TIRx-harness
的关注，可以在这一部分形成差异化理解：**Kernel
不仅要快，还必须在并发执行和不同调度条件下保持正确。**

------------------------------------------------------------------------

# 第九部分：建议学习顺序与阶段验收

## 25. 八周概念学习安排

以下是概念学习建议，不包含编码作业。每周重点是建立概念关系、读懂技术文档和能够用自己的话解释。

  ---------------------------------------------------------------------------------------------------------------------------------------------
  周次              主题              必须建立的概念                                                     阶段验收
  ----------------- ----------------- ------------------------------------------------------------------ --------------------------------------
  第 1 周           GPU 硬件架构      CU、Wavefront、Lane、VGPR、SGPR、LDS、HBM、CDNA/RDNA               能解释 GPU 的计算组织和存储层次

  第 2 周           GPU 执行模型      Work-item、Work-group、Kernel、Stream、Event、Barrier、Occupancy   能解释一个 Kernel 如何被 GPU 调度执行

  第 3 周           Kernel 设计       Tiling、Layout、Coalescing、Reduction、Fusion、Pipeline            能解释常见 Kernel 优化手段解决什么问题

  第 4 周           性能模型          Roofline、Arithmetic                                               能根据指标提出合理的性能瓶颈假设
                                      Intensity、Compute-bound、Memory-bound、Profiler                   

  第 5 周           大模型算子        GEMM、Attention、KV Cache、PagedAttention、MoE、Quantization       能解释典型大模型算子的计算与访存特征

  第 6 周           AMD 软件栈        ROCm、HIP、CK、AITER、Triton、PyTorch、RCCL                        能画出 PyTorch 到 AMD GPU 的主要调用链

  第 7 周           编译器基础        Compiler Pipeline、IR、SSA、LLVM、Backend、Codegen                 能解释程序如何从 IR 变成机器代码

  第 8 周           MLIR 与动态 Shape Dialect、Operation、Region、Block、Pass、Lowering、ODS、Symbolic   能解释 MLIR 如何承载和转换模型计算语义
                                      Shape                                                              
  ---------------------------------------------------------------------------------------------------------------------------------------------

如果某一周没有真正理解，不必为了赶进度进入下一周。尤其是第 1 至第 4
周，是后续所有 GPU 性能知识的基础。

## 26. 学习优先级

### P0：必须建立扎实的概念

-   GPU 执行模型；
-   CU、Wavefront、VGPR、SGPR、LDS、HBM；
-   GPU 存储层次；
-   Occupancy 与 Latency Hiding；
-   Kernel、Tiling、Layout、Coalescing；
-   Roofline 与 Compute-bound / Memory-bound；
-   GEMM、Attention、KV Cache；
-   ROCm、HIP、PyTorch 调用链；
-   IR、LLVM、MLIR 的基本关系。

### P1：需要形成系统理解

-   CK、AITER、Triton；
-   MFMA 与矩阵计算；
-   Fusion、Pipeline、Double Buffering；
-   ROCprofiler-SDK；
-   RCCL 与多 GPU 通信；
-   MLIR Dialect、ODS、Pass、Dialect Conversion；
-   Dynamic Shape、Shape Inference、Specialization。

### P2：先认识，不急于深入

-   AMDGPU ISA 的具体指令细节；
-   LLVM 各种优化 Pass 的内部算法；
-   芯片 RTL 与微架构设计；
-   完整 ONNX 编译器实现；
-   多节点通信库的底层协议细节。

------------------------------------------------------------------------

# 第十部分：概念框架是否真正搭起来了

## 27. 自我检查清单

进入实战阶段前，建议能够不依赖资料回答下面的问题。

### A. GPU 硬件与执行

-   [ ] CU、Wavefront、Lane、Work-group 分别是什么？
-   [ ] VGPR、SGPR、LDS、L1/L2、HBM 分别解决什么问题？
-   [ ] Occupancy 为什么会受到寄存器和 LDS 使用量影响？
-   [ ] Occupancy 高为什么不一定意味着性能高？
-   [ ] GPU 如何通过多个 Wavefront 隐藏访存延迟？
-   [ ] CDNA 与 RDNA 的定位有什么区别？

### B. Kernel 与性能

-   [ ] 算子、Kernel、算子库有什么区别？
-   [ ] Tiling 为什么能提高数据复用？
-   [ ] Coalescing 与 LDS Bank Conflict 有什么区别？
-   [ ] Compute-bound 和 Memory-bound 如何区分？
-   [ ] Roofline 模型表达了什么关系？
-   [ ] 为什么减少 HBM 数据搬运经常能提升性能？
-   [ ] Kernel Fusion 可能减少哪些开销，又可能带来什么代价？

### C. 大模型计算

-   [ ] Prefill 与 Decode 的计算特征有什么区别？
-   [ ] KV Cache 为什么能减少重复计算？
-   [ ] PagedAttention 解决了什么内存管理问题？
-   [ ] FlashAttention 为什么关注片上数据复用？
-   [ ] MoE 为什么可能受到 All-to-All 通信和负载不均衡影响？
-   [ ] 低精度计算为什么既可能提高性能，也可能影响数值结果？

### D. AMD 软件生态

-   [ ] ROCm、HIP、LLVM 分别是什么？
-   [ ] HIP Kernel 与 Triton Kernel 有什么区别？
-   [ ] CK、AITER、rocBLAS、RCCL 分别负责什么？
-   [ ] PyTorch Dispatcher 在调用链中处于什么位置？
-   [ ] ROCprofiler-SDK 能提供什么证据？

### E. 编译器与 MLIR

-   [ ] IR 为什么存在？
-   [ ] LLVM IR 与机器指令有什么区别？
-   [ ] MLIR 为什么叫 Multi-Level IR？
-   [ ] Dialect、Operation、Type、Attribute、Region、Block 分别是什么？
-   [ ] Pass 与 Rewrite Pattern 有什么区别？
-   [ ] Lowering 为什么通常分多个层次？
-   [ ] ODS 和 TableGen 解决什么问题？
-   [ ] Dynamic Shape 为什么会增加编译器复杂度？
-   [ ] Triton 与 LLVM/MLIR 的关系是什么？

**建议的进入实战标准：** P0 问题能够独立解释；P1
问题能够说明概念、上下游关系和主要用途；不要求背诵 API、Pass
名称或硬件参数。

------------------------------------------------------------------------

# 第十一部分：权威学习资料

优先阅读官方文档和项目源码。不要一开始就大量收集零散博客。

## 28. AMD GPU / HIP / ROCm

1.  [HIP Programming
    Model](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html)\
    GPU Host/Device 模型、线程组织、内存模型和执行方式。

2.  [Understanding GPU
    Performance](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html)\
    Occupancy、寄存器压力、访存、性能指标和优化思路。

3.  [HIP
    Documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/)\
    HIP 编程、硬件实现、编译器、性能指南和调试。

4.  [ROCprofiler-SDK](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)\
    GPU Trace、硬件性能计数器和性能分析基础设施。优先认识
    ROCprofiler-SDK 与 rocprofv3；不要把旧版 rocprof/rocprofv2
    当成长期学习重点。

## 29. AMD 算子库与 Kernel

1.  [ROCm/AITER](https://github.com/ROCm/aiter)\
    AMD 面向 AI 训练与推理的高性能算子库，适合观察实际 Kernel 生态。

2.  [ROCm/Composable Kernel](https://github.com/ROCm/composable_kernel)\
    了解 AMD GPU 上的组合式算子设计和底层实现。

3.  [Triton](https://github.com/triton-lang/triton)\
    了解 GPU Kernel DSL、编译器 IR 和 AMD 后端。

4.  [PyTorch HIP
    Semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)\
    理解 PyTorch 如何在 ROCm/HIP 环境下运行。

## 30. LLVM / MLIR

1.  [MLIR Language Reference](https://mlir.llvm.org/docs/LangRef/)\
    MLIR 核心概念的权威参考。

2.  [MLIR Tutorials](https://mlir.llvm.org/docs/Tutorials/)\
    从 Toy Tutorial、IR 结构到 Pass 和 Dialect。

3.  [Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)\
    理解 Dialect 的设计方式。

4.  [Operation Definition
    Specification](https://mlir.llvm.org/docs/DefiningDialects/Operations/)\
    理解 ODS、Operation、TableGen。

5.  [Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)\
    理解 Lowering 和不同 Dialect 之间的转换机制。

6.  [LLVM Language Reference](https://llvm.org/docs/LangRef.html)\
    理解 LLVM IR、SSA、指令和控制流。

## 31. ONNX 与模型编译（第二阶段再深入）

1.  [ONNX Documentation](https://onnx.ai/onnx/)\
    模型交换格式、Graph 和 Operator。

2.  [ONNX Shape
    Inference](https://onnx.ai/onnx/repo-docs/ShapeInference.html)\
    Shape 推导与动态维度。

3.  [ONNX-MLIR](https://github.com/onnx/onnx-mlir)\
    观察 ONNX 图如何进入 MLIR 编译器体系。

------------------------------------------------------------------------

# 第十二部分：学习时始终使用同一套思考模板

## 32. 六问法：把零散概念连接起来

学习任何一个技术概念时，都尝试回答：

1.  **它是什么？** 给出准确的定义。
2.  **它位于哪一层？** 模型、框架、Kernel、编译器、指令还是硬件？
3.  **它解决什么问题？** 为什么系统需要它？
4.  **它依赖什么？** 上游输入是什么，需要哪些硬件或软件能力？
5.  **它影响什么？**
    对正确性、延迟、吞吐、带宽、显存或可移植性有什么影响？
6.  **如何验证？** 应该观察什么指标、IR、指令、Trace 或测试结果？

例如，学习 LDS 时，不应只记住"LDS 是共享内存"，而应该继续追问：

-   哪些线程可以访问同一块 LDS？
-   LDS 与 VGPR、L1、L2、HBM 的关系是什么？
-   为什么把数据从 HBM 搬到 LDS 可能提高数据复用？
-   LDS 使用量为什么可能降低 Occupancy？
-   什么是 Bank Conflict？
-   哪类 Kernel 值得使用 LDS？

用同样的六问法学习 Wavefront、MFMA、Tiling、Triton Layout、MLIR Dialect
和 Lowering，最终才能形成可迁移的知识体系。

------------------------------------------------------------------------

# 最终知识框架

把整条路线浓缩成一句话：

> **模型定义计算，框架组织计算，Kernel
> 映射计算，编译器转换和优化计算，GPU 硬件执行计算，Profiler
> 提供证据，正确性测试保证结果可信。**

你的学习顺序应当是：

``` text
GPU 硬件架构
      |
      v
GPU 执行与存储模型
      |
      v
Kernel 设计与性能模型
      |
      v
GEMM / Attention / KV Cache / MoE
      |
      v
ROCm / HIP / CK / AITER / Triton
      |
      +----------------------+
      |                      |
      v                      v
性能分析与优化          编译器基础
                             |
                             v
                       LLVM IR
                             |
                             v
                           MLIR
                             |
                             v
                  Dialect / Pass / Lowering
                             |
                             v
                  动态 Shape 与模型编译
                             |
                             v
                  AI 加速器软硬件协同设计
```

**当前阶段只需要完成概念学习和自我检查，不需要急着租 GPU、安装
ROCm、编写 Kernel 或提交 PR。** 等 P0
概念真正建立起来，再根据薄弱环节制定实战项目，避免把时间花在没有知识框架支撑的工具操作上。
