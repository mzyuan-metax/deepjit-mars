# Mars HTHPCC 上 GEMM 与注意力算子性能对比报告（hcBLAS = 100% 归一化）

> 2026-12-22，真卡（2×Mars GPU，HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars，tilelang 0.1.13+mars，tileops 0.1.0+mars，flash_attn 2.6.3 / flash_attn_3 3.0.0）
> **GEMM 基准 = hcBLAS**（hcPyTorch `torch.matmul`，`a@b.T`）；GEMM 表所有非 hcBLAS 实现以 **hcBLAS 百分比** 表示（括号内为绝对 TFLOPS）。注意力算子为另一算域，单列对比。

## 1. BF16 GEMM 对比（A@B^T，hcBLAS=100%）

| 形状 (M×N×K) | hcBLAS (基准) | hctlassEx BF16 | hcTriton | TileLang | DeepGEMM 原生 | DeepGEMM(DeepJIT 版) |
|---|---|---|---|---|---|---|
| 512³ | 23.1 (100%) | 14.5 (62.8%) | 13.7 (59.3%) | 5.0 (21.6%) | 5.2 (22.5%) | 6.0 (26.0%) |
| 1024³ | 88.9 (100%) | 84.0 (94.5%) | 31.3 (35.2%) | 22.1 (24.9%) | 30.1 (33.9%) | 30.0 (33.7%) |
| 2048³ | 129.2 (100%) | 130.0 (100.6%) | 68.1 (52.7%) | 30.1 (23.3%) | 117.7 (91.1%) | 68.1 (52.7%) |
| 4096³ | 194.5 (100%) | 193.7 (99.6%) | 84.9 (43.7%) | 39.4 (20.3%) | **176.1 (90.5%)** | **115.2 (59.2%)** |
| 4096×4096×14336 | 198.1 (100%) | 202.2 (102.1%) | 88.7 (44.8%) | 34.4 (17.4%) | **194.9 (98.4%)** | **116.5 (58.8%)** |
| 2048×7168×2048 | 166.5 (100%) | 173.3 (104.1%) | 79.9 (48.0%) | 39.3 (23.6%) | **161.1 (96.8%)** | **95.9 (57.6%)** |
| 8192³ | 225.1 (100%) | 202.3 (89.9%) | 88.6 (39.4%) | 40.3 (17.9%) | **215.2 (95.6%)** | **121.0 (53.8%)** |

**几何平均（7 形状）**：hctlassEx 92.2% · DeepGEMM 原生 **66.5%** · DeepGEMM(DeepJIT 版) 46.9% · hcTriton 45.6% · TileLang 21.1%。

> - **DeepGEMM 原生** = deep-gemm-mars v0.5.0 的 `bf16_gemm_nt`（执行层为 `torch.matmul` = hcBLAS），故其 90–98% hcBLAS 的结果即“hcBLAS 路径 + Python 包装开销”（4096³ 0.7807 ms vs hcBLAS 0.7067 ms）
> - **DeepGEMM(DeepJIT 版)** = 同一 API 经 `deep_jit` 扩展走 JIT HPCC kernel（`backend='deepjit'`）；当前最优形态：256×128×64 单 shared 缓冲 + 寄存器双缓冲 + kernel 句柄缓存（4096³ 115.2 TFLOPS）
> - TileLang = `examples/gemm/example_gemm.py` 的 BF16 变体（5 配置扫描最优，block 128×128×32, num_stages=3）
> - hctlassEx = `FusedMoeGEMM` 单专家（topk=1）稠密 BF16 代理（其 `ScaledGEMM` 无 BF16 入口）

### 为什么 DeepGEMM 原生明显高于 DeepJIT 版？

**两者不是同一执行路径**：

1. **原生版不是 JIT kernel**：deep-gemm-mars v0.5.0 是纯 Python API 层（无 JIT、无 native 扩展），`bf16_gemm_nt` 直接调用 `torch.matmul` = **hcBLAS 厂商库**。因此它本质上是「hcBLAS 路径 + Python 包装开销」，4096³ 0.7807 ms vs hcBLAS 0.7067 ms（包装开销约 0.074 ms ≈ 10%），故为 90.5% hcBLAS；形状越大包装占比越小（8192³ 95.6%、14336 形状 98.4%），小形状被包装拖累（512³ 仅 22.5%）。
2. **DeepJIT 版是自研 kernel**：同一 API 经 `deep_jit` 扩展走 htcc 编译的 wmma BF16 kernel（256×128×64、16 warps、PAD=4、单 shared 缓冲 + 寄存器双缓冲、4×32-bit 共享写、向量化 epilogue、kernel 句柄缓存），4096³ 115.2 TFLOPS = 59.2% hcBLAS（独立 sweep 峰值 116.1）。
3. **差距（约 1.7–1.9×）在 kernel 微架构，不在 JIT 运行时**：
   - hcBLAS/hctlass 用 128×128×64 多级流水 + 跨 warp 预载 + cute 布局；自研已做到 BK=64 单缓冲寄存器双缓冲（115 TFLOPS），继续加深（4-stage）反而更慢（32.1 TFLOPS）
   - 无硬件 async copy：`__builtin_htc_ldg_b128_bsm` 在 stride 不等时地址错位（带 pad 不可用），寄存器级 `load_global_async128` 可用但 107.4 TFLOPS 与 v18 持平
   - 输出写仅部分向量化（v20 共享暂存 + 16B 写，+1.9%）
4. **一句话**：原生版 = 厂商 BLAS 的代理，DeepJIT 版 = 我们用 JIT 基础设施手写的 kernel；前者接近 hcBLAS 是“应该的”，后者的价值在于**无厂商库依赖、可按形状特化、可 JIT 分发**，当前达到 hcBLAS 的 59.2%（4096³）、8192³ 53.8%、2048×7168×2048 57.6%、4096×4096×14336 58.8%。

## 2. 注意力算子对比（BF16，非因果，`b=1, h=16/32, d=128`，FLOPs = 4·b·s²·h·d）

> 2026-12-22 第二轮调优后（hcTriton 与 fa2/fa3-DeepJIT 从 3/7.7 提升到 31/15.8）

| 实现 | s=1024 h=16 | s=2048 h=16 | s=4096 h=16 | s=4096 h=32 |
|---|---|---|---|---|
| 原生（torch SDPA） | 57.7 | 86.2 | 90.1 | 92.2 |
| FA2（flash_attn 2.6.3） | 61.1 | 86.6 | 90.6 | 91.8 |
| FA3（flash_attn_3 3.0.0 厂商 wheel） | 61.6 | 94.8 | **121.2** | **124.3** |
| hcTriton | 17.9 | 24.6 | 31.3 | 31.3 |
| TileLang（MHA fwd example） | 5.9 | 7.1 | 7.2 | 7.2 |
| fa2-DeepJIT | 10.8 | 13.9 | **15.8** | **16.0** |
| fa3-DeepJIT | 10.9 | 14.1 | 14.7 | 14.9 |

**结论与可行性说明**：
1. **可行**：7 个候选实现均可在 Mars 上跑出数据（TileOps 按要求不列入）。数值门控：native/FA2/FA3 maxdiff 0（对齐 SDPA），hcTriton 0.001–0.002，TileLang 0.0001–0.0002，fa2/fa3-DeepJIT 0（CPU 参考对拍）。
2. **原生/FA2/FA3 是注意力性能上限**：FA3 4096 序列 121–124 TFLOPS（达 BF16 MMA 峰值 239 的 52%），原生 SDPA 与 FA2 约 90（38%）。
3. **自研实现已大幅改善**：
   - **hcTriton**：从 2.5–4.4 提升到 **17.9–31.3 TFLOPS**（3.5–8 倍）。根因是 block 配置：`BM=64/BN=64` 只有 7 TFLOPS，`BM=128/BN=32` 达 31.3（共享内存 64KB 上限决定，扫 9 组配置取最优；S≥4096 用 128×32，S≤2048 用 64×16）。
   - **fa2/fa3-DeepJIT**：从 7.7 提升到 **15.8–16.0 TFLOPS**（2 倍）。关键改动：online softmax 改为**寄存器 + 16-lane shfl 归约**（去掉 fp32 分数 shared 缓冲与逐元素 shared 往返）、Q 常驻寄存器 fragment、BLOCK_M=128（8 warps）提升 K/V 复用。`fa3` 变体（下一 tile K/V 寄存器预取）略快于 `fa2`（14.9 vs 14.8 @h32），但在当前并行度下预取不是瓶颈。
4. **与 FA3 的差距（约 7.8×）** 来自：无 cp.async 硬件异步拷贝（Mars bsm async 带 pad 有地址缺陷，见 §5.1）、单缓冲 4-stage 流水缺位、P@V 的 wmma `matrix_b row_major` 加载路径为 4 次标量读 + bf16→f16 转换（改为直接 16-bit 装载无提速，v9 实测 14.7 持平）、每 N tile 3 次 `__syncthreads`。
5. **若要继续缩小差距**：需要仿 FA2 的 `Flash_fwd_kernel_traits<128, 64, 64, 4>` 四阶段流水（其符号已确认在厂商 .so 中），在 wmma 路径上等价实现需解决 K/V 双缓冲 + 跨阶段异步加载。

## 3. mma_perf 峰值基线

真机复跑 `mma_perf`（附件项目，纯 16×16×16 MMA 循环）：

| 指标 | 实测 |
|---|---|
| MMA_PERF_bfloat16 / fp16 | **239.02 TFLOPS** |
| MMA_PERF_tf32 | 119.51 TFLOPS |
| MMA_PERF_int8 | 477 TOPS |
| MMA_PERF_fp32_matrix / fp64_matrix | 29.90 / 21.48 TFLOPS |
| FMA_PERF_fp32_vector / fp64_vector | 14.82 / 14.82 TFLOPS |

4096³ GEMM 的 MMA 峰值利用率：hcBLAS 81.4%、hctlassEx 81.0%、DeepGEMM 原生 73.7%、DeepJIT 42.4%、hcTriton 35.5%、TileLang 16.5%。
注意力（FA3 4096/h32）52.0%。

## 4. DeepJIT 调优历程（GEMM）

| 版本 | 关键改动 | 4096³ TFLOPS | % hcBLAS |
|---|---|---|---|
| v1 基线 | 128×128×32，8 warps，warp 32×64 | 42.6 | 21.9% |
| v5 | 16 warps，warp 32×32，寄存器预取 + pad2 + swizzle | 52.2 | 26.8% |
| v8–v13 | 256×128 tile，warp 32×128 / 64×64 / 64×32，GROUP_M 扫描 | 78.2 | 40.2% |
| v14 | 共享写 uint4 → 4×32-bit（对齐安全），PAD=4 | 93.7 | 48.2% |
| v18 | 256×128×32，warp 64×32，GROUP_M=4，16 warps | 107.8 | 55.4% |
| v20 | 共享暂存 + 16B 向量化输出写 | 109.3 | 56.2% |
| 完整路径（形状特化 + epilogue） | 方阵 256×128 / 高K 128×256 | 101.4 | 52.1% |
| v23/v24 单缓冲 | 256×128×64 单 shared + 寄存器双缓冲 + 句柄缓存 | **115.2** | **59.2%** |

## 4b. 参考 mma_perf 的优化（16×16×16 MMA 视角）

mma_perf 的 239 TFLOPS 峰值内核（`wmma_kernel_flops`）结构是：每 warp 持有 **1 个 A fragment + 1 个 B fragment + 1 个累加 fragment**，在寄存器里循环 10000 次 `mma_sync`，不访问 shared/HBM。据此三条可迁移的优化原则：

1. **减少寄存器压力**：mma_perf 每 warp 只有 1 个累加器（4 regs）；我们 64×32 warp tile 是 MF×NF=4×2=8 个累加器（32 regs）+ 4 个 A fragment + 2 个 B fragment。按此把 KV/A fragment 声明收进内层循环作用域、避免数组残留（v23 的小改）。
2. **提高 fragment 复用率**：一次 A fragment 加载配合 NF 次 B fragment 复用；mma_perf 复用率 ∞（零访存）。我们按 BK=64 把每个 A fragment 复用到 8 次 MMA（MF×NF），相比 BK=32 提升 2×（这正是 93.7 → 115 TFLOPS 的主因）。
3. **提高并发 CTA 数**：峰值内核 grid 巨大（无 smem 限制，全 SM 占满）；我们用 256×128 双缓冲时 smem 58112B 只能 1 CTA/SM（16 warps），改单缓冲（smem 29056B）后同 SM 可驻留 2 CTA，等效占用翻倍。

按此实现（v23：单缓冲 + 寄存器双缓冲 + BK=64）在 4096³ 达 115.2 TFLOPS（59.2% hcBLAS），8192³ 121.0。再往上（逼近峰值）需要硬件 async copy 与更大的 K 深度——Mars 的 bsm async 有 stride 地址缺陷（§5.1），gvm 版 107 TFLOPS 无额外收益。

## 5. 关键硬件发现

1. **`__builtin_htc_ldg_b128_bsm` 在目标 stride ≠ 源 stride 时源侧取址错位**：带 padding 的 async copy 不可用（wrong 3584/4096）；stride 相同（PAD=0）正确。3 种规避（inline asm barrier / noinline helper / 独立偏移变量）均无效。
2. **`__builtin_htc_load_global_async128`（gvm）可用**：寄存器级异步加载 + 普通 shared 写正确，4096³ 107.4 TFLOPS（与 v18 持平）。
3. **对齐约束**：bsm 16B 目标需 16B 对齐；PAD 奇数触发 Memory Violation(0x4)。
4. **`__builtin_htc_arrive(64+X)`**：等待全部 async 完成用 `arrive(64)`；X≥1 不等待。
5. **64 KiB smem 上限**；warp 数上限 16（32 warps launch 返回 9）。
6. **uint4 共享写在 PAD≠0 时失效**（78 TFLOPS），4×32-bit 写后 93.7；PAD=4 最优。

## 6. hctlassEx BF16 深度测试结论

| 路径 | 结果 |
|---|---|
| `FusedMoeGEMM` BF16 | 支持；单专家 topk=1 即稠密 BF16 GEMM，4096³ 193.7 TFLOPS（99.6% hcBLAS） |
| `ScaledGEMM` BF16 | 无此路径（仅 int8/fp8/int4） |
| `hctlassExUniversalGemmBasic` BF16 | status=0 但输出全 0（canary 0xAAAA 未改写）；缺 `..._ep_NoScaleAsBs_arch_mars` key |
| FP8 | 无 FP8 tensor core；blockwise fp8 为 int8-scaled 仿真 |

## 7. 结论

1. **GEMM（4096³，hcBLAS=100%）**：hctlassEx 99.6% ≈ **DeepGEMM 原生 90.5%** > **DeepJIT 52.1%** > hcTriton 43.7% > TileLang 20.3%；TileOps GEMM 已移除。
2. **DeepGEMM 两种形态共存**：原生版（torch 后端）接近 hcBLAS，DeepJIT 版为自研 JIT kernel（52.1%），两者 API 相同、由 `backend` 切换。
3. **注意力**：FA3（124.3 TFLOPS，52% MMA 峰值）> FA2 ≈ 原生（~90） >> 自研朴素实现（hcTriton 3.1 / TileLang 7.2 / fa2-DeepJIT 7.7 / fa3-DeepJIT 7.7，均正确）。（TileOps 注意力已按要求移除）
4. 所有自研注意力实现都有 10 倍以上差距，主因是并行度（4 warps）与 K/V 重复加载，不是 wmma 指令限制。

## 8. 证据与复现

- GEMM：`scratch/final_bench2.py`（hcBLAS/hcTriton/hctlassEx）、`scratch/dgm_native_bench.py`（DeepGEMM 原生）、`scratch/tl_bench.py`（TileLang）
- 注意力：`attention/bench_attn.py`（native/fa2/fa3/triton）、`scratch/tl_attn.py`（TileLang）、`attention/run_attn_deepjit.cpp`（fa2/fa3-DeepJIT）
- DeepJIT GEMM/attention kernel：`deepjit-mars-work/kernels/`、`deepjit-mars-work/attention/`
- 仓库：deepjit-mars / deep-gemm-mars（见各自 README）
