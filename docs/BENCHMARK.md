# Mars HTHPCC 上 GEMM 与注意力算子性能对比报告（hcBLAS = 100% 归一化）

> 2026-12-22，真卡（2×Mars GPU，HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars，tilelang 0.1.13+mars，tileops 0.1.0+mars，flash_attn 2.6.3 / flash_attn_3 3.0.0）
> **GEMM 基准 = hcBLAS**（hcPyTorch `torch.matmul`，`a@b.T`）；GEMM 表所有非 hcBLAS 实现以 **hcBLAS 百分比** 表示（括号内为绝对 TFLOPS）。注意力算子为另一算域，单列对比。

## 1. BF16 GEMM 对比（A@B^T，hcBLAS=100%）

| 形状 (M×N×K) | hcBLAS (基准) | hctlassEx BF16 | hcTriton | TileLang | TileOps | DeepGEMM 原生 | DeepGEMM(DeepJIT 版) |
|---|---|---|---|---|---|---|---|
| 512³ | 23.1 (100%) | 14.5 (62.8%) | 13.7 (59.3%) | 5.0 (21.6%) | 7.9 (34.2%) | 5.2 (22.5%) | 7.0 (30.3%) |
| 1024³ | 88.9 (100%) | 84.0 (94.5%) | 31.3 (35.2%) | 22.1 (24.9%) | 33.5 (37.7%) | 30.1 (33.9%) | 33.5 (37.7%) |
| 2048³ | 129.2 (100%) | 130.0 (100.6%) | 68.1 (52.7%) | 30.1 (23.3%) | 73.3 (56.7%) | 117.7 (91.1%) | 61.7 (47.8%) |
| 4096³ | 194.5 (100%) | 193.7 (99.6%) | 84.9 (43.7%) | 39.4 (20.3%) | 96.5 (49.6%) | **176.1 (90.5%)** | **101.4 (52.1%)** |
| 4096×4096×14336 | 198.1 (100%) | 202.2 (102.1%) | 88.7 (44.8%) | 34.4 (17.4%) | —（b 形状限制） | **194.9 (98.4%)** | 80.6 (40.7%) |
| 2048×7168×2048 | 166.5 (100%) | 173.3 (104.1%) | 79.9 (48.0%) | 39.3 (23.6%) | —（b 形状限制） | **161.1 (96.8%)** | **89.5 (53.8%)** |
| 8192³ | 225.1 (100%) | 202.3 (89.9%) | 88.6 (39.4%) | 40.3 (17.9%) | 93.4 (41.5%) | **215.2 (95.6%)** | 103.6 (46.0%) |

**几何平均（有效 7 形状 / TileOps 5 形状）**：hctlassEx 92.2% · hcTriton 45.6% · TileLang 21.1% · **TileOps 43.2%**（5 形状：34.2/37.7/56.7/49.6/41.5）· DeepGEMM 原生 **66.5%**（7 形状）· DeepGEMM(DeepJIT 版) 43.3%。

> - **DeepGEMM 原生** = deep-gemm-mars v0.5.0 的 `bf16_gemm_nt`（执行层为 `torch.matmul` = hcBLAS），故其 90–98% hcBLAS 的结果即“hcBLAS 路径 + Python 包装开销”（4096³ 0.7807 ms vs hcBLAS 0.7067 ms）
> - **DeepGEMM(DeepJIT 版)** = 同一 API 经 `deep_jit` 扩展走 JIT HPCC kernel（`backend='deepjit'`）
> - TileOps = `tileops.gemm.GEMMFwdOp`（1.0.0+mars）：4096³ 96.5 TFLOPS，`b` 布局为 (K,N)，不支持 N≠K 形状；注意测量时输出 maxdiff 较大（其 kernel 对 bf16 的精度/布局与本表 hcBLAS 参考不同，数值仅供参考）
> - TileLang = `examples/gemm/example_gemm.py` 的 BF16 变体（5 配置扫描最优，block 128×128×32, num_stages=3）
> - hctlassEx = `FusedMoeGEMM` 单专家（topk=1）稠密 BF16 代理（其 `ScaledGEMM` 无 BF16 入口）

## 2. 注意力算子对比（BF16，非因果，`b=1, h=16/32, d=128`，FLOPs = 4·b·s²·h·d）

| 实现 | s=1024 h=16 | s=2048 h=16 | s=4096 h=16 | s=4096 h=32 |
|---|---|---|---|---|
| 原生（torch SDPA） | 57.7 | 86.2 | 90.1 | 92.2 |
| FA2（flash_attn 2.6.3） | 61.1 | 86.6 | 90.6 | 91.8 |
| FA3（flash_attn_3 3.0.0 厂商 wheel） | 61.6 | 94.8 | **121.2** | **124.3** |
| hcTriton（朴素 online-softmax kernel） | 2.5 | 4.4 | 3.1 | 3.1 |
| TileLang（MHA fwd example，block 64×64） | 5.9 | 7.1 | 7.2 | 7.2 |
| TileOps（GQADenseFwdOp） | 不可用 | 不可用 | 不可用 | 不可用 |
| fa2-DeepJIT（本仓 wmma kernel） | 6.1 | 7.6 | 7.7 | 7.7 |
| fa3-DeepJIT（寄存器预取变体） | 6.1 | 7.6 | 7.7 | 7.7 |

**结论与可行性说明**：
1. **可行**：8 个候选中 7 个可在 Mars 上跑出数据；TileOps 的 GQA dense 内核要求 arch 89（本机报 80），`OpNotAvailableError: no implementation serves this call`，故标记不可用（其 `MHA`/`GQA paged` 同样按 arch 门控）。
2. **原生/FA2/FA3 是注意力性能上限**：FA3 4096 序列 121–124 TFLOPS（达 BF16 MMA 峰值 239 的 52%），原生 SDPA 与 FA2 约 90（38%）。
3. **hcTriton/TileLang/DeepJIT 的注意力实现都是朴素版本**（未做多级流水、warp 分区、shared 重用），只有 3–8 TFLOPS：
   - hcTriton：32 个 M 块各自重新加载全部 K/V，无 L2 复用，2.5–4.4
   - TileLang：官方 example 默认 block_M=64/block_N=64/num_stages=1，5.9–7.2
   - fa2/fa3-DeepJIT（本仓）：4 warps/block（64 线程/16 行），maxdiff=0 正确但只有 7.7；`fa3` 变体的寄存器预取未带来提升（K/V 加载不是瓶颈，并行度才是）
4. **若要缩小差距**需要：更大 block（128–256 行 Q）、8 warps、双缓冲 + cp.async 风格预取、K/V 在 warp 间共享（当前每个 warp 重复读同一 K/V）。
5. 精确的数值门控：native/FA2/FA3 maxdiff 0（对齐 SDPA），hcTriton 0.001–0.002，TileLang 0.0001–0.0002，fa2/fa3-DeepJIT 0。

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

1. **GEMM（4096³，hcBLAS=100%）**：hctlassEx 99.6% ≈ **DeepGEMM 原生 90.5%** > **DeepJIT 52.1%** > hcTriton 43.7% > TileLang 20.3%；TileOps 49.6%（5 形状几何均 43.2%）。
2. **DeepGEMM 两种形态共存**：原生版（torch 后端）接近 hcBLAS，DeepJIT 版为自研 JIT kernel（52.1%），两者 API 相同、由 `backend` 切换。
3. **注意力**：FA3（124.3 TFLOPS，52% MMA 峰值）> FA2 ≈ 原生（~90） >> 自研朴素实现（hcTriton 3.1 / TileLang 7.2 / fa2-DeepJIT 7.7 / fa3-DeepJIT 7.7，均正确）。TileOps 注意力无 arch 89 内核，不可用。
4. 所有自研注意力实现都有 10 倍以上差距，主因是并行度（4 warps）与 K/V 重复加载，不是 wmma 指令限制。

## 8. 证据与复现

- GEMM：`scratch/final_bench2.py`（hcBLAS/hcTriton/hctlassEx）、`scratch/dgm_native_bench.py`（DeepGEMM 原生）、`scratch/tileops_gemm_all.py`（TileOps）、`scratch/tl_bench.py`（TileLang）
- 注意力：`attention/bench_attn.py`（native/fa2/fa3/triton）、`scratch/tl_attn.py`（TileLang）、`scratch/tileops_attn.py`（TileOps）、`attention/run_attn_deepjit.cpp`（fa2/fa3-DeepJIT）
- DeepJIT GEMM/attention kernel：`deepjit-mars-work/kernels/`、`deepjit-mars-work/attention/`
- 仓库：deepjit-mars / deep-gemm-mars（见各自 README）
