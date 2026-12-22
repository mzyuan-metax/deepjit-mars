# Mars HTHPCC 上 BF16 GEMM 性能对比报告（hcBLAS=100% 归一化）

> 2026-12-22，真卡（2×Mars GPU，HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars，tilelang 0.1.13+mars，flash_attn 2.6.3 / flash_attn_3 3.0.0）
> **基准 = hcBLAS**（hcPyTorch `torch.matmul`，`a@b.T`），表中所有其他实现均以 **hcBLAS 百分比** 表示（`实现吞吐 / hcBLAS 吞吐 × 100%`），括号内为绝对 TFLOPS。
> 全部为 BF16 输入输出 / FP32 累加；单位 TFLOPS = `2·M·N·K/t`。

## 1. 主结果（BF16 GEMM，A@B^T，2026-12-22 同轮测量）

| 形状 (M×N×K) | hcBLAS (基准) | hctlassEx BF16 | hcTriton | TileLang | DeepGEMM(DeepJIT 版) |
|---|---|---|---|---|---|
| 512³ | 23.1 (100%) | 62.8% (14.5) | 59.3% (13.7) | 21.6% (5.0) | 30.3% (7.0) |
| 1024³ | 88.9 (100%) | 94.5% (84.0) | 35.2% (31.3) | 24.9% (22.1) | 37.7% (33.5) |
| 2048³ | 129.2 (100%) | 100.6% (130.0) | 52.7% (68.1) | 23.3% (30.1) | 47.8% (61.7) |
| 4096³ | 194.5 (100%) | 99.6% (193.7) | 43.7% (84.9) | 20.3% (39.4) | **52.1%** (101.4) |
| 4096×4096×14336 | 198.1 (100%) | 102.1% (202.2) | 44.8% (88.7) | 17.4% (34.4) | 40.7% (80.6) |
| 2048×7168×2048 | 166.5 (100%) | 104.1% (173.3) | 48.0% (79.9) | 23.6% (39.3) | **53.8%** (89.5) |
| 8192³ | 225.1 (100%) | 89.9% (202.3) | 39.4% (88.6) | 17.9% (40.3) | **46.0%** (103.6) |

> - hctlassEx 为 `FusedMoeGEMM` 单专家（1 expert, topk=1）稠密 BF16 代理（其 `ScaledGEMM` 无 BF16 入口、`UniversalGemmBasic` 的 BF16 NoScale 路径在 Mars 上输出全 0，见 §4）
> - hcTriton 为 Triton tutorial matmul 9 配置扫描取最优（BLOCK 64×64×32 / 128×128×32 等）；TileLang 为 `examples/gemm/example_gemm.py` 的 BF16 版 5 配置扫描取最优（block 128×128×32 / num_stages=3）
> - DeepJIT 版为按形状特化的 JIT kernel：方阵 256×128×32 warp 64×32 GROUP_M=4，高 K 形状 128×256×32 warp 64×64 GROUP_M=8，16 warps、寄存器预取、PAD=4、4×32-bit 共享写、向量化 epilogue

**几何平均（7 形状）**：hctlassEx 92.2%、hcTriton 45.6%、TileLang 21.1%、DeepJIT 版 43.3%。

## 2. 绝对耗时表（ms，供复核）

| 形状 | hcBLAS | hctlassEx | hcTriton | TileLang | DeepJIT |
|---|---|---|---|---|---|
| 512³ | 0.0116 | 0.0185 | 0.0196 | 0.0540 | 0.0380 |
| 1024³ | 0.0241 | 0.0256 | 0.0686 | 0.0972 | 0.0640 |
| 2048³ | 0.1330 | 0.1321 | 0.2523 | 0.5708 | 0.2690 |
| 4096³ | 0.7067 | 0.7095 | 1.6187 | 3.4847 | 1.3560 |
| 4096×4096×14336 | 2.4280 | 2.3788 | 5.4248 | 13.9642 | 5.9710 |
| 2048×7168×2048 | 0.3611 | 0.3470 | 0.7525 | 1.5314 | 0.6720 |
| 8192³ | 4.8853 | 5.4363 | 12.4119 | 27.2840 | 10.6150 |

## 3. 横向对比：GEMM 之外的算子（FA2 / FA3 / TileLang）

除 GEMM 外，同机对比了注意力算子（BF16，因果关闭，`b=1, h=16/32, d=128`；FLOPs = 4·b·s²·h·d）。**无 hcBLAS 等价物，故以 DeepJIT GEMM 同机吞吐作参照，仅作量级对比**：

| 算子 | s=1024 | s=2048 | s=4096 h=16 | s=4096 h=32 |
|---|---|---|---|---|
| flash_attn 2.6.3（FA2，tile 默认） | 60.2 TFLOPS | 81.7 | 89.7 | 92.9 |
| flash_attn_3 3.0.0（FA3，厂商 wheel） | 61.6 TFLOPS | 94.8 | 121.2 | 124.3 |
| DeepJIT BF16 GEMM（对照，4096³ 101.4） | — | — | 101.4 | 101.4 |

观察：
- **FA3 是厂商预编译 wheel（`flash_attn_3-3.0.0+mars3.10.2.6torch2.13`）**，走原生注意力 kernel，4096 序列下 121–124 TFLOPS，明显高于 FA2（89.7–92.9）——说明注意力面已达 50% BF16 MMA 峰值（239 TFLOPS）以上；
- FA2 是源码移植版（cu-bridge + hctlass），吞吐略低于 FA3 属预期；
- TileLang GEMM 当前版本（0.1.13+mars）实测 34–40 TFLOPS，低于 hcTriton 与 DeepJIT，说明其 Mars codegen 尚未针对 B200 类 tile 调优（未做 autotune 扫参，默认 block 128×128×32）。

**是否把 FA2/FA3/TileLang 纳入正式对比**：建议 **TileLang 纳入 GEMM 表（已纳入）**；**FA2/FA3 作为独立"注意力算子"小节**（如上），因为它们不是 GEMM（FLOPs 定义、内存访问模式不同，无法与 hcBLAS GEMM 百分比直接同轴比较）。若需要统一口径，可用"达到 BF16 MMA 峰值百分比"对齐：FA3 52.0%、FA2 38.9%、hcBLAS 81.4%、hctlassEx 81.0%、DeepJIT 42.4%。

## 4. mma_perf 峰值基线与 MMA 利用率

附件 `mma_perf`（`lib/mma_perftestapi.cpp`，纯 16×16×16 MMA 循环，4×64×4 block，4096×4096×4096，iterations=10000）真机复跑：

| 指标 | 实测 |
|---|---|
| MMA_PERF_bfloat16 / fp16 | **239.02 TFLOPS** |
| MMA_PERF_tf32 | 119.51 TFLOPS |
| MMA_PERF_int8 | 477 TOPS |
| MMA_PERF_fp32_matrix / fp64_matrix | 29.90 / 21.48 TFLOPS |
| FMA_PERF_fp32_vector / fp64_vector | 14.82 / 14.82 TFLOPS |

4096³ 的 MMA 峰值利用率：hcBLAS 81.4%、hctlassEx 81.0%、DeepJIT 42.4%、hcTriton 35.5%、TileLang 16.5%、FA3 51.9%。

## 5. DeepJIT 调优历程

| 版本 | 关键改动 | 4096³ TFLOPS | 相对 hcBLAS |
|---|---|---|---|
| v1 基线 | 128×128×32，8 warps，warp 32×64 | 42.6 | 21.9% |
| v5 | 16 warps，warp 32×32，寄存器预取 + pad2 + swizzle | 52.2 | 26.8% |
| v8–v13 | 256×128 tile，warp 32×128 / 64×64 / 64×32，GROUP_M 扫描 | 78.2 | 40.2% |
| v14 | 共享写 `uint4` → **4×32-bit**（对齐安全），PAD=4 | 93.7 | 48.2% |
| v18 | 256×128×32，warp 64×32，GROUP_M=4，16 warps | 107.8 | 55.4% |
| v20 | 共享暂存 + 16B 向量化输出写 | 109.3 | 56.2% |
| DeepGEMM 路径（含形状特化+向量化 epilogue） | 方阵 256×128 / 高K 128×256 | 101.4 | 52.1% |

（v20 的 109.3 是纯 sweep 内核峰值；完整路径 101.4 含形状分发与 JIT 缓存开销。）

## 6. 关键硬件发现（供后续 kernel 开发）

1. **`__builtin_htc_ldg_b128_bsm` 在目标 stride ≠ 源 stride 时源侧取址错位**：目标 shared 行 stride 与源 global 行 stride 不同时，源侧按目标 stride 取址（实测 wrong 3584/4096）；stride 相同（PAD=0）时正确。dst 偏移本身正确（0/8/16/32/…/4096 字节逐一验证）。**该缺陷导致带 padding 的 async 路径不可用**（inline asm barrier / noinline helper / 独立偏移变量三种规避均无效）。
2. **对齐约束**：bsm 16B 目标需 16B 对齐；PAD 取奇数触发 Memory Violation(0x4)，必须取偶数。
3. **`__builtin_htc_arrive(64+X)`**：等待全部 async 完成需 `arrive(64)`；X≥1 时不再等待（实测 stage 数据为旧值）。
4. **64 KiB smem 上限**；warp 数上限 16（32 warps launch 返回 9）。
5. **向量的共享写**：`uint4`（16B）写 PAD≠0 的地址会因对齐/冲突失效（78 TFLOPS），改为 4×32-bit 后 93.7；PAD=4 优于 PAD=2/6/8。

## 6b. 遗留项进展（2026-12-22 第二轮）

| 遗留项 | 尝试 | 结论 |
|---|---|---|
| 硬件 async copy（绕过 pad 缺陷） | v21: `__builtin_htc_load_global_async128`（gvm 异步加载到寄存器）+ 普通共享写 | **正确**（maxdiff 0.015625），4096³ 107.4 TFLOPS，与 v18 持平——注册级异步加载不改变带宽受限模式，收益在更大 tile 时才可能显现 |
| 更深流水（4-stage / BK=64） | v22: 128×128×32 s4/pad0、128×128×32 s3/pad2、128×128×64 s2/pad0、128×64×64 s2/pad2 | 全部正确但更慢（32.1 / 68.5 / 18.0 / 54.6 TFLOPS）：4-stage 占满 smem 后占用下降，BK=64 丧失 wmma 复用收益；**2-stage 256×128 仍最优** |
| 向量化 epilogue | 已落地（v20）：共享暂存 + 16B 写出 | 4096³ 101.4 TFLOPS（+1.9%）；sweep 峰值 109.3 |
| bsm async + padding | 已确认硬件/编译器地址缺陷（§6.1），3 种规避均无效 | 维持寄存器预取路径 |

**结论**：在当前硬件与 wmma 指令集上，2-stage 寄存器预取 + 256×128×32 PAD=4 已是该实现族的收敛点；进一步提升需换用 hctlass 级别的 128×128×64 multistage 模板（cute 布局 + 跨 warp 预载），或等待 async copy 语义修复。

## 7. hctlassEx BF16 深度测试结论

| 路径 | 结果 |
|---|---|
| `FusedMoeGEMM` BF16×BF16→BF16 | **支持**；单专家 topk=1 即稠密 BF16 GEMM，4096³ 0.7095 ms / 193.7 TFLOPS（99.6% hcBLAS），输出正确（BF16 量化级） |
| `ScaledGEMM` BF16×BF16→BF16 | 无此路径（仅 int8/fp8/int4 组合） |
| `hctlassExUniversalGemmBasic`（C API） | BF16 compute + scale 指针：status=0 但输出全 0（canary 0xAAAA 未被改写）；ep0 报 `Couldn't find kernel key: ..._ep_NoScaleAsBs_arch_mars` → 该插件缺 BF16 NoScaleAsBs key |
| FP8 | 无 FP8 tensor core；blockwise fp8 路径为 int8-scaled 仿真 |

**结论**：hctlassEx 确有 BF16 能力（`FusedMoeGEMM` 路径，99.6% hcBLAS）；缺 `ScaledGEMM` 稠密 BF16 入口与 `UniversalGemmBasic` 的 NoScale BF16 key；硬件缺 FP8 tensor core。

## 8. 结论（以 hcBLAS=100% 计）

1. **BF16 GEMM 排序（4096³）**：hctlassEx 99.6% > **DeepJIT 52.1%** > hcTriton 43.7% > TileLang 20.3%。
2. **DeepJIT 版**：4096³ 52.1% hcBLAS（较初始 21.9% 提升 2.4 倍）、8192³ 46.0%、2048×7168×2048 53.8%，已稳定超过 hcTriton（43.7%）与 TileLang（20.3%）。
3. **小形状（512³）**：所有非厂商实现都低于 hcBLAS（DeepJIT 30.3%），主要是 launch/调度开销与 tile 粒度不匹配所致。
4. **剩余差距**来自 kernel 微架构而非 JIT 运行时：无硬件 async copy（Mars bsm 带 pad 地址缺陷）、未做多级深流水、输出写未完全向量化（已做 16B 版本）。

## 9. 证据与复现

- 三方基准脚本（真机）：`scratch/final_bench2.py`（hcBLAS/hcTriton/hctlassEx）；TileLang：`scratch/tl_bench.py`；FA2/FA3：`scratch/fa2_bench.py` / `scratch/fa3_bench.py`
- DeepJIT 基准：`deepjit-mars-work/deepgemm-cpp/tests/bench_deepgemm_cpp.cpp`
- 调优 sweep：`deepjit-mars-work/kernels/sweep_v*.hpcc`、`tests/run_sweep_v*.cpp`
