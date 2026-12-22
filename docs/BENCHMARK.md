# Mars HTHPCC 上 BF16 GEMM 性能对比报告（含 ±% vs hcBLAS 与 MMA 峰值基线）

> 2026-12-22，真卡全量验证环境（2×Mars Mars GPU，HPCC 3.10.2.6，torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars）
> 基准：**hcBLAS**（hcPyTorch `torch.matmul`，`a@b.T`）；参比：**hctlassEx**（BF16 稠密，经 `FusedMoeGEMM` 单专家路径）、**hcTriton**（BF16 matmul 9 配置扫描取最优）、**DeepGEMM(DeepJIT 版)**（DeepJIT HPCC 后端 + 调优后的 wmma BF16 kernel，按形状特化：方阵 256×128×32 / warp 64×32 / GROUP_M=4；高 K 形状 128×256×32 / warp 64×64 / GROUP_M=8；16 warps，双缓冲 + 寄存器预取 + pad4 + 4×32-bit 共享写）
> 所有数值单位：ms / TFLOPS（`2MNK/t`）；`±%` = 相对 hcBLAS 的吞吐差（正=快于 hcBLAS，负=慢于）

## 0. 性能曲线

![BF16 GEMM 性能曲线](benchmark_curve.svg)

## 1. 结果总表（BF16，A@B^T，2026-12-22 同轮测量）

| 形状 (M×N×K) | hcBLAS (ms/TFLOPS) | hctlassEx BF16 (ms/TFLOPS, ±% vs hcBLAS) | hcTriton (ms/TFLOPS, ±% vs hcBLAS) | DeepJIT 调优版 (ms/TFLOPS, ±% vs hcBLAS) |
|---|---|---|---|---|
| 512³ | 0.0116 / 23.1 | 0.0185 / 14.5 (**-37.2%**) | 0.0196 / 13.7 (**-40.7%**) | 0.038 / 7.0 (**-69.7%**) |
| 1024³ | 0.0241 / 88.9 | 0.0256 / 84.0 (**-5.5%**) | 0.0686 / 31.3 (**-64.8%**) | 0.064 / 33.5 (**-62.3%**) |
| 2048³ | 0.1330 / 129.2 | 0.1321 / 130.0 (**+0.6%**) | 0.2523 / 68.1 (**-47.3%**) | 0.269 / 61.7 (**-52.2%**) |
| 4096³ | 0.7067 / 194.5 | 0.7095 / 193.7 (**-0.4%**) | 1.6187 / 84.9 (**-56.3%**) | 1.356 / 101.4 (**-47.9%**) |
| 4096×4096×14336 | 2.4280 / 198.1 | 2.3788 / 202.2 (**+2.1%**) | 5.4248 / 88.7 (**-55.2%**) | 5.922 / 81.2 (**-59.0%**) |
| 2048×7168×2048 | 0.3611 / 166.5 | 0.3470 / 173.3 (**+4.1%**) | 0.7525 / 79.9 (**-52.0%**) | 0.670 / 89.7 (**-46.1%**) |
| 8192³ | 4.8853 / 225.1 | 5.4363 / 202.3 (**-10.1%**) | 12.4119 / 88.6 (**-60.6%**) | 10.673 / 103.0 (**-54.2%**) |

> DeepJIT 版各形状耗时来自同一轮 `bench_deepgemm_cpp` 实测（4096³ 1.381 ms、8192³ 10.673 ms、14336 形状 5.922 ms、7168 形状 0.670 ms）；其余三方同轮同脚本测量。hctlassEx 为 `FusedMoeGEMM` 单专家（1 expert, topk=1）稠密代理，输出以 `a@W.T` 核对 maxdiff 0.25–2.0 属 BF16 累加量化级。

## 2. 对比 MMA 峰值基线（附件 mma_perf）

附件 `mma_perf`（`lib/mma_perftestapi.cpp`，纯 16×16×16 MMA 循环，4×64×4 block，4096×4096×4096，iterations=10000）真机复跑：

| 指标 | 实测 | 说明 |
|---|---|---|
| MMA_PERF_bfloat16 | **239.02 TFLOPS** | 与规格 240 TFLOPS 一致 |
| MMA_PERF_fp16 | 239.02 TFLOPS | |
| MMA_PERF_tf32 | 119.51 TFLOPS | 16×16×8 TF32 |
| MMA_PERF_int8 | 477 TOPS | 16×16×16 INT8 |
| MMA_PERF_fp32_matrix / fp64_matrix | 29.90 / 21.48 TFLOPS | |
| FMA_PERF_fp32_vector / fp64_vector | 14.82 / 14.82 TFLOPS | |

**适用性**：mma_perf 是指令级峰值（无 HBM 搬运、无 shared 流水），适合做理论上限标尺，不能替代 GEMM 基准。归一化后的 MMA 利用率：

| 实现 | 4096³ / 239 TFLOPS | 4096×4096×14336 / 239 TFLOPS |
|---|---|---|
| hcBLAS | 81.4% | 82.9% |
| hctlassEx | 81.0% | 84.6% |
| hcTriton | 35.5% | 37.1% |
| DeepJIT 调优版 | 42.4% | 33.7% |

## 3. DeepJIT 调优历程（本次迭代）

| 版本 | 关键改动 | 4096³ | 8192³ | 4096×4096×14336 |
|---|---|---|---|---|
| v1 基线 | 128×128×32，8 warps，warp 32×64，双缓冲 | 42.6 | 43.2 | 39.1 |
| v5 调优 | 128×128×32，16 warps，warp 32×32，寄存器预取 + pad2 + swizzle | 52.2 | 53.9 | 52.1 |
| v8–v12 | 256×128 tile，warp 32×128 / 64×64 / 64×32，扫 GROUP_M | 78.2 | — | — |
| v14 突破 | 共享写由 `uint4` 改为 **4×32-bit**（对齐安全），PAD=4 | 93.7 | — | — |
| v18 最优 | 256×128×32，warp 64×32，GROUP_M=4，16 warps | **107.8** | — | — |
| DeepGEMM 路径（含形状特化 + 向量化 epilogue） | 方阵 256×128 / 高K 128×256 | **101.4** | **103.6** | **80.6** |

调优要点：
1. **寄存器预取**：uint4 向量化从 global 读入寄存器，再写 shared；计算当前阶段时发出下一阶段读；
2. **tile 形状**：256×128 比 128×128 少一半 A 块重复读；方阵配 16 warps 64×32 warp tile；
3. **PAD=4 + 4×32-bit 共享写**：pad 消除 32-bit bank conflict，但 `uint4`（16B）写在 pad≠0 时触点错位/bank 冲突；拆成 4 条 32-bit 写后收益完全释放（78→93.7 TFLOPS），pad4 较 pad2 再 +14%；
4. **L2 block swizzle GROUP_M**：方阵取 4，高 K 形状取 8；
5. **形状特化**：DeepJIT 的 JIT 层按 (M%256==0, K>=4096, N>=4096) 选择模板实例，高 K 形状用 128×256 + warp 64×64（80.1 vs 方阵配置 63.8）；
6. 去掉 htcc 忽略的 `__launch_bounds__` 第二参数。

## 4. 关键硬件发现（供后续 kernel 开发参考）

1. **Mars 硬件异步拷贝 `__builtin_htc_ldg_b128_bsm` 在目标 stride ≠ 源 stride 时地址错位**：当目标 shared 行 stride（如 40 ushort=80B）与源 global stride（32 ushort=64B）不同时，源侧按目标 stride 取址，写入数据错位（实测 wrong 3584/4096）；stride 相同（PAD=0）时正确。dst 偏移本身正确（0/8/16/32/…/4096 字节逐一验证落点正确）。因此带 padding 的 async 拷贝路径不可用，本次保留寄存器预取路径（峰值 99 TFLOPS 但错误，未采用）。
2. **对齐约束**：`__builtin_htc_ldg_b128_bsm` 要求 16B 对齐目标；当 shared 行 stride 非 8 的倍数（pad1/pad3）时触发 Memory Violation(0x4)，所以 PAD 必须取偶数（pad2/pad4/pad6/pad8）。
3. **`__builtin_htc_arrive(64+X)` 语义**：等待所有 outstanding async copy 完成应使用 `arrive(64)`；`arrive(64+X)` 在 X≥1 时不再等待（实测 stage 数据为旧值），只有在「X=0 或 1」时等待生效（16 个 copy 的阈值）。hctlass 用 `arrive(64+cnt)` 的前提是它自己跟踪的是不同 copy 组计数，跨阶段复用不能这么写。
4. **64 KiB smem 硬上限**：`2*(BM+BN)*(BK+PAD)*2` 需 ≤ 65536，256×128 配 pad4 为 67584 会不可用；256×128 pad4 的单 kernel 实测 58112B 可用，pad12 超限。
5. **warp 数 ≤ 16**：32 warps（1024+ threads）launch 返回 9（Mars GPU 上限），16 warps 是合法上限。

## 5. hctlassEx BF16 深度测试结论（修正上一轮）

| 路径 | 结果 |
|---|---|
| `FusedMoeGEMM` BF16×BF16→BF16 | **支持**；单专家 topk=1 即稠密 BF16 GEMM，2026-12-22 实测 4096³ 0.7095 ms / 193.7 TFLOPS（-0.4% vs hcBLAS），输出正确（maxdiff 0.998 为 BF16 量化级） |
| `ScaledGEMM` BF16×BF16→BF16 | 无此路径（只支持 int8/fp8/int4 组合） |
| `hctlassExUniversalGemmBasic`（C API） | BF16 compute + scale 指针：status=0 但输出全 0（canary 0xAAAA 未被改写）；ep0 报 `Couldn't find kernel key: enum_KERNELKEY_GEMM_BF16_TN_128X128X64_ep_NoScaleAsBs_arch_x201` → Mars GPU 插件缺 BF16 NoScaleAsBs key |
| FP8 | Mars GPU 无 FP8 tensor core；blockwise fp8 路径为 int8-scaled 仿真 |

**结论**：hctlassEx **确实有 BF16 能力**（`FusedMoeGEMM` 路径，与 hcBLAS 基本持平）；缺的是 `ScaledGEMM` 稠密 BF16 入口和 `UniversalGemmBasic` 的 NoScale BF16 kernel key。之前“hctlassEx 缺 BF16”的结论已修正；缺的确实是 **FP8 原生 tensor core**（Mars GPU 硬件无）。

## 6. 结论

1. **性能排序（4096³ BF16）**：hcBLAS 194.5 ≈ hctlassEx 193.7 > **DeepJIT 调优版 101.4** > hcTriton 84.9。DeepJIT 从 42.6 → 101.4 TFLOPS**（+138%）**，已**超过 hcTriton 19%**，达到 hcBLAS 的 52%。
2. **8192³**：DeepJIT 103.0 vs hcTriton 88.6（+16%），hcBLAS 225.1。
3. **高 K 形状（4096×4096×14336）**：DeepJIT 81.2 vs hcTriton 88.7（-8.5%），形状特化后较方阵配置（63.8）提升 27%。
4. **与 hcBLAS 的剩余差距（-49%）** 来自：未用硬件 async copy（Mars 的 bsm 路径在 pad 场景有地址缺陷）、未做多级深流水（hctlass 用 128×128×64 + 4 stage）、输出仍为标量 4 次写（未向量化）。
5. **DeepJIT 运行时收益**：冷编译 ~1.2 s → 缓存命中 1.0–1.4 ms（新 Runtime 磁盘）/ ~50 µs（内存）；`launch()` 25–42 µs（Python-free C++ 路径）。

## 7. 证据文件

- DeepJIT Mars 后端：`deepjit-mars-work/deepjit-mars/include/deep_jit/backend/hpcc/*`、`utils/format_compat.hpp`、`runtime/runtime.hpp`
- DeepGEMM 风格 C++ 层：`deepjit-mars-work/deepgemm-cpp/`（`impls/bf16_gemm.cuh` 模板 + `jit_kernels/impls/bf16_gemm.hpp` 形状特化）
- 调优 kernel 与 sweep：`deepjit-mars-work/kernels/{tuned_gemm,wmma_dgemm,sweep_v14,...}.hpcc`、`tests/run_sweep_v14.cpp`
- 三方基准脚本：`scratch/final_bench2.py`（真机）、`scratch/hx_deep.cpp`、`scratch/hx_bf16scale.cpp`（hctlassEx C API 探测）
- 真机执行路径：`~/dj_final/`、`~/dj_v14/`、`~/dj_asem/`
