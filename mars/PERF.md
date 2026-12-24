# 性能基准与优化台账（PERF）

> 基线口径：**SDK 自带算子库同卡同 shape/dtype 实测为第一基线**（hcBLAS / hctlassEx），
> 非 CPU/上游硬件跨口径数字。基线不是上限——优化空间评估见 §3。
> 原始数据：`mars/benchmarks/raw/`；历史全量报告：`docs/BENCHMARK.md`。

## 1. 基线与绝对值（2026-12-24 本批复测 + 既有同机实测）

测试条件：Mars GPU 单卡（CUDA_VISIBLE_DEVICES=1），BF16 输入输出 / FP32 累加，A@B^T，
SDK 3.10.2.6，htcc 1.0.0；GEMM 命令 = `bench_deepgemm_cpp`（dispatch 路径）/ `run_final_bench`
（wmma 单导出）；复现 = `bash mars/tests/run_all.sh`。

### BF16 GEMM（TFLOPS，绝对值）

| 形状 M×N×K | hcBLAS（SDK 基线） | hctlassEx（SDK） | DeepJIT dispatch（本仓） | 本批复测 | DeepJIT % hcBLAS |
|---|---|---|---|---|---|
| 4096³ | 194.5 | 193.7 | 115.2 | **115.5** | 59.2% |
| 8192³ | 225.1 | 202.3 | 121.0 | **120.5** | 53.8% |
| 4096×4096×14336 | 198.1 | 202.2 | 116.5 | **117.4** | 58.8% |
| 2048×7168×2048 | 166.5 | 173.3 | 95.9 | **97.0** | 57.6% |
| 2048³ | 129.2 | 130.0 | 68.1 | **67.8** | 52.7% |
| 1024³ | 88.9 | 84.0 | 30.0 | **35.2** | 33.7%–39.6% |
| 512³ | 23.1 | 14.5 | 6.0 | **7.6** | 26.0%–32.9% |

- hcBLAS/hctlassEx 为同机既有实测（`docs/BENCHMARK.md` §1，2026-12-22）；
  「本批复测」= 2026-12-24 run_all.sh 最终轮（maxdiff 0.015625/0.03125，BF16 精度级）。
- wmma 单导出路径（run_final_bench，无 shape 特化）：4096³ 105.0 / 8192³ 108.6 /
  4096×4096×14336 65.1 TFLOPS——14336 高 K 形状由 dispatch 的 tall-K 特化（128×256×32）
  承担（117.4），单导出不做特化。
- Python 路由（deep_gemm `backend='deepjit'`）：4096³ 最终轮 115.7 TFLOPS（1.188 ms，与
  C++ 直调同档——kernel 句柄缓存跨调用生效）；两批次间实测范围 71.6–115.7 TFLOPS，
  波动源为主机 CPU 负载下的 host 侧分发开销（共享机 load 敏感），kernel 本身无差距。
- 指令峰值参照：BF16 MMA 单指令微基准 239 TFLOPS（mma_perf，同机）——hcBLAS 81%、
  DeepJIT 48%。

### 注意力（BF16 non-causal，d=128，实验性质）

| 实现 | s=4096 h=32 TFLOPS | 备注 |
|---|---|---|
| FA3（厂商 SDK 库，上限参照） | 124.3 | HCFLASH 原生内核 |
| FA2 / 原生 SDPA | 91.8 / 92.2 | 厂商/框架 |
| hcTriton | 31.3 | shape-aware 配置 |
| **fa2_deepjit_128（本仓，本批复测）** | **15.9** | A4 冒烟 15.95；v0.1.8 分支计时复测 15.9 |
| fa2/fa3_deepjit（BLOCK_M=64） | 15.8 / 14.9 | v0.1.8 分支计时复测 14.8 / 14.9 |

数值正确性：DeepJIT kernel vs CPU fp32 参考 maxdiff=0.000173–0.000289（A2/A3）。

### JIT 缓存层次（本批复测，最终轮）

冷编译 521.2 ms → 磁盘缓存命中 1.9 ms（~274×）→ 内存缓存命中 ~48–66 µs；
launch 开销中位数 9.4 µs（run_final_bench）。

## 2. 平台特性优化台账（GEMM 调优史 42.6 → 115.2 TFLOPS，+170%）

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 |
|---|---|---|---|---|---|
| warp tile 16 warps + 寄存器预取 + pad2 + swizzle（v5） | warp 64 / htcore MMA | 42.6 | 52.2 | +23% | — |
| 256×128 tile + GROUP_M 扫描（v8–v13） | htcore MMA / L2 局部性 | 52.2 | 78.2 | +50% | — |
| 共享写 uint4 → 4×32-bit + PAD=4（v14） | 对齐约束规避（KI-4） | 78.2 | 93.7 | +20% | PAD 奇数触发 Memory Violation（KI-2） |
| BK=64 fragment 复用 + 降寄存器压力（v23） | mma_perf 参考实现三原则 | 107.8 | 115.2 | +7% | 4-stage 加深反而更慢（32.1，smem/寄存器压力） |
| 单 shared 缓冲（2 CTA/SM）+ 寄存器双缓冲（v23） | 64 KiB smem 上限下的并发 CTA | 109.3 | 115.2 | +5% | — |
| 形状特化 dispatch（方阵 256×128×64 / 高K 128×256×32） | JIT 按 shape 选 kernel | 101.4（全形状单配置） | 115.2–117.7 | 高K +16% | — |
| kernel 句柄缓存 | JIT 内存缓存 | — | launch 9.4 µs | 消除重复解析 | — |

注意力调优（v0.1.8）：online softmax 改寄存器 + 16-lane shfl 归约（去 shared 往返）、
Q 常驻寄存器 fragment、BLOCK_M=128（8 warps）→ 3–7.7 提升至 15.8–16.0 TFLOPS（2–8×）。

## 3. 优化空间评估（基线不是上限）

**现状**：DeepJIT GEMM = hcBLAS 的 53.8%–59.2%（大形状），mma 峰值利用率 48%（hcBLAS 81%）。

**差距归因**（`docs/BENCHMARK.md` §1/§4b 已定界）：
1. hcBLAS/hctlass 用 128×128×64 多级流水 + 跨 warp 预载 + cute 布局；本仓受**硬件 async copy
   stride 缺陷（KI-1）**限制无法做 cp.async 四阶段流水——寄存器双缓冲是当前可行最优形态；
2. 寄存器级异步 `__builtin_htc_load_global_async128` 实测 107 TFLOPS，与同步寄存器预取持平
   （无额外收益，已验证）；
3. 4-stage 加深在 64 KiB smem 上限下寄存器/smem 压力陡增（实测反降至 32.1 TFLOPS）。

**结论与回退条件**：在 KI-1 硬件约束未修复前，115–121 TFLOPS 接近该 kernel 族（无硬件异步
拷贝 + 64 KiB smem）的合理上限；继续提升的两条路径均有明确前置条件——
(a) 平台修复 async copy stride 缺陷后引入四阶段流水（预期对齐 hctlass 级，需重验 KI-2/KI-3）；
(b) 更大 K 深度 + tile 特化扩展（受 smem 上限约束，收益边际）。
**不以「对齐 SDK 基线」为终点**：上述评估即优化空间台账；若后续平台能力变化（新 SDK/驱动
修复 KI-1），按此台账重启调优。

## 4. 对照口径说明

- 「DeepGEMM 原生」对照（90.5% hcBLAS @4096³）= deep-gemm-mars 纯 Python API 层
  （执行层 torch.matmul = hcBLAS），非 JIT kernel——与 DeepJIT 版差距在 kernel 微架构而非
  JIT 运行时；详见 `docs/BENCHMARK.md` §1。
- 注意力 FA3/FA2/SDPA 为厂商/框架上限参照（HCFLASH 等 SDK 库），非本仓交付。