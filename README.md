# deepjit-mars

## 概述

DeepJIT 的 Mars HTHPCC 后端移植：保留上游 header-only C++20 公共层（运行时配置、include 解析、哈希缓存、编译调度、pybind11 API），新增 `deep_jit::HPCC` 后端，使用 `htcc` 编译 `.hcfb`、`hcModuleLoadData` 加载、`hcModuleGetFunction` 解析 kernel、`hcModuleLaunchKernel` / `hcModuleLaunchKernelEx` 启动。附带一个基于 DeepJIT 的 DeepGEMM 风格 BF16 GEMM 路径、调优 kernel 与 Attention 实验 kernel。

> 上游：<https://github.com/deepseek-ai/DeepJIT>（MIT）。

## 特性

- **HPCC 后端**：`deep_jit::Runtime<deep_jit::HPCC>`，API 与上游 CUDA/Ascend 后端同形
- **编译**：`htcc -x hpcc -fatbc` 生成 `.hcfb`；支持 `-O`/`-use-fast-math`/`-g`/额外 flags/arch
- **加载/启动**：`hcModuleLoadData` + `hcModuleGetFunction(tag)` + `hcModuleLaunchKernel`（无属性快路径）/ `hcModuleLaunchKernelEx`（cooperative 属性）
- **缓存**：共享磁盘缓存（`cache_v2/<tag>/<digest>/` 原子发布）+ 内存缓存；`DJ_JIT_CACHE_DIR` 配置
- **工具链兼容**：无 `<format>` 时回退到 `{fmt}`（torch 自带 fmt 头）；无 elfutils 头时 backtrace 退化为 dladdr
- **BF16 GEMM**：`examples/deepgemm-cpp/` 复刻 DeepGEMM 的 C++ JIT 调用结构；`kernels/` 含调优后的 wmma BF16 GEMM kernel（256×128×64 单缓冲 + 寄存器双缓冲，4096³ 115.2 TFLOPS）
- **Attention（实验）**：`attention/fa_deepjit.hpcc`（BF16 flash-attention forward，register-softmax，4096/h32 16.0 TFLOPS）
- **Python 绑定**：`examples/deepgemm-cpp/csrc/python_api.cpp` → `deep_jit.bf16_gemm_nt(a, b, d)`（deep-gemm-mars 的 `backend='deepjit'` 后端）

## 编译

前置：Mars HTHPCC SDK（`/opt/hpcc`）、PyTorch（含 `torch/csrc/stable/accelerator.h`）、`g++`（C++20）或 `htcc`。

```bash
g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I<torch>/include -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
  tests/test_backend.cpp \
  -L<torch>/lib -Wl,-rpath,<torch>/lib -L/opt/hpcc/lib -Wl,-rpath,/opt/hpcc/lib \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o bench_deepjit_gemm
```

## 验证

```bash
./tests/test_backend          # vector-add 正确性 + 缓存复用
./tests/run_final_bench       # BF16 GEMM 多形状正确性 + 性能（见 tests/archive/ 下的 sweep 驱动）
```

真机验证记录：vector add PASS；BF16 GEMM maxdiff 0.015625（BF16 精度级）；冷编译 ~1.1–1.3 s，磁盘缓存命中 ~1.4 ms，内存缓存命中 ~50 µs。

## 运行

```cpp
auto jit = std::make_shared<deep_jit::Runtime<deep_jit::HPCC>>(
    deep_jit::Config(root, "DG"));
auto kernel = jit->compile("kernel_name", source);
jit->launch(kernel, {.num_smem_bytes = 0,
                     .grid_dim = dim3(gx, gy, 1),
                     .block_dim = dim3(bx, 1, 1)}, args...);
```

## 性能对比

以 **hcBLAS = 100%** 为基准；表中为**绝对 TFLOPS（括号内为 hcBLAS 百分比）**。同机实测，BF16 输入输出 / FP32 累加，A@B^T：

| 形状 (M×N×K) | hcBLAS (基准) | hctlassEx BF16 | hcTriton | TileLang | DeepGEMM 原生 | DeepGEMM(DeepJIT 版) |
|---|---|---|---|---|---|---|
| 512³ | 23.1 (100%) | 14.5 (62.8%) | 13.7 (59.3%) | 5.0 (21.6%) | 5.2 (22.5%) | 6.0 (26.0%) |
| 1024³ | 88.9 (100%) | 84.0 (94.5%) | 31.3 (35.2%) | 22.1 (24.9%) | 30.1 (33.9%) | 30.0 (33.7%) |
| 2048³ | 129.2 (100%) | 130.0 (100.6%) | 68.1 (52.7%) | 30.1 (23.3%) | 117.7 (91.1%) | 68.1 (52.7%) |
| 4096³ | 194.5 (100%) | 193.7 (99.6%) | 84.9 (43.7%) | 39.4 (20.3%) | **176.1 (90.5%)** | **115.2 (59.2%)** |
| 4096×4096×14336 | 198.1 (100%) | 202.2 (102.1%) | 88.7 (44.8%) | 34.4 (17.4%) | **194.9 (98.4%)** | **116.5 (58.8%)** |
| 2048×7168×2048 | 166.5 (100%) | 173.3 (104.1%) | 79.9 (48.0%) | 39.3 (23.6%) | **161.1 (96.8%)** | **95.9 (57.6%)** |
| 8192³ | 225.1 (100%) | 202.3 (89.9%) | 88.6 (39.4%) | 40.3 (17.9%) | **215.2 (95.6%)** | **121.0 (53.8%)** |

- 几何平均：hctlassEx 92.2% · DeepGEMM 原生 66.5% · DeepJIT 版 46.9% · hcTriton 45.6% · TileLang 21.1%
- **DeepGEMM 原生** = deep-gemm-mars 的 `bf16_gemm_nt`（执行层 `torch.matmul`，即 hcBLAS 路径 + Python 包装开销）；**DeepGEMM(DeepJIT 版)** = 同一 API 经 `deep_jit` 扩展走 JIT HPCC kernel（`backend='deepjit'`）
- 同机 BF16 MMA 指令峰值 239 TFLOPS（mma_perf）：hcBLAS 81%、DeepGEMM 原生 74%、DeepJIT 48%、hcTriton 36%、TileLang 17%

![BF16 GEMM 性能曲线](docs/benchmark_curve.svg)

**为什么原生高于 DeepJIT 版**：原生版不是 JIT kernel——deep-gemm-mars v0.5.0 是纯 Python API 层，`bf16_gemm_nt` 直接调 `torch.matmul`（hcBLAS 厂商库），90.5% 即「hcBLAS + ~10% 包装开销」；DeepJIT 版是自研 wmma kernel（59.2%）。差距在 kernel 微架构（无硬件 async copy、单缓冲 2-stage vs hctlass 128×128×64 多级流水），不在 JIT 运行时。

## 注意力算子对比（BF16，非因果，b=1 h=16/32 d=128）

| 实现 | s=1024 h=16 | s=2048 h=16 | s=4096 h=16 | s=4096 h=32 |
|---|---|---|---|---|
| 原生（torch SDPA） | 57.7 | 86.2 | 90.1 | 92.2 |
| FA2（flash_attn 2.6.3） | 61.1 | 86.6 | 90.6 | 91.8 |
| FA3（flash_attn_3 3.0.0） | 61.6 | 94.8 | **121.2** | **124.3** |
| hcTriton | 17.9 | 24.6 | 31.3 | 31.3 |
| TileLang | 5.9 | 7.1 | 7.2 | 7.2 |
| fa2-DeepJIT | 10.8 | 13.9 | **15.8** | **16.0** |
| fa3-DeepJIT | 10.9 | 14.1 | 14.7 | 14.9 |

- FA3 达 BF16 MMA 峰值 52%；FA2 与原生 SDPA 约 38%；自研实现中 hcTriton 31.3、fa2/fa3-DeepJIT 15–16 TFLOPS（第二轮调优，从 3/7.7 提升 2–8 倍），TileLang 7.2；数值均正确（maxdiff 0–0.002）
- 完整报告（含绝对耗时、调优历程、硬件发现、hctlassEx 测试）见 [docs/BENCHMARK.md](docs/BENCHMARK.md)，曲线见 [docs/benchmark_curve.svg](docs/benchmark_curve.svg)

## 目录结构

```
include/deep_jit/           # header-only 公共层 + hpcc/cuda/ascend 后端
  backend/hpcc/             # HPCC 后端（driver/kernel/device/options/backend）
  utils/format_compat.hpp   # 无 <format> 回退
kernels/                    # 生产 GEMM kernel（tuned_gemm.hpcc、wmma_dgemm.hpcc）
  archive/                  # 调优 sweep 与诊断 kernel（实验记录）
attention/                  # BF16 flash-attention 实验 kernel + hcTriton 脚本
  archive/                  # 注意力迭代版本
examples/deepgemm-cpp/      # DeepGEMM 风格 C++ 层 + deep_jit Python 绑定
tests/                      # test_backend、run_final_bench（入口）+ archive/
docs/                       # BENCHMARK.md、benchmark_curve.svg
```

## Release

- 版本：`deepjit0.1.0-hpcc3.10.2.6`；标签 `v0.1.0`–`v0.1.8`
- 分支：`main` + 版本分支（v0.1.0 – v0.1.8）
- 最新：v0.1.8（注意力调优、GEMM 115.2 TFLOPS）

## 免责声明

本仓库为社区移植，与上游项目作者无关；按 MIT 许可分发。问题反馈：dev@deepjit-mars.org。
