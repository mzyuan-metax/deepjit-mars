# deepjit-mars

## 概述

DeepJIT 的 Mars HTHPCC 后端移植：保留上游 header-only C++20 公共层（运行时配置、include 解析、哈希缓存、编译调度、pybind11 API），新增 `deep_jit::HPCC` 后端，使用 `htcc` 编译 `.hcfb`、`hcModuleLoadData` 加载、`hcModuleGetFunction` 解析 kernel、`hcModuleLaunchKernel` / `hcModuleLaunchKernelEx` 启动。附带一个基于 DeepJIT 的 DeepGEMM 风格 BF16 GEMM 路径与基准。

> 上游：<https://github.com/deepseek-ai/DeepJIT>（MIT）。

## 特性

- HPCC 后端：`deep_jit::Runtime<deep_jit::HPCC>`，API 与上游 CUDA/Ascend 后端同形
- 编译：`htcc -x hpcc -fatbc` 生成 `.hcfb`；支持 `-O`/`-use-fast-math`/`-g`/额外 flags/arch
- 加载/启动：`hcModuleLoadData` + `hcModuleGetFunction(tag)` + `hcModuleLaunchKernel`（无属性快路径）/ `hcModuleLaunchKernelEx`（cooperative 属性）
- 缓存：共享磁盘缓存（`cache_v2/<tag>/<digest>/` 原子发布）+ 内存缓存；`DJ_JIT_CACHE_DIR` 配置
- 工具链兼容：无 `<format>` 时回退到 `{fmt}`（torch 自带 fmt 头）；无 elfutils 头时 backtrace 退化为 dladdr
- 附带 BF16 GEMM 路径：`examples/deepgemm-cpp/` 复刻 DeepGEMM 的 C++ JIT 调用结构；`kernels/` 含调优后的 wmma BF16 GEMM kernel
- 下游集成：`deep-gemm-mars` 仓库的 `bf16_gemm_*` 可路由到本仓库的 DeepJIT HPCC 后端（`backend='deepjit'`，见 deep-gemm-mars AGENTS.md）

## 编译

前置：Mars HTHPCC SDK（`/opt/hpcc`）、PyTorch（含 `torch/csrc/stable/accelerator.h`）、`g++`（C++20）或 `htcc`。

```bash
g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I<torch>/include -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
  -I<torch>/include/fmt \
  tests/bench_deepjit_gemm.cpp \
  -L<torch>/lib -Wl,-rpath,<torch>/lib -L/opt/hpcc/lib -Wl,-rpath,/opt/hpcc/lib \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o bench_deepjit_gemm
```


## 性能对比（BF16 GEMM，真机全量验证）

同机实测（BF16 输入输出 / FP32 累加，A@B^T；hcBLAS 为 `torch.matmul` 基准，hcTriton 为 9 配置扫描最优）：

| 形状 (M×N×K) | hcBLAS (TFLOPS) | hcTriton (TFLOPS) | DeepGEMM(DeepJIT 版) (TFLOPS) | DeepJIT vs hcBLAS |
|---|---|---|---|---|
| 512³ | 23.1 | 13.7 | 7.0 | -69.7% |
| 1024³ | 88.9 | 31.3 | 33.5 | -62.3% |
| 2048³ | 129.2 | 68.1 | 61.7 | -52.2% |
| 4096³ | 194.5 | 84.9 | **101.4** | -47.9% |
| 2048×7168×2048 | 166.5 | 79.9 | 89.5 | -46.2% |
| 4096×4096×14336 | 198.1 | 88.7 | 80.6 | -59.3% |
| 8192³ | 225.1 | 88.6 | **103.6** | -54.0% |

- 4096³ 上 DeepJIT 版 **101.4 TFLOPS**，较初始基线 42.6 TFLOPS 提升 **+138%**，超过 hcTriton 19%
- 同机 BF16 MMA 指令峰值 239 TFLOPS（mma_perf）：hcBLAS 81%、hcTriton 36%、DeepJIT 版 42%
- 完整报告与 ±% 明细见 [docs/BENCHMARK.md](docs/BENCHMARK.md)，曲线见 [docs/benchmark_curve.svg](docs/benchmark_curve.svg)

![BF16 GEMM 性能曲线](docs/benchmark_curve.svg)

## 验证

```bash
./tests/test_backend          # vector-add 正确性 + 缓存复用
./tests/bench_deepjit_gemm    # BF16 GEMM 多形状正确性 + 性能
```

真机验证记录：vector add PASS；BF16 GEMM maxdiff 0.015625（BF16 精度级）；冷编译 ~1.1–1.3 s，磁盘缓存命中 ~1.4 ms，内存缓存命中 ~50 µs。

BF16 GEMM 调优后 4096³ 约 101.4 TFLOPS、8192³ 约 103.6 TFLOPS（含向量化 epilogue）（同机型 BF16 MMA 指令峰值约 239 TFLOPS）；形状特化：方阵 256x128x32（warp 64x32，16 warps，PAD=4，4x32-bit 共享写），高 K 形状 128x256x32（warp 64x64，GROUP_M=8）。

## 运行

```cpp
auto jit = std::make_shared<deep_jit::Runtime<deep_jit::HPCC>>(
    deep_jit::Config(root, "DG"));
auto kernel = jit->compile("kernel_name", source);
jit->launch(kernel, {.num_smem_bytes = 0,
                     .grid_dim = dim3(gx, gy, 1),
                     .block_dim = dim3(bx, 1, 1)}, args...);
```

## Release

- 版本：`deepjit0.1.0-hpcc3.10.2.6`
- 分支：`main` + 版本分支；标签 `v0.1.0`
- v0.1.0 之后更新：BF16 GEMM 深度调优（4096³ 42.6 → 99.5 TFLOPS）、形状特化、CPU 侧 PAD=4 4x32-bit 共享写优化、硬件 async copy 地址缺陷记录（见 AGENTS.md 已知限制）

## 免责声明

本仓库为社区移植，与上游项目作者无关；按 MIT 许可分发。问题反馈：dev@deepjit-mars.org。
