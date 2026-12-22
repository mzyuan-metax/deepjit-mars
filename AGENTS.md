# AGENTS.md

## 1. 仓库定位

DeepJIT 的 Mars HTHPCC 后端移植（header-only C++20）+ DeepGEMM 风格 BF16 GEMM 路径 + 注意力实验 kernel。

## 2. 结构

- `include/deep_jit/backend/hpcc/` — HPCC 后端（backend/driver/kernel/device/options/stable_torch_utils）
- `include/deep_jit/utils/format_compat.hpp` — 无 `<format>` 工具链回退（`{fmt}`）
- `include/deep_jit/utils/exception.hpp` — elfutils 缺失回退（dladdr）
- `include/deep_jit/runtime/runtime.hpp` — backend `load(path, env, kernel_name)` 支持
- `kernels/` — 生产 GEMM kernel（`tuned_gemm.hpcc`、`wmma_dgemm.hpcc`）；`kernels/archive/` 为 sweep 与诊断记录
- `tests/` — `test_backend`（后端冒烟）、`run_final_bench`（GEMM 基准）；`tests/archive/` 为 sweep 驱动
- `attention/` — `fa_deepjit.hpcc`（BF16 flash-attention，register softmax）、`triton_flash_attn.py`（hcTriton 参考）、`bench_attn.py`；`attention/archive/` 为迭代版本
- `examples/deepgemm-cpp/` — DeepGEMM 风格 C++ JIT 调用层 + `deep_jit` Python 绑定
- `docs/` — BENCHMARK.md + benchmark_curve.svg

## 3. 约束

- kernel 名契约：kernel 用 `extern "C"` 导出，编译 tag 与函数名一致（hc_runtime 无 kernel 枚举 API）
- 动态 shared memory ≤ 64 KiB（硬件上限），launch 前检查
- 仅支持 `-O`/`-use-fast-math`/`-g`/extra flags/arch；JSON 属性映射不支持
- 无 GIL 的纯 C++ 场景用 `-DDJ_DISABLE_GIL=1`
- 设备端：warpSize=64（warp mask 用 64 位）、`__HPCC_ARCH__==1000`、无内联 PTX、无 `__dp4a`

## 4. 构建环境

Mars HTHPCC SDK：`/opt/hpcc`；`htcc`：`/opt/hpcc/htgpu_llvm/bin/htcc`；`-offload-arch=native`。
Python 绑定构建需 `-DUSE_HPCC -DUSE_CUDA -I<torch>/include -I<torch>/include/torch/csrc/api/include -I/opt/conda/include/python3.12 -I/opt/hpcc/include -I/opt/hpcc/include/hcr -I/opt/hpcc/tools/cu-bridge/include -I/opt/hpcc/include/common`，链接 `-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python -l:libhcruntime.so -ldl -lpthread`。

## 5. 验证数据

- vector add PASS；BF16 GEMM maxdiff 0.015625
- 冷编译 ~1.1–1.3 s → 磁盘缓存命中 ~1.4 ms（~875×）→ 内存缓存命中 ~50 µs
- BF16 GEMM 最终配置：方阵 256×128×64、warp 64×32、16 warps、PAD=4、**单 shared 缓冲 + 寄存器双缓冲**、4×32-bit 共享写、GROUP_M=4、kernel 句柄缓存；高 K 形状 128×256×32、warp 64×64、GROUP_M=8
  - 4096³ 115.2 TFLOPS（相对初始 42.6 +170%）；8192³ 121.0；4096×4096×14336 116.5；2048×7168×2048 95.9
  - 独立 sweep 峰值 116.1；与 GPU 指南 BF16 单指令微基准 116.1 一致
  - 同机 BF16 MMA 指令峰值 239 TFLOPS（mma_perf）；hcBLAS 194.5、hctlassEx 193.7、hcTriton 84.9 @4096³
- 注意力（BF16, non-causal, d=128）：FA3 124.3 / FA2 90.6 / 原生 SDPA 90.1 / hcTriton 31.3 / fa2·fa3-DeepJIT 15.8–16.0 / TileLang 7.2 TFLOPS @4096 h=32；DeepJIT kernel maxdiff=0
  - 调优：register softmax（16-lane shfl）、Q 常驻寄存器、BLOCK_M=128（8 warps）
  - hcTriton 调优：shape-aware 配置（S≥4096: 128×32/8 warps；S≤2048: 64×16/4 warps）

## 6. 已知限制

- 上游 CUDA/Ascend 后端的编译期校验逻辑未在 Mars 上完整复现（nvcc/clang 专属项已裁剪）
- hc_runtime 无 kernel 枚举 API；多 kernel 源需调用方保证 tag==函数名
- 未采用硬件 async copy（`__builtin_htc_ldg_b128_bsm`）：实测目标 shared 行 stride ≠ 源 global 行 stride 时源侧按目标 stride 取址出错（带 padding 的拷贝错位），仅 PAD=0 正确；当前用寄存器双缓冲（v23 单缓冲）替代
- 寄存器级 async（`__builtin_htc_load_global_async128`）可用且正确，但 107 TFLOPS 与同步寄存器预取持平
- mma_perf 参考实现（1 A + 1 B + 1 累加 fragment）提示：降低寄存器压力、提高 fragment 复用（BK=64）、提高并发 CTA（单缓冲 2 CTA/SM）是三条主收益
- 对齐约束：bsm 16B 目标需 16B 对齐；PAD 取奇数触发 Memory Violation(0x4)，必须取偶数
- `__builtin_htc_arrive(64+X)`：等待全部 async 完成需用 `arrive(64)`，X≥1 时不再等待
- 64 KiB smem 上限；warp 数上限 16（32 warps launch 报 9）
- 注意力与 FA3 差距（约 7.8×）：无 cp.async 四阶段流水（FA2 trait `<128,64,64,4>` 已反查）、每 N tile 3 次 `__syncthreads`
- 注意力内核为实验性质，未达生产质量；GEMM 路径是生产交付物
