# AGENTS.md

## 1. 仓库定位

DeepJIT 的 Mars HTHPCC 后端移植（header-only C++20）+ DeepGEMM 风格 BF16 GEMM 路径与基准。

## 2. 结构

- `include/deep_jit/backend/hpcc/` — HPCC 后端（backend/driver/kernel/device/options/stable_torch_utils）
- `include/deep_jit/utils/format_compat.hpp` — 无 `<format>` 工具链回退（`{fmt}`）
- `include/deep_jit/utils/exception.hpp` — elfutils 缺失回退（dladdr）
- `include/deep_jit/runtime/runtime.hpp` — backend `load(path, env, kernel_name)` 支持
- `kernels/` — BF16 GEMM wmma kernel（含调优版本）与 sweep 源
- `tests/` — 后端测试 / GEMM 基准驱动
- `examples/deepgemm-cpp/` — DeepGEMM 风格 C++ JIT 调用层

## 3. 约束

- kernel 名契约：kernel 用 `extern "C"` 导出，编译 tag 与函数名一致（hc_runtime 无 kernel 枚举 API）
- 动态 shared memory ≤ 64 KiB（硬件上限），launch 前检查
- 仅支持 `-O`/`-use-fast-math`/`-g`/extra flags/arch；JSON 属性映射不支持
- 无 GIL 的纯 C++ 场景用 `-DDJ_DISABLE_GIL=1`

## 4. 构建环境

Mars HTHPCC SDK：`/opt/hpcc`；`htcc`：`/opt/hpcc/htgpu_llvm/bin/htcc`；`-offload-arch=native`。

## 5. 验证数据

- vector add PASS；BF16 GEMM maxdiff 0.015625
- 冷编译 ~1.1 s → 磁盘缓存命中 ~1.4 ms（~875×）→ 内存缓存命中 ~50 µs
- BF16 GEMM 调优（最终）：方阵 256×128×64、warp 64×32、16 warps、PAD=4、**单 shared 缓冲 + 寄存器双缓冲**、4×32-bit 共享写、GROUP_M=4、kernel 句柄缓存；高 K 形状 128×256×32、warp 64×64、GROUP_M=8。
  - 4096³ 115.2 TFLOPS（相对初始 42.6 +170%）；8192³ 121.0；4096×4096×14336 116.5；2048×7168×2048 95.9。
  - 独立 sweep 峰值 116.1（native arch）；BK=64 + 单缓冲使 smem 从 58KB 降到 29KB（2 CTA/SM）。
  - 同机型 BF16 MMA 指令峰值 239 TFLOPS（mma_perf），hcBLAS 194.5、hctlassEx 193.7、hcTriton 84.9 @4096³。

## 6. 已知限制

- 上游 CUDA/Ascend 后端的编译期校验逻辑未在 Mars 上完整复现（nvcc/clang 专属项已裁剪）
- hc_runtime 无 kernel 枚举 API；多 kernel 源需调用方保证 tag==函数名
- 未采用硬件 async copy（`__builtin_htc_ldg_b128_bsm`）：实测目标 shared 行 stride ≠ 源 global 行 stride 时源侧按目标 stride 取址出错（带 padding 的拷贝错位），仅 PAD=0 正确；当前用寄存器双缓冲（v23 单缓冲）替代
- 寄存器级 async（`__builtin_htc_load_global_async128`）可用且正确，但 107 TFLOPS 与同步寄存器预取持平
- mma_perf 参考实现（1 A + 1 B + 1 累加 fragment）提示：降低寄存器压力、提高 fragment 复用（BK=64）、提高并发 CTA（单缓冲 2 CTA/SM）是三条主收益
- 对齐约束：bsm 16B 目标需 16B 对齐；PAD 取奇数触发 Memory Violation(0x4)，必须取偶数
- `__builtin_htc_arrive(64+X)`：等待全部 async 完成需用 `arrive(64)`，X≥1 时不再等待
- 64 KiB smem 上限；warp 数上限 16（32 warps launch 报错 9）
- 与 MMA 峰值 239 TFLOPS 的差距（约 41%）来自未向量化输出写、未多级深流水、无 async copy

## 7. 注意力算子（实验）

`attention/` 下有 BF16 flash-attention forward 实现，第二轮调优后：
- `fa_deepjit.hpcc`（= v5）：`fa2_deepjit` / `fa3_deepjit`（BLOCK_M=64, BLOCK_N=32, 4 warps）、`fa2_deepjit_128`（BLOCK_M=128, BLOCK_N=32, 8 warps）
- 关键优化：online softmax 在寄存器 + 16-lane shfl 归约（去掉 fp32 shared 分数缓冲）、Q 常驻寄存器 fragment、BLOCK_M=128 提升 K/V 复用
- 数值正确（maxdiff=0 vs SDPA），4096/h32 达 **16.0 TFLOPS**（fa2 14.8 / fa3 14.9），1024 10.8、2048 13.9
- hcTriton 注意力经 block 配置扫描（S>=4096: BM=128 BN=32 8 warps；S<=2048: BM=64 BN=16 4 warps）达 31.3 TFLOPS
- 同机对比：FA3 124.3、FA2 90.6、原生 SDPA 90.1、hcTriton 31.3、fa2/fa3-DeepJIT 15–16、TileLang 7.2 TFLOPS
- 构建：`htcc -x hpcc -offload-arch native -fatbc attention/fa_deepjit.hpcc -o attn.hcfb --hpcc-path=/opt/hpcc -O3`
- 驱动：`attention/run_attn_deepjit.cpp`、`tests/run_attn_final.cpp`（CPU 参考对拍 + 计时）
- 厂商 FA2 kernel traits 已反查：`Flash_fwd_kernel_traits<128, 64, 64, 4>`（BLOCK_M=128, BLOCK_N=64, K=64, 4 stages），其 90 TF 靠 4 阶段流水 + cp.async；本实现的 4–8× 差距主要在此

注意：注意力内核未达到生产质量，仅作可行性与基线记录；`kernels/` 的 GEMM 路径是生产交付物。
