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
- BF16 GEMM 调优：128×128×32，16 warps，warp tile 32×32，pad2，寄存器预取，L2 swizzle；4096³ 52.2 TFLOPS（+22.6% vs 调优前），4096×4096×14336 52.1 TFLOPS（+33.3%）

## 6. 已知限制

- 上游 CUDA/Ascend 后端的编译期校验逻辑未在 Mars 上完整复现（nvcc/clang 专属项已裁剪）
- hc_runtime 无 kernel 枚举 API；多 kernel 源需调用方保证 tag==函数名
- 未做 cp.async 异步拷贝；与 MMA 峰值（239 TFLOPS BF16）仍有差距
