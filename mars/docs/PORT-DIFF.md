# 相对上游差异（PORT-DIFF）

> 上游：DeepJIT（header-only C++20 JIT 运行时，NVIDIA CUDA + HUAWEI Ascend 双后端，MIT）。
> 本文件为人可读的移植差异清单，便于复盘与向上游回馈。

## 1. 保留的上游结构（零改动）

- `include/deep_jit/runtime/`（runtime.hpp / config.hpp / precompiler.hpp）——公共运行时层原样保留。
- `include/deep_jit/cache/`（disk.hpp / memory.hpp）——共享磁盘缓存 + 内存缓存原样保留。
- `include/deep_jit/utils/`——公共工具层原样保留（env/exception/executor/filesystem/gil/hash/
  json/lazy/parser/str/uuid 等）。
- `include/deep_jit/backend/cuda/`、`include/deep_jit/backend/ascend/`——上游参考后端原样保留
  （本平台不可用，无对应硬件/工具链；属框架多后端结构）。
- `include/deep_jit/python_api.hpp`——上游 pybind11 注册机制保留（本仓绑定未使用，见 api-coverage #13）。

## 2. 新增：HPCC 后端（本移植核心交付）

`include/deep_jit/backend/hpcc/`（6 文件）：

| 文件 | 职责 |
|---|---|
| `backend.hpp` | `deep_jit::HPCC` 后端：htcc 工具链发现（`--hpcc-path`/HPCC_PATH）、`compile()`（`htcc -x hpcc -fatbc` → `kernel.hcfb`）、CompilerInfo |
| `driver.hpp` | hc_runtime 动态加载（libhcruntime.so：hcModuleLoadData/hcModuleGetFunction/hcModuleLaunchKernel[Ex] 等惰性符号） |
| `kernel.hpp` | `Kernel::load(dir, env, name)`（**tag==函数名契约**，hc_runtime 无 kernel 枚举 API）+ `launch()` |
| `device.hpp` | 设备查询（hcGetDeviceProperties：SM 数/smem/架构/warpSize=64） |
| `options.hpp` | `CompilerOptions`（-O/-use-fast-math/-g/htcc_flags/extra_htcc_flags/arch）+ `LaunchOptions`（stream/num_smem_bytes/grid/block/cooperative） |
| `stable_torch_utils.h` | torch stable ABI 工具（与上游 CUDA/Ascend 同族） |

后端语义与上游 CUDA 后端同形（compile→cache→load→launch 工作流一致），差异仅在
工具链（htcc vs nvcc）、产物（.hcfb vs .cubin）、加载/启动 API（hc_runtime vs CUDA Driver API）。

## 3. 新增：工具链回退头（移植适配）

- `include/deep_jit/utils/format_compat.hpp`——目标工具链无 `<format>` 时回退 `{fmt}`
  （torch 自带 fmt 头）；上游默认假设有 `std::format`。
- `include/deep_jit/utils/exception.hpp`——elfutils 头缺失时 backtrace 退化为 dladdr。

## 4. 新增：mars 交付物（上游不存在）

- `kernels/`——生产 GEMM kernel（tuned_gemm.hpcc、wmma_dgemm.hpcc）+ `archive/`（sweep/async 诊断记录）。
- `attention/`——BF16 flash-attention 实验 kernel（fa_deepjit.hpcc）+ hcTriton 参考脚本 + `archive/`。
- `examples/deepgemm-cpp/`——DeepGEMM 风格 C++ JIT 调用层（bf16_gemm.hpp dispatch 四特化 +
  bf16_gemm.cuh 设备实现）+ `deep_jit` Python 绑定（python_api.cpp：init/bf16_gemm_nt）。
- `tests/`——test_backend（后端冒烟）+ run_final_bench（GEMM 基准）+ `archive/`（sweep 驱动）。
- `docs/BENCHMARK.md` + `benchmark_curve.svg`——性能报告。
- `mars/`——移植项目规范目录（本目录树）。

## 5. 裁剪/未实现（上游有、本移植无）

| 项 | 处置 | 原因 |
|---|---|---|
| 上游 CUDA 后端编译期校验逻辑（nvcc/clang 专属项） | 未完整复现 | 工具链专属，hpcc 后端按 htcc 能力面实现 |
| `CompilerOptions::post_hook`（编译后 Python 钩子） | hpcc 后端返回空（`get_post_hook_hash` → ""） | 上游 CUDA 专属诊断/后处理面，Mars 路径无对应需求 |
| `dump_ptx`/`dump_sass`（PTX/SASS 转储） | 未实现 | 上游 CUDA 专属产物；htcc 产物为 .hcfb |
| JSON 属性映射 | 不支持 | 仅支持 -O/-use-fast-math/-g/extra flags/arch（AGENTS.md §3） |
| 上游根 `CMakeLists.txt`（调试/IDE 索引用） | 未随仓 | header-only 直接 -I 集成；g++/htcc 命令见 QUICK_START |
| 上游 `tests/test_cuda_proj/`、`tests/test_ascend_proj/` 集成示例 | 未随仓 | 对应后端本平台不可用；mars/tests/ 提供本平台等价测试 |

## 6. 行为契约差异（调用方须知）

- **kernel 名契约**：hc_runtime 无 kernel 枚举 API → kernel 必须 `extern "C"` 导出且
  编译 tag == 函数名；多 kernel 源需调用方保证（上游 CUDA 后端用 CUBIN 符号表可枚举）。
- **缓存目录**：`cache_v2/<tag>/<digest>/`（与上游同构；上游 legacy `cache/<tag>.<digest>/`
  兼容消费）。`DJ_JIT_CACHE_DIR` 语义与上游一致。
- **GIL**：`-DDJ_DISABLE_GIL=1` 纯 C++ 场景（与上游同）。