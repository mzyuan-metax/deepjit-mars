# 快速上手（QUICK_START）

> 详细编译/验证/运行步骤。根 README 的「编译/验证/运行」三节只保留可复制代码块，
> 注意事项与排错统一在此。真机环境口径见 `ENV.md`。

## 0. 前置

- Mars HTHPCC 真卡机：SDK `/opt/hpcc`（`export HPCC_PATH=/opt/hpcc`，**先于 import torch**）；
- GPU 空闲检查：`ht-smi | tail -12`（Process 段无进程再测；共享机用 flock 排队）；
- 编译/测试纪律：`taskset -c 0-7 nice -n 10`（限核降优先级）。

## 1. 编译

### 1.1 C++ 测试/基准（g++，C++20）

```bash
export HPCC_PATH=/opt/hpcc
T=/path/to/torch/site-packages/torch        # torch 包目录（含 include/ 与 lib/）

# 后端冒烟（vector add + 缓存复用）
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I"$T/include" -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  tests/test_backend.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o /tmp/test_backend

# GEMM 基准（wmma 单导出）
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I"$T/include" -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  tests/run_final_bench.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o /tmp/run_final_bench

# deepgemm-cpp dispatch 基准（注意 cwd 须在 examples/deepgemm-cpp 下运行）
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -Iexamples/deepgemm-cpp/include -I"$T/include" \
  -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  examples/deepgemm-cpp/tests/bench_deepgemm_cpp.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o /tmp/bench_deepgemm_cpp
```

### 1.2 deep_jit Python 扩展

```bash
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -shared -fPIC \
  -DUSE_HPCC -DUSE_CUDA -DDJ_DISABLE_GIL=1 \
  -Iinclude -Iexamples/deepgemm-cpp/csrc -Iexamples/deepgemm-cpp/include \
  -I"$T/include" -I"$T/include/torch/csrc/api/include" -I/opt/conda/include/python3.12 \
  -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  -I"$HPCC_PATH/tools/cu-bridge/include" -I"$HPCC_PATH/include/common" \
  examples/deepgemm-cpp/csrc/python_api.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python \
  -l:libhcruntime.so -ldl -lpthread \
  -o /path/to/site-packages/deep_jit.so
```

### 1.3 kernel 独立编译（htcc，JIT 运行时同链）

```bash
"$HPCC_PATH/htgpu_llvm/bin/htcc" -x hpcc -offload-arch=native -fatbc \
  --hpcc-path="$HPCC_PATH" -O3 kernels/wmma_dgemm.hpcc -o /tmp/wmma_dgemm.hcfb
```

## 2. 验证

一键功能测试（推荐；GPU 段自动 flock 排队，构建在锁外）：

```bash
bash mars/tests/run_all.sh          # 退出码 0 = 全过（含允许 SKIP）
# 可选环境变量：CUDA_VISIBLE_DEVICES=1 GPU_LOCK=/home/test/.gpu-test.lock
#               TORCH_PREFIX=... VENV_PY=... OUT=/tmp/myrun
```

单独运行：

```bash
cd <repo> && /tmp/test_backend                       # JIT 链冒烟（out=3.5 精确 + 缓存复用）
cd <repo> && /tmp/run_final_bench                    # wmma GEMM 六形状正确性 + 性能
cd <repo>/examples/deepgemm-cpp && /tmp/bench_deepgemm_cpp   # dispatch 七形状
python3 mars/tests/test_python_integration.py        # Python 集成（需 deep_jit + deep_gemm）
```

判读：`[PASS]/[FAIL]` 行 + `SUMMARY ALL_PASS|FAILURES=n`；GEMM maxdiff ≤ 0.03125
（BF16 精度级，FP32 累加 vs fp32 参考）即正确。

## 3. 运行（Demo / 使用）

### 3.1 C++ 内嵌使用（header-only）

```cpp
#include <deep_jit/backend/hpcc/backend.hpp>
using JIT = deep_jit::Runtime<deep_jit::HPCC>;
auto jit = std::make_shared<JIT>(deep_jit::Config(
    std::filesystem::absolute("my_library_root"), "MYLIB"));
const auto kernel = jit->compile("kernel_name", source);   // tag == extern "C" 函数名
jit->launch(kernel, {.num_smem_bytes = 0,
                     .grid_dim = dim3(gx, gy, 1),
                     .block_dim = dim3(bx, 1, 1)}, args...);
```

### 3.2 Python（deep_gemm 路由）

```python
import os
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")   # 先于 import torch
import torch, deep_jit, deep_gemm
deep_jit.init("<repo>/examples/deepgemm-cpp")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
d = torch.empty(4096, 4096, device="cuda", dtype=torch.bfloat16)
deep_jit.bf16_gemm_nt(a, b, d)                    # A @ B^T，BF16/FP32 累加
# 或经 deep-gemm-mars 后端路由：
out = deep_gemm.bf16_gemm_nt(a, b, d, backend="deepjit")
```

### 3.3 Demo 案例

见 `mars/samples/README.md`（一案例一文件夹：入口 + 数据 + 结果 + 案例 README）。

## 4. 排错

| 现象 | 处置 |
|---|---|
| `libhtomp.so: cannot open shared object file` | 非交互 shell 未加载运行库：`export LD_LIBRARY_PATH=$HPCC_PATH/htgpu_llvm/lib:$LD_LIBRARY_PATH` |
| kernel 解析失败 / 加载报错 | 检查 tag==函数名契约（extern "C" 导出；hc_runtime 无枚举 API） |
| Memory Violation(0x4) | 检查 PAD 偶数 + 16B 对齐（KNOWN-ISSUES KI-2） |
| launch 返回 9 | warp 数 ≤ 16（2048 线程被拒，KI-5） |
| launch 抛 smem 异常 | 动态 smem ≤ 64 KiB（KI-6） |
| 改了 tracked header 但缓存不更新 | 解析器按 runtime 缓存 header digest——重建 Runtime（KI-7） |
| GPU 排队挂起 | `ht-smi` 查卡占用；换空闲卡或等待；勿抢卡 |