# deepjit-mars

[English](README.md)

## 1. 概述

DeepJIT 是一个轻量级 header-only C++20 GPU kernel JIT 运行时：运行时编译 kernel 源码、
缓存产物（内存 + 共享磁盘）、加载到设备并以后端选项启动。上游面向 NVIDIA CUDA 与
HUAWEI Ascend。本仓库将其移植到 **Mars HTHPCC** 栈：

1. **HPCC 后端**——新增 `deep_jit::HPCC` 后端：`htcc` 将 `.hpcc` 源码编译为 `.hcfb`
   fatbin，经 `hcModuleLoadData` 加载、`hcModuleGetFunction` 解析、
   `hcModuleLaunchKernel[Ex]` 启动。
2. **BF16 GEMM 生产路径**——DeepGEMM 风格形状特化 JIT dispatch。
3. **注意力实验 kernel**——同一 JIT 链上的 BF16 flash-attention forward。

- 上游：<https://github.com/deepseek-ai/DeepJIT>（MIT）
- 本仓库：<https://github.com/mzyuan-metax/deepjit-mars>（MIT，见 LICENSE）

### 版本

全部分支共享同一上游基线（DeepJIT main，header-only C++20）。`v0.1.0`–`v0.1.9` 分支为
本项目自研迭代线（移植 → GEMM 调优 → 注意力调优 → 整合归档），非上游 tag。

| 分支 | 定位 | 状态 | 要点 |
|---|---|---|---|
| `main`（默认） | 上游 main 基线 + Mars 适配 | ✅ 活跃 | 全功能 + 功能测试套件（`mars/tests/`） |
| `v0.1.0` | 迭代快照 | ✅ | 初始移植：HPCC 后端 + 首批 GEMM kernel |
| `v0.1.1` | 迭代快照 | ✅ | GEMM 调优第一轮 + 形状特化 |
| `v0.1.2` / `v0.1.3` | 迭代快照（分支 tip 同 commit） | ✅ | 基准同步 + Python 绑定 |
| `v0.1.4` | 迭代快照 | ✅ | hcBLAS 归一化基准 + TileLang 基线 |
| `v0.1.5` | 迭代快照 | ✅ | DeepGEMM 原生对照 + 注意力 kernel |
| `v0.1.6` | 迭代快照 | ✅ | 对 v0.1.5 仅文档差异 |
| `v0.1.7` | 迭代快照 | ✅ | GEMM 调优至 115 TFLOPS（单缓冲 BK=64） |
| `v0.1.8` | 迭代快照 | ✅ | 注意力调优（register softmax、shape-aware 配置） |
| `v0.1.9` | 迭代快照（现 main 的祖先提交） | ✅ | 仓库布局整合 |

> 注：分支 `v0.1.2` 与 `v0.1.3` 指向同一 commit（8dc0029，即 tag `v0.1.3`）；远端 tag
> `v0.1.2` 指向更早提交（e718346，与 8dc0029 差异含 Python 绑定代码面）——「同 commit」
> 仅分支层面成立。`v0.1.9`（7373a85）为现 `main` 的祖先提交，main 其后已有纯文档增量提交。

## 2. 特性

支持：

- **HPCC 后端**——`deep_jit::Runtime<deep_jit::HPCC>`，与上游 CUDA/Ascend 后端 API 同形
  （compile → cache → load → launch）。
- **JIT 编译**——`htcc -x hpcc -fatbc` 生成 `.hcfb`；支持 `-O<level>`、`-use-fast-math`、
  `-g`、额外 flags、arch 覆盖。
- **kernel 名契约**——kernel 以 `extern "C"` 导出，编译 tag == 函数名（hc_runtime 无
  kernel 枚举 API）。
- **缓存层次**——内存缓存 + 共享磁盘缓存（`cache_v2/<tag>/<digest>/`，原子发布）；
  `DJ_JIT_CACHE_DIR` 配置缓存根；冷编译 ~0.5–1.3 s → 磁盘命中 ~2 ms → 内存命中 ~50 µs。
- **BF16 GEMM 生产路径**——`examples/deepgemm-cpp/` DeepGEMM 风格 C++ JIT dispatch
  （方阵 / 高 K / 通用特化）+ `kernels/` 调优 wmma BF16 GEMM。
- **Python 绑定**——`deep_jit.init(root)` + `deep_jit.bf16_gemm_nt(a, b, d)`；作为
  deep-gemm-mars 包的 `backend='deepjit'` 路由。
- **注意力（实验）**——`attention/fa_deepjit.hpcc` BF16 flash-attention forward
  （register softmax）；数值正确性已验证，性能低于生产级 FA 库。
- **工具链回退**——`{fmt}` 替代 `<format>`、dladdr 替代 elfutils backtrace（固化的
  上游兼容 shim）。

不支持（原因具体）：

- **硬件 async copy GEMM 路径**——平台 async copy 在目标 shared stride ≠ 源 global stride
  时源侧取址错位（硬件/驱动缺陷）；生产路径改寄存器双缓冲。探针存档：`kernels/archive/`。
- **协作启动（cooperative）**——host 侧选项存在；设备端 cooperative-groups 支持未在本栈
  验证（登记待深挖）。
- **CUDA/Ascend 后端**——上游参考代码保留；本平台不可用（无对应硬件/工具链）。
- **JSON 属性映射、编译后 Python 钩子、PTX/SASS 转储**——上游 CUDA 专属面，HPCC 后端未实现。

## 3. 功能

- 可嵌入 header-only JIT 运行时（C++20）：从 C++ 或 Python 扩展自定义 Mars HTHPCC kernel
  的 compile → cache → load → launch。
- DeepGEMM 风格 BF16 GEMM（A @ B^T，FP32 累加），按形状 JIT 特化；亦可经 deep-gemm-mars
  包调用（`backend='deepjit'`）。
- 同一 JIT 链上的实验性 BF16 flash-attention forward kernel。

测试覆盖（真机，2026-12-24 批次；清单见 `mars/reports/`，复现 `bash mars/tests/run_all.sh`）：

- 算子：**8/9 支持（88.9%）**——JIT 链冒烟、生产 GEMM（单导出 + 四特化 dispatch）、
  Python 扩展 GEMM、注意力变体（fa2/fa3/fa2_128）；1 不支持（硬件 async copy 路径，
  有意裁剪，原因已记录）。
- 函数 API：**17/18 支持（94.4%）**——C++ 核心 API（compile/compile_without_load/launch/
  cache_key/lazy 构造/Kernel::load/设备查询/选项/launch 选项/include 解析/缓存）、
  Python 扩展（init/bf16_gemm_nt）、deep_gemm 集成契约；1 不支持（通用 `get_jit()` 透出，
  有意裁剪），1 待深挖（cooperative，不计入分母）。

## 4. 提示词

```text
为 Mars HTHPCC 移植并验证 DeepJIT：保留 header-only C++20 公共层，新增 deep_jit::HPCC
后端（htcc -x hpcc -fatbc -> .hcfb，hcModuleLoadData/GetFunction/LaunchKernel），kernel
以 extern "C" 导出且 tag == 函数名，动态 shared memory ≤ 64 KiB，warp ≤ 16，无内联 PTX；
交付 DeepGEMM 风格 BF16 GEMM 生产路径与注意力实验 kernel；真机以 mars/tests/ 一键 runner
验证（契约 / API 面 / 注意力 / Python 集成），四态覆盖清单入 mars/reports/，遵循仓库
README/AGENTS 规范。
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
T=/path/to/torch/site-packages/torch

# 后端冒烟测试（run_final_bench / bench_deepgemm_cpp 同法构建）
taskset -c 0-7 nice -n 10 g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 \
  -Iinclude -I"$T/include" -I"$HPCC_PATH/include" -I"$HPCC_PATH/include/hcr" \
  tests/test_backend.cpp \
  -L"$T/lib" -Wl,-rpath,"$T/lib" -L"$HPCC_PATH/lib" -Wl,-rpath,"$HPCC_PATH/lib" \
  -ltorch_cpu -ltorch_cuda -ltorch -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread \
  -o /tmp/test_backend
```

详细编译步骤（GEMM 基准、Python 扩展、htcc 独立 kernel 编译）：
[mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh    # 一键：构建 -> GPU 排队 -> 全套件 -> SUMMARY
```

## 7. 运行（Demo）

```python
import os
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")   # 先于 import torch
import torch, deep_jit
deep_jit.init("<repo>/examples/deepgemm-cpp")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
d = torch.empty(4096, 4096, device="cuda", dtype=torch.bfloat16)
deep_jit.bf16_gemm_nt(a, b, d)   # A @ B^T，BF16 输入 / FP32 累加
```

Demo 案例：[mars/samples/README.md](mars/samples/README.md)
（`mars/samples/bf16_gemm_deepjit/run.sh` 运行上例并报告正确性 + TFLOPS）。
C++ 内嵌与详细运行说明：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

- **硬件**：Mars GPU。
- **软件**：HTHPCC SDK ≥ 3.10.2.6（在此基线校准）；配套驱动。
- **主机编译器**：g++（C++20，实测 11.x）。

| 依赖 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6 | `htcc` + `libhcruntime.so` |
| g++ | ≥ 11（C++20） | 主机侧构建 |
| PyTorch（Mars 平台构建） | 2.13 | 仅 Python 扩展面 |
| Python | 3.12 | 绑定 / 集成测试 |
| [deep-gemm-mars](https://github.com/mzyuan-metax/deep-gemm-mars) | 0.5.1 | `backend='deepjit'` 路由宿主包 |

依赖文件：[mars/DEPS.md](mars/DEPS.md)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

- 标签 `v0.1.0` – `v0.1.9`（10 个 Release，迭代开发史）；源码分发（header-only——
  无 wheel 附件）。见 [Releases 页](https://github.com/mzyuan-metax/deepjit-mars/releases)。
- 许可：MIT（见 LICENSE）；上游 DeepJIT 为 MIT。
- Gitee 镜像：<https://gitee.com/mzyuan-metax/deepjit-mars>（仅代码/tag/Release）。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。