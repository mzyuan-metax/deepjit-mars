# 真机环境快照（ENV）

> 2026-12-24 功能测试闭环批次核实。air-gapped 真卡机（Mars GPU），不含内网 IP/凭据。

## 硬件

| 项 | 值 |
|---|---|
| GPU | Mars GPU（Mars HTHPCC 平台） |
| 设备属性（hcGetDeviceProperties） | 104 SM；动态 smem opt-in 上限 65536 B（64 KiB）；warpSize 64；架构 `htcore1000`（`__HPCC_ARCH__==1000`） |
| 显存 | 64 GB HBM2e |
| CPU | 128 核（编译纪律：`taskset -c 0-7 nice -n 10`） |

## 软件栈

| 组件 | 版本/路径 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（`HPCC_PATH`） |
| htcc | `/opt/hpcc/htgpu_llvm/bin/htcc`，version 1.0.0 (a4e493749b)，目标 x86_64-unknown-linux-gnu |
| 运行时 | `libhcruntime.so`（/opt/hpcc/lib；hc_runtime API） |
| 主机编译器 | g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0，C++20 |
| Python | 3.12.11（`/home/test/venv-deepjit-func`） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6（平台构建，`/home/test/fa-venv` site-packages 同源） |
| deep_gemm 包 | 0.5.1（deep-gemm-mars wheel，venv-deepjit-func 内；`backend='deepjit'` 路由至本仓扩展） |
| deep_jit 扩展 | `deep_jit.so`（venv-deepjit-func site-packages，由 examples/deepgemm-cpp/csrc/python_api.cpp 构建） |

## 关键环境变量

| 变量 | 用途 |
|---|---|
| `HPCC_PATH` | SDK 根（/opt/hpcc）；**先于 import torch 设置**（平台约定） |
| `CUDA_VISIBLE_DEVICES` | 选卡（测试默认 1；GPU0 为外部服务保留） |
| `DJ_JIT_CACHE_DIR` | JIT 磁盘缓存根（默认 $HOME/.dj；runner 用独立目录做冷/热对比） |
| `LD_LIBRARY_PATH` | 非交互 shell 需补 `${HPCC_PATH}/htgpu_llvm/lib`（libhtomp.so 等运行解析） |

## 编译口径

- kernel：`htcc -x hpcc -offload-arch=native -fatbc --hpcc-path=$HPCC_PATH [-O<level>] [-use-fast-math] [-g] [-I...] src.hpcc -o out.hcfb`
- C++ 测试/绑定：`g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 -I<repo>/include -I<torch>/include ...`
  链接 `-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda [-ltorch_python] -l:libhcruntime.so -ldl -lpthread`
  （Python 绑定另需 `-DUSE_HPCC -DUSE_CUDA` + torch/csrc/api/include + python3.12 + cu-bridge/common include，见 AGENTS.md §4）。

## 依赖安装来源

air-gapped：依赖 wheel 预置 wheelhouse 离线安装（`pip install --no-index --find-links`），
见 `mars/scripts/install_deps.sh` 与 `mars/DEPS.md`。