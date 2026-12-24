# 依赖清单（DEPS）

> C++/混合项目依赖单一事实源。上游已有依赖声明（本仓无 requirements.txt/setup.py/CMake）
> 保留原位原则不适用——本仓为 header-only + 示例/测试形态，依赖统一记录于此。
> 精确版本锁定见本表；安装脚本 `mars/scripts/install_deps.sh`（离线感知）。

## 构建/运行依赖

| 依赖 | 版本 | 用途 | 说明 |
|---|---|---|---|
| Mars HTHPCC SDK | ≥ 3.10.2.6（校准版本 3.10.2.6） | htcc 工具链 + hc_runtime + 设备查询 | `/opt/hpcc`；htcc 位于 `htgpu_llvm/bin`；`-offload-arch=native` |
| Mars 驱动 | 与 SDK 配套 | GPU 内核态 | `/opt/htdriver`（.run 约定前置） |
| g++ | ≥ 11（C++20） | 主机侧编译（header-only 框架 + 测试/绑定） | Ubuntu 22.04 的 11.4.0 实测 |
| PyTorch（平台构建） | 2.13.1（+torch2.13.1-hpcc3.10.2.6） | torch tensor 入口 / stable ABI / fmt 头 | 仅 Python 绑定与 torch 对拍需要；纯 C++ 路径仅需 hc_runtime |
| Python | 3.12 | deep_jit 扩展 / deep_gemm 集成 | pybind11 绑定 |
| deep-gemm-mars | 0.5.1 | `backend='deepjit'` 路由的宿主包 | 兄弟仓库 [deep-gemm-mars](https://github.com/mzyuan-metax/deep-gemm-mars)（纯 Python wheel） |
| pybind11 | torch 自带/系统版 | Python 绑定编译 | python_api.cpp |

## 测试期可选依赖

| 依赖 | 用途 | 说明 |
|---|---|---|
| hcTriton（triton 平台构建） | `attention/triton_flash_attn.py` 对照脚本 | 非本仓交付 kernel，仅性能对照 |
| flash_attn / flash_attn_3 | 注意力上限参照 | 厂商 wheel，仅对照 |

## 无依赖项（明确声明）

- 无 Python 运行时包依赖（header-only C++ 框架；Python 绑定为可选面）；
- 无 CUDA/Ascend 工具链依赖（上游参考后端不构建）；
- 无 elfutils / `<format>` 强依赖（回退头已固化：dladdr / {fmt}）。