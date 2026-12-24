# 算子覆盖清单（ops-coverage）

> deepjit-mars 功能测试批次 2026-12-24（main 分支，真机 Mars GPU，HPCC SDK 3.10.2.6）。
> 四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳ / 转支持 ⬆️。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；「初判不支持」不计入分母。
> 复现入口：`mars/tests/run_all.sh`（一键）；逐项数据见 `mars/docs/` 与 AGENTS.md §6。

## 覆盖率摘要

- 算子类：**8/9 支持**（88.9%）；1 不支持（硬件缺陷有意裁剪）；0 初判不支持；0 转支持。
- 验证方式：真机 JIT 链（compile→load→launch→verify）+ CPU fp32 参考对拍 + torch 参考对拍。

## 支持清单（✅）

| # | 算子/kernel | 说明 | 验证方式与结果 |
|---|---|---|---|
| 1 | `test_add` / `contract_add`（vector add） | JIT 框架冒烟 kernel | `mars/tests/test_jit_contract.cpp` T1：JIT 链全链（htcc 编译→hcModuleLoadData→launch），out=3.50 精确；PASS |
| 2 | `bf16_gemm_nt` @ `kernels/wmma_dgemm.hpcc` | 生产 GEMM kernel 单导出（256×128×32 tile，16 warps） | `tests/run_final_bench.cpp`：512³–8192³ + 4096×4096×14336 六形状，maxdiff 0.015625（8192³ 0.03125，BF16 精度级）；本批最终轮实测 4096³ 105.0 / 8192³ 108.6 / 14336 形状 65.1 TFLOPS；PASS |
| 3 | `bf16_gemm_nt` dispatch 四特化 @ `examples/deepgemm-cpp` | shape 特化 JIT 入口：bk64（256×128×64）/ tall-K（128×256×32）/ square（256×128×32）/ generic（128×128×32） | `examples/deepgemm-cpp/tests/bench_deepgemm_cpp.cpp`：7 形状 maxdiff 0.015625/0.03125；本批最终轮实测 4096³ 115.5、8192³ 120.5、4096×4096×14336 117.4、2048×7168×2048 97.0 TFLOPS；PASS |
| 4 | `bf16_gemm_nt` Python 扩展路径 | `deep_jit.bf16_gemm_nt(a,b,d)`（torch tensor 入口） | `mars/tests/test_python_integration.py` P1：5 形状 vs fp32 参考全过；P2：6 类非法输入（dtype/维度/连续性/K 维/D 形状/对齐）全部按契约报错；P7：vs torch BF16 matmul 平台基线 maxdiff=0.5000（容差 3.61）；PASS |
| 5 | `tuned_gemm.hpcc` sweep 实例（v14/v16/v19 系列） | 调优 sweep 集合（多 kernel 单源，NAME 宏实例化） | 本批：v0.1.1 分支树 htcc 全量编译可构建（.hcfb 产出）；运行态正确性/峰值为迭代史实测（standalone 峰值 116.1 TFLOPS，见 AGENTS.md §5）；sweep 驱动在 `tests/archive/` |
| 6 | `fa2_deepjit`（attention，BLOCK_M=64） | BF16 flash-attention forward（实验性） | `mars/tests/test_attention_jit.cpp` A2：S=512 H=4 随机输入 vs CPU fp32 参考 maxdiff=0.000173；PASS |
| 7 | `fa3_deepjit`（attention，+寄存器预取） | 同上，next-tile K/V 预取变体 | A3：同模块按名加载（tag==函数名契约）+ 对拍 maxdiff=0.000289；PASS |
| 8 | `fa2_deepjit_128`（attention，BLOCK_M=128） | 最快注意力变体（8 warps） | A3 对拍 maxdiff=0.000289；A4：s=4096 h=32 15.9 TFLOPS（文档口径 16.0）；PASS |

## 不支持清单（❌，原因具体）

| # | 项 | 不支持原因 | 替代/规避 |
|---|---|---|---|
| 1 | 硬件 async copy GEMM 路径（`kernels/archive/async_*.hpcc` 系列） | 硬件 async copy（`__builtin_htc_ldg_b128_bsm`）在目标 shared 行 stride ≠ 源 global 行 stride 时源侧按目标 stride 取址出错（带 padding 拷贝错位），仅 PAD=0 正确；且 PAD 奇数触发 Memory Violation(0x4)——**PAD 必须偶数**。属硬件/驱动能力缺陷，无法在本栈修复 | 已裁剪：生产路径改寄存器双缓冲（v23 单缓冲方案）；寄存器级 async（`__builtin_htc_load_global_async128`）可用且正确但性能与同步预取持平，未采用。详见 `mars/docs/KNOWN-ISSUES.md` |

## 初判不支持（⏳，待深挖；不计入覆盖率分母）

- 无。

## 转支持记录（⬆️）

- 无（本批无初判不支持项转正）。

## 备注

- `attention/triton_flash_attn.py`（hcTriton 参考实现，31.3 TFLOPS 历史记录）为对照参考脚本，
  非本仓交付 kernel，未纳入本批算子清单（依赖 hcTriton 环境，历史批次已实测）。
- 上游 CUDA/Ascend 后端（`include/deep_jit/backend/{cuda,ascend}/`）为上游参考代码保留，
  在本平台不可用（无对应硬件/工具链）——属框架多后端结构，不计入本项目算子清单。
- **已知约束复验（本批）**：64 KiB smem 上限（`test_jit_contract.cpp` T4：>64 KiB host 侧拒绝）
  与 16 warps 上限（T5：32 warps/2048 线程 launch 拒绝、16 warps 正常）已真机复验；
  async copy stride 缺陷与 PAD 偶数约束引用 v0.1.1 迭代实测（`kernels/archive/async_*.hpcc` +
  `tests/archive/run_async_*.cpp` 驱动入库存档，结论见 `mars/docs/KNOWN-ISSUES.md` 与
  `docs/BENCHMARK.md` §5.1），本批未重跑（硬件/驱动缺陷，生产路径已裁剪该路径）。