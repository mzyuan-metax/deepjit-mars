# AGENTS.md

## 1. 仓库概述

DeepJIT（header-only C++20 JIT kernel 编译框架）的 Mars HTHPCC 后端移植 + DeepGEMM 风格
BF16 GEMM 生产路径 + 注意力实验 kernel。

- **上游**：DeepJIT（<https://github.com/deepseek-ai/DeepJIT>，MIT，header-only C++20，
  CUDA + Ascend 双后端）
- **目标栈**：Mars HTHPCC（htcore 架构；`__HPCC_ARCH__==1000`，warpSize=64）
- **mars 版本标识**（仓内唯一载体，§3 规范）：当前迭代线最新 `deepjit0.1.9-hpcc3.10.2.6`
  （SDK 3.10.2.6 校准；header-only 源码分发，无 wheel 附件）
- **内部版本线**：v0.1.0 – v0.1.9（移植 → GEMM 调优 → 注意力调优 → 整合归档，10 个 Release）。
  **版本线考证**：v0.1.x 为 deepjit-mars **自研迭代版本线**，非上游官方 tag——全部 10 个
  版本分支是 main 的祖先提交（线性累积历史，git merge-base --is-ancestor 逐一核实，无分叉
  代码）；分支 v0.1.2 与 v0.1.3 指向同一 commit 8dc0029（= tag v0.1.3，无独立代码变更），
  远端 tag v0.1.2 指向更早提交 e718346（与 8dc0029 差异含 python_api.cpp 代码面）——
  「同 commit」仅分支层面成立；v0.1.9（7373a85）为 main 祖先提交（2026-12-24 快照时与
  main tip 同 commit，main 其后已有文档增量提交）；框架核心（include/deep_jit/）自
  v0.1.0 后零变更。考证详见 `mars/docs/PORT-HISTORY.md`。
- **分支布局**：`main`（默认，上游 main 基线 + 适配优化迭代）+ `v0.1.0`–`v0.1.9` 迭代版本分支；
  Gitee 镜像 `gitee.com/mzyuan-metax/deepjit-mars`（仅代码/tag/Release）。

## 2. 迁移规则与工具

- 本仓为上游源码直移 + 新增后端（非符号盲替换），转换规则不适用 `mars-hpcc-convert` CLI；
  差异清单见 `mars/docs/PORT-DIFF.md`。
- 本地技能（不随仓推送）：`mars-hpcc-github`（目录/发布规范）、`mars-hpcc-offline-build`
  （离线真卡编译验证）、`mars-hpcc-deepjit`（项目专属）、`mars-hpcc-audit`（审计门禁）、
  `mars-hpcc-gpu-specs`（硬件口径）。

## 3. 目录结构

- `include/deep_jit/` — header-only 公共层（runtime/cache/utils）+ `backend/hpcc/`（HPCC
  后端六文件）+ `backend/{cuda,ascend}/`（上游参考，本平台不可用）
- `include/deep_jit/utils/format_compat.hpp` — 无 `<format>` 工具链回退（`{fmt}`）
- `include/deep_jit/utils/exception.hpp` — elfutils 缺失回退（dladdr）
- `kernels/` — 生产 GEMM kernel（`tuned_gemm.hpcc`、`wmma_dgemm.hpcc`）；`kernels/archive/`
  为 sweep 与 async 诊断记录
- `tests/` — `test_backend`（后端冒烟）、`run_final_bench`（GEMM 基准）；`tests/archive/`
  为 sweep/async 驱动
- `attention/` — `fa_deepjit.hpcc`（BF16 flash-attention，register softmax）、
  `triton_flash_attn.py`（hcTriton 参考）、`bench_attn.py`；`attention/archive/` 为迭代版本
- `examples/deepgemm-cpp/` — DeepGEMM 风格 C++ JIT 调用层（四特化 dispatch）+ `deep_jit`
  Python 绑定
- `docs/` — BENCHMARK.md + benchmark_curve.svg（历史全量性能报告）
- `mars/` — 移植项目规范目录（README/QUICK_START/ENV/PERF/PROMPT/DEPS + docs/ + reports/ +
  benchmarks/ + samples/ + tests/ + scripts/），详见 `mars/README.md`

## 4. 构建指南

Mars HTHPCC SDK：`/opt/hpcc`（`HPCC_PATH`，**先于 import torch 设置**）；`htcc`：
`/opt/hpcc/htgpu_llvm/bin/htcc`；kernel 编译 `-offload-arch=native`。

- C++ 测试/基准：`g++ -std=c++20 -O2 -DDJ_DISABLE_GIL=1 -Iinclude -I<torch>/include
  -I$HPCC_PATH/include -I$HPCC_PATH/include/hcr ...` 链接 `-ltorch -ltorch_cpu -ltorch_cuda
  -lc10 -lc10_cuda -l:libhcruntime.so -ldl -lpthread`
- Python 绑定：另需 `-DUSE_HPCC -DUSE_CUDA` + `<torch>/include/torch/csrc/api/include` +
  `/opt/conda/include/python3.12` + `$HPCC_PATH/tools/cu-bridge/include` +
  `$HPCC_PATH/include/common` + `-ltorch_python`
- 资源纪律：编译/测试 `taskset -c 0-7 nice -n 10`（限核降优先级）；GPU 段 flock 排队
  （`/home/test/.gpu-test.lock`）；非交互 shell 需 `LD_LIBRARY_PATH` 补
  `$HPCC_PATH/htgpu_llvm/lib`（libhtomp.so 运行解析）
- 完整命令：`mars/QUICK_START.md`；环境快照：`mars/ENV.md`

## 5. 已知问题与规避（摘要；全量见 mars/docs/KNOWN-ISSUES.md）

| # | 现象 | 规避 |
|---|---|---|
| KI-1 | 硬件 async copy（`__builtin_htc_ldg_b128_bsm`）目标/源 stride 不等时源侧取址错位 | 生产路径禁用，寄存器双缓冲替代 |
| KI-2 | PAD 奇数触发 Memory Violation(0x4) | PAD 必须偶数（生产 PAD=4）；bsm 16B 目标需 16B 对齐 |
| KI-3 | `__builtin_htc_arrive(64+X)`（X≥1）不再等待 | 等待全部 async 完成用 `arrive(64)` |
| KI-4 | uint4 共享写在 PAD≠0 时失效 | 4×32-bit 共享写 |
| KI-5 | 32 warps（2048 线程）launch 报 9 | warp 数 ≤ 16 |
| KI-6 | 动态 smem > 64 KiB launch 被拒 | host 侧 launch 前检查；kernel smem ≤ 64 KiB |
| KI-7 | 改 tracked header 后同一 runtime 的 cache_key 不变 | 解析器 header digest 按 runtime 缓存（上游契约）——重建 runtime |
| KI-9 | cooperative 启动设备侧未验证 | 生产路径不依赖；登记待深挖 |
| KI-10 | 工具链无 `<format>` / elfutils | format_compat.hpp（`{fmt}`）/ exception.hpp（dladdr）回退 |

## 6. 验证状态

**2026-12-24 功能测试闭环批次（main 分支，真机 Mars GPU，SDK 3.10.2.6）：
`bash mars/tests/run_all.sh` → SUMMARY ALL_PASS，RUNNER_EXIT=0**（Runner 可复现门禁：
runner 改动后实跑验证，本批两轮 ALL_PASS——含 B5 修正后最终轮）。

### 测试覆盖明细（四态清单：mars/reports/）

- **算子 8/9 支持（88.9%）**：`mars/reports/ops-coverage.md`——JIT 链冒烟（T1）、生产 GEMM
  单导出（run_final_bench 六形状）、dispatch 四特化（bench_deepgemm_cpp 七形状）、Python
  扩展 GEMM（P1/P2）、注意力 fa2/fa3/fa2_128（A2/A3）；1 不支持 = 硬件 async copy 路径
  （有意裁剪，KI-1）。
- **函数 API 17/18 支持（94.4%）**：`mars/reports/api-coverage.md`——C++ 核心 API（B1–B6 +
  T 系列）、Python 扩展（init/bf16_gemm_nt）、deep_gemm 集成契约（P3–P5）；1 不支持 =
  通用 `get_jit()` 透出（有意裁剪）；1 初判不支持待深挖 = cooperative（不计入分母）。
- 测试代码：`mars/tests/`（run_all.sh 一键；T1–T7 契约 / B1–B6 API 面 / A1–A4 注意力 /
  P1–P7 Python 集成）。

### 真机实测数据（本批最终轮，2026-12-24）

- JIT 链：compile→load→launch→verify 全链 PASS（vector add out=3.5 精确）；kernel 名契约
  负例（错误 tag）抛异常 PASS；内存缓存同句柄 PASS。
- 缓存层次：冷编译 521.2 ms → 磁盘缓存 1.9 ms（~274×）→ 内存缓存 ~48–66 µs；launch
  开销中位数 9.4 µs。
- GEMM 数值：maxdiff 0.015625（8192³ 0.03125，BF16 精度级，vs fp32 参考）；平台基线
  对拍（vs torch BF16 matmul，hcBLAS 路径）maxdiff=0.5000（容差 3.61）PASS。
- GEMM 性能：dispatch 4096³ **115.5** / 8192³ **120.5** / 4096×4096×14336 **117.4** /
  2048×7168×2048 **97.0** TFLOPS；wmma 单导出 4096³ 105.0；Python 路由（deep_gemm
  backend='deepjit'）4096³ 115.7（两批次范围 71.6–115.7，host 分发开销受主机负载影响）。
  SDK 基线（同机既有实测）：hcBLAS 194.5 / hctlassEx 193.7 @4096³；mma 指令峰值 239。
  详见 `mars/PERF.md`。
- 注意力（实验）：vs CPU fp32 参考 maxdiff 0.000173–0.000289；fa2_deepjit_128 @4096 h32
  15.9 TFLOPS（v0.1.8 分支计时复测 fa2/fa3/fa2_128 = 14.8/14.9/15.9）。
- 边界约束复验：smem>64KiB host 侧拒绝（T4）、32 warps launch 拒绝 + 16 warps 正常（T5）、
  设备查询 104 SM / smem opt-in 65536 B / warp 64（B2）；async copy stride/PAD 约束引用
  v0.1.1 迭代实测（`kernels/archive/` + `tests/archive/` 存档，KI-1/KI-2）。
- 历史迭代基线（既有实测，AGENTS 前版记录）：GEMM 调优史 42.6 → 115.2 TFLOPS（+170%）；
  注意力 3–7.7 → 15.8–16.0 TFLOPS；FA3 124.3 / FA2 90.6 / SDPA 90.1 / hcTriton 31.3 /
  TileLang 7.2 @4096 h32。

### 分支等价比对矩阵（10 分支逐项结论，2026-12-24）

方法：git fetch 后逐对 tree SHA 比对 + 祖先关系核实 + 差异代码面分类；代码树不同者真机
独立冒烟（test_backend JIT 链 + bench_deepgemm_cpp GEMM 数值），树等价/仅文档差异者引用
覆盖证据。

| 分支 | tip / tree | 与 main 关系 | 结论 | 证据 |
|---|---|---|---|---|
| v0.1.0 | 5361931 / 010bea4 | 祖先；代码树不同（初始移植基线） | 真机独立测试 PASS | test_backend PASS；bench 4096³ 52.2 / 8192³ 53.9 TFLOPS，maxdiff 0.015625（branch-logs/v0.1.0.log） |
| v0.1.1 | 456a83a / 5edde1e | 祖先；代码树不同（GEMM 第一轮调优） | 真机独立测试 PASS | test_backend PASS；bench 99.9/103.0；tuned_gemm.hpcc 编译可构建（.hcfb 302652 B） |
| v0.1.2 | 8dc0029 / 9ad3fec | 祖先；代码树不同（基准同步+绑定修正） | 真机独立测试 PASS | test_backend PASS；bench 100.1/103.2；deep_jit.so + pycheck OK |
| v0.1.3 | 8dc0029 / 9ad3fec | **与 v0.1.2 同 commit** | **树等价，由 v0.1.2 覆盖** | 同 SHA/同 tree（git rev-parse 核实） |
| v0.1.4 | 484b9df / c8eed29 | 祖先；代码树不同（hcBLAS 归一+sweep 实验） | 真机独立测试 PASS | test_backend PASS；bench 99.9/103.0；python binding PASS |
| v0.1.5 | e01ec57 / a78b69f | 祖先；代码树不同（+注意力 kernel） | 真机独立测试 PASS | test_backend PASS；bench 99.7/102.9；python binding PASS；fa_deepjit.hpcc 编译 OK（97572 B） |
| v0.1.6 | 7a7e5a0 / 7623e10 | 祖先；**对 v0.1.5 仅文档差异**（README+BENCHMARK.md，零代码文件） | 代码由 v0.1.5 覆盖；另补直接证据 | git diff --name-only 核实零代码文件；test_backend PASS + bench 100.0/102.9（branch-logs/v0.1.6-cont2.log） |
| v0.1.7 | d5da0b7 / 81d3ed9 | 祖先；代码树不同（GEMM 最终调优 115 TFLOPS） | 真机独立测试 PASS | test_backend PASS；bench 115.6/120.4；python binding PASS |
| v0.1.8 | 86686e4 / 9bda19b | 祖先；代码树不同（注意力调优） | 真机独立测试 PASS | test_backend PASS；bench 115.4/120.3；python binding PASS；fa 编译 OK（113292 B）；注意力计时 fa2/fa3/fa2_128 = 14.8/14.9/15.9 TFLOPS @4096 h32 |
| v0.1.9 | 7373a85 / a797435 | **与 main 同 commit** | **树等价，由 main 覆盖** | 同 SHA（7373a85）；main 全量 runner ALL_PASS |

> 注（2027-01-01 复核）：本表为 2026-12-24 快照记录。v0.1.3 行「与 v0.1.2 同 commit」指
> **分支 tip 层面**（分支 v0.1.2 与 v0.1.3 同指 8dc0029 = tag v0.1.3）；远端 tag v0.1.2
> 指向更早提交 e718346，与 8dc0029 差异含 python_api.cpp 代码面——「同 commit」仅分支
> 层面成立。v0.1.9 行「与 main 同 commit」以当日 main tip 7373a85 为口径；main 其后已有
> 文档增量提交，v0.1.9 仍为 main 祖先提交。tag 一律不动（禁 force-push）。

结论：10/10 分支覆盖结论齐全——2 项树等价（v0.1.3≡v0.1.2、v0.1.9≡main）、1 项仅文档
差异（v0.1.6 代码由 v0.1.5 覆盖 + 直接证据补齐）、7 项真机独立测试全 PASS。框架核心
（include/deep_jit/）全版本线零变更，JIT 契约语义一致。

### 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-24 | 全树红线审计（audit.sh，推送前门禁） | deepjit-mars 全树（含 mars/ 新增、README 双语版、AGENTS.md） | **AUDIT PASS**（六项检查零命中：禁串/CI/运维信息/README GPU 型号/X 系型号全树/README SDK 版本号） | 无真命中；禁串扫描仅自然词误报（脚本已过滤） | 放行推送；后续增量推送前复跑 |

## 7. 已知限制 / 边界

- 上游 CUDA/Ascend 后端的编译期校验逻辑未在 Mars 上完整复现（nvcc/clang 专属项已裁剪）；
  JSON 属性映射、post_hook、PTX/SASS 转储未实现（上游 CUDA 专属面）。
- hc_runtime 无 kernel 枚举 API；多 kernel 源需调用方保证 tag==函数名。
- 未采用硬件 async copy（KI-1）；寄存器级 async（`__builtin_htc_load_global_async128`）
  可用且正确，但 107 TFLOPS 与同步寄存器预取持平。
- mma_perf 参考实现提示的三条主收益已落地：降寄存器压力、提 fragment 复用（BK=64）、
  提并发 CTA（单缓冲 2 CTA/SM）。
- 64 KiB smem 上限；warp 数上限 16（KI-5/KI-6）。
- 注意力与 FA3 差距（约 7.8×）：无 cp.async 四阶段流水、每 N tile 3 次 `__syncthreads`；
  **注意力内核为实验性质，未达生产质量；GEMM 路径是生产交付物**。
- Python 路由 TFLOPS 受主机 CPU 负载影响有波动（71.6–115.7 @4096³）；生产高频路径建议
  C++ 侧句柄缓存调用。
- cooperative 启动设备侧支持面待深挖（KI-9）。

## 8. 相关技能

`mars-hpcc-github`（目录/README/发布规范）、`mars-hpcc-offline-build`（离线真卡编译验证）、
`mars-hpcc-deepjit`（项目专属约定）、`mars-hpcc-audit`（审计门禁）、`mars-hpcc-gpu-specs`
（硬件口径）、`mars-hpcc-deep-gemm`（GEMM 风格参照）、`mars-hpcc-flash-attention`（注意力
对拍参照）。技能不随仓推送，仅名字登记。