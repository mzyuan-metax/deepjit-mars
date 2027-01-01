# 版本移植记录（PORT-HISTORY）

> deepjit-mars 版本线 v0.1.0 – v0.1.9 逐版本记录。日期 = 提交日期（版本线为
> 2026-12-22 单日密集迭代 + 2026-12-24 功能测试闭环批次）。

## 版本线迭代表

| 日期 | 版本/分支 | commit | 上游基线 | SDK | 适配改动 | 性能优化项 | 真卡验证结论 | tag |
|---|---|---|---|---|---|---|---|---|
| 2026-12-22 | v0.1.0 | 5361931 | DeepJIT main（header-only C++20） | 3.10.2.6 | HPCC 后端移植：`deep_jit::HPCC`（htcc `-x hpcc -fatbc` → `.hcfb`、hcModuleLoadData/GetFunction/LaunchKernel）；bf16_dgemm/wmma_dgemm 初始 kernel；Python 绑定雏形 | 初始 4096³ 52.2 TFLOPS（v1 基线 42.6） | 全分支 test_backend PASS；bench_deepgemm_cpp 4096³ 52.2 / 8192³ 53.9 TFLOPS，maxdiff 0.015625 | v0.1.0 |
| 2026-12-22 | v0.1.1 | 456a83a | 同上 | 3.10.2.6 | GEMM 调优第一轮 + shape 特化（tuned_gemm.hpcc）；async copy 探针全家桶（async_* 系列，后归档 kernels/archive/） | 4096³ 99.9 TFLOPS（+91%） | test_backend PASS；bench 4096³ 99.9 / 8192³ 103.0；tuned_gemm.hpcc 全量编译可构建（.hcfb 302652 B） | v0.1.1 |
| 2026-12-22 | v0.1.2 | 8dc0029（分支 tip） | 同上 | 3.10.2.6 | 基准数字同步 + Python 绑定修正 | — | test_backend PASS；bench 100.1/103.2；deep_jit.so 构建 + pycheck 128³/512³ OK | v0.1.2（远端 tag 实指 e718346，见下方考证） |
| 2026-12-22 | v0.1.3 | 8dc0029 | 同上 | 3.10.2.6 | **分支 v0.1.2 与 v0.1.3 指向同一 commit 8dc0029（= tag v0.1.3，无独立代码变更）**——版本线占位/重发布；「同 commit」仅分支层面成立（远端 tag v0.1.2 指向更早提交 e718346，差异含 python_api.cpp 代码面） | — | 树等价 v0.1.2（分支 tip），由 v0.1.2 覆盖 | v0.1.3 |
| 2026-12-22 | v0.1.4 | 484b9df | 同上 | 3.10.2.6 | 基准归一化 hcBLAS=100% + TileLang 基线；sweep_v21/v22 实验 | — | test_backend PASS；bench 99.9/103.0；python binding PASS | v0.1.4 |
| 2026-12-22 | v0.1.5 | e01ec57 | 同上 | 3.10.2.6 | DeepGEMM 原生对照 + 注意力实验 kernel（fa_deepjit.hpcc 初版）+ python_api | — | test_backend PASS；bench 99.7/102.9；python binding PASS；fa_deepjit.hpcc 编译 OK（97572 B） | v0.1.5 |
| 2026-12-22 | v0.1.6 | 7a7e5a0 | 同上 | 3.10.2.6 | **仅文档**（README 去 TileOps 行 + native vs DeepJIT 差距说明；对 v0.1.5 零代码差异） | — | 代码树与 v0.1.5 一致，由 v0.1.5 覆盖；2026-12-24 补直接证据：test_backend PASS + bench 100.0/102.9 | v0.1.6 |
| 2026-12-22 | v0.1.7 | d5da0b7 | 同上 | 3.10.2.6 | **GEMM 最终调优**：256×128×64 单 shared 缓冲 + 寄存器双缓冲 + BK=64 + 句柄缓存（sweep_v23/v25） | 4096³ 42.6 → 115.2 TFLOPS（+170%）；8192³ 121.0 | test_backend PASS；bench 115.6/120.4；python binding PASS；fa 编译 OK | v0.1.7 |
| 2026-12-22 | v0.1.8 | 86686e4 | 同上 | 3.10.2.6 | **注意力调优**：register softmax（16-lane shfl）+ Q 常驻寄存器 + BLOCK_M=128（8 warps）+ shape-aware 配置 | 注意力 3–7.7 → 15.8–16.0 TFLOPS（2–8×） | test_backend PASS；bench 115.4/120.3；python binding PASS；fa 编译 OK（113292 B）；2026-12-24 补计时：fa2/fa3/fa2_128 @4096 h32 = 14.8/14.9/15.9 TFLOPS | v0.1.8 |
| 2026-12-22 | v0.1.9 | 7373a85 | 同上 | 3.10.2.6 | 仓库布局整合（49b47d7：attention/kernels/tests 归档迁移）+ README 引用修正 | — | **树等价 main（2026-12-24 快照口径：同 commit 7373a85）**，由 main 全量 runner 覆盖（2026-12-24 ALL_PASS）；main 其后已有文档增量提交，v0.1.9 仍为 main 祖先 | v0.1.9 |
| 2026-12-24 | 功能测试闭环（main） | （本批增量） | 同上 | 3.10.2.6 | mars/tests/ 功能测试套件（契约 T1-T7 / API 面 B1-B6 / 注意力 A1-A4 / Python P1-P7）+ run_all.sh 一键 runner + 四态清单 + mars/ 目录规范 | 无新优化（复现既有基线） | **run_all.sh ALL_PASS**（冷编译 620 ms → 磁盘缓存 2.1 ms；GEMM 4096³ 115.6 TFLOPS；注意力 16.0 TFLOPS） | —（main 增量） |

未打 tag 的中间提交：3fab325（README 表格）、2645396（基准曲线图）、49b47d7（布局整合，
随 v0.1.9 发布）。e718346（基准报告+曲线+python_api）为**远端 tag v0.1.2 实指提交**——
分支 v0.1.2 tip 为 8dc0029（= tag v0.1.3），e718346 是其祖先（差异含 python_api.cpp
代码面 + README/BENCHMARK 文档）；tag 一律不动、禁 force-push，此处仅记录远端实况。

## 版本线考证

- **v0.1.0 – v0.1.9 为 deepjit-mars 自研迭代版本线**（移植 → GEMM 调优 → 注意力调优 →
  整合归档，10 个 Release），**非上游 DeepJIT 的官方 tag**——上游为 header-only 框架，
  本仓分支命名承载 mars 侧迭代史（与总规范「上游 tag 版本分支」约定的差异属项目自迭代线特例，
  已在 AGENTS.md 记录）。
- 版本线为**线性累积历史**：10 个版本分支全部是 main 的祖先提交（git merge-base --is-ancestor
  逐一核实），无分叉代码；分支 v0.1.2 与 v0.1.3 指向同一 commit 8dc0029（= tag v0.1.3），
  但远端 tag v0.1.2 指向更早提交 e718346（「同 commit」仅分支层面成立）；v0.1.9（7373a85）
  在 2026-12-24 快照时与 main tip 同 commit，main 其后已有文档增量提交（v0.1.9 仍为 main
  祖先提交）。
- 框架核心（include/deep_jit/）自 v0.1.0 后零变更——JIT 契约语义在全部版本一致；
  版本间代码差异集中于 kernel 调优（GEMM/注意力）与实验 sweep。
- 分支等价比对矩阵（2026-12-24，真机证据见 AGENTS.md §6）：10/10 分支覆盖结论齐全，
  无独立未测代码态。

## 转支持记录（⬆️）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （无） | — | — | — | — | — | — |

本批无「初判不支持 → 转支持」项。唯一的初判不支持项（LaunchOptions::cooperative，
待深挖）登记于 `mars/reports/api-coverage.md` 与 `mars/docs/KNOWN-ISSUES.md`。

## 已知能力缺口处置（非转支持，属硬件/上游裁剪）

- 硬件 async copy GEMM 路径：v0.1.1 迭代实证 stride 地址缺陷后**有意裁剪**（生产路径改
  寄存器双缓冲），归档于 `kernels/archive/`——属硬件能力缺口规避，非「初判不支持转支持」。

## 反哺去向（2026-12-24 功能测试闭环批次）

| 类别 | 目标技能 | 经验摘要 | 日期 |
|---|---|---|---|
| ① 项目技能 | `mars-hpcc-deepjit` | 分支等价比对方法（树 SHA + 祖先关系 + 逐分支真机冒烟）；B5 陷阱（include 解析器 header digest 按 runtime 缓存，改 header 须重建 runtime）；runner 可复现门禁实跑口径；P7 平台基线对拍（vs torch BF16 matmul）；v0.1.3/v0.1.6/v0.1.9 树等价结论 | 2026-12-24 |
| ② Mars 平台技能 | —（本批无新增平台级结论） | async copy stride 缺陷 / PAD 偶数 / 64 KiB smem / 16 warps 等既有结论已在此前批次实证并入技能；本批复验一致（T4/T5/B2） | 2026-12-24 |
| ③ 项目规范技能 | `mars-hpcc-github`（建议，只记录） | detached 任务启动状态核实勿用 `pgrep -f <pattern>`——检查命令自身命令行含同串会自匹配误报（与 pkill -f 禁令同族）；建议以日志文件存在性 + 进程精确 PID 核实 | 2026-12-24 |

技能稿：`/home/yuanmingzhuo/dsh-space/deepjit-mars-work/skill-update-SKILL.md`（双写由 lead 执行）。