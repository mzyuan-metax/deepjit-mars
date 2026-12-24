# 已知问题与规避（KNOWN-ISSUES）

> 现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见 `mars/reports/`）分开记录。

## KI-1 硬件 async copy stride 地址缺陷（已规避：裁剪）

- **现象**：`__builtin_htc_ldg_b128_bsm` 异步拷贝在目标 shared 行 stride ≠ 源 global 行
  stride 时，源侧按目标 stride 取址出错（带 padding 的拷贝错位，wrong 3584/4096）；
  仅 PAD=0（stride 相同）正确。
- **根因**：硬件/驱动能力缺陷——async copy 源侧寻址使用目标 stride。
  3 种规避尝试（inline asm barrier / noinline helper / 独立偏移变量）均无效。
- **规避**：生产路径放弃硬件 async copy，改**寄存器双缓冲**（v23 单缓冲方案，
  4096³ 115.2 TFLOPS）。寄存器级异步 `__builtin_htc_load_global_async128` 可用且正确，
  但 107 TFLOPS 与同步寄存器预取持平，未采用。
- **影响版本**：v0.1.1 起所有版本（生产路径已裁剪）。
- **是否上游缺陷**：否（平台硬件/驱动特性）。
- **状态**：已规避（证据：`kernels/archive/async_*.hpcc` + `tests/archive/run_async_*.cpp`
  入库存档；`docs/BENCHMARK.md` §5.1）。

## KI-2 PAD 奇数触发 Memory Violation（已规避：约束 PAD 偶数）

- **现象**：bsm 16B 目标需 16B 对齐；PAD 取奇数触发 Memory Violation(0x4)。
- **根因**：对齐约束（硬件）。
- **规避**：**PAD 必须取偶数**（生产配置 PAD=4）。
- **影响版本**：v0.1.1 起。
- **是否上游缺陷**：否（平台硬件约束）。
- **状态**：已规避（约束写入 kernel 配置与 AGENTS.md）。

## KI-3 arrive 语义：arrive(64+X) 不再等待（已规避：arrive(64)）

- **现象**：`__builtin_htc_arrive(64+X)`（X≥1）时不再等待全部 async 完成。
- **根因**：arrive 计数语义（平台）。
- **规避**：等待全部 async 完成须 `arrive(64)`。
- **影响版本**：v0.1.1（async 探针期）。
- **是否上游缺陷**：否（平台语义）。
- **状态**：已规避（随 KI-1 裁剪不再触及）。

## KI-4 uint4 共享写在 PAD≠0 时失效（已规避：4×32-bit 写）

- **现象**：uint4（16B）共享写在 PAD≠0 时结果错误（78 TFLOPS 档实测错）；
  改 4×32-bit 写后正确且更快（93.7 → 后续 115 TFLOPS）。
- **根因**：宽写与 padding 布局交互（平台）。
- **规避**：共享写用 4×32-bit（对齐安全）。
- **影响版本**：v0.1.1 调优期 → v0.1.4（v14 定稿）。
- **是否上游缺陷**：否。
- **状态**：已规避（生产 kernel 采用 4×32-bit 写）。

## KI-5 32 warps（2048 线程）launch 被拒（约束：warp 上限 16）

- **现象**：block_dim 2048 线程 launch 返回错误码 9；16 warps（1024 线程）正常。
- **根因**：硬件线程数上限。
- **规避**：warp 数 ≤ 16；launch 前检查（`mars/tests/test_jit_contract.cpp` T5 复验）。
- **影响版本**：全部。
- **是否上游缺陷**：否（硬件约束）。
- **状态**：已确认为平台约束（2026-12-24 T5 真机复验）。

## KI-6 64 KiB 动态 shared memory 上限（host 侧检查）

- **现象**：动态 smem > 64 KiB 时 launch 被拒。
- **根因**：硬件上限（Device 查询 smem_optin = 65536 B，2026-12-24 B2 复验）。
- **规避**：框架 host 侧 launch 前检查（>64 KiB 抛异常，T4 复验）；kernel 设计 smem ≤ 64 KiB。
- **影响版本**：全部。
- **是否上游缺陷**：否。
- **状态**：已确认（T4 真机复验）。

## KI-7 include 解析器 header digest 按 runtime 缓存（上游契约）

- **现象**：运行中修改 tracked header 内容后，同一 Runtime 的 `cache_key` 不变
  （2026-12-24 B5 初测 FAIL 根因）。
- **根因**：上游设计——header digest 缓存于 Parser 实例（runtime 生命周期），
  上游文档明确「recreate the runtime after changing tracked header files」。
- **规避**：修改 tracked header 后重建 Runtime（或进程重启）。
- **影响版本**：全部（上游契约，非移植引入）。
- **是否上游缺陷**：否（上游文档化行为）。
- **状态**：已确认为上游契约；测试侧以新建 Runtime 规避（B5 复验 PASS）。

## KI-8 注意力内核与 FA3 差距（约 7.8×，实验性质）

- **现象**：fa2/fa3-DeepJIT 15.8–16.0 TFLOPS vs FA3 124.3 TFLOPS @4096 h32。
- **根因**：无 cp.async 四阶段流水（FA2 trait `<128,64,64,4>` 已反查）；每 N tile
  3 次 `__syncthreads`；P@V wmma matrix_b row_major 加载路径为标量读 + bf16→f16 转换
  （改直接 16-bit 装载无提速，v9 实测持平）。
- **规避/现状**：注意力为**实验性质**交付（数值正确 maxdiff=0）；GEMM 路径是生产交付物。
  继续缩小差距需仿 FA2 四阶段流水（K/V 双缓冲 + 跨阶段异步加载），受 KI-1 硬件约束限制。
- **影响版本**：v0.1.5 起。
- **是否上游缺陷**：否。
- **状态**：待深挖（登记为长期优化方向，不计入功能缺口）。

## KI-9 LaunchOptions::cooperative 未验证（初判不支持，待深挖）

- **现象**：host 侧 cooperative 选项存在（→ hcModuleLaunchKernelEx 路径），但本栈无
  验证过的设备端 cooperative-groups grid 同步 kernel 示例。
- **根因**：设备侧支持面未验证（非确认缺口）。
- **规避**：生产路径不依赖协作启动。
- **影响版本**：全部。
- **是否上游缺陷**：否。
- **状态**：待深挖（`mars/reports/api-coverage.md` ⏳ 项；调研方向：最小 cooperative-groups
  探针验证 hcModuleLaunchKernelEx + 设备同步语义）。

## KI-10 htcc 工具链回退（移植期适配，已固化）

- **现象**：目标工具链无 `<format>` 头；elfutils 头缺失。
- **根因**：工具链能力面差异。
- **规避**：`include/deep_jit/utils/format_compat.hpp`（`{fmt}` 回退，torch 自带 fmt 头）；
  `include/deep_jit/utils/exception.hpp`（backtrace 退化 dladdr）。
- **影响版本**：v0.1.0 起（已固化入框架）。
- **是否上游缺陷**：否（上游假设有 `<format>`，Mars 工具链回退属移植适配）。
- **状态**：已解决（随框架交付）。