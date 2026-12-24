# 上游同步追踪（UPSTREAM-TRACK）

> 记录官方上游 main / tag 的新版本追踪——服务 main 跟官方 main 的长期迭代，
> 以及版本分支的 tag 移植决策。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-22 | DeepJIT main（移植基线，https://github.com/deepseek-ai/DeepJIT，MIT） | 初始移植：header-only 公共层原样 + 新增 HPCC 后端；CUDA/Ascend 参考后端保留 | vector add PASS；JIT 链全链 PASS | main + v0.1.0 |
| 2026-12-24 | （无新上游同步） | 功能测试闭环批次：无上游变更；mars/ 目录规范 + 测试套件 + 文档 | run_all.sh ALL_PASS | main |

## 说明

- **版本线性质**：本仓 v0.1.0 – v0.1.9 为 deepjit-mars **自研迭代版本线**（移植 → GEMM 调优 →
  注意力调优 → 整合归档），非上游官方 tag 移植——与总规范「上游 tag 版本分支」约定的差异
  属项目自迭代线特例（考证详见 `mars/docs/PORT-HISTORY.md`）。
- **上游跟踪基线**：移植时上游 main（header-only C++20，CUDA + Ascend 双后端）。上游若发布
  新公共层变更（runtime/cache/utils），同步策略：公共层增量合入 + HPCC 后端契约复验
  （kernel 名契约 / smem 上限 / warp 上限 / 缓存 digest 构成）。
- **上游 WIP 项**（上游 README 标注 in development，未随基线交付）：cache warmup from history、
  Python compilation API——本仓同样未实现，上游落地后按本表流程评估同步。
- 下次同步触发条件：上游 main 有新提交且涉及 `include/deep_jit/{runtime,cache,utils}/` 公共层，
  或用户指明新版本移植目标。