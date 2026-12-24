# mars/docs 文档索引

> 本目录存放 deepjit-mars 移植项目详细文档。覆盖率摘要在 `mars/reports/`，
> 可复现测试代码在 `mars/tests/`，本目录承载逐项明细、过程记录与追踪。

| 文件 | 内容 |
|---|---|
| `PORT-HISTORY.md` | 版本线迭代表（v0.1.0 – v0.1.9 逐版本：日期/commit/适配改动/性能优化/真卡结论/tag）+ 版本线考证 + 转支持记录 + 反哺去向 |
| `KNOWN-ISSUES.md` | 已知问题与规避（KI-1 – KI-10：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态） |
| `PORT-DIFF.md` | 相对上游 DeepJIT 的差异清单（保留/新增/裁剪/行为契约差异） |
| `UPSTREAM-TRACK.md` | 上游 main/tag 同步追踪表 + 版本线性质说明 |
| `../reports/ops-coverage.md` | 算子覆盖四态清单（8/9 支持） |
| `../reports/api-coverage.md` | 函数 API 覆盖四态清单（17/18 支持） |
| `../PERF.md` | 性能基准与优化台账（SDK 基线对照 + 绝对值 + 优化空间评估） |
| `../QUICK_START.md` | 详细编译/验证/运行步骤 |
| `../ENV.md` | 真机环境快照 |

## 测试脚本用法（mars/tests/）

- 一键入口：`bash mars/tests/run_all.sh`（仓库根目录执行；条件不满足的对应用例 SKIP 不算 FAIL）。
- 组成：
  - `test_jit_contract.cpp`（T1–T7）：JIT 全链 / kernel 名契约（含错误 tag 负例）/ 内存缓存 /
    smem>64KiB 拒绝 / warp 上限 / 编译选项 digest / 冷-热编译计时；
  - `test_api_surface.cpp`（B1–B6）：compile_without_load→load / 设备查询 / 显式 stream /
    lazy jit / include 解析 digest 敏感性 / 编译选项透传；
  - `test_attention_jit.cpp`（A1–A4）：注意力 kernel JIT 链 + CPU fp32 参考对拍 + TFLOPS 冒烟；
  - `test_python_integration.py`（P1–P7）：deep_jit 扩展正确性/输入契约 / deep_gemm 后端解析语义 /
    deepjit 路由数值/回落 / 平台基线（torch BF16 matmul）对拍；
  - `run_all.sh`：构建（taskset 限核降优先级）→ GPU flock 排队 → 逐用例执行 + 磁盘缓存冷热对比 → SUMMARY。
- 结果判读：每用例 `[PASS]/[FAIL]` 行 + 末尾 `SUMMARY ALL_PASS|FAILURES=n`；runner 退出码 0=全过。
- 环境变量：`HPCC_PATH`（默认 /opt/hpcc）、`CUDA_VISIBLE_DEVICES`（默认 1）、`GPU_LOCK`、
  `TORCH_PREFIX`（torch 包目录，自动探测）、`VENV_PY`（集成测试解释器，自动探测）、`OUT`（产物目录）。