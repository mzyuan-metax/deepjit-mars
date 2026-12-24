# mars/ 目录说明

> deepjit-mars 移植项目规范目录。上游源码原始结构（include/、tests/ 等）保持原样，
> 移植新增的全部项目文件存放于此。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件——mars 目录总说明 |
| `QUICK_START.md` | 快速上手：详细编译/验证/运行步骤（根 README 只留代码块） |
| `ENV.md` | 真机环境快照（SDK/工具链/torch/设备属性/环境变量） |
| `PERF.md` | 性能基准与优化台账（SDK 同口径基线 + 绝对值 + 优化空间评估） |
| `PROMPT.md` | 完整提示词（README「提示词」节入口） |
| `DEPS.md` | 依赖清单（C++/混合项目：依赖 + 版本 + 说明） |
| `docs/` | 项目文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK / 文档索引 |
| `reports/` | 测试报告与覆盖率清单（ops-coverage / api-coverage，四态） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `samples/` | Demo 案例（一案例一文件夹：入口 + 数据 + 结果 + 案例 README） |
| `tests/` | 可复现功能测试代码（run_all.sh 一键 runner） |
| `scripts/` | 依赖安装等脚本（install_deps.sh，离线感知） |
| `README.orig.md` | 上游 DeepJIT README 备份 |

## 与根目录 README / AGENTS.md 的分工

- **根 `README.md` / `README_CN.md`**：仓库主入口（十节结构），编译/验证/运行只留可复制代码块；
- **根 `AGENTS.md`**：约束、条件、过程描述、验证数据、已知限制、审计记录、分支等价矩阵；
- **`mars/`**：移植项目细节（本目录）——覆盖率清单、逐项文档、性能台账、测试代码、Demo。

## 维护技能（本地技能名，不随仓推送）

本目录结构与内容规范依赖：`mars-hpcc-github`（目录规范/测试报告四态/README 十节）、
`mars-hpcc-offline-build`（离线真卡编译验证）、`mars-hpcc-deepjit`（项目专属约定）、
`mars-hpcc-audit`（红线审计门禁）。