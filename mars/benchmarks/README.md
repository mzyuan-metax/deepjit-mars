# 性能基准原始数据（benchmarks）

> 本目录存性能脚本与**原始结果数据**（非只写结论），保证可复现、可复核。
> 台账与口径说明见 `mars/PERF.md`；历史全量报告见 `docs/BENCHMARK.md`。

## 原始数据

| 文件 | 内容 | 采集条件 |
|---|---|---|
| `raw/bench-20261224-final.log` | 2026-12-24 功能测试闭环最终轮：run_final_bench 六形状 / bench_deepgemm_cpp 七形状 / 注意力 A1-A4 / 契约 T 全项 / 磁盘缓存冷热对比 / runner SUMMARY | Mars GPU 单卡（CUDA_VISIBLE_DEVICES=1），SDK 3.10.2.6，htcc 1.0.0，g++ 11.4.0，torch 2.13.1 平台构建；`bash mars/tests/run_all.sh` |

## 复现

```bash
bash mars/tests/run_all.sh        # 一键全量（含 GEMM/注意力基准 + 正确性）
```

单独基准：

```bash
# wmma 单导出 GEMM（六形状正确性 + TFLOPS + launch 开销）
<repo根> && /tmp/run_final_bench
# dispatch 四特化 GEMM（七形状）——cwd 须在 examples/deepgemm-cpp
cd <repo>/examples/deepgemm-cpp && /tmp/bench_deepgemm_cpp
```

构建命令见 `mars/QUICK_START.md` §1。

## SDK 基线数据来源

hcBLAS / hctlassEx / hcTriton / TileLang / mma_perf 同机对照为 2026-12-22 迭代批次实测
（`docs/BENCHMARK.md` §1/§3，证据脚本 scratch/ 系列见该文档 §8）；本批未重跑 SDK 基线
（环境未变，引用既有同口径实测，见 PERF.md §1 口径说明）。