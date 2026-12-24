# Demo：BF16 GEMM via deep_jit（Python）

> 案例：用 `deep_jit` Python 扩展跑 DeepGEMM 风格 BF16 GEMM（A @ B^T），
> 与 fp32 参考对拍并报告 TFLOPS。这是本仓生产交付路径的最小可运行示例。

## 运行

```bash
bash mars/samples/bf16_gemm_deepjit/run.sh
```

条件：Mars GPU 真机 + torch 平台构建 + 本仓 `deep_jit` 扩展已构建
（`mars/QUICK_START.md` §1.2）+ `HPCC_PATH` 已设置（脚本默认 /opt/hpcc）。
run.sh 自动探测解释器（venv-deepjit-func → venv 内 python3）与仓库根。

## 预期输出

```
shape 4096x4096x4096: maxdiff=0.0156 (tol=...) OK
deep_jit bf16_gemm_nt 4096^3: X.XXX ms  XXX.X TFLOPS
SAMPLE PASS
```

- `maxdiff` 为 BF16 输出 vs fp32 参考的最大绝对差（BF16 精度级 ~0.02–0.5，随形状/数值规模）；
- TFLOPS 量级：4096³ 约 115（C++ 直调档；Python 路由受主机负载影响有波动，见 `mars/PERF.md`）。

## 结果记录

`results/20261224.txt`——2026-12-24 真机实际运行输出（原文）。