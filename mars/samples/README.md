# Demo 案例总述（samples）

> 一案例一文件夹：可运行入口 + 输入数据 + 运行结果 + 案例 README。
> 案例均真实可运行、可复现（条件见各案例 README 与 `mars/QUICK_START.md`）。

| 案例 | 说明 | 运行 |
|---|---|---|
| `bf16_gemm_deepjit/` | BF16 GEMM（A @ B^T）via deep_jit Python 扩展：fp32 参考对拍 + TFLOPS 报告（生产交付路径最小示例） | `bash mars/samples/bf16_gemm_deepjit/run.sh` |

更多可运行入口（非 demo 形态，属测试/基准）：`mars/tests/run_all.sh`（功能测试一键）、
`tests/run_final_bench`、`examples/deepgemm-cpp/tests/bench_deepgemm_cpp`（GEMM 基准）、
`attention/bench_attn.py`（注意力对照，需 hcTriton/厂商包环境）。