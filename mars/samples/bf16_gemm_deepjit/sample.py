#!/usr/bin/env python3
"""sample.py — BF16 GEMM via deep_jit (demo).

A @ B^T on BF16 tensors (FP32 accumulate), correctness vs fp32 reference,
TFLOPS report. Run via run.sh (auto-detects interpreter/repo) or directly:

    HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1 python3 sample.py [M N K]
"""
import os
import sys
import time

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")  # before torch import (platform rule)

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXT_ROOT = os.path.join(REPO, "examples", "deepgemm-cpp")


def main() -> int:
    if len(sys.argv) >= 4:
        m, n, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    else:
        m = n = k = 4096

    import deep_jit  # noqa: F401  (after HPCC_PATH is set)
    deep_jit.init(EXT_ROOT)

    torch.manual_seed(0)
    dev = "cuda"
    a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
    d = torch.empty(m, n, device=dev, dtype=torch.bfloat16)

    deep_jit.bf16_gemm_nt(a, b, d)
    torch.cuda.synchronize()

    ref = a.float() @ b.float().t()
    maxdiff = (d.float() - ref).abs().max().item()
    tol = 0.02 * ref.abs().max().item() + 0.05
    ok = maxdiff <= tol
    print(f"shape {m}x{n}x{k}: maxdiff={maxdiff:.4f} (tol={tol:.4f}) {'OK' if ok else 'FAIL'}")

    for _ in range(3):
        deep_jit.bf16_gemm_nt(a, b, d)
    torch.cuda.synchronize()
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        deep_jit.bf16_gemm_nt(a, b, d)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    tflops = 2.0 * m * n * k / ms / 1e9
    print(f"deep_jit bf16_gemm_nt {m}^{3}: {ms:.3f} ms {tflops:.1f} TFLOPS")

    print("SAMPLE PASS" if ok else "SAMPLE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())