#!/usr/bin/env python3
"""test_python_integration.py — deep_jit Python extension + deep_gemm routing.

Conditions (all required, else the test SKIPS with a reason):
  * Mars GPU visible (CUDA_VISIBLE_DEVICES), HTHPCC SDK at HPCC_PATH (or /opt/hpcc)
  * `deep_jit` extension importable (built from examples/deepgemm-cpp/csrc/python_api.cpp)
  * `deep_gemm` package importable (deep-gemm-mars wheel)
  * repo layout: <repo>/examples/deepgemm-cpp/include/deep_gemm present (kernel include root)

Run: python3 mars/tests/test_python_integration.py   (from anywhere; repo root
is derived from this file's location). Orchestrated by mars/tests/run_all.sh.

Covers:
  P1  deep_jit.init + bf16_gemm_nt correctness vs fp32 reference (multiple shapes)
  P2  deep_jit.bf16_gemm_nt input-contract errors (dtype/device/shape/contiguity)
  P3  deep_gemm.resolve_backend: 'deepjit' ok, 'auto' -> torch_bf16 (no hctlassEx),
      explicit 'hctlassEx' raises (documented explicit-error semantics)
  P4  deep_gemm.bf16_gemm_nt(backend='deepjit') numerics vs torch reference
  P5  deep_gemm backend='deepjit' silent torch fallback on ineligible shapes
  P6  TFLOPS sanity through the deep_gemm deepjit route (4096^3, > 60 TFLOPS)
  P7  platform baseline: deep_jit GEMM vs torch.matmul BF16 (hcBLAS path),
      both BF16-in/FP32-accum; cross-accumulation-order tolerance
"""
import os
import sys

# HPCC_PATH must be set before torch import (platform convention).
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT_ROOT = os.path.join(REPO, "examples", "deepgemm-cpp")

_results = []


def check(name, ok, detail=""):
    _results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def skip(reason):
    print(f"[SKIP] {reason}", flush=True)
    print(f"SUMMARY SKIP failures=0 ({reason})")
    sys.exit(0)


def main():
    if not torch.cuda.is_available():
        skip("no CUDA/HPCC device visible")
    try:
        import deep_jit  # noqa: F401
    except ImportError as e:
        skip(f"deep_jit extension not installed: {e}")
    try:
        import deep_gemm  # noqa: F401
        from deep_gemm import runtime as dg_runtime
    except ImportError as e:
        skip(f"deep_gemm package not installed: {e}")
    if not os.path.isdir(os.path.join(EXT_ROOT, "include", "deep_gemm")):
        skip(f"kernel include root missing: {EXT_ROOT}/include/deep_gemm")

    torch.manual_seed(0)
    dev = "cuda"

    # P1: deep_jit extension correctness
    deep_jit.init(EXT_ROOT)
    shapes = [(128, 128, 32), (256, 128, 64), (512, 512, 512),
              (1024, 512, 256), (2048, 2048, 2048)]
    p1_ok, p1_detail = True, []
    for (m, n, k) in shapes:
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        b = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        d = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        try:
            deep_jit.bf16_gemm_nt(a, b, d)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            p1_ok = False
            p1_detail.append(f"{m}x{n}x{k}:EXC:{str(e)[:60]}")
            continue
        ref = a.float() @ b.float().t()
        maxdiff = (d.float() - ref).abs().max().item()
        tol = 0.02 * ref.abs().max().item() + 0.05
        if maxdiff > tol:
            p1_ok = False
            p1_detail.append(f"{m}x{n}x{k}:maxdiff={maxdiff:.4f}>tol={tol:.4f}")
        else:
            p1_detail.append(f"{m}x{n}x{k}:md={maxdiff:.4f}")
    check("P1 deep_jit.bf16_gemm_nt correctness", p1_ok, " ".join(p1_detail))

    # P2: input-contract errors
    a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    d = torch.empty(256, 256, device=dev, dtype=torch.bfloat16)
    err_cases = {
        "fp16 dtype": lambda: deep_jit.bf16_gemm_nt(a.half(), b.half(), d.half()),
        "3-D tensors": lambda: deep_jit.bf16_gemm_nt(a[None], b[None], d[None]),
        "non-contiguous": lambda: deep_jit.bf16_gemm_nt(a.t(), b, d),
        "K mismatch": lambda: deep_jit.bf16_gemm_nt(a, b[:, :128].contiguous(), d),
        "D shape mismatch": lambda: deep_jit.bf16_gemm_nt(a, b, torch.empty(128, 128, device=dev, dtype=torch.bfloat16)),
        "unaligned M": lambda: deep_jit.bf16_gemm_nt(
            torch.randn(100, 256, device=dev, dtype=torch.bfloat16), b,
            torch.empty(100, 256, device=dev, dtype=torch.bfloat16)),
    }
    for name, fn in err_cases.items():
        try:
            fn()
            torch.cuda.synchronize()
            check(f"P2 reject {name}", False, "no error raised")
        except Exception:  # noqa: BLE001, S110
            check(f"P2 reject {name}", True)

    # P3: backend resolution semantics
    try:
        resolved = dg_runtime.resolve_backend("deepjit")
        check("P3 resolve_backend('deepjit')", resolved == "deepjit", f"-> {resolved}")
    except Exception as e:  # noqa: BLE001
        check("P3 resolve_backend('deepjit')", False, str(e)[:80])
    try:
        resolved = dg_runtime.resolve_backend("auto")
        has_hctlassEx = dg_runtime._hctlassEx_available()
        expected = "hctlassEx" if has_hctlassEx else "torch_bf16"
        check("P3 resolve_backend('auto')", resolved == expected,
              f"-> {resolved} (hctlassEx installed: {has_hctlassEx})")
    except Exception as e:  # noqa: BLE001
        check("P3 resolve_backend('auto')", False, str(e)[:80])
    if not dg_runtime._hctlassEx_available():
        try:
            dg_runtime.resolve_backend("hctlassEx")
            check("P3 explicit hctlassEx raises", False, "no error raised")
        except RuntimeError:
            check("P3 explicit hctlassEx raises", True)
    else:
        check("P3 explicit hctlassEx raises", True, "(hctlassEx installed; skip negative)")

    # P4: deep_gemm deepjit route numerics
    m, n, k = 512, 512, 512
    a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
    d = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    try:
        out = deep_gemm.bf16_gemm_nt(a, b, d, backend="deepjit")
        torch.cuda.synchronize()
        ref = a.float() @ b.float().t()
        maxdiff = ((out if out is not None else d).float() - ref).abs().max().item()
        tol = 0.02 * ref.abs().max().item() + 0.05
        check("P4 deep_gemm deepjit numerics", maxdiff <= tol, f"maxdiff={maxdiff:.4f}")
    except Exception as e:  # noqa: BLE001
        check("P4 deep_gemm deepjit numerics", False, str(e)[:100])

    # P5: ineligible shape -> silent torch fallback under backend='deepjit'
    a = torch.randn(100, 256, device=dev, dtype=torch.bfloat16)  # M%128 != 0
    b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    d = torch.empty(100, 256, device=dev, dtype=torch.bfloat16)
    try:
        out = deep_gemm.bf16_gemm_nt(a, b, d, backend="deepjit")
        torch.cuda.synchronize()
        ref = a.float() @ b.float().t()
        maxdiff = ((out if out is not None else d).float() - ref).abs().max().item()
        tol = 0.02 * ref.abs().max().item() + 0.05
        check("P5 ineligible shape falls back to torch", maxdiff <= tol,
              f"maxdiff={maxdiff:.4f} tol={tol:.4f}")
    except Exception as e:  # noqa: BLE001
        check("P5 ineligible shape falls back to torch", False, str(e)[:100])

    # P6: TFLOPS sanity through deep_gemm deepjit route
    m = n = k = 4096
    a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
    d = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    try:
        for _ in range(3):
            deep_gemm.bf16_gemm_nt(a, b, d, backend="deepjit")
        torch.cuda.synchronize()
        import time
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            deep_gemm.bf16_gemm_nt(a, b, d, backend="deepjit")
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1e3
        tflops = 2.0 * m * n * k / ms / 1e9
        print(f"deep_gemm deepjit 4096^3: {ms:.3f} ms {tflops:.1f} TFLOPS", flush=True)
        check("P6 deepjit GEMM TFLOPS sanity", tflops > 60.0, f"{tflops:.1f} TFLOPS")
    except Exception as e:  # noqa: BLE001
        check("P6 deepjit GEMM TFLOPS sanity", False, str(e)[:100])

    # P7: platform baseline — same-shape comparison against torch.matmul BF16
    # (hcBLAS vendor path on this platform). Both sides are BF16-in/FP32-accum;
    # accumulation order differs, so use the same tolerance scale as P1.
    m, n, k = 1024, 1024, 1024
    a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
    d = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    try:
        deep_jit.bf16_gemm_nt(a, b, d)
        torch.cuda.synchronize()
        ref_torch = torch.matmul(a, b.t())
        torch.cuda.synchronize()
        maxdiff = (d.float() - ref_torch.float()).abs().max().item()
        tol = 0.02 * ref_torch.abs().max().item() + 0.05
        check("P7 platform baseline torch bf16 matmul", maxdiff <= tol,
              f"maxdiff={maxdiff:.4f} tol={tol:.4f}")
    except Exception as e:  # noqa: BLE001
        check("P7 platform baseline torch bf16 matmul", False, str(e)[:100])

    failures = sum(1 for _, ok, _ in _results if not ok)
    print(f"SUMMARY {'ALL_PASS' if failures == 0 else 'FAILURES'} failures={failures}")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
