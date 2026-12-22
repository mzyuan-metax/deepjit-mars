"""Attention benchmark: native(torch SDPA) / fa2 / fa3 / hcTriton / tilelang / tileops / deepjit."""
import math, time, sys, os
import torch

SHAPES = [(1, 1024, 16, 128), (1, 2048, 16, 128), (1, 4096, 16, 128), (1, 4096, 32, 128)]

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3

def flops(b, s, h, d):
    return 4 * b * s * s * h * d

def native_sdpa(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

def make_fn(name):
    if name == "native":
        return native_sdpa, None
    if name == "fa2":
        from flash_attn import flash_attn_func
        return flash_attn_func, None
    if name == "fa3":
        from flash_attn_3 import flash_attn_func
        return flash_attn_func, None
    if name == "triton":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from triton_flash_attn import flash_attn_func
        return flash_attn_func, None
    if name == "tilelang":
        return None, "tilelang"
    if name == "tileops":
        return None, "tileops"
    if name == "deepjit":
        return None, "deepjit"
    raise SystemExit(f"unknown {name}")

def main():
    name = sys.argv[1]
    fn, special = make_fn(name)
    torch.manual_seed(0)
    for (b, s, h, d) in SHAPES:
        q = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
        if fn is not None:
            try:
                out = fn(q, k, v)
                torch.cuda.synchronize()
                ref = native_sdpa(q, k, v)
                md = (out.float() - ref.float()).abs().max().item()
                ms = bench(lambda: fn(q, k, v), 10, 3)
                print(f"ATTN {name} b={b} s={s} h={h} d={d} ms={ms:.4f} TFLOPS={flops(b,s,h,d)/ms/1e9:.1f} maxdiff={md:.4f}", flush=True)
            except Exception as e:
                print(f"ATTN {name} b={b} s={s} h={h} d={d} FAIL {type(e).__name__}: {str(e)[:160]}", flush=True)
        else:
            print(f"ATTN {name} b={b} s={s} h={h} d={d} SPECIAL:{special}", flush=True)

if __name__ == "__main__":
    main()
