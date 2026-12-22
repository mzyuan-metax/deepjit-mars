# DeepJIT attention kernels (experimental)

- `fa_deepjit.hpcc` — BF16 flash-attention forward (head_dim=128, non-causal):
  - `fa2_deepjit` — BLOCK_M=64, BLOCK_N=32, 4 warps
  - `fa3_deepjit` — same + next-tile K/V register prefetch
  - `fa2_deepjit_128` — BLOCK_M=128, BLOCK_N=32, 8 warps (fastest: 16.0 TFLOPS @4096 h=32)
- `triton_flash_attn.py` — hcTriton forward (shape-aware config, 31.3 TFLOPS)
- `bench_attn.py` — driver for native SDPA / fa2 / fa3 / hcTriton / tilelang / deepjit
- `run_attn_final.cpp` — device-side correctness+timing driver for the DeepJIT kernels
- `archive/` — iteration history (v2–v9)

Build (Mars):

```bash
htcc -x hpcc -offload-arch native -fatbc attention/fa_deepjit.hpcc -o attention.hcfb --hpcc-path=/opt/hpcc -O3
```

Measured (BF16, b=1, h=16/32, d=128): s=1024 10.8, s=2048 13.9, s=4096 14.6–16.0 TFLOPS;
maxdiff 0 vs reference. Experimental; the GEMM path in `kernels/` is the production artifact.
