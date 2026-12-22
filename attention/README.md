# DeepJIT attention kernels (WIP)

- `fa_deepjit.hpcc` — BF16 flash-attention forward (head_dim=128):
  - `fa2_deepjit` — non-causal schedule, K/V tiles loaded per block
  - `fa3_deepjit` — register-prefetched next K/V tile (overlap variant)
- `triton_flash_attn.py` — hcTriton flash-attention forward (same math)
- `bench_attn.py` — driver for native SDPA / fa2 / fa3 / hcTriton / tilelang / tileops / deepjit

Build (Mars):

```bash
htcc -x hpcc -offload-arch native -fatbc attention/fa_deepjit.hpcc -o attention.hcfb --hpcc-path=/opt/hpcc -O3
```

Note: the DeepJIT attention kernels are experimental (not yet validated on
device); the GEMM path in `kernels/` is the production artifact.
