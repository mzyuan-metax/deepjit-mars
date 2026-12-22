"""hcTriton flash-attention forward (BF16, non-causal, head_dim=128).

Shape-aware block config (from a config sweep on Mars):
  * S <= 2048 : BLOCK_M=64,  BLOCK_N=16, 4 warps
  * S >= 4096 : BLOCK_M=128, BLOCK_N=32, 8 warps
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_kernel(Q, K, V, O, sm_scale,
                     N_CTX: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    b = off_hz // H
    h = off_hz % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + ((b * N_CTX + offs_m[:, None]) * H + h) * D + offs_d[None, :])
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for start_n in range(0, N_CTX, BN):
        offs_n = start_n + tl.arange(0, BN)
        k = tl.load(K + ((b * N_CTX + offs_n[:, None]) * H + h) * D + offs_d[None, :])
        v = tl.load(V + ((b * N_CTX + offs_n[:, None]) * H + h) * D + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        l_i = l_new
    acc = acc / l_i[:, None]
    tl.store(O + ((b * N_CTX + offs_m[:, None]) * H + h) * D + offs_d[None, :], acc.to(tl.bfloat16))


def flash_attn_func(q, k, v, block_m=None, block_n=None, num_warps=None):
    b, s, h, d = q.shape
    if s >= 4096:
        block_m, block_n, num_warps = 128, 32, 8
    else:
        block_m, block_n, num_warps = 64, 16, 4
    if block_m is not None:
        pass
    o = torch.empty_like(q)
    grid = (s // block_m, b * h)
    sm_scale = 1.0 / math.sqrt(d)
    _attn_fwd_kernel[grid](q, k, v, o, sm_scale, N_CTX=s, H=h, D=d, BM=block_m, BN=block_n,
                           num_warps=num_warps)
    return o
