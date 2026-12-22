import math, torch, triton, triton.language as tl

@triton.jit
def _attn(Q, K, V, O, sm_scale, N_CTX: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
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
        m_i = m_new; l_i = l_new
    acc = acc / l_i[:, None]
    tl.store(O + ((b * N_CTX + offs_m[:, None]) * H + h) * D + offs_d[None, :], acc.to(tl.bfloat16))

b, s, h, d = 1, 1024, 16, 128
q = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
k = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
v = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
o = torch.empty_like(q)
_attn[(s // 64, b * h)](q, k, v, o, 1.0 / math.sqrt(d), N_CTX=s, H=h, D=d, BM=64, BN=64)
torch.cuda.synchronize()
ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)
print("simple kernel maxdiff:", (o.float() - ref.float()).abs().max().item())
