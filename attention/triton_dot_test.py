import torch, triton, triton.language as tl

@triton.jit
def dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, M)
    offs_k = tl.arange(0, K)
    offs_n = tl.arange(0, N)
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
    b = tl.load(B + offs_k[:, None] * N + offs_n[None, :])
    c = tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c)

a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
b = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
c = torch.empty(64, 64, device="cuda", dtype=torch.float32)
dot_kernel[(1,)](a, b, c, M=64, N=64, K=64)
torch.cuda.synchronize()
ref = a.float() @ b.float()
print("triton dot maxdiff:", (c - ref).abs().max().item())
